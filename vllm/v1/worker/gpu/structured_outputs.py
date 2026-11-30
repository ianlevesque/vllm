# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

# Overridden on CPU in vllm/v1/worker/cpu/shm.py.
GRAMMAR_BITMASK_BLOCK_SIZE = 8192


def _build_grammar_mapping(
    req_ids: list[str],
    grammar_req_ids: list[str],
    cu_num_logits_np: np.ndarray,
    num_draft_tokens_per_req: np.ndarray | None,
    num_bonus_tokens: int,
    mask_stride: int,
    num_invalid_spec_tokens: dict[str, int] | None = None,
    *,
    fixed_stride: bool = False,
) -> list[int]:
    mapping: list[int] = []
    req_id_to_idx = {req_id: i for i, req_id in enumerate(req_ids)}
    for grammar_req_id in grammar_req_ids:
        req_idx = req_id_to_idx[grammar_req_id]
        if num_draft_tokens_per_req is None:
            num_positions = int(
                cu_num_logits_np[req_idx + 1] - cu_num_logits_np[req_idx]
            )
        else:
            # Grammar masks follow the scheduled layout even when adaptive
            # verification compacts the actual CPU logit offsets to bonus-only.
            num_positions = int(num_draft_tokens_per_req[req_idx]) + num_bonus_tokens
        row_count = mask_stride if fixed_stride else num_positions
        base = len(mapping)
        mapping.extend(
            req_idx * mask_stride + position for position in range(row_count)
        )
        num_invalid = (num_invalid_spec_tokens or {}).get(grammar_req_id, 0)
        # Negative keys mark input tokens in the invalid draft suffix. The
        # first logit row consumes the preceding sampled token, not a draft.
        for pos in range(
            max(1, num_positions - num_invalid), min(num_positions, row_count)
        ):
            mapping[base + pos] = -mapping[base + pos] - 1
    return mapping


class StructuredOutputsWorker:
    def __init__(
        self,
        max_num_logits: int,
        vocab_size: int,
        device: torch.device,
        mask_stride: int,
        num_bonus_tokens: int = 1,
    ):
        self.logits_indices = torch.zeros(
            max_num_logits, dtype=torch.int32, device=device
        )
        self.grammar_bitmask = torch.zeros(
            (max_num_logits, cdiv(vocab_size, 32)), dtype=torch.int32, device=device
        )
        self.device = device
        self.copy_stream = torch.cuda.Stream()
        self.mask_stride = mask_stride
        self.num_bonus_tokens = num_bonus_tokens

    def register_warmups(
        self,
        *,
        logits,
        vocab_size: int,
        invalid_spec_tokens: bool,
    ) -> None:
        from spark_ds41.sampling import tilelang_structured
        from spark_ds41.sampling.tilelang_sampling import _call, declare

        declare(
            lambda: [
                _call(
                    tilelang_structured.grammar_bitmask_kernel,
                    *tilelang_structured.grammar_bitmask_key(
                        dtype, self.mask_stride, has_invalid
                    ),
                )
                for dtype in dict.fromkeys(dt for dt, _ in logits)
                for has_invalid in ((False, True) if invalid_spec_tokens else (False,))
            ]
        )

    def apply_grammar_bitmask(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_req_ids: list[str],
        grammar_bitmask: np.ndarray,
        num_invalid_spec_tokens: dict[str, int] | None = None,
    ) -> None:
        if not grammar_req_ids:
            return

        # Asynchronously copy the bitmask to GPU.
        with torch.cuda.stream(self.copy_stream):
            bitmask = async_tensor_h2d(
                grammar_bitmask, out=self.grammar_bitmask[: grammar_bitmask.shape[0]]
            )

        mapping = _build_grammar_mapping(
            input_batch.req_ids,
            grammar_req_ids,
            input_batch.cu_num_logits_np,
            input_batch.num_draft_tokens_per_req,
            self.num_bonus_tokens,
            self.mask_stride,
            num_invalid_spec_tokens,
            fixed_stride=(
                bitmask.shape[0] == len(grammar_req_ids) * self.mask_stride
            ),
        )

        # Asynchronously copy the mapping to GPU.
        with torch.cuda.stream(self.copy_stream):
            logits_indices = torch.tensor(
                mapping, dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
            )
            logits_indices = self.logits_indices[: len(mapping)].copy_(
                logits_indices, non_blocking=True
            )

        # Ensure all async copies are complete before launching the kernel.
        current_stream = torch.cuda.current_stream()
        current_stream.wait_stream(self.copy_stream)

        assert bitmask.shape[0] == len(mapping)
        from spark_ds41 import use_tilelang_runner_kernels

        if logits.is_cuda and use_tilelang_runner_kernels():
            from spark_ds41.sampling import tilelang_structured

            tilelang_structured.apply_grammar_bitmask(
                logits,
                logits_indices,
                input_batch.cu_num_logits,
                input_batch.input_ids if num_invalid_spec_tokens else None,
                input_batch.logits_indices if num_invalid_spec_tokens else None,
                bitmask,
                self.mask_stride,
            )
        else:
            num_masks = bitmask.shape[0]
            vocab_size = logits.shape[-1]
            BLOCK_SIZE = GRAMMAR_BITMASK_BLOCK_SIZE
            grid = (num_masks, triton.cdiv(vocab_size, BLOCK_SIZE))
            _apply_grammar_bitmask_kernel[grid](
                logits,
                logits.stride(0),
                logits_indices,
                input_batch.cu_num_logits,
                bitmask,
                bitmask.stride(0),
                vocab_size,
                MASK_STRIDE=self.mask_stride,
                BLOCK_SIZE=BLOCK_SIZE,
            )

        # Ensure the copy stream waits for the device tensors to finish being used
        # before it re-uses or deallocates them
        self.copy_stream.wait_stream(current_stream)


# Adapted from
# https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    bitmask_idx = tl.program_id(0)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    logits_idx += position_idx
    position_is_active = position_idx < num_req_logits

    # Load the bitmask.
    block_id = tl.program_id(1)
    bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
    packed_bitmask = tl.load(
        bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
        mask=bitmask_offset < bitmask_stride,
    )
    # Unpack the bitmask.
    bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
    bitmask = bitmask.reshape(BLOCK_SIZE)

    # Apply the bitmask to the logits.
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(
        logits_ptr + logits_idx * logits_stride + block_offset,
        -float("inf"),
        mask=position_is_active & bitmask & (block_offset < vocab_size),
    )

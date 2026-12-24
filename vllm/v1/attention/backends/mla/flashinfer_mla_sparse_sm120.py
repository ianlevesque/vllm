# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 implementation variant for `FLASHINFER_MLA_SPARSE_SM120`."""

from typing import TYPE_CHECKING, cast

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
)
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseMetadata,
    _get_workspace_buffer,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import SparseMLABank
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer

# FlashInfer SM120 v32 prefill (num_tokens > 64) only instantiates topk=2048,
# whereas its decode kernel (num_tokens <= 64) accepts arbitrary topk widths
# (e.g. GLM-5.4 cycle-1 window_bank topk=128).
_SM120_DECODE_MAX_TOKENS = 64
_SM120_PREFILL_TOPK = 2048


def _kv_scale_format_for_model(model_type: str | None) -> str:
    if model_type is not None and model_type.startswith("glm"):
        return "arbitrary_fp32"
    return "pow2_fp32"


class FlashInferMLASparseSM120Impl(SparseMLACommonImpl[FlashInferMLASparseMetadata]):
    """SM120 FlashInfer sparse-MLA implementation."""

    is_sparse = True
    # GLM-5.4 enforces the sliding window through explicit loop_window_bank indices.
    supports_indexed_sliding_window = True
    supports_dcp = True
    can_return_lse_for_decode = True
    lse_base_on_e = True

    def get_fp8_ds_mla_row_bytes(self) -> int:
        if self.kv_lora_rank == 512 and self.qk_rope_head_dim == 0:
            return 528
        return super().get_fp8_ds_mla_row_bytes()

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        if any(
            [
                alibi_slopes,
                sliding_window and not self.supports_indexed_sliding_window,
                logits_soft_cap,
            ]
        ):
            raise NotImplementedError(
                "FLASHINFER_MLA_SPARSE_SM120 does not support alibi_slopes / "
                "sliding_window / logits_soft_cap"
            )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "FLASHINFER_MLA_SPARSE_SM120 only supports decoder self-attention"
            )

        if kv_cache_dtype not in ("fp8_ds_mla", "nvfp4_ds_mla"):
            raise NotImplementedError(
                "FLASHINFER_MLA_SPARSE_SM120 requires the packed fp8_ds_mla "
                f"or nvfp4_ds_mla KV cache layout; got kv_cache_dtype={kv_cache_dtype!r}."
            )

        topk_indices_buffer = mla_args.pop("topk_indices_buffer", None)
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        self.supports_dense_mha_prefill = self.qk_rope_head_dim > 0
        vllm_config = get_current_vllm_config()
        model_type = None
        if vllm_config.model_config is not None:
            model_type = getattr(
                vllm_config.model_config.hf_text_config, "model_type", None
            )
        self.kv_scale_format = (
            "nvfp4_ds_mla"
            if kv_cache_dtype == "nvfp4_ds_mla"
            else _kv_scale_format_for_model(model_type)
        )

        from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120

        if not has_flashinfer_sparse_mla_sm120():
            raise RuntimeError(
                "FLASHINFER_MLA_SPARSE_SM120 requires FlashInfer's "
                "sparse MLA decode API."
            )
        assert self.topk_indices_buffer is not None

        self.supports_quant_query_input = False
        self._workspace_buffer: torch.Tensor | None = None

    def prepare_sparse_bank(self, topk_width: int) -> SparseMLABank:
        """Prepare an explicit sparse bank descriptor for `forward_sparse_bank`."""
        return SparseMLABank(topk_width=topk_width)

    def forward_sparse_bank(
        self,
        bank: SparseMLABank,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        *,
        via_index_group: bool = False,
        layer: AttentionLayer | None = None,
        kv_layer: AttentionLayer | None = None,
        dcp_sharded: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend one explicit `(kv_cache, logical_topk)` bank on SM120.

        Always returns natural-log (`base-e`) float32 LSE `[tokens, heads]` so
        outputs feed `glm_loop`'s `merge_banks` and `MLADCPManager` directly.
        """
        del via_index_group
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        topk_width = logical_topk.shape[-1]
        assert topk_width == bank.topk_width, (
            f"bank built for top-k width {bank.topk_width}, got {topk_width}"
        )
        num_actual_toks = q.shape[0]
        if num_actual_toks == 0:
            out = q.new_empty((0, q.shape[1], self.kv_lora_rank), dtype=q.dtype)
            lse = torch.empty((0, q.shape[1]), dtype=torch.float32, device=q.device)
            return out, lse

        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_cache, attn_metadata.block_size
        )
        if dcp_sharded is None:
            # Infer from layer/kv_layer sliding_window when omitted:
            # GlmLoopLaterCycleAttention keeps small SWA window caches replicated.
            target_layer = kv_layer if kv_layer is not None else layer
            is_replicated_window = (
                target_layer is not None
                and getattr(target_layer, "sliding_window", None) is not None
            )
            use_dcp = (
                self.dcp_world_size > 1
                and not attn_metadata.kv_gathered
                and not is_replicated_window
            )
        else:
            use_dcp = (
                dcp_sharded
                and self.dcp_world_size > 1
                and not attn_metadata.kv_gathered
            )
        if use_dcp:
            topk_indices_physical, seq_lens = cast(
                tuple[torch.Tensor, torch.Tensor],
                triton_filter_and_convert_dcp_index(
                    attn_metadata.req_id_per_token[:num_actual_toks],
                    attn_metadata.block_table,
                    logical_topk[:num_actual_toks],
                    dcp_size=self.dcp_world_size,
                    dcp_rank=self.dcp_rank,
                    cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_width,
                    return_valid_counts=True,
                ),
            )
        else:
            topk_indices_physical, seq_lens = cast(
                tuple[torch.Tensor, torch.Tensor],
                triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[:num_actual_toks],
                    attn_metadata.block_table,
                    logical_topk[:num_actual_toks],
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_width,
                    return_valid_counts=True,
                ),
            )
        out, lse = self._run_mqa_kernel(
            q,
            # The SM120 kernels are built for 64-row pages only.
            kv_rows.view(-1, 64, kv_rows.shape[-1]),
            topk_indices_physical,
            seq_lens=seq_lens,
            return_lse=True,
        )
        assert lse is not None
        return out, lse

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)

        num_actual_toks = q.shape[0]
        want_lse = self.dcp_world_size > 1
        if num_actual_toks == 0:
            out = q.new_empty((0, q.shape[1], self.kv_lora_rank), dtype=q.dtype)
            lse = (
                torch.empty((0, q.shape[1]), dtype=torch.float32, device=q.device)
                if want_lse
                else None
            )
            return out, lse

        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[
            attn_metadata.topk_start : attn_metadata.topk_start + num_actual_toks
        ]
        index_group = self.index_group
        if isinstance(index_group, HiSparseMLAIndexGroup):
            assert self.dcp_world_size == 1
            num_decode_tokens = attn_metadata.num_decode_tokens
            physical_kv_cache = index_group.physical_kv_cache(self.index_group_index)
            if (
                num_decode_tokens == num_actual_toks
                or index_group.cache(self.index_group_index).all_context_pages_on_device
            ):
                topk_indices_physical = cast(
                    torch.Tensor,
                    index_group.convert_logical_to_physical_topk(
                        self.index_group_index,
                        topk_indices,
                        attn_metadata,
                        block_stride_rows=None,
                        return_valid_counts=False,
                    ),
                )
                return self._run_mqa_kernel(
                    q,
                    physical_kv_cache,
                    topk_indices_physical,
                    return_lse=want_lse,
                )

            outputs = []
            lses = []
            if num_decode_tokens:
                topk_indices_physical = cast(
                    torch.Tensor,
                    index_group.convert_logical_to_physical_topk(
                        self.index_group_index,
                        topk_indices[:num_decode_tokens],
                        attn_metadata,
                        block_stride_rows=None,
                        return_valid_counts=False,
                    ),
                )
                dec_out, dec_lse = self._run_mqa_kernel(
                    q[:num_decode_tokens],
                    physical_kv_cache,
                    topk_indices_physical,
                    return_lse=want_lse,
                )
                outputs.append(dec_out)
                if dec_lse is not None:
                    lses.append(dec_lse)
            prefill_cache, block_table, req_ids = index_group.stage_prefill_rows(
                self.index_group_index,
                kv_c_and_k_pe_cache,
                attn_metadata,
            )
            topk_indices_physical = cast(
                torch.Tensor,
                triton_convert_req_index_to_global_index(
                    req_ids,
                    block_table,
                    topk_indices[num_decode_tokens:],
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                ),
            )
            pre_out, pre_lse = self._run_mqa_kernel(
                q[num_decode_tokens:],
                prefill_cache,
                topk_indices_physical,
                return_lse=want_lse,
            )
            outputs.append(pre_out)
            if pre_lse is not None:
                lses.append(pre_lse)
            output = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
            lse = (
                (torch.cat(lses) if len(lses) > 1 else lses[0])
                if want_lse
                else None
            )
            return output, lse

        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        if self.dcp_world_size > 1 and not attn_metadata.kv_gathered:
            topk_indices_physical, seq_lens = cast(
                tuple[torch.Tensor, torch.Tensor],
                triton_filter_and_convert_dcp_index(
                    attn_metadata.req_id_per_token[:num_actual_toks],
                    attn_metadata.block_table,
                    topk_indices,
                    dcp_size=self.dcp_world_size,
                    dcp_rank=self.dcp_rank,
                    cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                    return_valid_counts=True,
                ),
            )
        else:
            topk_indices_physical = cast(
                torch.Tensor,
                triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[:num_actual_toks],
                    attn_metadata.block_table,
                    topk_indices,
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                ),
            )
            seq_lens = None
        return self._run_mqa_kernel(
            q,
            # The SM120 kernels are built for 64-row pages only.
            kv_rows.view(-1, 64, kv_rows.shape[-1]),
            topk_indices_physical,
            seq_lens=seq_lens,
            return_lse=want_lse,
        )

    def _run_mqa_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices_physical: torch.Tensor,
        *,
        seq_lens: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_actual_toks, input_heads, _ = q.shape
        # The shared FlashInfer SM120 prefill path requires >= 8 heads; pad
        # narrower queries before calling and slice back afterwards.
        kernel_heads = max(8, input_heads)
        if kernel_heads != input_heads:
            q = torch.nn.functional.pad(q, (0, 0, 0, kernel_heads - input_heads))

        output = q.new_empty(
            (num_actual_toks, kernel_heads, self.kv_lora_rank),
            dtype=q.dtype,
        )
        lse_out: torch.Tensor | None = (
            torch.empty(
                (num_actual_toks, kernel_heads),
                dtype=torch.float32,
                device=q.device,
            )
            if return_lse
            else None
        )
        if num_actual_toks == 0:
            return (
                output[:, :input_heads].contiguous(),
                lse_out[:, :input_heads].contiguous() if lse_out is not None else None,
            )

        if self._workspace_buffer is None:
            self._workspace_buffer = _get_workspace_buffer(q.device)

        from vllm.utils.flashinfer import (
            flashinfer_trtllm_batch_decode_with_kv_cache_mla,
        )

        sparse_capacity = topk_indices_physical.shape[1]
        kv_view = kv_cache.view(torch.uint8).unsqueeze(1)
        # Keep non-2048 top-k widths (e.g. GLM-5.4 window=128) on the <=64-row
        # SM120 decode kernel rather than hitting the topk=2048-only prefill grid.
        chunk_size = (
            _SM120_DECODE_MAX_TOKENS
            if sparse_capacity != _SM120_PREFILL_TOPK
            and num_actual_toks > _SM120_DECODE_MAX_TOKENS
            else num_actual_toks
        )
        for start in range(0, num_actual_toks, chunk_size):
            end = min(start + chunk_size, num_actual_toks)
            q_chunk = q[start:end]
            idx_chunk = topk_indices_physical[start:end]
            seq_chunk = seq_lens[start:end] if seq_lens is not None else None
            out_chunk = output[start:end]
            lse_chunk = lse_out[start:end] if lse_out is not None else None
            kwargs = dict(
                query=q_chunk.unsqueeze(1),
                kv_cache=kv_view,
                workspace_buffer=self._workspace_buffer,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                block_tables=idx_chunk.unsqueeze(1),
                seq_lens=seq_chunk,
                max_seq_len=sparse_capacity,
                out=out_chunk.unsqueeze(1),
                bmm1_scale=self.scale,
                bmm2_scale=1.0,
                sparse_mla_top_k=sparse_capacity,
                kv_scale_format=self.kv_scale_format,
            )
            if lse_chunk is not None:
                kwargs["lse"] = lse_chunk
                kwargs["return_lse"] = True
                kwargs["return_lse_base"] = "basee"
            flashinfer_trtllm_batch_decode_with_kv_cache_mla(**kwargs)
        output = output[:, :input_heads].contiguous()
        if lse_out is not None:
            lse_out = lse_out[:, :input_heads].contiguous()
        if seq_lens is not None:
            # A DCP shard or all-(-1) row may own no selected tokens. Its
            # kernel scratch is not a valid partial softmax; fill the neutral
            # element for merge_banks and MLADCPManager.
            empty_rows = seq_lens == 0
            output.masked_fill_(empty_rows.view(-1, 1, 1), 0.0)
            if lse_out is not None:
                lse_out.masked_fill_(empty_rows.view(-1, 1), float("-inf"))
        return output, lse_out

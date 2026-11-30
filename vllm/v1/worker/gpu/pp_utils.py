# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.distributed.pp_transport import BroadcastSpec, NcclBroadcast, PPBroadcast
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    sampled_tokens: torch.Tensor  # [num_reqs, sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]
    confidences: torch.Tensor | None = None  # [planes, num_reqs, num_speculative_steps]
    is_calibrated: torch.Tensor | None = None  # [1] int32


@dataclass(slots=True)
class PendingConf:
    """Last-rank mirror of PendingRecv for lockstep PP adaptive verification."""

    event: torch.cuda.Event
    confidences: torch.Tensor
    is_calibrated: torch.Tensor
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    need_sampled_mask: np.ndarray
    gen_at_receive_np: np.ndarray


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if getattr(input_batch, "max_seq_len_np", None) is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    The broadcasts (`broadcast_specs`) use the PP transport when it carries
    them, and otherwise a dedicated NCCL communicator (sibling of the PP
    `device_group`), so they do not serialize on the wire with the
    inter-stage hidden-state p2p ops.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        pp_group = get_pp_group()
        self.is_last_rank = pp_group.is_last_rank
        self.last_rank = pp_group.last_rank
        self.pp_world_size = pp_group.world_size
        self.local_last_rank = pp_group.world_size - 1
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        self.max_num_reqs = max_num_reqs
        self._pp_bcast_p2p = None
        if os.environ.get("VLLM_PP_SPARKNET_P2P", "0") == "1":
            from sparknet.integration.vllm import SparknetOneShotP2P

            p2p = SparknetOneShotP2P(
                group=get_pp_group().cpu_group,
                device=device,
                slot_bytes=64 * 1024,
                pack_bytes=256 * 1024,
            )
            if not p2p.disabled:
                self._pp_bcast_p2p = p2p

        # Dedicated subgroup and PPBroadcast channels when SparkNet P2P is off.
        self.broadcast_group = (
            None
            if self._pp_bcast_p2p is not None
            else get_pp_group().make_sibling_device_group(
                group_desc="pp_broadcast"
            )
        )
        n = max_num_reqs
        self.broadcast_specs: dict[str, dict[str, BroadcastSpec]] = {}
        self.broadcasts: dict[str, PPBroadcast] = {}
        if self.broadcast_group is not None:
            self.broadcast_specs["sampled"] = {
                "tokens": (torch.int64, n * self.max_sample_len),
                "counts": (torch.int32, 2 * n),
            }
            if num_speculative_steps > 0:
                self.broadcast_specs["drafts"] = {
                    "drafts": (torch.int64, n * num_speculative_steps)
                }
            self.broadcasts = {
                name: NcclBroadcast(
                    self.broadcast_group, self.last_rank, specs, device
                )
                for name, specs in self.broadcast_specs.items()
            }
        # Whether sampled tokens were broadcast this step.
        self.sampled_tokens_broadcast = False
        self.broadcast_confidences: bool = False
        self.confidence_planes: int = 1
        self.local_conf_queue: deque[PendingConf | None] = deque()
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False
        # The intermediate tensors this stage receives sharded across TP ranks.
        self.sequence_parallel: frozenset[str] = frozenset()

    def configure_confidence_broadcast(
        self, enabled: bool, *, planes: int = 1
    ) -> None:
        self.broadcast_confidences = bool(enabled and self.num_speculative_steps > 0)
        self.confidence_planes = max(1, int(planes))
        if self.broadcast_confidences and self.broadcast_group is not None:
            conf_specs: dict[str, BroadcastSpec] = {
                "confidences": (
                    torch.float32,
                    self.confidence_planes
                    * self.max_num_reqs
                    * self.num_speculative_steps,
                ),
                "is_calibrated": (torch.int32, 1),
            }
            self.broadcast_specs["confidences"] = conf_specs
            if "confidences" not in self.broadcasts:
                self.broadcasts["confidences"] = NcclBroadcast(
                    self.broadcast_group,
                    self.last_rank,
                    conf_specs,
                    self.device,
                )
        if self.is_last_rank and self.broadcast_confidences:
            self.local_conf_queue = deque([None] * self.pp_world_size)
        else:
            self.local_conf_queue = deque()

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def _sample_len(self, input_batch: InputBatch) -> int:
        # Width of the sampled-token broadcast. Must be the same on all ranks.
        if self._pp_bcast_p2p is not None:
            return self.max_sample_len
        return (
            self.max_sample_len
            if getattr(input_batch, "num_draft_tokens", 0) > 0
            else 1
        )

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def allocate_intermediate_tensors(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype,
        max_num_tokens: int,
        num_position_dims: int,
    ) -> IntermediateTensors:
        """What a non-first stage receives: the intermediate tensors its model
        declares, as it allocates them, plus the positions the first stage
        relays and the aux hidden states earlier stages take."""
        tensors = model.make_empty_intermediate_tensors(
            max_num_tokens, dtype, self.device
        )
        # A model declares a tensor sequence parallel by allocating one TP
        # rank's rows of it.
        rows = {k: t.shape[0] for k, t in tensors.items()}
        self.sequence_parallel = frozenset(
            k for k, n in rows.items() if n != max_num_tokens
        )
        if self.sequence_parallel:
            sp_rows = cdiv(max_num_tokens, get_tp_group().world_size)
            assert all(rows[k] == sp_rows for k in self.sequence_parallel), (
                f"Intermediate tensors of {rows} rows for {max_num_tokens} tokens"
            )
        if self.relay_positions:
            tensors[PP_POSITIONS_KEY] = torch.zeros(
                (max_num_tokens, num_position_dims),
                dtype=torch.int64,
                device=self.device,
            )
        if self.upstream_aux_keys:
            from vllm.model_executor.models.interfaces import get_eagle_decoder

            decoder = cast(torch.nn.Module, get_eagle_decoder(model))
            for key in self.upstream_aux_keys:
                tensors[key] = torch.zeros(
                    (max_num_tokens, decoder.config.hidden_size),
                    dtype=decoder.aux_hidden_state_dtype or dtype,
                    device=self.device,
                )
        return tensors

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def intermediate_tensor_inputs(
        self, persistent: IntermediateTensors, num_tokens: int
    ) -> IntermediateTensors:
        """Views of the persistent intermediate tensors for a batch padded to
        `num_tokens`: `cdiv(num_tokens, tp_size)` rows of the sequence-parallel
        ones."""
        sp_rows = cdiv(num_tokens, get_tp_group().world_size)
        return IntermediateTensors(
            {
                k: v[: sp_rows if k in self.sequence_parallel else num_tokens]
                for k, v in persistent.items()
            }
        )

    def copy_received(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors,
        num_tokens: int,
        num_tokens_padded: int,
    ) -> None:
        """Copy the received tokens into the persistent intermediate tensors.

        The previous stage sends the first `num_tokens` rows of each tensor, so
        every TP rank receives `min(cdiv(padded, tp_size), num_tokens)` rows of a
        sequence-parallel one, `padded` being that stage's padded batch size.
        Where that differs from this stage's count, every TP rank sees it and
        the rows are re-split for this stage's padding."""
        tp = get_tp_group()
        sp_rows = cdiv(num_tokens_padded, tp.world_size)
        for k, dst in persistent.items():
            src = received[k]
            if k not in self.sequence_parallel:
                src = src[:num_tokens]
            elif src.shape[0] != min(sp_rows, num_tokens):
                # The previous stage padded the batch to another size.
                src = tp.all_gather(src, 0)[:num_tokens]
                src = src[tp.rank_in_group * sp_rows :][:sp_rows]
            # Some PP transports receive into the persistent tensors.
            if src.data_ptr() != dst.data_ptr():
                dst[: src.shape[0]].copy_(src)

    def prepare_intermediate_tensors(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors | None,
        positions: torch.Tensor,
        input_batch: InputBatch,
    ) -> IntermediateTensors:
        """The model's intermediate tensors for this step: what the previous
        stage sent (nothing in dummy runs) copied into the persistent tensors,
        as views for the padded batch. CUDA graph padding can differ between
        stages, so only the unpadded tokens are copied."""
        if received is not None:
            num_tokens = input_batch.num_tokens
            self.copy_received(
                persistent, received, num_tokens, input_batch.num_tokens_after_padding
            )
            self.receive_positions(received, positions, num_tokens)
        return self.intermediate_tensor_inputs(
            persistent, input_batch.num_tokens_after_padding
        )

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(
        self,
        draft_tokens_to_update: torch.Tensor | None = None,
        *,
        on_confidences: Callable[
            [torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor], None
        ]
        | None = None,
    ) -> dict[str, torch.Tensor | None] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        self.main_stream.wait_event(slot.event)
        keep_idx_mapping = slot.idx_mapping
        keep_idx_mapping_np = slot.idx_mapping_np
        keep_t = None
        if exclude_mask.any():
            keep = ~exclude_mask
            keep_t = torch.as_tensor(keep, device=self.device)
            keep_idx_mapping_np = slot.idx_mapping_np[keep]
            keep_idx_mapping = async_tensor_h2d(keep_idx_mapping_np, device=self.device)
        if slot.draft_tokens is not None and draft_tokens_to_update is not None:
            dt = slot.draft_tokens[keep_t] if keep_t is not None else slot.draft_tokens
            draft_tokens_to_update[keep_idx_mapping] = dt
        if (
            slot.confidences is not None
            and slot.is_calibrated is not None
            and on_confidences is not None
        ):
            conf_slice = (
                slot.confidences[:, keep_t, :] if keep_t is not None else slot.confidences
            )
            on_confidences(
                keep_idx_mapping, keep_idx_mapping_np, conf_slice, slot.is_calibrated
            )
        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=slot.draft_tokens,
        )

    def consume_local_confidences(
        self,
        on_confidences: Callable[
            [torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor], None
        ]
        | None,
    ) -> None:
        if not self.local_conf_queue:
            return
        slot = self.local_conf_queue.popleft()
        self.local_conf_queue.append(None)
        if slot is None or on_confidences is None:
            return
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        if exclude_mask.all():
            return
        self.main_stream.wait_event(slot.event)
        if exclude_mask.any():
            keep = ~exclude_mask
            keep_t = torch.as_tensor(keep, device=self.device)
            keep_idx_np = slot.idx_mapping_np[keep]
            keep_idx = async_tensor_h2d(keep_idx_np, device=self.device)
            conf_slice = slot.confidences[:, keep_t, :]
        else:
            keep_idx = slot.idx_mapping
            keep_idx_np = slot.idx_mapping_np
            conf_slice = slot.confidences
        on_confidences(keep_idx, keep_idx_np, conf_slice, slot.is_calibrated)

    def broadcast_drafts(
        self,
        draft_tokens: torch.Tensor,
        input_batch: InputBatch | None = None,
        *,
        confidences: torch.Tensor | None = None,
        is_calibrated: bool = False,
    ) -> None:
        """Broadcast draft proposals (and optional adaptive verification confidences)."""
        assert self.is_last_rank
        if input_batch is not None:
            need_sampled_mask = compute_need_sampled_mask(input_batch)
            if need_sampled_mask is None:
                return
            gen_at_send_np = self.req_idx_gen_np[input_batch.idx_mapping_np]
            send_src = draft_tokens[input_batch.idx_mapping]
            num_reqs = input_batch.num_reqs
        else:
            if not self.sampled_tokens_broadcast:
                return
            need_sampled_mask = None
            gen_at_send_np = None
            send_src = draft_tokens
            num_reqs = draft_tokens.shape[0]
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            send = send_src.contiguous()
            if input_batch is not None:
                input_batch.idx_mapping.record_stream(self.broadcast_stream)
            draft_tokens.record_stream(self.broadcast_stream)
            send_conf = None
            send_cal = None
            if self.broadcast_confidences:
                if confidences is None:
                    send_conf = torch.ones(
                        (
                            self.confidence_planes,
                            num_reqs,
                            self.num_speculative_steps,
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )
                else:
                    send_conf = confidences.contiguous()
                    confidences.record_stream(self.broadcast_stream)
                send_cal = torch.tensor(
                    [1 if is_calibrated else 0],
                    dtype=torch.int32,
                    device=self.device,
                )
            if self._pp_bcast_p2p is not None:
                payload = (
                    [send, send_conf, send_cal]
                    if self.broadcast_confidences
                    else [send]
                )
                for dst in range(self.pp_world_size):
                    if dst != self.local_last_rank:
                        self._pp_bcast_p2p.send_tensors(
                            payload, dst=dst, stream=self.broadcast_stream
                        )
            else:
                self.broadcasts["drafts"].send({"drafts": send})
                if self.broadcast_confidences:
                    assert send_conf is not None and send_cal is not None
                    self.broadcasts["confidences"].send(
                        {"confidences": send_conf, "is_calibrated": send_cal}
                    )
            if self.broadcast_confidences:
                assert send_conf is not None and send_cal is not None
                ev = self.broadcast_stream.record_event()
                send_conf.record_stream(self.main_stream)
                send_cal.record_stream(self.main_stream)
                if (
                    self.local_conf_queue
                    and input_batch is not None
                    and need_sampled_mask is not None
                    and gen_at_send_np is not None
                ):
                    self.local_conf_queue[-1] = PendingConf(
                        ev,
                        send_conf,
                        send_cal,
                        input_batch.idx_mapping,
                        input_batch.idx_mapping_np,
                        need_sampled_mask,
                        gen_at_send_np,
                    )

    def receive(
        self, input_batch: InputBatch, recv_drafts: bool | None = None
    ) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            return False
        if recv_drafts is None:
            recv_drafts = self.num_speculative_steps > 0
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]
        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sample_len = self._sample_len(input_batch)
            if self._pp_bcast_p2p is not None:
                sampled_tokens = torch.empty(
                    num_reqs, sample_len, dtype=torch.int64, device=self.device
                )
                combined = torch.empty(
                    2, num_reqs, dtype=torch.int32, device=self.device
                )
                self._pp_bcast_p2p.recv_tensors(
                    [sampled_tokens, combined],
                    src=self.local_last_rank,
                    stream=self.broadcast_stream,
                )
            else:
                received = self.broadcasts["sampled"].recv(
                    {
                        "tokens": (num_reqs, sample_len),
                        "counts": (2, num_reqs),
                    }
                )
                sampled_tokens, combined = received["tokens"], received["counts"]
            draft_tokens = None
            confidences = None
            is_calibrated = None
            if recv_drafts:
                if self._pp_bcast_p2p is not None:
                    draft_tokens = sampled_tokens.new_empty(
                        num_reqs, self.num_speculative_steps
                    )
                    if self.broadcast_confidences:
                        confidences = torch.empty(
                            self.confidence_planes,
                            num_reqs,
                            self.num_speculative_steps,
                            dtype=torch.float32,
                            device=self.device,
                        )
                        is_calibrated = torch.empty(
                            1, dtype=torch.int32, device=self.device
                        )
                    rx_payload = (
                        [draft_tokens, confidences, is_calibrated]
                        if self.broadcast_confidences
                        else [draft_tokens]
                    )
                    self._pp_bcast_p2p.recv_tensors(
                        rx_payload,
                        src=self.local_last_rank,
                        stream=self.broadcast_stream,
                    )
                else:
                    draft_tokens = self.broadcasts["drafts"].recv(
                        {"drafts": (num_reqs, self.num_speculative_steps)}
                    )["drafts"]
                    if self.broadcast_confidences:
                        conf_recv = self.broadcasts["confidences"].recv(
                            {
                                "confidences": (
                                    self.confidence_planes,
                                    num_reqs,
                                    self.num_speculative_steps,
                                ),
                                "is_calibrated": (1,),
                            }
                        )
                        confidences = conf_recv["confidences"]
                        is_calibrated = conf_recv["is_calibrated"]
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(self.main_stream)
            if confidences is not None:
                confidences.record_stream(self.main_stream)
            if is_calibrated is not None:
                is_calibrated.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
            confidences,
            is_calibrated,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            self.sampled_tokens_broadcast = False
            return

        assert sampled_token_ids.dtype == torch.int64
        self.sampled_tokens_broadcast = True

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sample_len = self._sample_len(input_batch)
            if self._pp_bcast_p2p is not None:
                send_tokens = torch.nn.functional.pad(
                    sampled_token_ids,
                    (0, sample_len - sampled_token_ids.shape[-1]),
                ).contiguous()
                combined = torch.stack((num_sampled, num_rejected), dim=0).contiguous()
                for dst in range(self.pp_world_size):
                    if dst != self.local_last_rank:
                        self._pp_bcast_p2p.send_tensors(
                            [send_tokens, combined],
                            dst=dst,
                            stream=self.broadcast_stream,
                        )
            else:
                # receive() allocates the same width on the other ranks.
                assert sampled_token_ids.shape[-1] == sample_len
                combined = torch.stack((num_sampled, num_rejected), dim=0)
                self.broadcasts["sampled"].send(
                    {"tokens": sampled_token_ids, "counts": combined}
                )
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)

    def close(self) -> None:
        if self._pp_bcast_p2p is not None:
            self._pp_bcast_p2p.close()
            self._pp_bcast_p2p = None

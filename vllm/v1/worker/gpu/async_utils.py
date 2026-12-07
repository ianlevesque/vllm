# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.platforms import current_platform
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.utils import raise_if_nan_logits

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool


def _timing_event() -> torch.Event:
    return torch.Event(enable_timing=True)


@dataclass(slots=True)
class StepTimingEvents:
    forward_start: torch.Event = field(default_factory=_timing_event)
    forward_end: torch.Event = field(default_factory=_timing_event)
    drafter_start: torch.Event = field(default_factory=_timing_event)
    drafter_end: torch.Event = field(default_factory=_timing_event)


class StepTimingCollector:
    """Times the steps run inside `collect`; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._batch = (False, 0, 0)
        self._timed: list[tuple[StepTimingEvents, tuple[bool, int, int]]] = []

    @contextlib.contextmanager
    def collect(self) -> Generator[list[StepTimingSample]]:
        """Time every step run in this block.

        The yielded list holds one sample per timed step once the block exits;
        it stays empty inside the block, where the timings are still on device.
        """
        samples: list[StepTimingSample] = []
        self._collecting = True
        try:
            yield samples
        finally:
            self._collecting = False
            timed, self._timed, self._step = self._timed, [], None
        if not timed:
            return
        # Same stream, issue order: once the last step is done, so are the rest.
        timed[-1][0].drafter_end.synchronize()
        samples.extend(
            StepTimingSample(
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                num_target_tokens,
                num_reqs,
                full_cudagraph,
            )
            for events, (full_cudagraph, num_target_tokens, num_reqs) in timed
        )

    def record_batch(self, input_batch: "InputBatch", full_cudagraph: bool) -> None:
        """Costs from different execution modes must not share a cost curve."""
        self._batch = (full_cudagraph, input_batch.num_tokens, input_batch.num_reqs)

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()

    def drafter_start(self) -> None:
        if self._step is not None:
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._timed.append((self._step, self._batch))
            self._step = None


class AsyncOutputSlot:
    """Persistent blocking copy event and pinned host byte slabs for one
    in-flight AsyncOutput, eliminating per-step cuEventCreateWithFlags and
    CachingHostAllocator traffic on steady-state decode steps."""

    __slots__ = (
        "copy_event",
        "_sampled_bytes",
        "_num_sampled_bytes",
        "_sink_events_bytes",
        "_num_drafted_bytes",
        "_num_verified_bytes",
    )

    def __init__(self, max_num_reqs: int, max_sampled_cols: int = 24) -> None:
        cap_reqs = max(1, int(max_num_reqs))
        cap_cols = max(8, int(max_sampled_cols))
        self.copy_event = torch.Event(blocking=True)
        self._sampled_bytes = torch.empty(
            (cap_reqs * cap_cols * 8,), dtype=torch.uint8, pin_memory=True
        )
        self._num_sampled_bytes = torch.empty(
            (cap_reqs * 8,), dtype=torch.uint8, pin_memory=True
        )
        self._sink_events_bytes = torch.empty(
            (cap_reqs * 8 * 8,), dtype=torch.uint8, pin_memory=True
        )
        self._num_drafted_bytes = torch.empty(
            (cap_reqs * 8,), dtype=torch.uint8, pin_memory=True
        )
        self._num_verified_bytes = torch.empty(
            (cap_reqs * 8,), dtype=torch.uint8, pin_memory=True
        )

    @staticmethod
    def _copy(buf: torch.Tensor, src: torch.Tensor) -> np.ndarray:
        nbytes = src.numel() * src.element_size()
        if src.is_cuda and src.is_contiguous() and nbytes <= buf.numel():
            dst = buf[:nbytes].view(src.dtype).view(src.shape)
            dst.copy_(src, non_blocking=True)
            return dst.numpy()
        return async_copy_to_np(src)

    def copy_sampled(self, src: torch.Tensor) -> np.ndarray:
        return self._copy(self._sampled_bytes, src)

    def copy_num_sampled(self, src: torch.Tensor) -> np.ndarray:
        return self._copy(self._num_sampled_bytes, src)

    def copy_sink_events(self, src: torch.Tensor) -> np.ndarray:
        return self._copy(self._sink_events_bytes, src)

    def copy_num_drafted(self, src: torch.Tensor) -> np.ndarray:
        return self._copy(self._num_drafted_bytes, src)

    def copy_num_verified(self, src: torch.Tensor) -> np.ndarray:
        return self._copy(self._num_verified_bytes, src)


class AsyncOutputRing:
    """Fixed ring of AsyncOutputSlot instances sized beyond max concurrent
    in-flight batches so pinned host views remain untouched until consumed."""

    __slots__ = ("_slots", "_idx")

    def __init__(
        self,
        max_num_reqs: int,
        max_sampled_cols: int = 24,
        ring_size: int = 8,
    ) -> None:
        size = max(2, int(ring_size))
        self._slots = tuple(
            AsyncOutputSlot(max_num_reqs, max_sampled_cols=max_sampled_cols)
            for _ in range(size)
        )
        self._idx = 0

    def next_slot(self) -> AsyncOutputSlot:
        idx = self._idx
        self._idx = (idx + 1) % len(self._slots)
        return self._slots[idx]


class AsyncOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
        check_ep_fault: bool = False,
        pending_aux_output: "PendingAuxOutput | None" = None,
        num_drafted_tokens_per_req: torch.Tensor | None = None,
        num_verified_tokens_per_req: torch.Tensor | None = None,
        take_kv_transfer_results: Callable[[ModelRunnerOutput], None] | None = None,
        output_slot: AsyncOutputSlot | None = None,
        pre_cloned_counts: bool = False,
        defer_copy: bool = False,
    ):
        self.take_kv_transfer_results = take_kv_transfer_results
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.copy_stream = copy_stream
        self.num_sampled_tokens = num_sampled_tokens
        self.pending_aux_output = pending_aux_output
        if pre_cloned_counts:
            self.num_drafted_tokens_per_req = num_drafted_tokens_per_req
            self.num_verified_tokens_per_req = num_verified_tokens_per_req
        else:
            self.num_drafted_tokens_per_req = (
                num_drafted_tokens_per_req.clone()
                if num_drafted_tokens_per_req is not None
                else None
            )
            self.num_verified_tokens_per_req = (
                num_verified_tokens_per_req.clone()
                if num_verified_tokens_per_req is not None
                else None
            )
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = (
            output_slot.copy_event
            if output_slot is not None
            else torch.Event(blocking=True)
        )
        self._output_slot = output_slot
        self._main_stream = main_stream
        self._has_fault: torch.Tensor | None = None
        self._copy_stream = copy_stream
        self.copy_draft_alloc: torch.Tensor | None = None
        self.copy_draft_alloc_np: np.ndarray | None = None
        self.copy_draft_alloc_event: torch.Event | None = None
        self._copy_draft_alloc_same_stream: bool = False
        sink = getattr(sampler_output, "sink", None)
        sampled_token_ids = sampler_output.sampled_token_ids
        if sink is not None and sink.tokens is not None:
            assert sink.num_tokens is not None
            sampled_token_ids = sink.tokens
            num_sampled_tokens = sink.num_tokens
            self.num_sampled_tokens = num_sampled_tokens
        self._sampled_token_ids_gpu = sampled_token_ids
        self._sink = sink
        self.sampled_token_ids: np.ndarray | None = None
        self.num_sampled_tokens_np: np.ndarray | None = None
        self.num_drafted_tokens_per_req_np: np.ndarray | None = None
        self.num_verified_tokens_per_req_np: np.ndarray | None = None
        self.sink_events: np.ndarray | None = None
        self.sink_recovered_logprobs: np.ndarray | None = None
        self.sink_recovered_ranks: np.ndarray | None = None
        self.logprobs_tensors: LogprobsTensors | None = None
        self.num_nans: np.ndarray | None = None
        self.sampling_mask_tensors: SamplingMaskTensors | None = None
        self.prompt_logprobs_dict: dict[str, LogprobsTensors | None] = {}
        self.prompt_token_id_logprobs_dict: dict[str, torch.Tensor] = {}
        self._has_fault_gpu: torch.Tensor | None = None
        if check_ep_fault:
            # Computed on the main stream: the copy stream only carries copies.
            self._has_fault_gpu = get_ep_all2all_manager().query_fault()

        self._copy_deferred = False
        if defer_copy:
            self._copy_deferred = True
        else:
            with stream(copy_stream, main_stream):
                self._enqueue_d2h_copies(wait_main=True, record_copy_event=True)

    def _enqueue_d2h_copies(
        self, *, wait_main: bool, record_copy_event: bool
    ) -> None:
        if wait_main:
            self._copy_stream.wait_stream(self._main_stream)
        slot = self._output_slot
        sink = self._sink
        sampler_output = self.sampler_output
        self.sampled_token_ids = (
            slot.copy_sampled(self._sampled_token_ids_gpu)
            if slot is not None
            else async_copy_to_np(self._sampled_token_ids_gpu)
        )
        if sink is not None:
            self.sink_events = (
                slot.copy_sink_events(sink.events)
                if slot is not None
                else async_copy_to_np(sink.events)
            )
            if sink.recovered_logprobs is not None:
                assert sink.recovered_ranks is not None
                self.sink_recovered_logprobs = async_copy_to_np(
                    sink.recovered_logprobs
                )
                self.sink_recovered_ranks = async_copy_to_np(sink.recovered_ranks)
        if sampler_output.logprobs_tensors is not None:
            self.logprobs_tensors = (
                sampler_output.logprobs_tensors.to_cpu_nonblocking()
            )
        if sampler_output.num_nans is not None:
            self.num_nans = async_copy_to_np(sampler_output.num_nans)
        self.num_sampled_tokens_np = (
            slot.copy_num_sampled(self.num_sampled_tokens)
            if slot is not None
            else async_copy_to_np(self.num_sampled_tokens)
        )
        if self.num_drafted_tokens_per_req is not None:
            self.num_drafted_tokens_per_req_np = (
                slot.copy_num_drafted(self.num_drafted_tokens_per_req)
                if slot is not None
                else async_copy_to_np(self.num_drafted_tokens_per_req)
            )
        if self.num_verified_tokens_per_req is not None:
            self.num_verified_tokens_per_req_np = (
                slot.copy_num_verified(self.num_verified_tokens_per_req)
                if slot is not None
                else async_copy_to_np(self.num_verified_tokens_per_req)
            )
        if sampler_output.sampling_mask_tensors is not None:
            self.sampling_mask_tensors = (
                sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
            )
        if self.model_runner_output.prompt_logprobs_dict:
            self.prompt_logprobs_dict = {
                k: v.to_cpu_nonblocking() if v is not None else None
                for k, v in self.model_runner_output.prompt_logprobs_dict.items()
            }
        token_id_logprobs = self.model_runner_output.prompt_token_id_logprobs_dict
        if token_id_logprobs:
            self.prompt_token_id_logprobs_dict = {
                k: v.to("cpu", non_blocking=True) for k, v in token_id_logprobs.items()
            }
        if self.pending_aux_output is not None:
            self.pending_aux_output.enqueue_cpu_copy(
                num_sampled=self.num_sampled_tokens_np,
                num_rejected=async_copy_to_np(sampler_output.num_rejected),
            )
        if self._has_fault_gpu is not None:
            self._has_fault = self._has_fault_gpu.to("cpu", non_blocking=True)
        self._copy_deferred = False
        if record_copy_event:
            self.copy_event.record(self._copy_stream)

    def wait_for_stream(self, main_stream: torch.Stream) -> None:
        """Delay output readiness until work queued on main_stream completes."""
        if self._copy_deferred:
            with stream(self._copy_stream, self._main_stream):
                self._enqueue_d2h_copies(wait_main=True, record_copy_event=False)
        self.copy_stream.wait_stream(main_stream)
        self.copy_event.record(self.copy_stream)
        if self._copy_draft_alloc_same_stream and self.copy_draft_alloc_event is not None:
            self.copy_draft_alloc_event.record(self.copy_stream)

    def attach_copy_draft_alloc(
        self,
        copy_draft_alloc: Any,
        copy_stream: torch.Stream,
        main_stream: torch.Stream,
        *,
        num_reqs: int | None = None,
        alloc_event: torch.Event | None = None,
    ) -> None:
        self.copy_draft_alloc_event = (
            alloc_event if alloc_event is not None else torch.Event(blocking=True)
        )
        same_stream = (
            copy_stream is self._copy_stream or copy_stream == self._copy_stream
        )
        self._copy_draft_alloc_same_stream = same_stream
        if self._copy_deferred and not same_stream:
            with stream(self._copy_stream, self._main_stream):
                self._enqueue_d2h_copies(wait_main=True, record_copy_event=True)
        if hasattr(copy_draft_alloc, "copy_to_cpu"):
            n = copy_draft_alloc.gpu.shape[0] if num_reqs is None else num_reqs
            self.copy_draft_alloc = copy_draft_alloc.gpu[:n]
            with stream(copy_stream, main_stream):
                copy_stream.wait_stream(main_stream)
                if self._copy_deferred:
                    self._enqueue_d2h_copies(
                        wait_main=False, record_copy_event=False
                    )
                copy_draft_alloc.copy_to_cpu(n)
                self.copy_draft_alloc_np = copy_draft_alloc.np[:n]
                self.copy_draft_alloc_event.record(copy_stream)
            return
        self.copy_draft_alloc = copy_draft_alloc.clone()
        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if self._copy_deferred:
                self._enqueue_d2h_copies(
                    wait_main=False, record_copy_event=False
                )
            self.copy_draft_alloc_np = async_copy_to_np(self.copy_draft_alloc)
            self.copy_draft_alloc_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if self._copy_deferred:
            with stream(self._copy_stream, self._main_stream):
                self._enqueue_d2h_copies(wait_main=True, record_copy_event=True)
        synced_draft_alloc = bool(
            self.copy_draft_alloc_np is not None
            and self.copy_draft_alloc_event is not None
            and getattr(self, "_copy_draft_alloc_same_stream", False)
        )
        try:
            if synced_draft_alloc:
                # copy_draft_alloc_event was recorded on the same copy_stream after
                # copy_event, so synchronizing it waits for both D2H transfers once.
                self.copy_draft_alloc_event.synchronize()
            else:
                self.copy_event.synchronize()
        finally:
            if self.take_kv_transfer_results is not None:
                # Include transfers that finished while the GPU ran this step.
                # On failure, they are reported with the step's KV output.
                self.take_kv_transfer_results(self.model_runner_output)

        # NOTE(woosuk): The following code is to ensure compatibility with
        # the existing model runner.
        # Going forward, we should keep the data structures as NumPy arrays
        # rather than Python lists.
        sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
        num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
        for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
            del token_ids[num_tokens:]
        self.model_runner_output.sampled_token_ids = sampled_token_ids
        if self.num_drafted_tokens_per_req_np is not None:
            self.model_runner_output.num_drafted_tokens_per_req = (
                self.num_drafted_tokens_per_req_np.tolist()
            )
        if self.num_verified_tokens_per_req_np is not None:
            self.model_runner_output.num_verified_tokens_per_req = (
                self.num_verified_tokens_per_req_np.tolist()
            )
        if self.copy_draft_alloc_np is not None:
            assert self.copy_draft_alloc_event is not None
            if not synced_draft_alloc:
                self.copy_draft_alloc_event.synchronize()
            self.model_runner_output.copy_draft_alloc = (
                self.copy_draft_alloc_np.tolist()
            )

        if self.sampling_mask_tensors is not None:
            self.model_runner_output.sampling_masks = (
                self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)
            )

        if self.num_nans is not None:
            self.model_runner_output.num_nans_in_logits = dict(
                zip(self.model_runner_output.req_ids, self.num_nans.tolist())
            )
        if self.sink_events is not None:
            from spark_ds41.sampling.sink import events_to_dict

            self.model_runner_output.sink_events = events_to_dict(
                self.sink_events.tolist(),
                self.model_runner_output.req_ids,
                self.sink_recovered_logprobs.tolist()
                if self.sink_recovered_logprobs is not None
                else None,
                self.sink_recovered_ranks.tolist()
                if self.sink_recovered_ranks is not None
                else None,
            )
            if envs.VLLM_RAISE_ON_LOGIT_NANS:
                raise_if_nan_logits(self.model_runner_output.num_nans_in_logits)

        if self.logprobs_tensors is not None:
            self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
        self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
        self.model_runner_output.prompt_token_id_logprobs_dict = (
            self.prompt_token_id_logprobs_dict
        )
        if self.pending_aux_output is not None:
            self.model_runner_output.aux_output_connector_output = (
                self.pending_aux_output.process_output()
            )
            self.model_runner_output.aux_dropped_objects = (
                self.pending_aux_output.take_dropped_objects()
            )

        if self._has_fault is not None and self._has_fault.item():
            mask = get_ep_all2all_manager().query_active_mask()
            raise RuntimeError(
                "Fault detected in EP all2all communication: "
                "one or more ranks timed out during dispatch/combine. "
                f"Mask: {mask.cpu().tolist()}"
            )

        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


class AsyncPoolingOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        pooler_output: PoolerOutput,
        finished_mask: list[bool],
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
    ):
        self.model_runner_output = model_runner_output
        self.pooler_output = pooler_output
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if isinstance(self.pooler_output, torch.Tensor) and all(finished_mask):
                self.pooler_output_cpu: PoolerOutput = self.pooler_output.to(
                    "cpu", non_blocking=True
                )
            else:
                outputs = (
                    self.pooler_output.unbind()
                    if isinstance(self.pooler_output, torch.Tensor)
                    else self.pooler_output
                )
                self.pooler_output_cpu = [
                    None
                    if output is None or not is_finished
                    else output.to("cpu", non_blocking=True)
                    for output, is_finished in zip(outputs, finished_mask, strict=True)
                ]
            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if isinstance(self.pooler_output_cpu, torch.Tensor):
            pooler_output = list(self.pooler_output_cpu.unbind(dim=0))
        else:
            pooler_output = self.pooler_output_cpu
        self.copy_event.synchronize()
        self.model_runner_output.pooler_output = pooler_output
        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    return x.to("cpu", non_blocking=True, copy=True).numpy()


def new_d2h_stream(device: torch.device | int | None = None) -> torch.Stream:
    """Create a stream for non_blocking D2H copies.

    It must only carry copies: compute anything it copies on the producer stream
    first (see `conf_compute_utils.new_external_d2h_stream()`).
    """
    if not current_platform.is_confidential_compute():
        return torch.Stream(device)
    from vllm.v1.conf_compute_utils import new_external_d2h_stream

    return new_external_d2h_stream(device)


@contextlib.contextmanager
def stream(to_stream: torch.Stream, from_stream: torch.Stream):
    """Lightweight accelerator stream context manager which
    avoids current_stream and device lookups.
    """
    try:
        torch.accelerator.set_stream(to_stream)
        yield
    finally:
        torch.accelerator.set_stream(from_stream)

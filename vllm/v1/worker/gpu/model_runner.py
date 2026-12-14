# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import functools
import gc
import time
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphWrapper,
    is_breakable_cudagraph_enabled,
)
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat, CUDAGraphWrapper
from vllm.compilation.wrapper import (
    compile_model_with_stock_torch,
    remove_bytecode_hooks,
)
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.aux_output_connector.worker import (
    AuxOutputWorkerConnector,
    get_aux_output_connector,
)
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    single_pp_stage,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.mamba.checkpoint import (
    align_mamba_prefill_checkpoints,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    refresh_quantized_lm_heads,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.model_loader.utils import log_layer_backends
from vllm.model_executor.models.interfaces import requires_raw_input_tokens
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import (
    MultiModalBudget,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, async_tensor_h2d
from vllm.v1.conf_compute_utils import install as install_conf_compute_copy_patches
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import (
    DraftTokenIds,
    ECConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.sample.ops.topk_topp_sampler import maybe_reserve_topk_topp_workspace
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.spec_decode import (
    create_speculative_target_watermarker,
    speculative_target_watermark_key,
)
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.extensible_kv_cache import (
    ExtensibleKVCache,
    kv_cache_export_handle_types,
)
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    AsyncOutputRing,
    AsyncPoolingOutput,
    StepTimingCollector,
    new_d2h_stream,
)
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    build_slot_mappings_by_layer,
    get_kv_cache_layer_configs,
    init_attn_backend,
    init_kv_cache,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import set_default_max_concurrency
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    has_compiled_submodule,
    make_cudagraph_stats,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    profile_cudagraph_memory as _profile_cudagraph_memory,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    post_update,
    post_update_num_computed_tokens,
    assign_dummy_blocks,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
    set_dummy_context,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    create_lora_capture_hook,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.sample.batch_shard import (
    BatchSharder,
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
    gather_sampler_output,
)
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from spark_ds41 import is_sm120_family as _is_sm120_family

if _is_sm120_family():
    from spark_ds41.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        maybe_create_adaptive_verification_manager,
        resolve_adaptive_cudagraph_mode,
    )
else:
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        maybe_create_adaptive_verification_manager,
        resolve_adaptive_cudagraph_mode,
    )
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    get_drafter_hidden_states,
)
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchRunner,
    UBatchState,
    maybe_build_ubatch_runner,
)
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import (
    KVBlockZeroer,
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.workspace import lock_workspace, use_workspace_lane

logger = init_logger(__name__)


from spark_ds41.runner.mixin import SparkModelRunnerMixin


class GPUModelRunner(SparkModelRunnerMixin, LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self._draft_workspace_lane = int(
            self.speculative_config is not None
            and self.speculative_config.uses_separate_workspace_lane
        )
        self.observability_config = vllm_config.observability_config
        self.jit_warmup_registry = JitWarmupRegistry(vllm_config)

        self.device = device
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: KVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        masked = self.model_config.masked_token_ids
        self.masked_token_ids = (
            torch.tensor(masked, dtype=torch.int64, device=self.device)
            if masked
            else None
        )
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.output_copy_stream = new_d2h_stream(self.device)
        if current_platform.is_confidential_compute():
            install_conf_compute_copy_patches()

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # Size the UVA buffer pools to the max number of concurrent in-flight
        # steps. Must run before any pooled buffer is constructed
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        # PP broadcast/recv helper. Runs the collective on a side stream.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Dual batch overlap. Created in initialize_kv_cache(), once everything
        # it runs the microbatched forward with exists.
        self.ubatch_runner: UBatchRunner | None = None

        # Detect EP all2all peer faults to prevent emitting corrupted output.
        # Only meaningful for MoE + DP with an FT-capable all2all backend.
        self.check_ep_fault = False
        if self.dp_size > 1 and self.model_config.is_moe:
            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
        self.uses_inputs_embeds = (
            self.supports_mm_inputs or self.model_config.enable_prompt_embeds
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)

        self.num_speculative_steps = getattr(
            vllm_config, "num_verification_tokens", vllm_config.num_speculative_tokens
        )
        self.num_draft_steps = vllm_config.num_speculative_tokens
        self.copy_drafter: Any = None
        self._async_output_ring: AsyncOutputRing | None = (
            AsyncOutputRing(
                max_num_reqs=self.max_num_reqs,
                max_sampled_cols=max(8, self.num_speculative_steps + 4),
                ring_size=max(8, vllm_config.max_concurrent_batches + 4),
            )
            if current_platform.is_cuda_alike()
            else None
        )
        num_prefill_lookahead = max(1, vllm_config.num_prefill_lookahead_tokens)
        use_dense_all_token_ids = (
            self.speculative_config is not None
            and self.speculative_config.speculator_config.prefer_dense_token_history
        )

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            num_prefill_lookahead=num_prefill_lookahead,
            use_dense_all_token_ids=use_dense_all_token_ids,
        )

        # Speculative decoding.
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(
                    self.vllm_config, self.device, self.req_states
                )

            self.use_aux_hidden_state_outputs = (
                self.speculative_config.uses_aux_hidden_states
            )

        copy_drafts_cfg = (
            getattr(self.speculative_config, "copy_drafts", None)
            if self.speculative_config is not None
            else None
        )
        if copy_drafts_cfg is not None and self.speculator is not None:
            from spark_ds41.sampling.copy_drafts import CopyDrafter
            self.copy_drafter = CopyDrafter(
                copy_drafts_cfg,
                self.req_states,
                num_draft_steps=self.num_draft_steps,
                device=self.device,
            )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(
            self.device,
            track_consumed_drafts=bool(
                getattr(self.scheduler_config, "async_scheduling", False)
            ),
        )

        # Built before memory profiling; block tables are attached at KV init.
        self.pcp_manager = pcp.maybe_build_pcp_manager(
            self.vllm_config,
            self.device,
            self.supports_mm_inputs,
            cls=self.pcp_manager_cls,
        )

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        self.step_timing = StepTimingCollector()
        self.adaptive_verification: AdaptiveVerificationManager | None = None
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        self.fast_prefill: FastPrefillHelper | None = None
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
            )

        # Samplers and decode_query_len created in load_model() after
        # model_state exists (num_new_sampled_tokens_per_step from ModelState).
        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        self.batch_sharder: BatchSharder | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        self.cudagraph_manager: ModelCudaGraphManager | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self.lora_capture_cases = [0]
        if self.lora_config:
            self.lora_capture_cases = get_lora_capture_cases(
                self.lora_config, self.compilation_config
            )

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None
        self._pending_post_prefill_cache_flush: bool = False
        self._last_batch_cg_mode: CUDAGraphMode = CUDAGraphMode.NONE
        self.layer_progress = None
        from spark_ds41.sampling.sink import SinkConfig

        self.sink_config = SinkConfig.for_model(vllm_config)
        self.sink: Any = None
        self._sink_decoding = torch.zeros(
            self.max_num_reqs, dtype=torch.int8, device=self.device
        )

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        # The AuxOutput Connector owns R3 capture, copying, and storage.
        self.aux_output_connector: AuxOutputWorkerConnector | None = None

        set_offloader(create_offloader(self.vllm_config.offload_config))

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len
        if self.speculator is not None:
            self.speculator.update_max_model_len(max_model_len)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        **kwargs,
    ) -> None:
        time_before_load = time.perf_counter()
        if model is None and load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info_once("Loading model from scratch...")

            from spark_ds41.direct_io.direct_loader import (
                hold_weight_arena_sponge,
                trim_held_weight_arena_sponges,
            )

            with hold_weight_arena_sponge(self.device):
                # Capture warmup providers selected while constructing the model.
                with self.jit_warmup_registry.activate():
                    self.model = model or model_loader.load_model(
                        vllm_config=self.vllm_config,
                        model_config=self.vllm_config.model_config,
                    )
                log_layer_backends(self.model, self.vllm_config.model_config)
                if self.lora_config:
                    self.model = self.load_lora_model(
                        self.model, self.vllm_config, self.device
                    )

                if self.use_aux_hidden_state_outputs:
                    assert self.speculative_config is not None
                    set_eagle3_aux_hidden_state_layers(
                        self.model, self.speculative_config, self.use_pp
                    )
                    if self.pp_handler is not None:
                        self.pp_handler.configure_aux_hidden_state_relay(self.model)
                if isinstance(self.speculator, DraftModelSpeculator):
                    trim_held_weight_arena_sponges(self.device)
                    with self.draft_context(), self.jit_warmup_registry.activate():
                        self.speculator.load_model(self.model)
                        assert self.speculative_config is not None
                        log_layer_backends(
                            self.speculator.model,
                            self.speculative_config.draft_model_config,
                        )
                        # The drafter never runs its MoE layers in this mode.
                        if not self.speculative_config.prefill_context_kv_only:
                            eplb_models_added = self.eplb.maybe_register_speculator(
                                self.speculator,
                                self.speculative_config,
                                load_dummy_weights,
                            )
                        self.speculator.free_unused_weights(self.model)
        from spark_ds41.worker import display_carveout
        if display_carveout.required():
            display_carveout.confirm_streamed_weights(
                self.model,
                self.device,
                getattr(self.speculator, "model", None),
            )
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        if envs.VLLM_LATE_ADMISSION_LAYER >= 0 and not self.use_pp:
            from spark_ds41.worker.late_admission import LayerProgress
            self.layer_progress = LayerProgress(
                self.model, envs.VLLM_LATE_ADMISSION_LAYER
            )
        logger.info(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        if self.pp_handler is not None:
            self.pp_handler.relay_positions = (
                self.model_state.positions_depend_on_encoder
            )

        # Copy drafts verify more positions than num_speculative_tokens; every
        # consumer of the decode width has to hold the widest verification.
        self.decode_query_len = (
            self.vllm_config.num_verified_draft_positions
            + self.model_state.num_new_sampled_tokens_per_step
        )
        self.uniform_decode_query_len = (
            self.num_draft_steps
            + self.model_state.num_new_sampled_tokens_per_step
        )

        draft_logits = (
            self.speculator.draft_logits
            if isinstance(self.speculator, DraftModelSpeculator)
            else None
        )
        if self.parallel_config.enable_batch_sharded_sampling:
            if batch_sharded_sampling_enabled(self.vllm_config, self.model):
                self.batch_sharder = BatchSharder(
                    max_num_reqs=self.max_num_reqs,
                    max_num_logits_per_req=self.decode_query_len,
                    device=self.device,
                    adaptive_verification_enabled=(
                        self.speculative_config is not None
                        and self.speculative_config.enable_adaptive_verification
                    ),
                    draft_logits=draft_logits,
                )
                logger.info("Batch-sharded sampling enabled.")
            else:
                logger.warning_once(
                    "Disabling batch-sharded sampling: %s does not implement "
                    "compute_logits_local",
                    type(self.model).__name__,
                )

        # Initialize samplers. Model states may override via custom_sampler().
        config_processors = self.model_config.logits_processors or ()
        custom_logits_processors = build_custom_logits_processors(
            self.vllm_config, self.req_states, self.is_pooling_model, config_processors
        )
        if self.is_last_pp_rank and not self.is_pooling_model:
            # Speculative verification uses native top-k/top-p masking even
            # when target-only sampling can use FlashInfer's fused sampler.
            if current_platform.is_rocm() or (
                current_platform.is_cuda() and self.speculative_config is not None
            ):
                from vllm.v1.sample.ops.topk_topp_sampler import (
                    register_top_k_top_p_warmups,
                )

                if not self._use_spark_tilelang:
                    with self.jit_warmup_registry.activate():
                        register_top_k_top_p_warmups()

            sampler_kwargs: dict[str, Any] = {
                "vllm_config": self.vllm_config,
                "max_num_reqs": self.max_num_reqs,
                "vocab_size": self.vocab_size,
                "device": self.device,
                "req_states": self.req_states,
                "logprobs_mode": self.model_config.logprobs_mode,
                "num_speculative_tokens": self.decode_query_len,
                "use_fp64_gumbel": self.model_config.use_fp64_gumbel,
                "enable_trace_replay": self.model_config.enable_trace_replay,
                "return_sampling_mask": self.model_config.return_sampling_mask,
                "custom_logits_processors": custom_logits_processors,
            }
            if self.vllm_config.watermark_config is None:
                if self._use_spark_tilelang:
                    from spark_ds41.sampling.sampler import Sampler as SparkSampler
                    self.sampler = SparkSampler(**sampler_kwargs)
                else:
                    self.sampler = Sampler(**sampler_kwargs)
            else:
                wm_config = self.vllm_config.watermark_config
                watermarker = create_watermarker(wm_config)
                if self.speculative_config is not None:
                    watermarker = create_speculative_target_watermarker(watermarker)
                self.sampler = GPUWatermarkSampler(
                    watermarker,
                    deduplicate_contexts=wm_config.deduplicate_contexts,
                    deduplicate_contexts_max_history=(
                        wm_config.deduplicate_contexts_max_history
                    ),
                    **sampler_kwargs,
                )
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                assert draft_logits is None or draft_logits.row_mapping is None, (
                    "A custom rejection sampler cannot read batch-sharded draft logits"
                )
                self.vllm_config._check_supports_watermarking(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                _RejSamplerCls = RejectionSampler
                if self._use_spark_tilelang:
                    from spark_ds41.sampling.rejection_sampler import (
                        RejectionSampler as _RejSamplerCls,
                    )
                self.rejection_sampler = _RejSamplerCls(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
            _PromptLogprobsCls = PromptLogprobsWorker
            if self._use_spark_tilelang:
                from spark_ds41.sampling.prompt_logprob import (
                    PromptLogprobsWorker as _PromptLogprobsCls,
                )
            self.prompt_logprobs_worker = _PromptLogprobsCls(
                self.max_num_reqs,
                self.device,
                logprobs_mode=self.model_config.logprobs_mode,
            )
            self.structured_outputs_worker = StructuredOutputsWorker(
                vocab_size=self.vocab_size,
                # The scheduler's block per request: copy drafts verify more
                # positions than decode_query_len counts.
                mask_stride=self.vllm_config.grammar_bitmask_stride,
                num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            )
            if self.sink_config is not None:
                self._init_sink(self.sink_config, custom is not None)

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model, self.model_config
        )
        self.eplb.maybe_start_async_loop(eplb_models_added, load_dummy_weights)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            assert self.pp_handler is not None
            self.intermediate_tensors = self.pp_handler.allocate_intermediate_tensors(
                self.model,
                self.model_config.dtype,
                self.max_num_tokens,
                self.model_config.mrope_num_dims,
            )

        get_offloader().post_init()

        if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
            compile_model_with_stock_torch(self.model, self.vllm_config)

    @property
    def dp_size(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_size

    @property
    def dp_rank(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_rank

    def get_model(self) -> nn.Module:
        return self.model

    def get_draft_model(self) -> nn.Module | None:
        speculator = getattr(self, "speculator", None)
        if not isinstance(speculator, DraftModelSpeculator):
            return None
        return speculator.model

    @contextmanager
    def draft_context(self) -> Iterator[None]:
        """Build and run the draft model in its own workspace lane and as the
        only pipeline stage: it runs whole on the last PP rank."""
        with use_workspace_lane(self._draft_workspace_lane), single_pp_stage():
            yield

    def on_target_weights_replaced(self) -> None:
        # Called whenever the target's weights are replaced (reload, weight
        # transfer), so draft weights derived from them must follow.
        draft_model = self.get_draft_model()
        if draft_model is not None:
            with set_current_vllm_config(self.vllm_config):
                refresh_quantized_lm_heads(draft_model)
                # Drafts that precompute weights from the target's (e.g. a
                # folded LM head) re-derive them in place.
                refresh = getattr(draft_model, "refresh_derived_weights", None)
                if refresh is not None:
                    refresh()

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload weights in place."""
        vllm_config = self.vllm_config
        model = self.get_model()
        reload_weights(
            vllm_config, model, weights_iterator, weights_path, is_checkpoint_format
        )
        self.on_target_weights_replaced()
        self.reset_encoder_cache()
        self.reset_mm_cache()

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        # Cache the default CUDA stream to avoid lookup overhead.
        return torch.cuda.current_stream(self.device)

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        encoder_runner = getattr(self.model_state, "encoder_runner", None)
        return encoder_runner.get_encoder_timing_stats() if encoder_runner else {}

    def get_kv_cache_layer_configs(self):
        configs = get_kv_cache_layer_configs(self.vllm_config)
        # A draft running at DCP=1 under a DCP target keeps a replicated cache.
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and self.speculator.dcp_size == 1
            and self.dcp_size > 1
        ):
            for name in self.speculator.draft_attn_layer_names & configs.keys():
                config = configs[name]
                configs[name] = replace(
                    config, spec=replace(config.spec, dcp_sharded=False)
                )
        return configs

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
        extensible: bool = False,
    ) -> None:
        """Initialize the KV cache and everything that depends on its layout.

        With `extensible=True`, num_blocks is a capacity: address space is
        reserved for it but only the null block is committed before capture.
        """
        # GPUWorker finalizes the PD interleave before KV cache initialization.
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self.extensible_kv_cache: ExtensibleKVCache | None = None
        if extensible:
            self.extensible_kv_cache = ExtensibleKVCache(
                kv_cache_config,
                self.device,
                self.cache_config.get_resolved_kv_cache_layout(),
                export_handle_types=kv_cache_export_handle_types(self.vllm_config),
            )

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens, which
            # can exceed the decoder's max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        kv_cache_groups = kv_cache_config.kv_cache_groups
        max_num_blocks_per_group = [
            g.block_table_width(self.vllm_config, block_table_max_model_len)
            for g in kv_cache_groups
        ]

        target_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            # Adaptive verification validates target attention separately.
            target_attn_layer_names = {
                layer_name
                for group in self.kv_cache_config.kv_cache_groups
                for layer_name in group.layer_names
            } - self.speculator.draft_attn_layer_names
        draft_attn_layer_names = None
        no_attn_metadata_layer_names: set[str] = set()
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_attn_layer_names = self.speculator.draft_attn_layer_names
            if self.speculator.speculative_config.prefill_context_kv_only:
                no_attn_metadata_layer_names = draft_attn_layer_names
        # Metadata builders select attention kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            (
                self.attn_groups,
                attn_cg_support,
                self.kernel_block_sizes,
            ) = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
                draft_layer_names=draft_attn_layer_names,
                no_attn_metadata_layer_names=no_attn_metadata_layer_names,
            )
        additional_attn_cg_support = self.model_state.get_additional_cg_support()
        attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
        # The speculator clears the flag at load time when the checkpoint has
        # no confidence head, so it holds the effective value on the last PP rank;
        # non-last PP ranks follow speculative_config so all stages agree.
        adaptive_enabled = (
            getattr(self.speculator, "enable_adaptive_verification", False)
            if getattr(self, "is_last_pp_rank", True)
            else bool(
                self.speculative_config is not None
                and self.speculative_config.enable_adaptive_verification
            )
        )
        planned_confidences_enabled = (
            getattr(self, "copy_drafter", None) is not None
            if getattr(self, "is_last_pp_rank", True)
            else bool(
                getattr(getattr(self, "speculative_config", None), "copy_drafts", None) is not None
            )
        )
        if getattr(self, "_use_spark_tilelang", False) and adaptive_enabled:
            from spark_ds41.spec_decode.adaptive_verification import (
                maybe_create_adaptive_verification_manager as _spark_av_factory,
            )
            sc = self.speculative_config
            _av_kw: dict[str, Any] = {
                "enable_adaptive_verification": True,
                "attn_groups": self.attn_groups,
                "attn_cg_support": attn_cg_support,
                "req_states": self.req_states,
                "query_start_loc": self.input_buffers.query_start_loc,
                "num_bonus_tokens": self.model_state.num_new_sampled_tokens_per_step,
                "max_total_logits": get_max_chunk_logits(self.vocab_size),
                "vllm_config": self.vllm_config,
                "target_layer_names": target_attn_layer_names,
                "additional_attn_cg_support": additional_attn_cg_support,
                "planned_confidences": planned_confidences_enabled,
                "tp_invariant_confidence": bool(
                    getattr(self.speculator, "tp_invariant_confidence", True)
                ),
                "copy_admitted_drafts_to_host": self.batch_sharder is not None,
                "calibrated_confidence": lambda: bool(
                    (
                        getattr(
                            getattr(self.speculator, "acceptance_estimator", None),
                            "is_calibrated",
                            False,
                        )
                        or getattr(
                            getattr(self.speculator, "acceptance_estimator", None),
                            "_refits",
                            0,
                        )
                        > 0
                    )
                    and getattr(self.speculator, "use_confidence_head", False)
                ),
            }
            if sc is not None:
                for _k in (
                    "adaptive_verification_row_cost",
                    "adaptive_verification_single_req_row_cost_scale",
                    "adaptive_verification_high_row_cost_scale",
                    "adaptive_verification_wide_row_cost_knee",
                    "adaptive_verification_wide_row_cost_scale",
                ):
                    _v = getattr(sc, _k, None)
                    if _v is not None:
                        _av_kw[_k] = _v
            self.adaptive_verification = _spark_av_factory(**_av_kw)
        else:
            self.adaptive_verification = maybe_create_adaptive_verification_manager(
                enable_adaptive_verification=adaptive_enabled,
                attn_groups=self.attn_groups,
                req_states=self.req_states,
                query_start_loc=self.input_buffers.query_start_loc,
                num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
                max_total_logits=get_max_chunk_logits(self.vocab_size),
                vllm_config=self.vllm_config,
                target_layer_names=target_attn_layer_names,
                additional_attn_cg_support=additional_attn_cg_support,
                copy_admitted_drafts_to_host=self.batch_sharder is not None,
            )
        if getattr(self, "pp_handler", None) is not None and self.adaptive_verification is not None:
            self.pp_handler.configure_confidence_broadcast(
                True, planes=self.adaptive_verification._confidence_buffer.shape[0]
            )

        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

        self.block_tables = BlockTables(
            block_sizes=[g.block_size for g in kv_cache_groups],
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            slot_mapping_enabled=[g.uses_slot_mapping for g in kv_cache_groups],
            slot_mapping_circular=[
                isinstance(g.manager_cls, type)
                and issubclass(g.manager_cls, CircularBufferManager)
                for g in kv_cache_groups
            ],
            dcp_sharded=[g.dcp_sharded for g in kv_cache_groups],
            sliding_window_reach=[g.sliding_window_reach for g in kv_cache_groups],
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        if self.pcp_manager is not None:
            self.pcp_manager.set_block_tables(self.block_tables)
        self.ubatch_runner = maybe_build_ubatch_runner(
            self.vllm_config,
            self.device,
            self.model_state,
            self.attn_groups,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        if self.speculator is not None:
            self.speculator.pcp_manager = self.pcp_manager
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
        piecewise_capture_available = bool(
            is_breakable_cudagraph_enabled(self.vllm_config.compilation_config)
            or has_compiled_submodule(self.model)
        )
        if self.adaptive_verification is not None:
            self.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
                self.compilation_config.cudagraph_mode,
                piecewise_capture_available=piecewise_capture_available,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
                self.decode_query_len
            ),
            lora_capture_cases=(
                self.lora_capture_cases
                if self.lora_config
                else getattr(
                    self.model_state,
                    "cudagraph_capture_cases",
                    self.lora_capture_cases,
                )
            ),
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
            specialize_full_decode=self.model_state.specialize_full_decode_graphs,
            single_request_prefill_tokens=(
                self.model_state.single_request_prefill_cudagraph_tokens
            ),
            secondary_case_size_filter=(
                None
                if self.lora_config
                else getattr(
                    self.model_state, "filter_secondary_cudagraph_sizes", None
                )
            ),
        )
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
        check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
                self.kernel_block_sizes,
            )
        if self.speculator is not None:
            # After set_attn, so the speculator can size its cudagraph mode
            # to its own attention support.
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        allocate_fn = None
        if self.extensible_kv_cache is not None:
            allocate_fn = self.extensible_kv_cache.allocate

        # Capture warmup providers that depend on allocated KV-cache strides.
        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                block_tables=self.block_tables,
                # Draft groups build their own metadata, so they map the views too.
                attn_groups=(
                    g
                    for groups in self.attn_groups
                    + getattr(self.speculator, "attn_groups", [])
                    for g in groups
                ),
                allocate=allocate_fn,
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)

        if is_profiling:
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_caches_by_layer = kv_caches_dict
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)

            # AuxOutput connector requires resolved kv_cache_config.
            if self.vllm_config.aux_output_config.enabled:
                if self.aux_output_connector is None:
                    self.aux_output_connector = get_aux_output_connector(
                        self.model, self.vllm_config
                    )
                self.aux_output_connector.initialize_output_storage(kv_cache_config)

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(g for groups in self.attn_groups for g in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        profile_num_reqs: int | None = None,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
        num_active_loras: int | None = None,
        single_request_prefill: bool = False,
        profile_all_kv_cache_groups: bool = False,
        real_rows: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )
        if real_rows and (skip_attn or is_profile or uniform_decode):
            raise ValueError("real_rows is for the engine grid's dummy steps only.")

        num_reqs = (
            1
            if single_request_prefill
            else (
                profile_num_reqs
                if profile_num_reqs is not None
                else min(num_tokens, self.max_num_reqs)
            )
        )
        if not 1 <= num_reqs <= min(num_tokens, self.max_num_reqs):
            raise ValueError(
                f"Invalid dummy batch shape: {num_tokens=} {profile_num_reqs=}"
            )
        if uniform_decode:
            assert not single_request_prefill
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        elif (
            self.speculator is not None
            and not single_request_prefill
            and profile_num_reqs is None
        ):
            assert self.speculative_config is not None
            draft_slots = self.speculative_config.max_num_new_slots_for_drafting
            # Every request needs its query tokens plus its draft slots.
            tokens_per_req = self.speculator.num_query_per_req + draft_slots
            num_reqs = min(num_reqs, self.max_num_tokens // tokens_per_req)
            num_tokens = min(num_tokens, self.max_num_tokens - num_reqs * draft_slots)
        # The block tables only fit max_model_len tokens per request, but
        # max_num_batched_tokens can exceed num_reqs * max_model_len (e.g.
        # after auto-fit lowers max_model_len).
        num_tokens = min(num_tokens, num_reqs * self.max_model_len)

        assert num_tokens <= self.max_num_tokens, (
            f"Dummy run with {num_tokens} tokens exceeds max_num_batched_tokens "
            f"({self.max_num_tokens})"
        )

        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.

        num_tokens_per_request = [
            num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
            for i in range(num_reqs)
        ]

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        if num_active_loras is None:
            num_active_loras = (
                self.lora_config.max_loras if self.lora_config is not None else 0
            )
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=num_active_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs,
                profile_all_kv_cache_groups=profile_all_kv_cache_groups,
                real_dummy_rows=real_rows,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        self.execute_model_state = None

        self.step_timing.forward_end()

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            self.step_timing.drafter_start()
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                all_false = torch.zeros(
                    input_batch.num_tokens, dtype=torch.bool, device="cpu"
                )
                mm_inputs = [], all_false

            spec_hidden_states = get_drafter_hidden_states(self.model, hidden_states)
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler, input_batch.idx_mapping
                )
            with self.draft_context():
                self.speculator.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings_by_layer,
                    last_hidden_states=spec_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=torch.ones(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    num_rejected=torch.zeros(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    last_sampled=self.req_states.last_sampled_tokens,
                    next_prefill_tokens=self.req_states.next_prefill_tokens,
                    temperature=self.sampler.sampling_states.draft_temperature.gpu,
                    seeds=self.sampler.sampling_states.seeds.gpu,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                )
            self.step_timing.drafter_end()

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.sampler is not None
        if self.model_state.dummy_sampler_run(self.sampler, hidden_states):
            return
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        maybe_reserve_topk_topp_workspace(
            self.vllm_config, logits.device, logits.shape[-1]
        )
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # Default pass: compiles the kernels the first real step uses (logits in
        # the model dtype, no per-request processing).
        self.sampler(logits, dummy_input_batch)
        if current_platform.is_cpu():
            # The CPU worker sizes the KV cache from process RSS, which would
            # keep the extra pass's buffers, and has no warmup OOM to prevent.
            return
        # Warmup-param pass: warmup_kernels (run after the KV cache is sized)
        # pays for the fp32 logits pipeline, so the profiled peak must too.
        warmup_params = SamplingParams.for_sampler_warmup()
        for req_idx in range(num_reqs):
            self.sampler.add_request(req_idx, warmup_params)
        self.sampler.apply_staged_writes()
        self.sampler(logits, dummy_input_batch)
        self._spark_dummy_sampler_run(hidden_states, dummy_input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(
        self,
        randomize_inputs: Any = False,
        *,
        prepare_profile_state: Any = None,
    ) -> None:
        if callable(randomize_inputs):
            prepare_profile_state = randomize_inputs
            randomize_inputs = False
        if hasattr(self, "_reserve_profile_scratch"):
            self._reserve_profile_scratch()
        vllm_cfg = getattr(self, "vllm_config", None)
        if (
            vllm_cfg is not None
            and getattr(vllm_cfg, "aux_output_config", None) is not None
            and vllm_cfg.aux_output_config.enabled
        ):
            self.aux_output_connector = get_aux_output_connector(
                self.model, self.vllm_config
            )
        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config, self.mm_registry, enable_cache=False
                )
                dummy_mm_inputs = mm_budget.get_dummy_encoder_profile_inputs()
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        dummy_kwargs: dict[str, Any] = {"skip_attn": True, "is_profile": True}
        if randomize_inputs:
            dummy_kwargs["randomize_inputs"] = True
        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens,
            **dummy_kwargs,
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        # The generic and DeepSeek-specific passes represent separate scheduler
        # steps. Release the generic outputs so KV admission uses the larger
        # transient peak instead of an unreachable sum of both passes.
        torch.accelerator.synchronize()
        del hidden_states, sample_hidden_states
        from spark_ds41.worker.mem_utils import reclaim_uma_memory, trim_host_heap

        reclaim_uma_memory(getattr(self, "device", None), synchronize=False)
        if prepare_profile_state is not None:
            self._profile_deepseek_v4_attention(prepare_profile_state)
        else:
            self._profile_deepseek_v4_attention()
        self.reset_encoder_cache()
        gc.collect()
        trim_host_heap()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()
        self.ec_connector.reset()

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    @torch.inference_mode()
    def profile_cudagraph_memory(
        self, prepare_profile_state: Any = None
    ) -> int:
        """Estimate the GPU memory required to capture CUDA graphs."""
        if self.cache_config.enable_extensible_kv_cache:
            # The extensible KV cache measures the capture footprint after warmup.
            return 0
        # Runs before the KV cache exists, outside compile_or_warm_up_model.
        with self.eplb.suppress():
            if prepare_profile_state is None:
                return _profile_cudagraph_memory(self)
            return _profile_cudagraph_memory(self, prepare_profile_state)

    def needs_cudagraph_capture(self) -> bool:
        """Whether capture_model() has any CUDA graphs left to capture."""
        return (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        ) or (
            self.cudagraph_manager is not None
            and self.cudagraph_manager.needs_capture()
        )

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        assert self.cudagraph_manager is not None
        capture_encoder = (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        )
        capture_decoder = self.cudagraph_manager.needs_capture()
        if not capture_encoder and not capture_decoder:
            logger.warning(
                "Skipping encoder and decoder CUDA graph capture. To enable "
                "encoder capture, ensure `cudagraph_mm_encoder` is enabled; "
                "to enable decoder capture, ensure `cudagraph_mode` is not `NONE`."
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        from spark_ds41.worker.mem_utils import trim_host_heap

        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            trim_host_heap()
            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]

            with self.maybe_setup_dummy_loras(self.lora_config):
                if capture_encoder:
                    self.model_state.encoder_runner.capture()

                if capture_decoder:
                    input_buffers = self.input_buffers
                    if self.pcp_manager is not None:
                        input_buffers = self.pcp_manager.input_buffers
                    self.cudagraph_manager.capture(
                        self.model,
                        self.model_state,
                        input_buffers,
                        self.intermediate_tensors,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        pcp_manager=self.pcp_manager,
                        use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
                        lora_capture_hook=(
                            create_lora_capture_hook(self.lora_config, self)
                            if self.lora_config
                            else getattr(
                                self.model_state, "cudagraph_capture_hook", None
                            )
                        ),
                        pp_handler=self.pp_handler,
                    )
                    capture_inner = getattr(
                        self.model_state, "capture_inner_cudagraphs", None
                    )
                    if callable(capture_inner):
                        capture_inner(
                            input_buffers,
                            self.block_tables,
                            self.attn_groups,
                            self.kv_cache_config,
                            self.cudagraph_manager.capture_stream,
                        )
                    if self.speculator is not None:
                        torch.accelerator.empty_cache()
                        trim_host_heap()
                        with self.draft_context():
                            self.speculator.capture()
                        torch.accelerator.empty_cache()
                        trim_host_heap()
                    self.kv_connector.reset_capture_state()

        if (
            capture_decoder
            and self.adaptive_verification is not None
            and not profile_only
        ):
            with self.maybe_setup_dummy_loras(self.lora_config):
                self.profile_adaptive_verification()
            gc.collect()

        # Warmup activations stay cached on the capture streams, which
        # nothing allocates from after capture; release them.
        torch.accelerator.empty_cache()
        trim_host_heap()

        end_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        if not profile_only:
            # Lock workspace to prevent resizing during execution. A resize after
            # capture frees the static cuda graph buffer.
            lock_workspace()
            from spark_ds41.worker import display_carveout

            display_carveout.start_checks()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    @torch.inference_mode()
    def profile_adaptive_verification(self) -> None:
        if self.adaptive_verification is None:
            return
        if hasattr(self.adaptive_verification, "warm_tail_shapes"):
            assert self.cudagraph_manager is not None
            self.adaptive_verification.warm_tail_shapes(
                self._dummy_run,
                self.cudagraph_manager.captured_token_counts(),
            )
            self.adaptive_verification.load_draft_budget_kernels()
            return
        if not hasattr(self.adaptive_verification, "batches_to_profile"):
            return
        """Seed adaptive verification's cost curves from timed dummy runs, which
        read KV context from the committed blocks."""
        assert self.adaptive_verification is not None
        assert self.cudagraph_manager is not None
        with self.step_timing.collect() as timings:
            for batch in self.adaptive_verification.batches_to_profile(
                self.cudagraph_manager.captured_token_counts()
            ):
                self._dummy_run(**batch, skip_eplb=True)
        self.adaptive_verification.set_initial_cost_curves(timings)

    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
        # so the model_state can still look up the slot index.
        self.model_state.remove_request(req_id)
        self.draft_tokens_handler.discard(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
            # Preempted docs keep their query-use reservation until rescheduled.
            self.pooling_runner.on_requests_finished(finished_req_ids)
        if self.speculator is not None and finished_req_ids:
            self.speculator.on_requests_finished(finished_req_ids)
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        # Sorted so every TP rank frees request slots in the same order.
        # Features like batch-sharded sampling derive rank request ownership
        # from the slot index.
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self):
        # For non-last PP ranks, update decode requests with sampler output from
        # the prior step in which they were scheduled (pp_size steps ago).
        # With PP adaptive verification, both last and non-last ranks consume
        # their lockstep pp_size-deep confidence queue here so every stage sees
        # bit-identical confidences before prepare_inputs().
        if self.pp_handler is not None:
            on_conf = (
                self.adaptive_verification.apply_pp_confidences
                if self.adaptive_verification is not None
                else None
            )
            if self.is_last_pp_rank:
                self.pp_handler.consume_local_confidences(on_conf)
            else:
                outputs = self.pp_handler.get_prev_sampled_outputs(
                    on_confidences=on_conf,
                )
                if outputs is not None:
                    self.postprocess_sampled(**outputs)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            if req_id in self.req_states.req_id_to_index:
                prepare_update = getattr(
                    self.model_state, "prepare_streaming_update", None
                )
                if prepare_update is not None:
                    prepare_update(req_id)
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]
            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)
            if self.copy_drafter is not None:
                self.copy_drafter.add_request(req_index)
            if self.speculator is not None:
                self.speculator.add_request(req_index, new_req_data)

            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            mrope_position_delta = self.model_state.get_mrope_position_delta(req_index)
            if mrope_position_delta is not None:
                self.kv_connector.record_mrope_position_delta(
                    req_id, mrope_position_delta
                )
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(req_index, new_req_data.sampling_params)
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
            if self.adaptive_verification is not None and hasattr(
                self.adaptive_verification, "apply_staged_writes"
            ):
                self.adaptive_verification.apply_staged_writes()
            if self.copy_drafter is not None:
                self.copy_drafter.apply_staged_writes()
            if self.sampler is not None:
                self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if req_new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        # Update CPU num_computed_prefill_tokens.
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

        # Apply copy-on-write block copies for partial prefix-cache hits, after
        # zeroing new blocks and before the forward pass reads them.
        if scheduler_output.kv_cache_block_copies:
            copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                scheduler_output.kv_cache_block_copies,
            )

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple["BatchReqState | None", int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        draft_tokens = self._drafter_spec_tokens(scheduler_output)
        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(
            num_tokens_per_req,
            draft_tokens,
            getattr(self, "uniform_decode_query_len", self.decode_query_len),
        )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None
        if self.use_pp and has_prefill:
            # consumed by the PP `compute_need_sampled_mask` for batches with prefill.
            max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]

        num_draft_tokens_np = None
        if draft_tokens:
            num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
            num_draft_tokens_np = np.fromiter(
                num_drafts_iter, dtype=np.int32, count=num_reqs
            )
            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_tokens_per_req, draft_tokens
                )

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill and self.pcp_manager is None:
            # One new prompt token over existing context (possibly padded with
            # placeholder drafts) runs as a decode. PCP partitions prefill rows.
            num_new_tokens = num_scheduled_tokens
            if num_draft_tokens_np is not None:
                num_new_tokens = num_new_tokens - num_draft_tokens_np
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            num_draft_tokens_np=num_draft_tokens_np,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
        draft_tokens = self._drafter_spec_tokens(scheduler_output)
        # The general branch also serves a no-draft batch with k != 1, and
        # compact_batch's budget is only primed when drafts are scheduled.
        adaptive_verification = self.adaptive_verification if draft_tokens else None
        is_padding = self.input_buffers.is_padding[:num_tokens_after_padding]
        need_padding_rows = (
            envs.VLLM_MOE_SKIP_PADDING or adaptive_verification is not None
        )
        use_spark_tl = getattr(self, "_use_spark_tilelang", False)

        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = async_tensor_h2d(
            idx_mapping_np, device=self.device, dtype=torch.int64
        )
        num_reqs = len(req_ids)

        if self.sink is not None:
            self._set_sink_decoding(scheduler_output, batch_req_state)

        # Get the number of draft tokens for each request.
        num_draft_tokens_per_req = None
        if not draft_tokens and self.model_state.num_new_sampled_tokens_per_step == 1:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            one_logit_cu = getattr(self.input_buffers, "one_logit_cu", None)
            cu_num_logits = (
                one_logit_cu[: num_reqs + 1]
                if one_logit_cu is not None
                else torch.arange(
                    num_reqs + 1, device=self.device, dtype=torch.int32
                )
            )
            expanded_idx_mapping = idx_mapping
            zero_local_pos = getattr(self.input_buffers, "zero_local_pos", None)
            expanded_local_pos = (
                zero_local_pos[:num_reqs]
                if zero_local_pos is not None
                else torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
            )
        else:
            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            # combine_sampled_and_draft_tokens places a request's logits rows
            # at [query_end - num_logits, query_end). Fewer query rows than
            # that would silently select the preceding request's hidden states.
            assert (num_scheduled_tokens_np >= num_logits).all()
            if adaptive_verification is not None or total_num_logits != num_tokens:
                cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
                cu_num_logits_np[0] = 0
                np.cumsum(num_logits, out=cu_num_logits_np[1:])
                if adaptive_verification is None:
                    cu_num_logits = async_tensor_h2d(
                        cu_num_logits_np, device=self.device
                    )

        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        num_admitted_draft_tokens = None
        self._cu_num_logits_np_exact = True
        if adaptive_verification is not None:
            # num_scheduled_tokens represents the draft budget evenly distributed across
            # all verification requests, `reallocate_drafts` will unevenly assign the
            # draft budget to requests on the GPU side only.
            batch_budget = getattr(adaptive_verification, "_batch_budget", None)
            num_drafts_total = int(num_draft_tokens_per_req.sum())
            if batch_budget is not None and 0 < batch_budget[2] < num_drafts_total:
                self._cu_num_logits_np_exact = False
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )

        # Get query_start_loc.
        # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc = self.input_buffers.query_start_loc
        if adaptive_verification is None:
            query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
            query_start_loc_np[0] = 0
            np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
            # Pad for full CUDA graph mode.
            # Some attention backends like FA3 require query_start_loc to be non-decreasing.
            query_start_loc_np[num_reqs + 1 :] = num_tokens
            async_tensor_h2d(query_start_loc_np, out=query_start_loc)
            if (
                num_draft_tokens_per_req is not None
                and total_num_logits == num_tokens
            ):
                cu_num_logits_np = query_start_loc_np[: num_reqs + 1]
                cu_num_logits = query_start_loc[: num_reqs + 1]
        else:
            query_start_loc_np = np.empty(num_reqs_padded + 1, dtype=np.int32)
            query_start_loc_np[0] = 0
            np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
            query_start_loc_np[num_reqs + 1 :] = num_tokens
        _fused_expand = False
        if adaptive_verification is not None:
            _realloc = adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
            if len(_realloc) == 5:
                (
                    cu_num_logits,
                    query_start_loc,
                    total_num_draft_tokens,
                    expanded_idx_mapping,
                    expanded_local_pos,
                ) = _realloc
                num_admitted_draft_tokens = getattr(
                    adaptive_verification, "step_admitted_draft_tokens", None
                )
                _fused_expand = True
            else:
                (
                    cu_num_logits,
                    query_start_loc,
                    total_num_draft_tokens,
                    num_admitted_draft_tokens,
                ) = _realloc
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
        deferred_expand_max_len: int | None = None
        if num_draft_tokens_per_req is not None and not _fused_expand:
            if (
                adaptive_verification is None
                and self.pcp_manager is None
                and self._batch_verifies_greedily(
                    idx_mapping_np,
                    num_reqs,
                    total_num_draft_tokens,
                    scheduler_output.has_structured_output_requests,
                )
            ):
                expanded_idx_mapping = idx_mapping
                expanded_local_pos = self.input_buffers.zero_local_pos[:num_reqs]
                deferred_expand_max_len = self.decode_query_len
            else:
                expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                    idx_mapping,
                    total_num_logits,
                    cu_num_logits,
                    self.decode_query_len,
                    out=(
                        self.input_buffers.expanded_idx_mapping,
                        self.input_buffers.expanded_local_pos,
                    ),
                )
        query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
        query_start_loc = query_start_loc[: num_reqs_padded + 1]

        # Get prefill tokens if any.
        if batch_req_state.has_prefill:
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )

        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

        # Dead verification rows are marked inside the draft combine;
        # sample() clamps committed tokens to live rows.
        fused_padding_rows = (
            num_tokens_after_padding
            if use_spark_tl
            and need_padding_rows
            and getattr(adaptive_verification, "_realloc_ring_size", 0) > 0
            else 0
        )
        dead_rows = None
        if (
            adaptive_verification is not None
            and self.batch_sharder is None
            and hasattr(adaptive_verification, "dead_row_args")
        ):
            dead_rows = (
                adaptive_verification.dead_row_args(
                    self.input_buffers.is_padding,
                    num_reqs,
                    padded_rows=fused_padding_rows,
                )
                if fused_padding_rows > 0
                else adaptive_verification.dead_row_args(
                    self.input_buffers.is_padding, num_reqs
                )
            )
        if need_padding_rows and (
            dead_rows is None or getattr(dead_rows, "padded_rows", 0) <= 0
        ):
            if use_spark_tl:
                from spark_ds41.sampling import tilelang_inputs

                tilelang_inputs.padding_rows(
                    self.input_buffers.is_padding, num_tokens, num_tokens_after_padding
                )
            else:
                is_padding[:num_tokens].fill_(False)
                is_padding[num_tokens:].fill_(True)
        self._dead_row_cut = dead_rows.cut if dead_rows is not None else None

        if adaptive_verification is not None and hasattr(adaptive_verification, "step_steps"):
            max_step_drafts = adaptive_verification.step_steps
        elif num_draft_tokens_per_req is not None:
            max_step_drafts = int(num_draft_tokens_per_req.max(initial=0))
        else:
            max_step_drafts = 0
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        step_draft_steps = (
            num_draft_steps
            if 0 < num_draft_steps < self.req_states.draft_tokens.shape[-1]
            and max_step_drafts <= num_draft_steps
            else self.req_states.draft_tokens.shape[-1]
        )
        self._step_draft_steps = step_draft_steps

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens[:, :step_draft_steps],
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
            dead_rows=dead_rows,
            out=self.input_buffers.logits_indices,
        )

        fast_prefill = None
        if self.fast_prefill is not None:
            fast_prefill = self.fast_prefill.prepare(
                logits_indices,
                num_reqs,
                cu_num_logits_np,
                batch_req_state.has_prefill,
                batch_desc,
                num_active_loras=num_active_loras,
            )

        # CPU upper bound on seq_lens; padded entries left at zero.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_upper_bound,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            num_admitted_draft_tokens=num_admitted_draft_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=prompt_lens,
            fast_prefill=fast_prefill,
            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else None
            ),
            mamba_prefill_checkpoints=align_mamba_prefill_checkpoints(
                scheduler_output.mamba_prefill_checkpoints, req_ids
            ),
        )
        if self.pcp_manager is not None:
            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)
        if deferred_expand_max_len is not None:
            input_batch._deferred_expand_max_len = deferred_expand_max_len
        if (
            adaptive_verification is None
            and self.pcp_manager is None
            and total_num_logits == num_tokens
        ):
            input_batch._logits_rows_contiguous = True
        return input_batch

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if self.pcp_manager is not None:
            return self.pcp_manager.prepare_attn(input_batch)

        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=self.req_states.num_computed_tokens.gpu,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch, valid_state_slots: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_table_provider = self.pcp_manager or self.block_tables
        block_tables = block_table_provider.get_dummy_block_tables(
            input_batch.num_reqs_after_padding
        )
        if valid_state_slots:
            state_slots = torch.arange(
                1, input_batch.num_reqs + 1, dtype=torch.int32, device=self.device
            )
            for block_table in block_tables:
                block_table[: input_batch.num_reqs, 0].copy_(state_slots)
        slot_mappings = block_table_provider.get_dummy_slot_mappings(
            input_batch.num_tokens_after_padding
        )
        return block_tables, slot_mappings

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if hasattr(self, "_spark_try_sample"):
            spark_result = self._spark_try_sample(
                hidden_states, input_batch, grammar_output
            )
            if spark_result is not None:
                return spark_result
        elif (
            self.batch_sharder is None
            and getattr(self, "_verifies_greedily", None) is not None
            and self._verifies_greedily(input_batch, grammar_output)
        ):
            sample_hidden_states = (
                hidden_states[: input_batch.logits_indices.shape[0]]
                if getattr(input_batch, "_logits_rows_contiguous", False)
                else hidden_states[input_batch.logits_indices]
            )
            output = self._verify_greedily(
                sample_hidden_states,
                input_batch,
                self._sink_flags(input_batch)
                if getattr(self, "sink", None) is not None
                else None,
            )
            assert output.num_sampled is not None and output.num_rejected is not None
            return output, output.num_sampled, output.num_rejected
        if hasattr(input_batch, "ensure_expanded_idx_mapping"):
            input_batch.ensure_expanded_idx_mapping(self.input_buffers)
        sink_flags = None
        if getattr(self, "sink", None) is not None and input_batch.num_reqs > 0:
            sink_flags = self._sink_flags(input_batch)
        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_vocab_shards(
                local_logits,
                shard_metadata.num_logits_per_rank,
                shard_metadata.num_local_logits,
            )
            logits = logits[:, : self.vocab_size]
        else:
            sample_hidden_states = (
                hidden_states[: input_batch.logits_indices.shape[0]]
                if getattr(input_batch, "_logits_rows_contiguous", False)
                else hidden_states[input_batch.logits_indices]
            )
            if hasattr(self, "model_state"):
                logits = self.model_state.compute_sample_logits(sample_hidden_states)
            else:
                logits = self.model.compute_logits(sample_hidden_states)

        if getattr(self, "masked_token_ids", None) is not None:
            logits.index_fill_(-1, self.masked_token_ids, float("-inf"))

        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
                getattr(grammar_output, "num_invalid_spec_tokens", None),
            )

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            # This rank owns no requests this step. It contributes an
            # all-padding block to the gather below.
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            rs_kwargs: dict[str, Any] = {}
            if getattr(self, "_use_spark_tilelang", False):
                rs_kwargs["dead_row_cut"] = (
                    getattr(self, "_dead_row_cut", None)
                    if shard_metadata is None
                    else None
                )
                if sink_flags is not None:
                    rs_kwargs["sink_flags"] = sink_flags
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
                **rs_kwargs,
            )
        if sink_flags is not None and sampler_output is not None:
            self._apply_sink(sampler_output, input_batch, sink_flags)

        if shard_metadata is not None:
            # Gather the sharded sampler outputs from the TP ranks into a single
            # sampler output.
            assert self.sampler is not None
            sampler_output = gather_sampler_output(
                sampler_output,
                shard_metadata,
                device=self.device,
                global_batch=global_input_batch,
                local_batch=input_batch,
                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np
                ),
            )

        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,  # May include -1 for masked entries
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        # Drafts received from the last PP rank (non-last ranks only).
        draft_tokens: torch.Tensor | None = None,
    ) -> None:
        # Update the number of computed tokens.
        output_bin_counts = None
        if self.is_last_pp_rank:
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts
        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            draft_tokens,
            self.req_states.draft_tokens,
        )

        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: SchedulerOutput, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        """Let the EC connector send/recv on a step with no work to run."""
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
        profile_all_kv_cache_groups: bool = False,
        real_dummy_rows: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        # Drain transfers that still read pages this step may reuse.
        self.kv_connector.handle_preemptions(scheduler_output)
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
            # Update the request states.
            self.update_pp_decode_requests()
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if getattr(self, "encoder_cache", None) is not None:
                # add_requests initializes RoPE positions from CPU metadata first.
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)
            self.block_tables.apply_staged_writes()
            if getattr(self, "aux_output_connector", None) is not None:
                # Register this step before the GPU forward.
                self.aux_output_connector.begin_step(
                    scheduler_output.aux_output_connector_metadata
                )
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        raw_max_query_len = max(scheduler_output.num_scheduled_tokens.values())
        max_query_len: int | None = raw_max_query_len
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run
        )
        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if not getattr(batch_req_state, "decode_graph_eligible", True):
                # A query-length bound alone would admit a short prefill.
                max_query_len = None
            if self.pcp_manager is not None:
                num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                    batch_req_state.num_scheduled_tokens,
                    batch_req_state.is_prefilling_np,
                )

        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config, self.lora_state, req_ids, dummy_run
            )
        elif not dummy_run and self.model_state is not None:
            dispatch_case = getattr(
                self.model_state, "cudagraph_dispatch_case", None
            )
            if callable(dispatch_case):
                num_active_loras = dispatch_case(batch_req_state)

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True

        model_state = getattr(self, "model_state", None)
        can_use_single_prefill_graph = (
            not dummy_run
            and self.cudagraph_manager is not None
            and getattr(self.cudagraph_manager, "use_breakable_cg", False) is True
            and model_state is not None
            and model_state.can_use_single_request_prefill_graph(
                num_reqs, num_toks, scheduler_output.num_scheduled_tokens
            )
            is True
        )
        if can_use_single_prefill_graph:
            max_query_len = raw_max_query_len
        max_cudagraph_query_len = getattr(
            model_state, "max_cudagraph_query_len", None
        )
        exceeds_cudagraph_query_len = (
            not dummy_run
            and isinstance(max_cudagraph_query_len, int)
            and (
                raw_max_query_len > max_cudagraph_query_len
                or (
                    model_state is not None
                    and model_state.compacts_short_queries(batch_req_state)
                )
            )
            and not can_use_single_prefill_graph
        )
        model_state_needs_eager = (
            not dummy_run
            and model_state is not None
            and model_state.requires_eager_execution(batch_req_state)
        )

        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=(
                is_profile
                or skip_compiled
                or exceeds_cudagraph_query_len
                or model_state_needs_eager
            ),
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count
            == getattr(self, "uniform_decode_query_len", self.decode_query_len),
            allow_skip_drafts=scheduler_output.skip_drafts,
        )

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return self._merge_ec_connector_no_forward(scheduler_output, empty_output)

        cudagraph_stats = None
        if not dummy_run:
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            if self.observability_config.cudagraph_metrics:
                cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
            assert batch_req_state is not None
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            set_consumed = getattr(
                self.draft_tokens_handler, "set_consumed_draft_tokens", None
            )
            if callable(set_consumed):
                set_consumed(input_batch, self.req_states.draft_tokens)
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # Mamba prefix-cache pre-copy: migrate recurrent state across block
            # boundaries before the forward. Runs only on real batches, and
            # before model_state.prepare_attn gathers num_accepted_tokens so the
            # boundary reset is visible to the attention metadata.
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                    np.diff(input_batch.cu_num_logits_np),
                )
                self._set_active_loras(*lora_inputs)
        else:
            # No actual tokens to run. A dummy run for DP or memory profiling.
            # DP padding can exceed max_model_len; split so each dummy request
            # fits a block-table row (bounded by max_num_reqs).
            padded_num_reqs = min(
                max(
                    batch_desc.num_reqs or num_reqs,
                    cdiv(batch_desc.num_tokens, self.max_model_len),
                ),
                self.max_num_reqs,
            )
            max_q = min(batch_desc.max_query_len or self.max_model_len, self.max_model_len)
            dummy_num_reqs = (
                num_reqs
                if not is_profile
                and self.pcp_manager is None
                and 0 < num_reqs <= padded_num_reqs
                and num_reqs * max_q >= batch_desc.num_tokens
                else padded_num_reqs
            )
            input_batch = InputBatch.make_dummy(
                dummy_num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
                max_query_len=batch_desc.max_query_len,
                uniform_token_count=(
                    dp_sync_state.uniform_token_count
                    if dp_sync_state is not None
                    else (
                        uniform_tok_count
                        if batch_desc.cg_mode != CUDAGraphMode.PIECEWISE
                        else None
                    )
                ),
                # Profiling and warmup must route the dummy tokens to experts
                # so MoE memory is measured and MoE kernels are exercised.
                is_padding=not is_profile,
                num_reqs_after_padding=padded_num_reqs,
            )
            if randomize_inputs:
                # All-zero input_ids route every token to the same experts.
                input_batch.input_ids.random_(0, self.vocab_size)
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.prepare_inputs_for_capture_or_profile(
                    input_batch
                )
            if skip_attn_for_dummy_run:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables, slot_mappings = None, None
            else:
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots
                )
                if context_len:
                    if self.extensible_kv_cache is not None:
                        num_blocks = self.extensible_kv_cache.num_committed_blocks
                    else:
                        num_blocks = self.kv_cache_config.num_blocks
                    set_dummy_context(
                        input_batch,
                        self.block_tables,
                        context_len,
                        self.kv_cache_config.num_blocks_per_group(num_blocks),
                        self.max_model_len,
                        input_block_tables=block_tables,
                    )
                elif profile_all_kv_cache_groups:
                    assert block_tables is not None
                    num_blocks = (
                        self.extensible_kv_cache.num_committed_blocks
                        if self.extensible_kv_cache is not None
                        else self.kv_cache_config.num_blocks
                    )
                    assign_dummy_blocks(
                        self.block_tables,
                        block_tables,
                        input_batch.num_reqs,
                        input_batch.max_query_len
                        or int(input_batch.num_scheduled_tokens.max()),
                        self.kv_cache_config.num_blocks_per_group(num_blocks),
                    )
                if real_dummy_rows:
                    assert block_tables is not None
                    slot_mappings = self._real_dummy_rows(
                        input_batch, block_tables, context_len
                    )

        if self.dcp_size > 1 and not (dummy_run and skip_attn_for_dummy_run):
            input_buffers = self.input_buffers
            if self.pcp_manager is not None:
                input_buffers = self.pcp_manager.input_buffers
            input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
                input_buffers.dcp_local_seq_lens,
                input_batch.seq_lens,
                input_batch.num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )

        attn_metadata = None
        slot_mappings_by_layer = None
        ubatch_state: UBatchState | None = None
        if batch_desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            assert block_tables is not None and slot_mappings is not None
            ubatch_state = self.ubatch_runner.prepare(
                input_batch,
                block_tables,
                slot_mappings,
                batch_desc,
                dp_sync_state,
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
        elif not (dummy_run and skip_attn_for_dummy_run):
            if (
                not dummy_run
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and self.cudagraph_manager is not None
                and getattr(
                    self.cudagraph_manager, "captures_full_attn_metadata", False
                )
                and self.kv_connector is NO_OP_KV_CONNECTOR
                and (
                    self.speculator is None
                    or not getattr(
                        self.speculator, "uses_target_attn_metadata", True
                    )
                )
            ):
                stage_full_cg = getattr(
                    self.model_state, "stage_full_cudagraph_attn", None
                )
                if callable(stage_full_cg):
                    stage_full_cg(input_batch)
            else:
                assert slot_mappings is not None
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                assert block_tables is not None
                attn_groups = self.attn_groups
                if (
                    dummy_run
                    and is_profile
                    and not valid_dummy_state_slots
                    and not profile_all_kv_cache_groups
                ):
                    # Mamba layers take a cheap warmup path with no metadata;
                    # attention metadata is still built so those kernels tune.
                    # valid_dummy_state_slots runs the real Mamba kernels on distinct
                    # state slots; the caller must restore that state afterwards.
                    attn_groups = [
                        [
                            g
                            for g in groups
                            if not isinstance(g.kv_cache_spec, MambaSpec)
                        ]
                        for groups in attn_groups
                    ]
                attn_metadata = self.model_state.prepare_attn(
                    input_batch,
                    batch_desc.cg_mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    self.kv_cache_config,
                    # FULL replay reads capture-time metadata buffers. Re-stage them
                    # from the zeroed dummy block tables instead of retaining state
                    # indices from the previous real batch.
                    for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
                )

        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            # Prepare inputs_embeds (MM encoder outputs and/or prompt_embeds
            # overlay). Only first PP rank prepares them.
            if dummy_run:
                # Obtain embeddings of correct shape for compiled model. The
                # model reads these instead of input_ids, so embed the random ids.
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding,
                    input_ids if randomize_inputs else None,
                )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                if self.supports_mm_inputs and self.lora_config is not None:
                    set_active_mm_loras(
                        model=self.model,
                        lora_manager=self.lora_manager,
                        encoder_cache=self.encoder_cache,
                        req_id_to_index=self.req_states.req_id_to_index,
                        lora_state=self.lora_state,
                        scheduled_encoder_inputs=scheduled_encoder_inputs,
                    )
                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
            if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
                input_ids = None

        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": None,
            # NOTE: Values returned by `prepare_inputs` will override the default
            # values above.
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        if not self.is_first_pp_rank:
            # Update for non-first PP ranks.
            if not requires_raw_input_tokens(self.model):
                model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            assert self.intermediate_tensors is not None
            assert self.pp_handler is not None
            _pp_p2p = getattr(self, "_pp_p2p", None)
            if not dummy_run and intermediate_tensors is None and _pp_p2p is not None:
                num_tokens = input_batch.num_tokens
                pp_group = get_pp_group()
                src = (pp_group.rank_in_group - 1) % pp_group.world_size
                rx_tensors = {
                    k: v[:num_tokens]
                    for k, v in self.intermediate_tensors.tensors.items()
                }
                keys = [
                    k for k in sorted(rx_tensors.keys()) if rx_tensors[k].numel() > 0
                ]
                if keys:
                    _pp_p2p.recv_tensor_dict_fixed(rx_tensors, keys, src=src)
                intermediate_tensors = IntermediateTensors(rx_tensors)
            elif not dummy_run:
                assert intermediate_tensors is not None
            model_inputs["intermediate_tensors"] = (
                self.pp_handler.prepare_intermediate_tensors(
                    self.intermediate_tensors,
                    None if dummy_run else intermediate_tensors,
                    model_inputs["positions"],
                    input_batch,
                )
            )
            del intermediate_tensors

        # Update the EPLB meta.
        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None
        self.eplb.prepare_forward(
            self.model_config, input_batch.num_tokens, ubatch_slices
        )

        if not dummy_run:
            self._last_batch_cg_mode = batch_desc.cg_mode
            max_cg_tokens = (
                getattr(self.compilation_config, "max_cudagraph_capture_size", None)
                or 0
            )
            has_prefill = (
                batch_req_state.has_prefill
                if batch_req_state is not None
                else (
                    max_query_len is not None
                    and max_query_len > self.decode_query_len
                )
            )
            if batch_desc.cg_mode == CUDAGraphMode.NONE and (
                (
                    has_prefill
                    and input_batch.num_tokens_after_padding > max_cg_tokens
                )
                or bool(scheduler_output.scheduled_encoder_inputs)
            ):
                self._pending_post_prefill_cache_flush = True

        self.step_timing.record_batch(
            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL
        )
        self.step_timing.forward_start()

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                num_reqs=(
                    batch_desc.num_reqs
                    if batch_desc.num_tokens
                    == self.model_state.single_request_prefill_cudagraph_tokens
                    else None
                ),
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=dp_sync_state
                and dp_sync_state.num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                ubatch_slices=ubatch_slices,
                moe_prefill_metadata=self._build_moe_prefill_metadata(input_batch),
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
            ):
                self.kv_connector.pre_forward(
                    scheduler_output, input_batch, attn_metadata=attn_metadata
                )
                if ubatch_state is not None:
                    assert self.ubatch_runner is not None
                    model_output = self.ubatch_runner.run(
                        self.model, model_inputs, ubatch_state
                    )
                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable
                    # cudagraph, chosen inside run_pw_graph). cg_mode is only
                    # PIECEWISE after the cudagraph manager exists.
                    assert self.cudagraph_manager is not None
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)

        self.kv_connector.finish_forward()

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                if self.pp_handler is not None:
                    model_output = self.pp_handler.add_upstream_aux_hidden_states(
                        model_inputs["intermediate_tensors"], model_output
                    )
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output

        finished_req_ids = scheduler_output.finished_req_ids
        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them.
        skip_drafts = (
            dp_sync_state.skip_drafts
            if dp_sync_state is not None
            else scheduler_output.skip_drafts
        )
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync_state=dp_sync_state,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=(
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
        )

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending. The first
            # num_tokens rows of each tensor hold all its unpadded tokens, also of
            # a sequence-parallel shard, as PPHandler.copy_received expects; the
            # next stage pads for its own CUDA graphs.
            assert output_intermediate_tensors is not None
            assert self.pp_handler is not None
            output_intermediate_tensors = self.pp_handler.relay_aux_hidden_states(
                model_inputs["intermediate_tensors"], output_intermediate_tensors
            )
            relayed = self.pp_handler.send_positions(
                output_intermediate_tensors, model_inputs["positions"]
            )[: input_batch.num_tokens]
            if (
                not dummy_run
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and getattr(self, "_pending_post_prefill_cache_flush", False)
            ):
                self._pending_post_prefill_cache_flush = False
                from spark_ds41.worker.mem_utils import reclaim_uma_memory

                reclaim_uma_memory(getattr(self, "device", None), synchronize=False)
            return relayed
        if self.layer_progress is not None and not dummy_run:
            return self.layer_progress.reply()
        return None

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None

        if not self.is_last_pp_rank:
            # Non-last PP rank: hidden_states is None because this rank produced
            # IntermediateTensors instead of final hidden states. Receive the
            # sampled tokens broadcast from the last rank and update local state.
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.global_batch
            assert self.pp_handler is not None
            all_decode_next = self.pp_handler.receive(
                input_batch, recv_drafts=num_spec_tokens > 0
            )
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # Might contain non-final prefill chunks, which will be scheduled
                # in the immediate next step (rather than in pp_size steps).
                self.model_state.postprocess_state(input_batch.idx_mapping, 0)

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            # The first PP rank holds the encoder cache, so pass its EC output on.
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        # Last rank: sample tokens
        assert hidden_states is not None
        draft_hidden_states = hidden_states
        if self.pcp_manager is not None:
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )

        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        assert self.prompt_logprobs_worker is not None
        prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
            self.model.compute_logits,
            hidden_states,
            input_batch,
            self.req_states.all_token_ids.gpu,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.prompt_len.np,
        )
        prompt_token_id_logprobs_dict = (
            self.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.prompt_len.np,
            )
        )

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            cudagraph_stats=cudagraph_stats,
        )
        pending_aux_output = None
        if self.aux_output_connector is not None:
            pending_aux_output = self.aux_output_connector.prepare_output(input_batch)

        num_drafted_tokens_per_req, num_verified_tokens_per_req = (
            self._get_num_drafted_and_verified(input_batch)
        )
        # Start async output copy here (or coalesce onto output_copy_stream
        # with copy_draft_alloc right before speculator.propose launches).
        output_ring = getattr(self, "_async_output_ring", None)
        pre_cloned_counts = bool(
            num_drafted_tokens_per_req is None
            and self.adaptive_verification is not None
            and getattr(self.adaptive_verification, "_realloc_ring_size", 0) > 0
        )
        defer_output_copy = bool(
            self.speculator is not None
            and self.copy_drafter is not None
            and num_spec_tokens > 0
            and not self.check_ep_fault
            and pending_aux_output is None
        )
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
            num_drafted_tokens_per_req=num_drafted_tokens_per_req,
            num_verified_tokens_per_req=num_verified_tokens_per_req,
            take_kv_transfer_results=self.kv_connector.transfer_results_taker(),
            output_slot=(
                output_ring.next_slot() if output_ring is not None else None
            ),
            pre_cloned_counts=pre_cloned_counts,
            defer_copy=defer_output_copy,
        )

        # Collect KV transfer results now; finalize saves after the drafter runs.
        defer_kv_finalize = self.speculator is not None
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids, defer_finalize=defer_kv_finalize
        )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        # The encoder runner exists only on the first PP rank, so later ranks
        # have no cached embeddings to gather.
        if (
            self.speculator is not None
            and self.speculator.supports_mm_inputs
            and self.model_state.supports_mm_inputs
        ):
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            # The EAGLE/MTP drafter reads one position ahead of the target.
            # TODO(TheEpicDolphin): Gather MM embeddings for all speculative
            # steps during multi-module MTP.
            mm_inputs = self.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )

        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        # This sequencing may slightly reduce latency as async D2H copy does not
        # need to wait for the postprocess to finish.
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )

        draft_tokens_for_next_step: torch.Tensor | None = None
        pp_conf_slice: torch.Tensor | None = None
        pp_is_cal = False
        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                if hasattr(self.speculator, "_dspark_use_acceptance_estimator"):
                    sink_obj = getattr(sampler_output, "sink", None)
                    self.speculator.prepare_propose(
                        input_batch,
                        num_sampled,
                        num_rejected,
                        self.sampler,
                        dead_row_cut=getattr(self, "_dead_row_cut", None),
                        copy_int_state=(
                            self.copy_drafter.int_state
                            if self.copy_drafter is not None
                            else None
                        ),
                        sink_events=(
                            sink_obj.events if sink_obj is not None else None
                        ),
                    )
                else:
                    self.speculator.prepare_propose(
                        input_batch,
                        num_sampled,
                        num_rejected,
                        self.sampler,
                    )
            if self.copy_drafter is not None and num_spec_tokens > 0:
                match_idx_mapping = None
                if input_batch.has_prefill:
                    incomplete_prefill_np = (
                        input_batch.num_computed_prefill_tokens_np
                        + input_batch.num_scheduled_tokens
                        < input_batch.prefill_len_np
                    )
                    if incomplete_prefill_np.any():
                        match_idx_mapping = async_tensor_h2d(
                            np.where(
                                incomplete_prefill_np, -1, input_batch.idx_mapping_np
                            ),
                            dtype=input_batch.idx_mapping.dtype,
                            device=self.device,
                        )
                verified = num_verified_tokens_per_req
                self.copy_drafter.prepare_alloc(
                    input_batch.idx_mapping,
                    num_sampled,
                    verified,
                    getattr(self, "_dead_row_cut", None) if verified is not None else None,
                    match_idx_mapping=match_idx_mapping,
                )
                self.copy_drafter.attach_async_output(
                    async_output,
                    input_batch.num_reqs,
                    self.output_copy_stream,
                    self.main_stream,
                )
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            with self.draft_context():
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.draft_temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=min(num_spec_tokens, self.num_draft_steps),
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
            if self.pcp_manager is not None:
                self.pcp_manager.sync_drafts(
                    draft_tokens, input_batch.idx_mapping, self.speculator.draft_logits
                )
            if getattr(self, "_use_spark_tilelang", False) and (
                num_spec_tokens < draft_tokens.shape[1]
            ):
                draft_tokens = draft_tokens[:, :num_spec_tokens]
            confidences = self.speculator.draft_token_confidence_probs
            planned_confidences = None
            if self.copy_drafter is not None and num_spec_tokens > 0:
                draft_tokens, confidences, planned_confidences = (
                    self.copy_drafter.propose(
                        input_batch.idx_mapping, draft_tokens, confidences
                    )
                )
            num_draft_cols = draft_tokens.shape[1]
            if not getattr(self, "_use_spark_tilelang", False) and (
                num_spec_tokens < num_draft_cols
            ):
                draft_tokens[:, num_spec_tokens:] = -1
            if getattr(self, "_use_spark_tilelang", False):
                if num_draft_cols > 0:
                    from spark_ds41.sampling import tilelang_inputs

                    if self.draft_tokens_handler.track_consumed_drafts:
                        tilelang_inputs.scatter_rows(
                            input_batch.idx_mapping,
                            draft_tokens,
                            self.req_states.draft_tokens,
                            gather=False,
                        )
                        draft_tokens_for_next_step = draft_tokens
                    else:
                        draft_tokens_for_next_step = tilelang_inputs.scatter_rows(
                            input_batch.idx_mapping,
                            draft_tokens,
                            self.req_states.draft_tokens,
                            gather=True,
                        )
                else:
                    draft_tokens_for_next_step = draft_tokens
            elif num_draft_cols > 0:
                self.req_states.draft_tokens[
                    input_batch.idx_mapping, :num_draft_cols
                ] = draft_tokens
            if self.adaptive_verification is not None and num_spec_tokens > 0:
                if self.pp_handler is not None:
                    pp_conf_slice, pp_is_cal = (
                        self.adaptive_verification.prepare_pp_confidences(
                            confidences, input_batch, planned=planned_confidences
                        )
                    )
                elif planned_confidences is not None:
                    self.adaptive_verification.record_confidences(
                        confidences, input_batch, planned=planned_confidences
                    )
                else:
                    self.adaptive_verification.record_confidences(
                        confidences, input_batch
                    )

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            next_drafts = (
                draft_tokens_for_next_step
                if draft_tokens_for_next_step is not None
                else self.req_states.draft_tokens[input_batch.idx_mapping]
            )
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, next_drafts[:, :num_spec_tokens]
            )
            # Drafts aren't used when none were proposed this step (e.g. skip_drafts).
            if self.pp_handler is not None and num_spec_tokens > 0:
                self.pp_handler.broadcast_drafts(
                    self.req_states.draft_tokens,
                    input_batch,
                    confidences=pp_conf_slice,
                    is_calibrated=pp_is_cal,
                )

        if self.sink is not None:
            self.sink.log_counts(get_tensor_model_parallel_rank())

        if defer_kv_finalize:
            self.kv_connector.finalize_step()
        model_runner_output.ec_connector_output = ec_connector_output

        if self.speculator is not None and self.kv_connector.requires_step_completion:
            # The output copy was enqueued before the drafter's KV writes.
            async_output.wait_for_stream(self.main_stream)

        if (
            getattr(self, "_pending_post_prefill_cache_flush", False)
            and getattr(self, "_last_batch_cg_mode", None) == CUDAGraphMode.FULL
        ):
            self._pending_post_prefill_cache_flush = False
            from spark_ds41.worker.mem_utils import reclaim_uma_memory

            reclaim_uma_memory(getattr(self, "device", None), synchronize=False)

        return async_output

    def _get_num_drafted_and_verified(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Drafted and verified draft tokens per request.

        Must run before the drafter overwrites the draft tokens being verified.
        """
        if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
            return None, None
        if getattr(self, "_use_spark_tilelang", False):
            if self.adaptive_verification is not None and hasattr(
                self.adaptive_verification, "get_verified_draft_counts"
            ):
                return None, self.adaptive_verification.get_verified_draft_counts(
                    input_batch.num_reqs, getattr(self, "_dead_row_cut", None)
                )
            return None, None
        draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
        # -1 marks a draft slot without a draft token.
        num_drafted = (draft_tokens != -1).sum(dim=-1)
        if self.adaptive_verification is not None and hasattr(
            self.adaptive_verification, "get_verified_draft_counts"
        ):
            num_verified = self.adaptive_verification.get_verified_draft_counts(
                input_batch.num_reqs, getattr(self, "_dead_row_cut", None)
            )
            return num_drafted, num_verified
        num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
        num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
        num_verified = torch.minimum(num_in_forward, num_drafted)
        return num_drafted, num_verified

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncPoolingOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        assert self.pooling_runner is not None
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            finished_mask=finished_mask,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        return async_output

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Update the number of computed tokens.
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        if self.eplb_state is not None:
            self.eplb_state.stop_async_loop()
        torch.accelerator.synchronize()
        if current_platform.is_rocm():
            # RCCL's ncclCommAbort waits for live graphs that captured the comm:
            # https://github.com/ROCm/rocm-systems/issues/13018
            CUDAGraphWrapper.clear_all_graphs()
            BreakableCUDAGraphWrapper.clear_all_graphs()
        if self.aux_output_connector is not None:
            self.aux_output_connector.close()
        set_offloader(None)
        self.cudagraph_manager = None
        self.fast_prefill = None
        self.pooling_runner = None
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "kv_caches_by_layer"):
            self.kv_caches_by_layer.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        if hasattr(self, "model_state") and self.model_state.supports_mm_inputs:
            self.model_state.encoder_runner.clear()
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        # Detach the layer-level KV/state cache tensors before dropping the
        # models; the model objects can outlive this runner.
        # Their compiled modules' bytecode hooks would keep them alive: by the
        # time LLMEngine's finalizer runs, the top-level model may be gone.
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            speculator.shutdown()
            self.speculator = None
        if hasattr(self, "model"):
            clear_layer_kv_caches(self.model.modules())
            remove_bytecode_hooks(self.model)
            del self.model
        # Its views do not keep it alive, and the runner can outlive shutdown
        # (an in-process engine), so unmap the extensible KV cache explicitly.
        if (kv_cache := getattr(self, "extensible_kv_cache", None)) is not None:
            kv_cache.free()
            self.extensible_kv_cache = None

        gc.collect()
        # cuBLAS workspaces created during capture would keep the graph pool alive.
        if current_platform.is_cuda():
            torch._C._cuda_clearCublasWorkspaces()
        torch.accelerator.empty_cache()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self, expanded_physical_to_logical: torch.Tensor
    ) -> None:
        self.eplb.setup_from_mapping(self.model_config, expanded_physical_to_logical)

    ########### EPLB methods end ###########

    # Out-of-tree hardware runners can select a PCP manager class.
    @property
    def pcp_manager_cls(self) -> type[pcp.PCPManager]:
        return pcp.PCPManager


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int


class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # May be less than scheduler_output.total_num_scheduled_tokens:
    # adaptive verification trims the draft budget before running.
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None  # [num_reqs], None if no drafts
    idx_mapping_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    max_seq_len_np: np.ndarray | None  # [num_reqs], None in non-pp case
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray | None  # [num_reqs]
    decode_graph_eligible: bool


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading.
    key = lambda r: (
        not draft_tokens.get(r),
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)

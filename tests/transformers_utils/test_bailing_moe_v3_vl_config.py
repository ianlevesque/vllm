# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoConfig

from tests.config_utils import create_test_model_config
from vllm.transformers_utils.config import get_config, uses_mrope
from vllm.transformers_utils.configs.bailing_moe_v3_vl import (
    BailingMoeV3TextConfig,
    BailingMoeV3VisionConfig,
    BailingMoeV3VLConfig,
    get_bailing_v3_dspark_config,
)


def _bailing_v3_vl_config() -> dict[str, Any]:
    return {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "auto_map": {
            "AutoConfig": ("configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig")
        },
        "model_type": "bailing_moe_v3_vl",
        "mrope_section": [8, 12, 12],
        "text_config": {
            "num_hidden_layers": 42,
            "layer_group_size": 6,
            "rope_theta": 6_000_000,
        },
        "vision_config": {"disable_merger_proj": True},
    }


def _write_config(path: Path, config: dict[str, Any]) -> None:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("disable_merger_proj", [False, True])
def test_bailing_v3_vl_config_loads_without_remote_code(
    tmp_path: Path, disable_merger_proj: bool
):
    model_path = tmp_path / "model"
    config_dict = _bailing_v3_vl_config()
    config_dict["vision_config"]["disable_merger_proj"] = disable_merger_proj
    _write_config(model_path, config_dict)

    config = get_config(model_path, trust_remote_code=False)

    assert isinstance(config, BailingMoeV3VLConfig)
    assert isinstance(config.text_config, BailingMoeV3TextConfig)
    assert isinstance(config.vision_config, BailingMoeV3VisionConfig)
    assert isinstance(
        AutoConfig.from_pretrained(model_path, trust_remote_code=False),
        BailingMoeV3VLConfig,
    )
    assert config.mrope_section == [8, 12, 12]
    assert uses_mrope(config)

    text_config = config.text_config
    assert text_config.model_type == "bailing_hybrid"
    assert text_config.architectures == ["BailingMoeV3ForCausalLM"]
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]
    assert text_config.rope_parameters["rope_theta"] == 6_000_000
    assert text_config.layer_types.count("linear_attention") == 35
    assert [
        layer_idx
        for layer_idx, layer_type in enumerate(text_config.layer_types)
        if layer_type == "full_attention"
    ] == [5, 11, 17, 23, 29, 35, 41]
    assert config.vision_config.disable_merger_proj is disable_merger_proj
    assert config.vision_config.out_hidden_size == (
        4608 if disable_merger_proj else 3584
    )
    assert config.vision_config.deepstack_visual_indexes == (
        [] if disable_merger_proj else [8, 16, 24]
    )

    normalized = config.to_dict()
    restored = BailingMoeV3VLConfig.from_dict(normalized)
    assert isinstance(restored.text_config, BailingMoeV3TextConfig)
    assert isinstance(restored.vision_config, BailingMoeV3VisionConfig)
    assert restored.to_dict() == normalized


def test_bailing_v3_vl_config_preserves_explicit_nested_values():
    config_dict = _bailing_v3_vl_config()
    config_dict["architectures"] = ["CustomBailingVLForConditionalGeneration"]
    text_config = config_dict["text_config"]
    text_config["architectures"] = ["CustomBailingForCausalLM"]
    text_config["layer_types"] = (["linear_attention"] * 5 + ["full_attention"]) * 7
    text_config["rope_theta"] = 1_000_000
    text_config["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 1_000_000,
        "mrope_section": [8, 12, 12],
    }
    original = copy.deepcopy(config_dict)

    config = BailingMoeV3VLConfig(**config_dict)

    assert config_dict == original
    assert config.architectures == ["CustomBailingVLForConditionalGeneration"]
    assert config.text_config.architectures == ["CustomBailingForCausalLM"]
    assert config.text_config.layer_types == text_config["layer_types"]
    assert config.text_config.rope_parameters["rope_theta"] == 1_000_000
    assert config.text_config.rope_parameters["mrope_section"] == [8, 12, 12]


@pytest.mark.parametrize(
    ("top_sections", "text_sections"),
    [([8, 12, 12], None), (None, [8, 12, 12])],
    ids=["top-level", "inherited"],
)
def test_bailing_v3_vl_config_normalizes_config_instance(top_sections, text_sections):
    text_config = BailingMoeV3TextConfig(mrope_section=text_sections)
    config = BailingMoeV3VLConfig(text_config=text_config, mrope_section=top_sections)

    assert config.text_config is text_config
    assert config.mrope_section == [8, 12, 12]
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]


@pytest.mark.parametrize("field", ["mrope_section", "rope_parameters"])
def test_bailing_v3_vl_config_loads_nested_mrope_section(tmp_path: Path, field: str):
    config_dict = _bailing_v3_vl_config()
    sections = config_dict.pop("mrope_section")
    config_dict["text_config"][field] = (
        sections if field == "mrope_section" else {"mrope_section": sections}
    )
    model_path = tmp_path / "model"
    _write_config(model_path, config_dict)

    config = get_config(model_path, trust_remote_code=False)

    assert config.mrope_section == sections
    assert config.text_config.rope_parameters["mrope_section"] == sections


def test_bailing_v3_legacy_text_checkpoint_without_layer_types():
    config = create_test_model_config(
        hf_overrides={
            "architectures": ["BailingMoeV3ForCausalLM"],
            "num_hidden_layers": 42,
            "layer_group_size": 6,
        }
    )
    group = ["linear_attention"] * 5 + ["full_attention"]
    assert config.hf_text_config.layer_types == group * 7


def test_bailing_v3_text_config_trailing_and_legacy_layers():
    expected = ["linear_attention", "linear_attention", "full_attention"] * 2 + [
        "full_attention"
    ] * 2
    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=3,
    )
    assert text_config.layer_types == expected

    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=[1] * 7 + [0],
    )
    assert text_config.layer_types == ["linear_attention"] * 7 + ["full_attention"]

    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=3,
        layers_block_type=["mamba", "mamba", "attention"] * 2 + ["attention"] * 2,
    )
    assert text_config.layer_types == expected


def test_bailing_v3_vl_config_rejects_invalid_values():
    with pytest.raises(ValueError, match="layer_group_size must be positive"):
        BailingMoeV3TextConfig(layer_group_size=0)

    with pytest.raises(ValueError, match="must match the layer_group_size schedule"):
        BailingMoeV3TextConfig(
            num_hidden_layers=8,
            layer_group_size=3,
            layer_types=["full_attention"] * 8,
        )

    for field in ("mrope_section", "rope_parameters"):
        sections = [4, 14, 14]
        value = sections if field == "mrope_section" else {"mrope_section": sections}
        with pytest.raises(ValueError, match="conflicting M-RoPE sections"):
            BailingMoeV3VLConfig(
                text_config={field: value},
                mrope_section=[8, 12, 12],
            )


def _ling33_bundle_config(**dspark_overrides: Any) -> dict[str, Any]:
    dspark = {
        "architectures": ["LingV3ForCausalLMDSparkMLA"],
        "attention_type": "mla",
        "num_hidden_layers": 3,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "num_target_layers": 72,
        "target_layer_ids": [55, 63, 71],
        "first_k_dense_replace": 0,
        "layer_group_size": 1,
        "num_nextn_predict_layers": 0,
        "block_size": 5,
        "mask_token_id": 156894,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "confidence_head_with_markov": True,
        "confidence_head_pre_norm": True,
        "quantization_config": None,
        "swa_window_size": 2048,
        "num_experts": 128,
        "num_experts_per_tok": 4,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
    }
    dspark.update(dspark_overrides)
    return {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "dspark_bundle_format": "namespaced_safetensors",
        "dspark_bundle_version": 1,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
        "text_config": {
            "model_type": "bailing_hybrid",
            "hidden_size": 4096,
            "vocab_size": 157184,
            "num_hidden_layers": 72,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "max_position_embeddings": 1048576,
            "layer_group_size": [1, 1, 1, 1, 1, 1, 1, 0] * 9,
            "index_compress_ratio": 4,
            "index_topk": 2048,
            "index_weighted_pooling": True,
            "mrope_section": [8, 12, 12],
            "rope_theta": 20_000_000,
            "short_conv_kernel_size": 4,
            "num_experts": 512,
            "num_experts_per_tok": 8,
            "expert_swiglu_limit_list": [0] * 64 + [10] * 8,
            "share_expert_swiglu_limit_list": [0] * 64 + [10] * 8,
        },
        "dspark_config": dspark,
    }


def test_bailing_v3_dspark_namespaced_bundle_normalizes_and_builds_spec_config(
    tmp_path: Path,
):
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

    target_path = tmp_path / "target"
    draft_path = tmp_path / "draft"
    target_dict = _ling33_bundle_config()
    target_dict.pop("dspark_bundle_format")
    target_dict.pop("dspark_bundle_version")
    target_dict.pop("dspark_config")
    _write_config(target_path, target_dict)
    _write_config(draft_path, _ling33_bundle_config())

    loaded_draft = get_config(draft_path, trust_remote_code=False)
    normalized = get_bailing_v3_dspark_config(loaded_draft)
    assert normalized.architectures == ["LingV3ForCausalLMDSparkMLA"]
    assert normalized.target_depth == 72
    assert normalized.num_target_layers == 3
    assert normalized.target_layer_ids == [56, 64, 72]
    assert normalized.eagle_aux_hidden_state_layer_ids == [56, 64, 72]
    assert normalized.target_hidden_size == 4096
    assert normalized.draft_vocab_size == 157184
    assert normalized.target_attn_input_strategy == "mixed"
    assert normalized.layer_types == ["full_attention"] * 3
    assert normalized.expert_swiglu_limit_list == [0, 0, 0]
    assert normalized.share_expert_swiglu_limit_list == [0, 0, 0]
    assert normalized.index_compress_ratio == 1
    assert normalized.index_topk is None
    assert normalized.mrope_section is None
    assert "mrope_section" not in normalized.rope_parameters
    assert normalized.quantization_config is None
    assert normalized.mask_token_id == 156894

    target_mc = ModelConfig(
        model=str(target_path), tokenizer_mode="skip", max_model_len=1048576
    )
    target_pc = ParallelConfig(
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        disable_custom_all_reduce=True,
        distributed_executor_backend="external_launcher",
    )
    spec_cfg = SpeculativeConfig(
        model=str(draft_path),
        method="dspark",
        num_speculative_tokens=5,
        attention_backend="TRITON_MLA",
        moe_backend="triton",
        draft_load_config={"load_format": "auto"},
        target_model_config=target_mc,
        target_parallel_config=target_pc,
    )
    dmc = spec_cfg.draft_model_config
    assert dmc.architectures == ["LingV3ForCausalLMDSparkMLA"]
    assert dmc.quantization is None
    assert dmc.uses_mrope is False
    assert dmc.is_hybrid is False
    assert dmc.is_moe is True
    assert dmc.use_mla is True
    assert spec_cfg.kv_cache_dtype == "auto"
    assert dmc.hf_config.eagle_aux_hidden_state_layer_ids == [56, 64, 72]
    assert dmc.hf_config.mask_token_id == 156894


@pytest.mark.parametrize("bad_ids", [[55, 63, 72], [-1, 63, 71], [], [55, True]])
def test_bailing_v3_dspark_namespaced_bundle_rejects_invalid_target_layer_ids(
    bad_ids: list[Any],
):
    raw = _ling33_bundle_config(target_layer_ids=bad_ids)
    loaded = BailingMoeV3VLConfig(**raw)
    with pytest.raises(ValueError, match="target_layer_ids"):
        get_bailing_v3_dspark_config(loaded)

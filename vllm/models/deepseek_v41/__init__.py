# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 hardware-isolated model entry point."""

import importlib
import importlib.util

from vllm.platforms import current_platform

from .quant_config import DeepseekV4FP8Config


def _use_spark_tilelang() -> bool:
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    ):
        return False
    return importlib.util.find_spec("spark_ds41") is not None


def __getattr__(name: str):
    if name in ("DSparkDeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"):
        sub = "dspark" if name.startswith("DSpark") else "vl_model"
        if current_platform.is_rocm():
            mod = importlib.import_module(f".amd.{sub}", __name__)
        elif _use_spark_tilelang():
            mod = importlib.import_module(f"spark_ds41.model.{sub}")
        else:
            mod = importlib.import_module(f".nvidia.{sub}", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DSparkDeepseekV4ForCausalLM",
    "DeepseekV4FP8Config",
    "DeepseekV41ForCausalLM",
]

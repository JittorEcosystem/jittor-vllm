"""Explicit unpacked CPU GEMM for source-qualified vLLM weight processing.

The frontend owns the real dense implementation. No AMX/oneDNN capability,
packed weight, or accelerator execution is advertised by this provider.
"""
from functools import wraps
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys

from .version_contract import cpu_variant_selected, supported_version_pair

FLAG = "JITTOR_VLLM_CPU_UNQUANTIZED_GEMM"
TARGET = "vllm.model_executor.layers.utils"
SOURCE_SHA256 = "bc4f5701aad407bdd5a7f02872dfb1e14b75d247199619e218482555451502fe"
_MARKER = "_jittor_cpu_unquantized_gemm"


def selected(environment=None):
    env = os.environ if environment is None else environment
    return (env.get("JT_BACKEND") == env.get("JITTOR_VLLM_PLATFORM") == "cpu"
            and (env.get(FLAG) == "1" or env.get("JITTOR_VLLM_ACL_JINA_V3") == "1"))


def frontend():
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    vllm = sys.modules.get("vllm")
    if (not selected() or not cpu_variant_selected()
            or namespace_owner(torch) is not jt or vllm is None
            or not supported_version_pair(metadata.version("vllm"), vllm.__version__, cpu_mode=True)
            or jt.compiler.build_config.backend != "cpu"
            or not jt.compiler.core_build_is_current()):
        raise RuntimeError("CPU GEMM requires the explicit source-current CPU frontend")
    return jt, torch


def patch(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    frontend()
    root = Path(metadata.distribution("vllm").locate_file("")).resolve(strict=True)
    path = Path(inspect.getfile(module)).resolve(strict=True)
    if (module.__name__ != TARGET or sys.modules.get(TARGET) is not module
            or path != root / "vllm/model_executor/layers/utils.py"
            or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256):
        raise RuntimeError("CPU GEMM source/module owner changed")
    from .acl_single_rank import _verify_function
    _verify_function(module, "dispatch_cpu_unquantized_gemm", path.read_bytes(), path)
    original = module.dispatch_cpu_unquantized_gemm

    @wraps(original)
    def dispatch(layer, remove_weight):
        if not selected():
            return original(layer, remove_weight=remove_weight)
        jt, torch = frontend()
        weight = getattr(layer, "weight", None)
        if (not isinstance(layer, torch.nn.Module)
                or not isinstance(weight, torch.nn.Parameter) or not isinstance(weight, jt.Var)):
            raise TypeError("CPU GEMM requires a genuine frontend-owned Parameter")
        if weight.is_meta:
            # Original dispatch only registers F.linear for missing/retired
            # stages. It never reads or materializes their meta storage.
            return original(layer, remove_weight=remove_weight)
        if str(weight.device) != "cpu":
            raise ValueError("CPU GEMM requires actual CPU storage")
        if (weight.ndim != 2 or weight.dtype not in
                (torch.float32, torch.float16, torch.bfloat16) or type(remove_weight) is not bool):
            raise ValueError("CPU GEMM requires a floating matrix and boolean weight policy")
        # Upstream's public unpacked implementation consumes the live weight
        # argument. Keep its Parameter registered, even when a packed provider
        # could have removed it; replacements remain visible at each call.
        layer.cpu_linear = torch.nn.functional.linear

    from jittor.compat.transaction import set_attr
    set_attr(module, "dispatch_cpu_unquantized_gemm", dispatch)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET: patch}

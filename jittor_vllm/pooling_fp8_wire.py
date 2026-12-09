"""CPU FP8 pooling wire representation, not FP8 Tensor or model computation.

The NumPy encoder is reused unchanged from PR #230, edc152ce, which owns the
separate CPU/ACL profile. CUDA uses only this private vLLM serialization
boundary; the existing shape and scalar serialization owners are unchanged.
"""
from functools import wraps
import ast
import base64
import csv
import hashlib
from importlib import metadata
import inspect
import io
from pathlib import Path
import sys

TARGET_MODULE = "vllm.utils.serial_utils"
SOURCE_SHA256 = "f41af4faeb71229109a1909b9ef4f6f24e6e9d2f30e3e8cd83b741f60546043e"
_FUNCTION_SHA256 = "04d1a462f9571863de087a4d20fc9a9d84c59cdc7ec8d2834520a95f41b85a5b"
_NATIVE_DISTRIBUTION_VERSION = "2.13.0"
_NATIVE_BUILD_VERSION = "2.13.0+cu130"
REFERENCE_FILES = {
    "torch/version.py": "d7662da37d4b8b037c81e7ae20381a43893b379facf17988a6d4f17a93265140",
    "torch/include/torch/headeronly/util/Float8_e4m3fn.h": "7570fe37c23b679eaa20eec895e20fa81fc482946d18a6bcd55e7fce450908b7",
    "torch/include/torch/headeronly/util/Float8_e5m2.h": "602101d6f81fe6b478daa61073a5685f3e3ac1e701b657c697945b5d246b05e3",
}
_MARKER = "_jittor_cuda_pooling_fp8_wire"


def fp8_wire_bytes(values, embed_dtype):
    """Encode an actual float32 ndarray; preserve IEEE sign and NaNs."""
    import numpy as np
    if (not isinstance(values, np.ndarray) or values.dtype != np.dtype("float32")
            or embed_dtype not in ("fp8_e4m3", "fp8_e5m2")):
        raise TypeError("FP8 wire encoder requires float32 ndarray and a supported wire format")
    values = np.ascontiguousarray(values).reshape(-1)
    bits = values.view(np.uint32)
    sign = ((bits >> 24) & 0x80).astype(np.uint8)
    magnitude = bits & np.uint32(0x7fffffff)
    result = np.zeros(values.size, dtype=np.uint8)
    nan = magnitude > np.uint32(0x7f800000)
    result[nan] = 0x7f
    if embed_dtype == "fp8_e4m3":
        mantissa, bias, min_normal, overflow = 3, 7, 2.0**-6, 480.0
        overflow_code = 0x7e  # Pinned Torch 2.13 header: finite/inf saturation.
    else:
        mantissa, bias, min_normal, overflow = 2, 15, 2.0**-14, 65536.0
        overflow_code = 0x7c
    # Classify NaNs from their bits before arithmetic, including signaling
    # NaNs. Their payload is intentionally canonicalized as Native does.
    absolute = np.zeros(values.size, dtype=np.float64)
    absolute[~nan] = np.abs(values[~nan]).astype(np.float64)
    too_large = ~nan & (absolute >= overflow)
    result[too_large] = overflow_code
    finite = ~nan & ~too_large
    subnormal = finite & (absolute < min_normal)
    quantum = min_normal / (1 << mantissa)
    result[subnormal] = np.rint(absolute[subnormal] / quantum).astype(np.uint8)
    normal = finite & ~subnormal
    _, exponent = np.frexp(absolute[normal])
    exponent = exponent.astype(np.int32) - 1
    quantum = np.ldexp(np.ones(exponent.size, dtype=np.float64), exponent - mantissa)
    rounded = np.rint(absolute[normal] / quantum).astype(np.int32)
    encoded = ((exponent + bias) << mantissa) + rounded - (1 << mantissa)
    if embed_dtype == "fp8_e4m3":
        encoded = np.minimum(encoded, 0x7e)
    result[normal] = encoded.astype(np.uint8)
    return (result | sign).tobytes()

def _vllm_distribution():
    distribution = metadata.distribution("vllm")
    if distribution.version != "0.29.0":
        raise RuntimeError("FP8 wire requires the pinned vLLM distribution")
    return distribution


def _native_torch_distribution():
    # The active Torch metadata finder describes compat. Read only physical
    # distributions next to the already matched vLLM installation instead.
    root = Path(_vllm_distribution().locate_file("")).resolve(strict=True)
    matches = [dist for dist in metadata.distributions(path=[str(root)])
               if dist.metadata.get("Name", "").lower().replace("_", "-") == "torch"]
    if len(matches) != 1:
        raise RuntimeError("FP8 wire requires one physical Native Torch reference wheel")
    distribution = matches[0]
    if Path(distribution.locate_file("")).resolve(strict=True) != root:
        raise RuntimeError("FP8 wire Native reference owner changed")
    return distribution


def verify_reference():
    """Validate the real reference package without importing Native Torch."""
    distribution = _native_torch_distribution()
    if distribution.version != _NATIVE_DISTRIBUTION_VERSION:
        raise RuntimeError("FP8 wire requires the exact reviewed Native distribution")
    root = Path(distribution.locate_file("")).resolve(strict=True)
    rows = list(csv.reader(io.StringIO(distribution.read_text("RECORD") or "")))
    if len({row[0] for row in rows}) != len(rows):
        raise RuntimeError("FP8 wire reference RECORD has duplicate entries")
    record = {row[0]: row[1:] for row in rows}
    for relative, digest in REFERENCE_FILES.items():
        path = Path(distribution.locate_file(relative)).resolve(strict=True)
        if not path.is_relative_to(root):
            raise RuntimeError("FP8 wire reference file owner changed")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("FP8 wire reference file changed: " + relative)
        encoded = "sha256=" + base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=").decode()
        if record.get(relative) != [encoded, str(len(data))]:
            raise RuntimeError("FP8 wire reference RECORD mismatch: " + relative)
    version_file = Path(distribution.locate_file("torch/version.py")).read_text()
    version = next((ast.literal_eval(node.value)
                    for node in ast.parse(version_file).body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "__version__"
                            for target in node.targets)), None)
    if version != _NATIVE_BUILD_VERSION:
        raise RuntimeError("FP8 wire Native build version changed")
    return {"native_distribution_version": distribution.version,
            "native_build_version": version, "reference_root": str(root),
            "reference_files_checked": len(REFERENCE_FILES)}


def selected():
    import jittor as jt
    capability = jt.capability.accelerator("cuda")
    return capability.enabled and capability.evidence.get("build_backend") == "cuda"


def _cpu_tensor_wire_bytes(tensor, embed_dtype, endianness):
    """Encode genuine inference CPU staging; also exercised by CPU controls."""
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    assert isinstance(tensor, torch.Tensor)
    assert embed_dtype in ("fp8_e4m3", "fp8_e5m2")
    assert endianness in ("native", "big", "little")
    if namespace_owner(torch) is not jt or not isinstance(tensor, jt.Var):
        raise RuntimeError("FP8 wire Tensor/frontend owner changed")
    if str(tensor.device) != "cpu" or tensor.requires_grad:
        raise RuntimeError("FP8 wire requires original inference CPU staging")
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("FP8 wire CPU staging requires FP32, FP16 or BF16")
    verify_reference()
    import numpy as np
    actual = tensor.contiguous().reshape(-1)
    if tensor.dtype == torch.float32:
        values = actual.numpy()
    else:
        # Read the original CPU representation. A generic FP16->FP32 cast
        # may canonicalize negative NaNs before the wire encoder sees them.
        raw = actual.view(torch.uint16).numpy()
        if tensor.dtype == torch.float16:
            values = raw.view(np.float16).astype(np.float32)
        else:
            values = (raw.astype(np.uint32) << 16).view(np.float32)
    if actual.location() != "cpu":
        raise RuntimeError("FP8 wire input was not materialized on CPU")
    # FP8 is one byte per element; all three endianness requests coincide.
    return fp8_wire_bytes(values, embed_dtype)


def patch_fp8_wire(module):
    if not selected():
        return False
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    from jittor.compat.transaction import set_attr
    if namespace_owner(torch) is not jt:
        raise RuntimeError("FP8 wire requires Jittor-owned Torch")
    original = module.tensor2binary
    owner = getattr(module, _MARKER, None)
    if owner is not None and owner is original:
        return False
    if owner is not None:
        raise RuntimeError("FP8 wire patch owner changed")
    path = Path(_vllm_distribution().locate_file("vllm/utils/serial_utils.py")).resolve(strict=True)
    if (module.__name__ != TARGET_MODULE or sys.modules.get(TARGET_MODULE) is not module
            or Path(inspect.getfile(module)).resolve(strict=True) != path):
        raise RuntimeError("FP8 wire module owner changed")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("FP8 wire original source changed")
    if (tuple(inspect.signature(original).parameters) != ("tensor", "embed_dtype", "endianness")
            or original.__module__ != TARGET_MODULE
            or original.__globals__ is not module.__dict__
            or Path(original.__code__.co_filename).resolve(strict=True) != path
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != _FUNCTION_SHA256):
        raise RuntimeError("FP8 wire function source/signature/owner changed")

    @wraps(original)
    def tensor2binary(tensor, embed_dtype, endianness):
        if not selected() or embed_dtype not in ("fp8_e4m3", "fp8_e5m2"):
            return original(tensor, embed_dtype, endianness)
        if (not isinstance(tensor, torch.Tensor)
                or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            return original(tensor, embed_dtype, endianness)
        return _cpu_tensor_wire_bytes(tensor, embed_dtype, endianness)

    set_attr(module, "tensor2binary", tensor2binary)
    set_attr(module, _MARKER, tensor2binary)
    return True


PATCHES = {TARGET_MODULE: patch_fp8_wire}

"""FP8 *wire bytes* for original pooling HTTP, not FP8 Tensor support.

Inference outputs are already staged on CPU by vLLM. Convert their actual
float32 values to the pinned Native Torch 2.13 CPU wire format using IEEE
round-to-nearest-even. No FP8 Tensor/dtype/provider or numerical kernel is
created, no model calculation is replaced, and the default encoder remains
responsible for every other wire dtype.
"""
from functools import wraps
import hashlib
from importlib import metadata
import inspect
from pathlib import Path
import sys

from .acl_pooling_serialization import selected

TARGET_MODULE = "vllm.utils.serial_utils"
SOURCE_SHA256 = "f41af4faeb71229109a1909b9ef4f6f24e6e9d2f30e3e8cd83b741f60546043e"
TORCH_VERSION = "2.13.0+cpu"
REFERENCE_HEADERS = {
    "torch/include/torch/headeronly/util/Float8_e4m3fn.h": "7570fe37c23b679eaa20eec895e20fa81fc482946d18a6bcd55e7fce450908b7",
    "torch/include/torch/headeronly/util/Float8_e5m2.h": "602101d6f81fe6b478daa61073a5685f3e3ac1e701b657c697945b5d246b05e3"
}
_MARKER = "_jittor_pooling_fp8_wire"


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


def _native_torch_distribution():
    """Read the physical reference wheel, not the active Torch facade."""
    import sysconfig
    roots = {str(Path(sysconfig.get_path(kind)).resolve(strict=True))
             for kind in ("purelib", "platlib")}
    # The public shim metadata finder correctly answers default queries with
    # compat's version. An explicit standard-site scan describes the separately
    # installed Native Torch reference without importing or changing it.
    matches = [dist for dist in metadata.distributions(path=sorted(roots))
               if dist.metadata.get("Name", "").lower().replace("_", "-") == "torch"]
    if len(matches) != 1:
        raise RuntimeError("FP8 wire requires one physical Native Torch reference wheel")
    return matches[0]


def verify_reference():
    import base64
    import csv
    import io
    distribution = _native_torch_distribution()
    if distribution.version != TORCH_VERSION:
        raise RuntimeError("FP8 wire encoding requires the exact reviewed Torch distribution")
    record = {row[0]: row[1:] for row in csv.reader(io.StringIO(
        distribution.read_text("RECORD") or ""))}
    for relative, digest in REFERENCE_HEADERS.items():
        path = Path(distribution.locate_file(relative)).resolve(strict=True)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("FP8 wire reference header changed: " + relative)
        encoded = "sha256=" + base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=").decode()
        if record.get(relative) != [encoded, str(len(data))]:
            raise RuntimeError("FP8 wire reference header RECORD mismatch: " + relative)
    return {"native_version": distribution.version,
            "reference_root": str(Path(distribution.locate_file("")).resolve()),
            "logical_frontend_version": metadata.version("torch"),
            "reference_headers_checked": len(REFERENCE_HEADERS)}


def patch_fp8_wire(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    from jittor.compat.transaction import set_attr
    from .acl_single_rank import _verify_function
    from .version_contract import cpu_variant_selected
    if namespace_owner(torch) is not jt:
        raise RuntimeError("FP8 wire requires Jittor-owned Torch")
    if cpu_variant_selected() and jt.compiler.build_config.backend != "cpu":
        raise RuntimeError("CPU FP8 wire requires the actual CPU Core")
    verify_reference()
    path = Path(metadata.distribution("vllm").locate_file(
        "vllm/utils/serial_utils.py")).resolve(strict=True)
    if (module.__name__ != TARGET_MODULE or sys.modules.get(TARGET_MODULE) is not module
            or Path(inspect.getfile(module)).resolve(strict=True) != path):
        raise RuntimeError("FP8 wire module owner changed")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("FP8 wire original source changed")
    original = module.tensor2binary
    _verify_function(module, "tensor2binary", source, path, fn=original)

    @wraps(original)
    def tensor2binary(tensor, embed_dtype, endianness):
        if not selected() or embed_dtype not in ("fp8_e4m3", "fp8_e5m2"):
            return original(tensor, embed_dtype, endianness)
        if endianness not in module.ENDIANNESS:
            raise ValueError("Unsupported wire byte order")
        if (namespace_owner(torch) is not jt or not isinstance(tensor, torch.Tensor)
                or not isinstance(tensor, jt.Var)):
            raise RuntimeError("FP8 wire Tensor/frontend owner changed")
        if str(tensor.device) != "cpu" or tensor.requires_grad:
            raise RuntimeError("FP8 wire requires original inference CPU staging")
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return original(tensor, embed_dtype, endianness)
        actual = tensor.to(torch.float32).flatten().contiguous()
        values = actual.numpy()
        if actual.location() != "cpu":
            raise RuntimeError("FP8 wire input was not materialized on CPU")
        # Every FP8 element is one byte, so the three byte orders coincide.
        return fp8_wire_bytes(values, embed_dtype)

    set_attr(module, "tensor2binary", tensor2binary)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET_MODULE: patch_fp8_wire}

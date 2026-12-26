"""Owned vLLM pooling bytes metadata: serialize native shape containers.

Only the metadata shape representation changes; the original encoder produces
every byte. Native Torch.Size is JSON serializable, native Jittor NanoVector
is not. CPU Host and explicit ACL pooling profiles are scoped independently;
CUDA and foreign Torch owners retain the original implementation.
"""
from functools import wraps
import hashlib
from importlib import metadata
import inspect
import math
import operator
from pathlib import Path
import sys

from .version_contract import cpu_variant_selected

TARGET_MODULE = "vllm.entrypoints.pooling.utils"
SOURCE_SHA256 = "2f4b8a8600b7d0f3aee28a7a5f76fa63f6f6938630b7d49f7b69682df0b276b3"
_MARKER = "_jittor_pooling_bytes_shape"


def selected():
    from . import acl_pooling_engine
    return cpu_variant_selected() or acl_pooling_engine.selected()


def serializable_metadata(body, items, outputs, embed_dtype, endianness, dtype_info):
    """Validate the original byte spans and replace only shape containers."""
    if len(body) != len(items) or len(items) != len(outputs):
        raise RuntimeError("Pooling byte metadata/output count changed")
    converted, offset = [], 0
    for index, (chunk, item, output) in enumerate(zip(body, items, outputs)):
        shape = tuple(operator.index(value) for value in output.outputs.data.shape)
        if any(value < 0 for value in shape):
            raise RuntimeError("Pooling output has a negative dimension")
        size = math.prod(shape) * dtype_info.nbytes
        if (not isinstance(chunk, bytes) or len(chunk) != size
                or set(item) != {"index", "embed_dtype", "endianness", "start", "end", "shape"}
                or item["index"] != index or item["embed_dtype"] != embed_dtype
                or item["endianness"] != endianness
                or item["start"] != offset or item["end"] != offset + size
                or tuple(item["shape"]) != shape):
            raise RuntimeError("Pooling byte metadata does not match its actual Tensor")
        converted.append(dict(item, shape=shape))
        offset += size
    return body, converted


def patch_pooling_bytes(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    from jittor.compat.transaction import set_attr
    from .acl_single_rank import _verify_function
    if namespace_owner(torch) is not jt:
        raise RuntimeError("Pooling bytes require the active Jittor-owned frontend")
    if cpu_variant_selected() and jt.compiler.build_config.backend != "cpu":
        raise RuntimeError("CPU pooling bytes require the actual CPU Core")
    path = Path(metadata.distribution("vllm").locate_file(
        "vllm/entrypoints/pooling/utils.py")).resolve(strict=True)
    if (module.__name__ != TARGET_MODULE or sys.modules.get(TARGET_MODULE) is not module
            or Path(inspect.getfile(module)).resolve(strict=True) != path):
        raise RuntimeError("Pooling bytes module owner changed")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Pooling bytes original source changed")
    original = module.encode_pooling_bytes
    _verify_function(module, "encode_pooling_bytes", source, path, fn=original)

    @wraps(original)
    def encode_pooling_bytes(pooling_outputs, embed_dtype, endianness):
        body, items = original(pooling_outputs, embed_dtype, endianness)
        if not selected():
            return body, items
        if namespace_owner(torch) is not jt or any(
                not isinstance(output.outputs.data, jt.Var) for output in pooling_outputs):
            raise RuntimeError("Pooling bytes Tensor/frontend owner changed")
        return serializable_metadata(body, items, pooling_outputs, embed_dtype,
                                     endianness, module.EMBED_DTYPES[embed_dtype])

    set_attr(module, "encode_pooling_bytes", encode_pooling_bytes)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET_MODULE: patch_pooling_bytes}

"""Scalar pooling/audio metadata bytes at the pinned vLLM Msgpack boundary."""
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

from ._guards import dtype_name, native_cuda, require_source_contract

_MARKER = "_jittor_fp32_scalar_tensor_data"
_SOURCE_SHA256 = "c6c99f5f5e8198633f7e1acbe0e6ca6de0eac7e8d715491716b428f8630d92bf"


def _native_cuda():
    return native_cuda(jt)


def patch_msgpack_scalar_data(module):
    if getattr(module, _MARKER, False):
        return False
    original = module.tensor_data
    require_source_contract(
        original, ("tensor",), _SOURCE_SHA256, "vLLM tensor_data",
        inspect_module=inspect,
    )

    def tensor_data(tensor):
        # Only observed CPU FP32 pooling results and INT64 audio length scalars.
        # Keep the encoder's original object (and its shape/OOB consumer) intact.
        # A one-element view supplies Native flatten's byte-export shape without
        # changing Framework's global Tensor methods or the wire shape metadata.
        if (_native_cuda() and isinstance(tensor, jt.Var) and tensor.is_cpu
                and tuple(tensor.shape) == ()
                and dtype_name(tensor) in ("float32", "int64")):
            return original(tensor.reshape(1))
        return original(tensor)

    set_attr(module, "tensor_data", tensor_data)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {"vllm.v1.serial_utils": patch_msgpack_scalar_data}

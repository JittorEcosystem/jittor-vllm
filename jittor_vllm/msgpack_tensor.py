"""Keep genuine vLLM Msgpack Tensor bytes, normalize only native shape metadata."""
from functools import wraps
import hashlib
from importlib import metadata
import inspect
import operator
from pathlib import Path
import sys
from types import CodeType

from .version_contract import acl_variant_selected, cpu_variant_selected

TARGET = "vllm.v1.serial_utils"
SOURCE_SHA256 = "d75c17a098231b2398cbdb7da6f9983e5b9229c0ba138b2874934d45fafd1f28"
TENSOR_DATA_SOURCE_SHA256 = "4093f1c040a5f3def599bb044b72109301b970f70a5e5b622fd03a450a11e36a"
_MARKER = "_jittor_msgpack_tensor_shape"


def selected():
    return cpu_variant_selected() or acl_variant_selected()


def normalize_shape(encoded, native_shape):
    if not isinstance(encoded, tuple) or len(encoded) != 3:
        raise RuntimeError("Original Msgpack Tensor metadata layout changed")
    dtype, shape, data = encoded
    actual = tuple(operator.index(x) for x in native_shape)
    if (not isinstance(dtype, str) or any(x < 0 for x in actual)
            or tuple(operator.index(x) for x in shape) != actual):
        raise RuntimeError("Msgpack shape metadata disagrees with native Tensor")
    # Keep the exact original inline Ext, external-buffer index or OOB dict.
    return dtype, actual, data


def patch_msgpack(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    from .version_contract import supported_version_pair
    from jittor.compat.transaction import set_attr
    vllm = sys.modules.get("vllm")
    backend = "cpu" if cpu_variant_selected() else "acl"
    if (namespace_owner(torch) is not jt or vllm is None
            or not supported_version_pair(metadata.version("vllm"), vllm.__version__,
                acl_mode=acl_variant_selected(), cpu_mode=cpu_variant_selected())
            or jt.compiler.build_config.backend != backend
            or not jt.compiler.core_build_is_current()):
        raise RuntimeError("Msgpack Tensor frontend/Core/version ownership changed")
    path = Path(metadata.distribution("vllm").locate_file("vllm/v1/serial_utils.py")).resolve(strict=True)
    if (module.__name__ != TARGET or sys.modules.get(TARGET) is not module
            or Path(inspect.getfile(module)).resolve(strict=True) != path):
        raise RuntimeError("Msgpack source module owner changed")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Msgpack source SHA changed")
    owner = module.MsgpackEncoder
    original = owner._encode_tensor
    compiled = compile(source, str(path), "exec", dont_inherit=True,
                       optimize=sys.flags.optimize)
    cls = next(x for x in compiled.co_consts
               if isinstance(x, CodeType) and x.co_name == "MsgpackEncoder")
    expected = next(x for x in cls.co_consts
                    if isinstance(x, CodeType) and x.co_name == "_encode_tensor")
    if original.__code__ != expected or original.__globals__ is not vars(module):
        raise RuntimeError("Msgpack Tensor encoder loaded callable changed")
    shape_descriptor = inspect.getattr_static(jt.Var, "shape")
    from vllm.v1 import utils as tensor_utils
    from .acl_single_rank import _verify_function
    helper_path = Path(metadata.distribution("vllm").locate_file("vllm/v1/utils.py")).resolve(strict=True)
    helper_source = helper_path.read_bytes()
    if (hashlib.sha256(helper_source).hexdigest() != TENSOR_DATA_SOURCE_SHA256
            or Path(inspect.getfile(tensor_utils)).resolve(strict=True) != helper_path
            or module.tensor_data is not tensor_utils.tensor_data):
        raise RuntimeError("Msgpack original tensor-data helper source/alias changed")
    _verify_function(tensor_utils, "tensor_data", helper_source, helper_path)
    original_data = module.tensor_data

    @wraps(original_data)
    def tensor_data(obj):
        if not selected():
            return original_data(obj)
        if not isinstance(obj, torch.Tensor) or not isinstance(obj, jt.Var):
            raise TypeError("Msgpack raw data requires a frontend-owned Tensor")
        # Native flatten maps a scalar to a one-element view. Express that
        # exact view locally for vLLM's helper; do not change global flatten
        # semantics or the Tensor offered to the original OOB consumer.
        if not tuple(shape_descriptor.__get__(obj, jt.Var)):
            return original_data(obj.view(1))
        return original_data(obj)

    @wraps(original)
    def encode(self, obj):
        if not selected():
            return original(self, obj)
        if (namespace_owner(torch) is not jt or not isinstance(obj, torch.Tensor)
                or not isinstance(obj, jt.Var)):
            raise TypeError("Msgpack requires the actual frontend-owned Tensor")
        actual = tuple(operator.index(x) for x in shape_descriptor.__get__(obj, jt.Var))
        if tuple(operator.index(x) for x in obj.shape) != actual:
            raise RuntimeError("Msgpack shape getter disagrees with native Tensor")
        result = original(self, obj)
        if result[0] != str(obj.dtype).removeprefix("torch."):
            raise RuntimeError("Msgpack Tensor dtype metadata changed")
        return normalize_shape(result, actual)

    set_attr(module, "tensor_data", tensor_data)
    set_attr(owner, "_encode_tensor", encode)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET: patch_msgpack}

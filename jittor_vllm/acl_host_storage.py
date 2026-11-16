"""vLLM CPU metadata views through the public native Var.data contract.

The independent Torch Tensor shadows .data with Tensor semantics; the native
base descriptor remains public and owns an exact-allocation DataView lease.
No saved installation descriptor, raw pointer wrapper or framework mutation.
"""
import hashlib
import inspect
from importlib import metadata
from pathlib import Path
from types import GetSetDescriptorType

from .version_contract import acl_variant_selected

SOURCE_GUARDS = {
    "src/core/var_holder.cc": "233f8b3ca16b05bf51a64ba71c2fddab5d9e16cb46fb61e5660a2a200073ce08",
    "src/core/var_holder.h": "02387951801e1b027ce4f9e54cc3b37c7d31c9bdd3c53df3b7c43fb29c5a2a97",
    "src/bindings/pyjt/py_converter.h": "ab4de908dd80cc9fa6ccb5abc60e6bc7507601e424a2006356f3c690fbbe16df",
}


def _verify_core_sources(jt):
    if (metadata.version("jittor") != "2.0.2"
            or metadata.version("jittor-compat") != "2.0.2"):
        raise RuntimeError("ACL host views require the pinned framework versions")
    root = Path(inspect.getfile(jt)).resolve(strict=True).parent
    for relative, expected in SOURCE_GUARDS.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("ACL native DataView source changed: " + relative)
    if (not jt.compiler.has_acl or jt.compiler.build_config.backend != "acl"
            or not jt.compiler.core_build_is_current()):
        raise RuntimeError("ACL host views require a current ACL Core")


def _public_descriptor(jt, torch, tensor):
    from jittor.compat.torch import namespace_owner
    if (namespace_owner(torch) is not jt or jt.Var is torch.Tensor
            or type(tensor) is not torch.Tensor or not isinstance(tensor, jt.Var)
            or jt.Var is not getattr(jt.core, "Var", None)):
        raise RuntimeError("ACL host views require independent native/Torch Tensor owners")
    descriptor = inspect.getattr_static(jt.Var, "data", None)
    if (not isinstance(descriptor, GetSetDescriptorType)
            or descriptor.__objclass__ is not jt.Var or descriptor.__name__ != "data"):
        raise RuntimeError("Native public Var.data is not the Core descriptor")
    _verify_core_sources(jt)
    return descriptor


def _require_host(tensor):
    if tensor.placement_backend != 0 or str(tensor.device) != "cpu":
        raise RuntimeError("Shared host views require explicit CPU placement")
    tensor.sync()
    if tensor.placement_backend != 0 or tensor.location() != "cpu":
        raise RuntimeError("Shared host views require actual CPU residency")


def host_array(tensor):
    """Return the native allocation-owning writable ndarray, never a snapshot."""
    if not acl_variant_selected():
        raise RuntimeError("ACL host views require explicit ACL selection")
    import jittor as jt
    import torch
    import numpy as np
    descriptor = _public_descriptor(jt, torch, tensor)
    # Native data may migrate a device Var to CPU. Refuse that possibility:
    # these buffers are explicit host metadata, not an implicit D2H fallback.
    _require_host(tensor)
    pointer = tensor.data_ptr()
    view = descriptor.__get__(tensor, jt.Var)
    _require_host(tensor)
    if (type(view) is not np.ndarray or not view.flags.writeable
            or view.flags.owndata or view.base is None
            or tuple(view.shape) != tuple(tensor.shape)
            or view.dtype.name != str(tensor.dtype).removeprefix("torch.")
            or tuple(view.strides) != tuple(int(s) * view.dtype.itemsize for s in tensor.stride())
            or view.__array_interface__["data"][0] != pointer
            or tensor.data_ptr() != pointer):
        raise RuntimeError("Native DataView did not attest matching writable shared storage")
    return view

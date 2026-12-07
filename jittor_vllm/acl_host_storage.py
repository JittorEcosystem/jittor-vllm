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
    "src/core/var_holder.cc": "cd7882c87308e704c7ca25593a1126da417d5502c0a60ad126b06611d6447cbb",
    "src/core/var_holder.h": "b56ab4e18b710e36d2324071531c3ca814708a113b82fd0f534655a81be00df0",
    "src/bindings/pyjt/py_converter.h": "ca8b0399334ce369ede120417d56cbb69fae74a3a8fb3b5c22b5422c0d469fd1",
}
PRIVATE_SOURCE_GUARDS = {
    "src/core/var_holder.cc": "db401db60de0f9b0313468c9a24c3074a12053078b706df8a56c8f36fd489360",
    "src/core/var_holder.h": "dc5821c61a18e183b86a6fc6384e3ec126d4fb71f001f064f7ff9c0f3b4a32ac",
    "src/bindings/pyjt/py_converter.h": "ca8b0399334ce369ede120417d56cbb69fae74a3a8fb3b5c22b5422c0d469fd1",
}


META_SOURCE_GUARDS = {'src/core/var_holder.cc': 'c559ec7a152fc45377b53c323ab1efa4bdba9697f7c7c03e47c1783913b999d4',
 'src/core/var_holder.h': 'c8124e21c01bddfc08f34a5b70f3a7d6e5c610819b5f60e5a27d94df0ba4f919',
 'src/bindings/pyjt/py_converter.h': '33cbb45d65c56843120031d7fb1fb5b31c723d7988daf32fc46232551bf43193'}


def _verify_core_sources(jt):
    if (metadata.version("jittor") != "2.0.2"
            or metadata.version("jittor-compat") != "2.0.2"):
        raise RuntimeError("ACL host views require the pinned framework versions")
    root = Path(inspect.getfile(jt)).resolve(strict=True).parent
    from .acl_private_generator import selected
    from .acl_scope import meta_profile_selected
    if selected() or meta_profile_selected():
        from .acl_doctor import _private_provider_source
        sources = META_SOURCE_GUARDS if meta_profile_selected() else PRIVATE_SOURCE_GUARDS
        for relative, expected in sources.items():
            _private_provider_source(jt, relative, expected)
    else:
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

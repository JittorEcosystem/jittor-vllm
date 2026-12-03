"""Real writable CPU ndarray leases for the explicit CPU workers."""
import inspect
from types import GetSetDescriptorType

from . import cpu_pooling_metadata, cpu_generation


def host_array(tensor):
    if not (cpu_pooling_metadata.selected() or cpu_generation.selected()):
        raise RuntimeError("CPU host views require the explicit CPU worker profile")
    from .cpu_linear import frontend
    from .acl_doctor import _private_provider_source
    from .acl_host_storage import META_SOURCE_GUARDS, _require_host
    import numpy as np
    jt, torch = frontend()
    if (type(tensor) is not torch.Tensor or not isinstance(tensor, jt.Var)
            or jt.Var is torch.Tensor or jt.Var is not getattr(jt.core, "Var", None)):
        raise RuntimeError("CPU host views require independent native/Torch Tensor owners")
    descriptor = inspect.getattr_static(jt.Var, "data", None)
    if (not isinstance(descriptor, GetSetDescriptorType)
            or descriptor.__objclass__ is not jt.Var or descriptor.__name__ != "data"):
        raise RuntimeError("Native public Var.data is not the Core descriptor")
    for relative, digest in META_SOURCE_GUARDS.items():
        _private_provider_source(jt, relative, digest)
    _require_host(tensor)
    pointer = tensor.data_ptr()
    view = descriptor.__get__(tensor, jt.Var)
    _require_host(tensor)
    if (type(view) is not np.ndarray or not view.flags.writeable
            or view.flags.owndata or view.base is None
            or tuple(view.shape) != tuple(tensor.shape)
            or view.dtype.name != str(tensor.dtype).removeprefix("torch.")
            or tuple(view.strides) != tuple(int(s)*view.dtype.itemsize for s in tensor.stride())
            or view.__array_interface__["data"][0] != pointer
            or tensor.data_ptr() != pointer):
        raise RuntimeError("CPU DataView did not attest matching writable shared storage")
    return view

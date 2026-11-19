"""Source-bound ACL Tensor checks for the public runtime doctor only.

Read the public Tensor property through its pinned implementation; never
replace a getter, infer physical IDs, or install a Torch namespace attribute.
"""
import hashlib
from importlib import metadata
import inspect
from pathlib import Path
import sys
import types

DEVICE_GETTER_MODULE = "jittor.compat.torch.installers.tensor.method_api"
DEVICE_GETTER_SHA256 = "3c69a406c4dfdcb0262130a612d9dbe076741fe599f7b8875a27a5f2bd1b3f5e"


def _require_device_getter(jt, torch, tensor):
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("NPU doctor requires the Jittor-owned Torch namespace")
    # Doctor factories/results must be the actual frontend Tensor, not an
    # arbitrary Var subclass overriding placement or device properties.
    if type(tensor) is not torch.Tensor or not isinstance(tensor, jt.Var):
        raise RuntimeError("NPU doctor requires the exact frontend Tensor type")
    descriptor = inspect.getattr_static(type(tensor), "device", None)
    module = sys.modules.get(DEVICE_GETTER_MODULE)
    namespace = vars(module) if module is not None else {}
    getter = descriptor.fget if isinstance(descriptor, property) else None
    if (not isinstance(getter, types.FunctionType)
            or getter is not namespace.get("_device")
            or getter.__module__ != DEVICE_GETTER_MODULE
            or getter.__qualname__ != "_device"
            or getter.__globals__ is not namespace
            or getter.__defaults__ is not None or getter.__kwdefaults__ is not None
            or getter.__closure__ is not None):
        raise RuntimeError("NPU doctor device property is not the loaded compat getter")
    from .runtime import FRAMEWORK_VERSION
    distribution = metadata.distribution("jittor-compat")
    if distribution.version != FRAMEWORK_VERSION:
        raise RuntimeError("NPU doctor requires the pinned compat distribution")
    source = Path(distribution.locate_file(DEVICE_GETTER_MODULE.replace(".", "/") + ".py")).resolve(strict=True)
    if (not namespace.get("__file__")
            or Path(namespace["__file__"]).resolve(strict=True) != source
            or Path(getter.__code__.co_filename).resolve(strict=True) != source):
        raise RuntimeError("NPU doctor device getter source differs from installed compat")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEVICE_GETTER_SHA256:
        raise RuntimeError("NPU doctor compat device getter source SHA256 changed")
    # Compilation only: never execute/import the framework source. Comparing
    # code also rejects an in-memory replacement that borrows the right path.
    compiled = compile(raw, getter.__code__.co_filename, "exec", dont_inherit=True)
    originals = [code for code in compiled.co_consts
                 if isinstance(code, types.CodeType) and code.co_name == "_device"]
    if len(originals) != 1 or getter.__code__ != originals[0]:
        raise RuntimeError("NPU doctor loaded device getter code differs from source")


def checked_tensor(jt, torch, tensor, *, user_device):
    """Authenticate label provenance and actual ACL/user/physical placement."""
    if type(user_device) is not int or user_device < 0:
        raise ValueError("NPU doctor requires a nonnegative user ordinal")
    _require_device_getter(jt, torch, tensor)
    from .acl_platform import tensor_identity
    # This synchronizes and validates the actual current SDK mapping, admitted
    # physical allocation, device residency, ACL backend2 and user ordinal.
    identity = tensor_identity(tensor)
    if identity["user_device"] != user_device:
        raise RuntimeError("NPU doctor SDK current user differs from requested ordinal")
    label = tensor.device
    if (type(label) is not torch.device or label.type != "npu"
            or label.index != user_device or str(label) != "npu:%d" % user_device):
        raise RuntimeError("NPU doctor Tensor label disagrees with its ACL placement")
    return dict(identity, device=str(label), api_device="cuda:%d" % user_device,
                device_getter_sha256=DEVICE_GETTER_SHA256)

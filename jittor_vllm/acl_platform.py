"""ACL platform for bounded count/attention on the unmodified pinned Core.

``cuda`` is the existing Jittor Torch tensor API spelling, not NVIDIA hardware.
There is no NVML discovery, SM capability or synthetic memory fallback here.
"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import jittor as jt
import torch


def _require_acl():
    if not (jt.compiler.has_acl and jt.compiler.build_config.backend == "acl"):
        raise RuntimeError("Jittor ACL platform requires an actual ACL Core")
    if not jt.compiler.core_build_is_current():
        raise RuntimeError("ACL Core does not match its installed source/build identity")
    count = int(jt.core.backend_device_count("acl"))
    if count < 1:
        raise RuntimeError("ACL runtime has no devices")
    capability = jt.capability.accelerator("acl")
    if not capability.enabled or capability.evidence.get("build_backend") != "acl":
        raise RuntimeError("ACL capability does not attest the actual Core")
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("ACL platform requires the Jittor Torch frontend")
    return count


@lru_cache(maxsize=1)
def _runtime():
    # The launch contract supplies the actual CANN installation, not find_library.
    root = Path(os.environ["ASCEND_TOOLKIT_HOME"]).resolve(strict=True)
    library = (root / "lib64/libascendcl.so").resolve(strict=True)
    if not library.is_relative_to(root):
        raise RuntimeError("ACL runtime library escapes the selected CANN root")
    # Jittor's ACL configure has already loaded libascendcl. Refuse to create
    # another runtime instance or silently resolve a different library.
    lib = ctypes.CDLL(str(library), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    lib.aclrtGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    lib.aclrtGetDevice.restype = ctypes.c_int
    lib.aclrtGetCurrentContext.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.aclrtGetCurrentContext.restype = ctypes.c_int
    lib.aclrtGetMemInfo.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),
                                  ctypes.POINTER(ctypes.c_size_t)]
    lib.aclrtGetMemInfo.restype = ctypes.c_int
    lib.aclrtGetSocName.argtypes = []
    lib.aclrtGetSocName.restype = ctypes.c_char_p
    lib.aclGetDeviceCapability.argtypes = [ctypes.c_uint32, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_int64)]
    lib.aclGetDeviceCapability.restype = ctypes.c_int
    for name in ("aclrtGetLogicDevIdByUserDevId", "aclrtGetUserDevIdByLogicDevId",
                 "aclrtGetPhyDevIdByLogicDevId", "aclrtGetLogicDevIdByPhyDevId"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        fn.restype = ctypes.c_int
    return lib


def device_identity(user_device=None):
    """Return explicit SDK ID domains; calls neither initialize nor switch device."""
    _require_acl()
    current = int(jt.core.current_device())
    requested = current if user_device is None else user_device
    if type(requested) is not int or requested != current:
        raise ValueError("ACL identity query must target the current user device")
    lib = _runtime()
    sdk_user = ctypes.c_int32(-1)
    code = lib.aclrtGetDevice(ctypes.byref(sdk_user))
    if code != 0 or sdk_user.value != current:
        raise RuntimeError("Jittor/CANN current user device mismatch: %s" % code)
    def translate(name, value):
        out = ctypes.c_int32(-1)
        error = getattr(lib, name)(value, ctypes.byref(out))
        if error != 0 or out.value < 0:
            raise RuntimeError("%s failed: %s" % (name, error))
        return out.value
    logical = translate("aclrtGetLogicDevIdByUserDevId", current)
    # CANN's legacy *PhyDevIdByLogicDevId name is misleading: its input is
    # actually a USER ID, and *LogicDevIdByPhyDevId returns a USER ID. Feeding
    # the unmasked logical ID back through the first API applies visibility
    # translation twice (e.g. user0 -> logical3 -> invalid user3).
    # Keep the true user<->logical pair separate from the user<->physical pair.
    physical = translate("aclrtGetPhyDevIdByLogicDevId", current)
    if (translate("aclrtGetUserDevIdByLogicDevId", logical) != current
            or translate("aclrtGetLogicDevIdByPhyDevId", physical) != current):
        raise RuntimeError("ACL device mapping inverse check failed")
    from .acl_worker import admitted_devices
    ids = admitted_devices()
    masked = bool(os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    if (masked and (current >= len(ids) or ids[current] != physical)
            or not masked and (current != physical or physical not in ids)):
        raise RuntimeError("Actual ACL device disagrees with the admitted mapping")
    return {"user_device": current, "logical_device": logical,
            "physical_device": physical, "runtime_masked": masked,
            "backend": "acl", "api_device_type": "cuda"}


def _current_memory(device=None):
    """Read the current ACL context; do not initialize or switch a context."""
    count = _require_acl()
    current = int(jt.core.current_device())
    if device is None:
        requested = current
    elif isinstance(device, int) and not isinstance(device, bool):
        requested = device
    else:
        parsed = torch.device(device)
        if parsed.type not in ("cuda", "npu"):
            raise ValueError("ACL memory query requires the logical accelerator")
        requested = current if parsed.index is None else parsed.index
    if not 0 <= requested < count or requested != current:
        raise ValueError("ACL memory query must target the current device")
    device_identity(current)
    # This is the vLLM platform's SDK query, not a Torch namespace override.
    # CANN is already loaded; neither context creation nor device switching is
    # permitted while observing the admitted current device.
    lib = _runtime()
    context = ctypes.c_void_p()
    error = lib.aclrtGetCurrentContext(ctypes.byref(context))
    if error != 0 or not context.value:
        raise RuntimeError("ACL memory query requires an existing context: %s" % error)
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    # aclrtMemAttr::ACL_HBM_MEM = 1 in the bound CANN 9.0.1 public header.
    error = lib.aclrtGetMemInfo(1, ctypes.byref(free), ctypes.byref(total))
    if error != 0:
        raise RuntimeError("aclrtGetMemInfo failed: %s" % error)
    if not 0 <= free.value <= total.value or total.value == 0:
        raise RuntimeError("Invalid ACL free/total memory")
    return free.value, total.value


def tensor_identity(tensor):
    """Check actual ACL residency before reading values for any benchmark."""
    if not isinstance(tensor, jt.Var):
        raise RuntimeError("ACL evidence requires an actual Jittor Var")
    tensor.sync()
    mapping = device_identity()
    if (tensor.location() != "device" or int(tensor.placement_backend) != 2
            or int(tensor.device_id) != mapping["user_device"]):
        raise RuntimeError("Tensor is not resident on the admitted ACL device")
    return dict(mapping, location="device", placement_backend=2,
                tensor_device_id=int(tensor.device_id))


# All helpers must exist before importing vLLM. Its package initialization can
# immediately call register_acl_platform and select our class. That class lives
# in a separate module so the selector never resolves an unfinished public alias.
from vllm.platforms.interface import Platform, PlatformEnum  # noqa: E402,F401
from ._acl_platform import AclPlatform  # noqa: E402,F401

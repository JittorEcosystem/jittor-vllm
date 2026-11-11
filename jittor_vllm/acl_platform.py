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
from vllm.platforms.interface import Platform, PlatformEnum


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



class AclPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "Ascend ACL"
    physical_backend = "acl"
    device_type = "cuda"  # Jittor's documented logical accelerator API.
    dispatch_key = "CUDA"
    dist_backend = "hccl"
    device_control_env_var = "ASCEND_RT_VISIBLE_DEVICES"
    simple_compile_backend = "eager"

    def is_cuda_alike(self):
        # API compatibility permits the existing eager worker, not CUDA kernels.
        return True

    @property
    def supported_dtypes(self):
        return [torch.bfloat16, torch.float32]

    @classmethod
    def device_count(cls):
        return _require_acl()

    @classmethod
    def logical_device_id_to_visible_device_id(cls, device_id):
        from .acl_worker import worker_device
        physical = worker_device(device_id)
        if physical >= _require_acl():
            raise RuntimeError('Admitted ACL physical device is unavailable')
        return physical

    @classmethod
    def device_id_to_physical_device_id(cls, device_id):
        from .acl_worker import admitted_devices, worker_device
        worker_device(device_id)  # validates local rank and visibility contract
        return admitted_devices()[device_id]

    @classmethod
    def set_device(cls, device):
        parsed = torch.device(device)
        if parsed.type != "cuda" or parsed.index is None:
            raise ValueError("ACL worker requires an explicit logical cuda index")
        from .acl_worker import validate_user_device
        validate_user_device(parsed.index)
        if not 0 <= parsed.index < _require_acl():
            raise ValueError("ACL device index is out of range")
        jt.core.set_device(parsed.index)
        device_identity(parsed.index)

    @classmethod
    def get_device_capability(cls, device_id=0):
        return None  # Ascend has no NVIDIA SM capability.

    @classmethod
    def num_compute_units(cls, device_id=None):
        # CANN 9.0.1 acl_base_rt.h: ACL_DEVICE_INFO_AI_CORE_NUM = 0.
        # vLLM calls this with the already mapped physical device index.
        _current_memory(device_id)
        device_id = device_identity(device_id)["physical_device"]
        count = ctypes.c_int64()
        error = _runtime().aclGetDeviceCapability(device_id, 0,
                                                  ctypes.byref(count))
        if error != 0 or count.value <= 0:
            raise RuntimeError("ACL AI Core count query failed: {} / {}".format(
                error, count.value))
        return count.value

    @classmethod
    def manual_seed_all(cls, seed):
        _require_acl()
        # Existing compat's native _set_seed64 owns CPU/accelerator callbacks.
        torch.manual_seed(seed)

    @classmethod
    def get_current_memory_usage(cls, device=None):
        _current_memory(device)
        return int(torch.cuda.memory_allocated(device))

    @classmethod
    def is_pin_memory_available(cls):
        return False

    @classmethod
    def get_device_name(cls, device_id=None):
        _current_memory(device_id)  # Validate the actual current context first.
        name = _runtime().aclrtGetSocName()
        if not name:
            raise RuntimeError("aclrtGetSocName returned no device model")
        return name.decode("ascii", errors="strict")

    @classmethod
    def get_device_total_memory(cls, device_id=None):
        return _current_memory(device_id)[1]

    @classmethod
    def check_if_supports_dtype(cls, dtype):
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("ACL operator candidate supports BF16 and float32 only")

    @classmethod
    def get_device_communicator_cls(cls):
        # The normal base uses torch.distributed -> native HCCL ProcessGroup.
        # CudaCommunicator would unconditionally construct PyNccl for TP>1.
        return "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase"

    @classmethod
    def use_custom_allreduce(cls):
        return False

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config,
                             num_heads=None):
        if getattr(selected_backend, "name", None) != "FLASH_ATTN":
            raise ValueError("ACL product requires explicit FLASH_ATTN adapter")
        return "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"

    @classmethod
    def check_and_update_config(cls, config):
        # Fail before model construction. Do not skip sampler warmup, replace
        # torch.Generator, or install a pseudo host view to make this pass.
        from .acl_scope import reject_model_benchmark
        reject_model_benchmark()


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

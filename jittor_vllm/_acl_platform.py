"""ACL platform class loaded after vLLM's platform interface is available.

Keep the class separate from the public helper module: vLLM can select a
platform while that module is still importing vLLM. Helpers are already defined
at that point, but the public AclPlatform alias cannot be published until the
selection has returned.
"""
import ctypes
from importlib import import_module

import jittor as jt
import torch
from vllm.platforms.interface import Platform, PlatformEnum

_acl = import_module(__package__ + ".acl_platform")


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
        from .trace_acl_engine import selected
        if selected():
            return [torch.float32]
        return [torch.bfloat16, torch.float32]

    @classmethod
    def device_count(cls):
        return _acl._require_acl()

    @classmethod
    def logical_device_id_to_visible_device_id(cls, device_id):
        from .acl_worker import worker_device
        physical = worker_device(device_id)
        if physical >= _acl._require_acl():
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
        if not 0 <= parsed.index < _acl._require_acl():
            raise ValueError("ACL device index is out of range")
        jt.core.set_device(parsed.index)
        _acl.device_identity(parsed.index)

    @classmethod
    def get_device_capability(cls, device_id=0):
        return None  # Ascend has no NVIDIA SM capability.

    @classmethod
    def num_compute_units(cls, device_id=None):
        # CANN 9.0.1 acl_base_rt.h: ACL_DEVICE_INFO_AI_CORE_NUM = 0.
        # vLLM passes self.device.index (a user ordinal). The capability API
        # also uses the visible user domain, not the certified physical ID.
        _acl._current_memory(device_id)
        device_id = _acl.device_identity(device_id)["user_device"]
        count = ctypes.c_int64()
        error = _acl._runtime().aclGetDeviceCapability(device_id, 0,
                                                  ctypes.byref(count))
        if error != 0 or count.value <= 0:
            raise RuntimeError("ACL AI Core count query failed: {} / {}".format(
                error, count.value))
        return count.value

    @classmethod
    def manual_seed_all(cls, seed):
        _acl._require_acl()
        # Existing compat's native _set_seed64 owns CPU/accelerator callbacks.
        torch.manual_seed(seed)

    @classmethod
    def get_current_memory_usage(cls, device=None):
        _acl._current_memory(device)
        return int(torch.cuda.memory_allocated(device))

    @classmethod
    def is_pin_memory_available(cls):
        return False

    @classmethod
    def get_device_name(cls, device_id=None):
        _acl._current_memory(device_id)  # Validate the actual current context first.
        name = _acl._runtime().aclrtGetSocName()
        if not name:
            raise RuntimeError("aclrtGetSocName returned no device model")
        return name.decode("ascii", errors="strict")

    @classmethod
    def get_device_total_memory(cls, device_id=None):
        return _acl._current_memory(device_id)[1]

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
        from . import trace_acl_engine
        if trace_acl_engine.selected():
            if getattr(selected_backend, "name", None) != "CUSTOM":
                raise ValueError("ACL V2 requires its registered CUSTOM attention provider")
            trace_acl_engine.install_attention()
            return trace_acl_engine.ATTENTION
        if getattr(selected_backend, "name", None) != "FLASH_ATTN":
            raise ValueError("ACL product requires explicit FLASH_ATTN adapter")
        return "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"

    @classmethod
    def apply_config_platform_defaults(cls, config):
        from . import acl_basic, acl_pooling_engine, trace_acl_engine
        if trace_acl_engine.selected():
            trace_acl_engine.apply_defaults(config)
            return
        if acl_pooling_engine.selected():
            acl_pooling_engine.apply_defaults(config)
            return
        if acl_basic.selected():
            acl_basic.apply_defaults(config)
            return
        return super().apply_config_platform_defaults(config)

    @classmethod
    def check_and_update_config(cls, config):
        import os
        from .acl_greedy import FLAG, require_config, verify_sources
        from . import acl_basic, acl_pooling_engine
        from . import trace_acl_engine
        if trace_acl_engine.selected():
            trace_acl_engine.require_config(config)
            return
        if acl_pooling_engine.selected():
            from importlib import metadata
            acl_pooling_engine.require_config(config)
            verify_sources(metadata.distribution("vllm").locate_file(""))
            acl_pooling_engine.verify_sources(metadata.distribution("vllm").locate_file(""))
            return
        if acl_basic.selected():
            from importlib import metadata
            acl_basic.require_config(config)
            verify_sources(metadata.distribution("vllm").locate_file(""))
            return
        if os.environ.get(FLAG) == "1":
            from importlib import metadata
            require_config(config)
            verify_sources(metadata.distribution("vllm").locate_file(""))
            return  # Original processed-mode warmup still executes unchanged.
        # Other configurations retain the existing explicit refusal.
        from .acl_scope import reject_model_benchmark
        reject_model_benchmark()

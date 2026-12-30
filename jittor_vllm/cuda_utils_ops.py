"""The vLLM CUDA utility operator used by batch-invariant initialization."""

import ctypes

from ._guards import register_library_fragment


_NAME = "get_max_shared_memory_per_block_device_attribute"
_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97  # CUDA driver API attribute.


def _check(status, operation):
    if status != 0:
        raise RuntimeError("CUDA driver %s failed with status %d" % (operation, status))


def _max_shared_memory_per_block(device):
    """Return the opt-in shared-memory limit for a visible CUDA ordinal."""
    if not isinstance(device, int) or device < 0:
        raise ValueError("CUDA device must be a nonnegative ordinal")
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuInit.restype = ctypes.c_int
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDeviceGet.restype = ctypes.c_int
    driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int),
                                            ctypes.c_int, ctypes.c_int]
    driver.cuDeviceGetAttribute.restype = ctypes.c_int
    _check(driver.cuInit(0), "cuInit")
    cuda_device = ctypes.c_int()
    _check(driver.cuDeviceGet(ctypes.byref(cuda_device), device), "cuDeviceGet")
    value = ctypes.c_int()
    _check(driver.cuDeviceGetAttribute(ctypes.byref(value),
                                       _MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                       cuda_device), "cuDeviceGetAttribute")
    if value.value <= 0:
        raise RuntimeError("CUDA opt-in shared-memory limit must be positive")
    return value.value


def register(torch_module):
    """Publish the vLLM-specific operator with the compatibility registry."""
    return register_library_fragment(
        torch_module,
        "_C_cuda_utils",
        ((_NAME, _NAME + "(int device) -> int", _max_shared_memory_per_block),),
        conflict_message="vLLM cannot replace an existing CUDA utility operator",
        owner_message="vLLM CUDA utility registration requires an owned registry",
    )

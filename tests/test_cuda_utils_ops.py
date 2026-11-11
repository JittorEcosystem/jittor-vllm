"""The batch-invariance CUDA attribute query matches the driver's ordinal."""

import ctypes
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jittor_vllm import cuda_utils_ops


def test_max_shared_memory_queries_optin_attribute_on_visible_device():
    calls = []

    def cu_init(flags):
        calls.append(("init", flags))
        return 0

    def cu_device_get(pointer, ordinal):
        calls.append(("device", ordinal))
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int)).contents.value = 11
        return 0

    def cu_attribute(pointer, attribute, device):
        calls.append(("attribute", attribute, device.value))
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int)).contents.value = 101376
        return 0

    driver = SimpleNamespace(cuInit=cu_init, cuDeviceGet=cu_device_get,
                             cuDeviceGetAttribute=cu_attribute)
    with patch.object(cuda_utils_ops.ctypes, "CDLL", return_value=driver):
        assert cuda_utils_ops._max_shared_memory_per_block(2) == 101376
    assert calls == [("init", 0), ("device", 2), ("attribute", 97, 11)]


def test_max_shared_memory_rejects_invalid_device_without_querying_driver():
    with pytest.raises(ValueError, match="nonnegative ordinal"):
        cuda_utils_ops._max_shared_memory_per_block(-1)

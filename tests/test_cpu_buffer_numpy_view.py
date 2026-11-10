"""Host contract for vLLM's current-allocation NumPy buffer getter."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jittor_vllm.buffers import patch_cpu_gpu_buffer


def test_getter_reacquires_the_public_view_and_respects_numpy_opt_in():
    class CpuGpuBuffer:
        def __init__(self):
            self.cpu = object()

    first, second = object(), object()
    with patch("jittor.compat.torch.numpy_interop.numpy_view",
               side_effect=[first, second]) as view:
        assert patch_cpu_gpu_buffer(SimpleNamespace(CpuGpuBuffer=CpuGpuBuffer))
        assert not patch_cpu_gpu_buffer(SimpleNamespace(CpuGpuBuffer=CpuGpuBuffer))
        buffer = CpuGpuBuffer()
        with pytest.raises(AttributeError, match="with_numpy=False"):
            _ = buffer.np
        buffer.np = object()
        assert buffer.np is first
        assert buffer.np is second
    assert view.call_count == 2
    assert all(call.args == (buffer.cpu,) for call in view.call_args_list)

"""Actual CPU DataView leases and original NumPy scheduler writes."""
import gc
import weakref
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from jittor_vllm.cpu_host_storage import host_array
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

pytestmark = pytest.mark.runtime


def test_original_batched_arange_writes_shared_buffer_and_publishes():
    buffer=CpuGpuBuffer(12,dtype=torch.int64,device=torch.device("cpu"),pin_memory=False)
    assert type(buffer.np) is np.ndarray and buffer.np.ctypes.data==buffer.cpu.data_ptr()
    # Exercise this original pure host algorithm, not a simulated engine.
    counts=GPUModelRunner._get_cumsum_and_arange(SimpleNamespace(arange_np=np.arange(12)),
                                               np.array([2,5,3]),buffer.np)
    np.testing.assert_array_equal(counts,[2,7,10])
    expected=[0,1,0,1,2,3,4,0,1,2]
    np.testing.assert_array_equal(buffer.cpu.numpy()[:10],expected)
    buffer.copy_to_gpu(10)
    np.testing.assert_array_equal(buffer.gpu.numpy()[:10],expected)
    buffer.np[:3]=[9,8,7];buffer.copy_to_gpu(3)
    np.testing.assert_array_equal(buffer.gpu.numpy()[:3],[9,8,7])


def test_view_keeps_holder_and_exact_allocation_after_rebind():
    value=torch.ones((2,3),dtype=torch.int32,device="cpu")
    array=host_array(value);holder=weakref.ref(value);oldptr=array.ctypes.data
    array[0,0]=4;assert value.tolist()[0][0]==4
    value.data=torch.full((2,3),8,dtype=torch.int32,device="cpu")
    current=host_array(value)
    assert current.ctypes.data!=oldptr
    del value;gc.collect();assert holder() is not None
    array[:]=3
    np.testing.assert_array_equal(current,np.full((2,3),8))
    np.testing.assert_array_equal(array,np.full((2,3),3))


def test_noncontiguous_cpu_view_retains_strides_and_writes():
    value=torch.zeros((3,4),dtype=torch.int32)
    sliced=value[:,1:3];array=host_array(sliced)
    assert array.strides==(16,4)
    array[:]=7
    np.testing.assert_array_equal(value.numpy(),[[0,7,7,0]]*3)


def test_meta_refused_before_data_access():
    with pytest.raises((RuntimeError,NotImplementedError)):
        host_array(torch.empty((2,),device="meta"))


def test_disabled_profile_refused(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_CPU_POOLING_ENGINE")
    with pytest.raises(RuntimeError,match="explicit pooling"):
        host_array(torch.zeros(2))

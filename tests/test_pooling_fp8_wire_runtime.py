"""Real CPU staging controls; CUDA selection/model evidence is separate."""
import numpy as np
import pytest
import torch
from jittor_vllm import pooling_fp8_wire as wire

pytestmark = pytest.mark.runtime


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("endianness", ["native", "big", "little"])
@pytest.mark.parametrize("fmt,expected", [
    ("fp8_e4m3", [0,128,56,184,48,64,126,254,127,255]),
    ("fp8_e5m2", [0,128,60,188,56,64,124,252,127,255]),
])
def test_real_cpu_staging_matches_native_wire_bits(dtype, endianness, fmt, expected):
    values = np.array([0.,-0.,1.,-1.,.5,2.,np.inf,-np.inf,np.nan,-np.nan],dtype=np.float32)
    if dtype == torch.float32:
        tensor = torch.from_numpy(values)
    elif dtype == torch.float16:
        raw = values.astype(np.float16).view(np.uint16)
        tensor = torch.from_numpy(raw.copy()).view(dtype)
    else:
        raw = (values.view(np.uint32) >> 16).astype(np.uint16)
        tensor = torch.from_numpy(raw.copy()).view(dtype)
    before = tensor.view(torch.uint32 if dtype == torch.float32 else torch.uint16).numpy().copy()
    pointer = tensor.data_ptr()
    assert wire._cpu_tensor_wire_bytes(tensor,fmt,endianness) == bytes(expected)
    assert tensor.data_ptr() == pointer and tensor.dtype == dtype
    np.testing.assert_array_equal(tensor.view(torch.uint32 if dtype == torch.float32 else torch.uint16).numpy(), before)


@pytest.mark.parametrize("dtype", [torch.float32,torch.float16,torch.bfloat16])
def test_real_cpu_noncontiguous_empty_and_scalar(dtype):
    tensor = torch.arange(32,dtype=torch.float32).reshape(4,8).to(dtype)[:,::2]
    before = tensor.to(torch.float32).numpy().copy()
    for fmt in ("fp8_e4m3","fp8_e5m2"):
        assert wire._cpu_tensor_wire_bytes(tensor,fmt,"native") == wire.fp8_wire_bytes(before,fmt)
        assert wire._cpu_tensor_wire_bytes(torch.empty((0,4),dtype=dtype),fmt,"little") == b""
        assert len(wire._cpu_tensor_wire_bytes(torch.tensor(1.,dtype=dtype),fmt,"big")) == 1
    np.testing.assert_array_equal(tensor.to(torch.float32).numpy(),before)


@pytest.mark.parametrize("case", ["format","endianness","dtype","requires_grad"])
def test_real_cpu_invalid_inputs_rejected(case):
    tensor = torch.tensor([1.],dtype=torch.float32)
    fmt,end = "fp8_e4m3","native"
    if case == "format": fmt="float32"
    if case == "endianness": end="invalid"
    if case == "dtype": tensor=tensor.to(torch.float64)
    if case == "requires_grad": tensor.requires_grad_(True)
    with pytest.raises((AssertionError,TypeError,RuntimeError)):
        wire._cpu_tensor_wire_bytes(tensor,fmt,end)

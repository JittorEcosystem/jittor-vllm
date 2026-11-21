"""Bit-exact row selection, sentinel zeroing and immediate CUDA visibility."""
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('width',[8,40,512])
def test_shuffle_rows_bits_backing_and_repeated_map(dtype,width):
    integer=torch.int32 if dtype==torch.float32 else torch.int16
    npint=np.int32 if dtype==torch.float32 else np.int16
    patterns=(np.array([0,0x80000000,1,0x7f800000,0xff800000,0x7fc12345,0xff812345,0x3f800000],np.uint32).view(np.int32)
              if dtype==torch.float32 else np.array([0,32768,1,31744,64512,32705,32767,65535,15360],np.uint16).view(np.int16))
    bits=np.resize(patterns,3*width).reshape(3,width)
    x=torch.tensor(bits,device='cuda',dtype=integer).view(dtype)
    mapping=np.array([-1,2,0,3,1,1,2147483647,-2147483648],np.int32)
    row_map=torch.tensor(mapping,device='cuda',dtype=torch.int32)
    backing=torch.full((10,width),2.,device='cuda',dtype=dtype)
    output=backing[1:9];before=backing.view(integer).cpu().numpy().copy()
    pointers=(x.data_ptr(),row_map.data_ptr(),backing.data_ptr(),output.data_ptr())
    for step in range(2):
        if step:
            mapping=np.array([2,1,-1,0,2,3,0,1],np.int32)
            row_map.copy_(torch.tensor(mapping,device='cuda',dtype=torch.int32))
        assert torch.ops._moe_C.shuffle_rows(x,row_map,output) is None
        checksum=int(output.view(integer).to(torch.int64).sum().item())
        expected=np.stack([bits[k] if 0<=k<3 else np.zeros(width,dtype=npint)for k in mapping])
        observed=backing.view(integer).cpu().numpy()
        np.testing.assert_array_equal(observed[1:9],expected)
        np.testing.assert_array_equal(observed[[0,9]],before[[0,9]])
        assert checksum==int(expected.astype(np.int64).sum())
        assert (x.data_ptr(),row_map.data_ptr(),backing.data_ptr(),output.data_ptr())==pointers
        np.testing.assert_array_equal(x.view(integer).cpu().numpy(),bits)
        np.testing.assert_array_equal(row_map.cpu().numpy(),mapping)
        # Exercise the actual public vLLM wrapper's newly allocated output too.
        result=ops.shuffle_rows(x,row_map)
        assert result.shape==(8,width) and result.dtype==dtype and result.is_contiguous()
        np.testing.assert_array_equal(result.view(integer).cpu().numpy(),expected)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('width',[1,37])
def test_native_width_restriction_is_retained(dtype,width):
    x=torch.zeros((3,width),dtype=dtype,device='cuda')
    row_map=torch.tensor([0,2],dtype=torch.int32,device='cuda')
    with pytest.raises(RuntimeError,match='num_cols must be divisible'):
        ops.shuffle_rows(x,row_map)

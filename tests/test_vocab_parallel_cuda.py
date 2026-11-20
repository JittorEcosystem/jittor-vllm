"""Same-input exact row mapping, output backing and untouched sources on CUDA."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('id_dtype',[torch.int32,torch.int64])
def test_base_added_padding_and_unowned_rows_preserve_all_bits(dtype,id_dtype):
    integer=torch.int32 if dtype==torch.float32 else torch.int16
    ndtype=np.int32 if dtype==torch.float32 else np.int16
    if dtype==torch.float32:
        patterns=np.array([0,0x80000000,1,0x7f800000,0xff800000,0x7fc00001,0x3f800000],np.uint32).view(np.int32)
    else:patterns=np.array([0,32768,1,31744,64512,32767,65535],np.uint16).view(np.int16)
    bits=np.resize(patterns,45).reshape(9,5)
    weight=torch.tensor(bits,device='cuda').view(dtype)
    large=(1<<31)+7 if id_dtype==torch.int64 else (1<<31)-1
    values=np.array([-1,9,10,12,13,100,101,102,large],np.int64)
    ids=torch.tensor(values,dtype=id_dtype,device='cuda')
    backing=torch.full((len(values)+2,5),2.,device='cuda',dtype=dtype)
    out=backing[1:-1];pointers=(backing.data_ptr(),out.data_ptr(),ids.data_ptr(),weight.data_ptr())
    expected=backing.view(integer).cpu().numpy().copy()
    for i,id in enumerate(values):
        row=id-10 if 10<=id<13 else id-100+5 if 100<=id<102 else None
        expected[i+1]=0 if row is None else bits[row]
    assert torch.ops._C.vocab_parallel_embedding(out,ids,weight,10,13,2,100,102)is None
    checksum=int(out.view(integer).to(torch.int64).sum().item())
    np.testing.assert_array_equal(backing.view(integer).cpu().numpy(),expected)
    assert checksum==int(expected[1:-1].astype(np.int64).sum())
    np.testing.assert_array_equal(weight.view(integer).cpu().numpy(),bits)
    np.testing.assert_array_equal(ids.cpu().numpy(),values)
    assert (backing.data_ptr(),out.data_ptr(),ids.data_ptr(),weight.data_ptr())==pointers
    assert out.dtype==weight.dtype==dtype and out.is_cuda


def test_empty_ids_has_no_output_write():
    ids=torch.empty((0,),dtype=torch.int64,device='cuda')
    weight=torch.ones((7,5),dtype=torch.float32,device='cuda')
    output=torch.empty((0,5),device='cuda');ptr=output.data_ptr()
    assert torch.ops._C.vocab_parallel_embedding(output,ids,weight,10,13,2,100,102)is None
    assert output.data_ptr()==ptr and output.shape==(0,5)

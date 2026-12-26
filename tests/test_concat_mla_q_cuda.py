"""Check exact values and repeated stores through offset CUDA backing views."""
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('tokens',[1,4])
def test_repeated_copy_preserves_bits_backing_and_padding(dtype,tokens):
    heads=4
    # Include NaNs (including payloads), infinities, signed zero and normals.
    patterns=np.array([0,32768,1,32769,31744,64512,32767,65535,32705,32640,65408,15360],np.uint16).view(np.int16)
    nbits=np.resize(patterns,tokens*heads*512).reshape(heads,tokens,512)
    pbits=np.resize(patterns[::-1],tokens*heads*192).reshape(tokens,heads,192)
    nope=torch.tensor(nbits,device='cuda').view(dtype).transpose(0,1)
    pe_base=torch.tensor(pbits,device='cuda').view(dtype)
    pe=pe_base.split([128,64],dim=-1)[1]
    backing=torch.full((tokens,12,592),2.,device='cuda',dtype=dtype)
    output=backing[:,1:9,8:584]
    original=backing.view(torch.int16).cpu().numpy().copy()
    expected=original.copy()
    pointers=(backing.data_ptr(),output.data_ptr(),nope.data_ptr(),pe.data_ptr())
    strides=output.stride()
    for step in range(2):
        if step:
            changed=np.resize(np.roll(patterns,3),tokens*heads*192).reshape(tokens,heads,192)
            pe_base.copy_(torch.tensor(changed,device='cuda').view(dtype))
        assert ops.concat_mla_q(nope,pe,output) is None
        # Consume the stored values on CUDA immediately, before a host snapshot.
        checksum=int(output[:,:heads].view(torch.int16).to(torch.int32).sum().item())
        expected[:,1:1+heads,8:520]=nbits.transpose(1,0,2)
        expected[:,1:1+heads,520:584]=(pbits if step==0 else changed)[:,:,128:]
        observed=backing.view(torch.int16).cpu().numpy()
        np.testing.assert_array_equal(observed,expected)
        assert checksum==int(expected[:,1:1+heads,8:584].astype(np.int64).sum())
        assert (backing.data_ptr(),output.data_ptr(),nope.data_ptr(),pe.data_ptr())==pointers
        assert output.stride()==strides
        np.testing.assert_array_equal(nope.view(torch.int16).cpu().numpy(),nbits.transpose(1,0,2))
        np.testing.assert_array_equal(pe_base.view(torch.int16).cpu().numpy(),pbits if step==0 else changed)

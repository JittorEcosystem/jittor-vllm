"""Verify the vLLM private cache stores persist in engine-owned CUDA backing."""
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('layout',['NHD','HND','separate'])
def test_two_writes_preserve_original_storage_and_untouched_slots(dtype,layout):
    shape=(2,2,128,256)
    if layout=='separate':
        kc=torch.full((2,128,2,128),-7.,dtype=dtype,device='cuda');vc=torch.full_like(kc,-7.)
        backing=None
    else:
        backing=(torch.full(shape,-7.,dtype=dtype,device='cuda') if layout=='HND'
                 else torch.full((2,128,2,256),-7.,dtype=dtype,device='cuda').permute(0,2,1,3))
        kc,vc=backing.transpose(1,2).split(128,dim=-1)
    ptrs=(kc.data_ptr(),vc.data_ptr());strides=(kc.stride(),vc.stride())
    base_ptr=backing.data_ptr() if backing is not None else None
    # Exactly representable values avoid changing the reference by rounding.
    source=((np.arange(768,dtype=np.float32)%37)-18).reshape(3,2,128)/8
    key=torch.tensor(source,dtype=dtype,device='cuda');value=torch.tensor(source+4,dtype=dtype,device='cuda')
    # Auto mode must not apply these non-unit quantization scales.
    scale=torch.full((),3.,device='cuda');expected_k=np.full((2,128,2,128),-7.,np.float32);expected_v=expected_k.copy()
    observed_sums=[]
    for slots in ([0,133,-1],[255,4,-1]):
        mapping=torch.tensor(slots,dtype=torch.int64,device='cuda')
        assert ops.reshape_and_cache_flash(key,value,kc,vc,mapping,'auto',scale,scale) is None
        # Read through the same engine-bound allocation, not just the split view.
        # GPU reduction also observes the immediately preceding write.
        observed_sums.append(float((backing if backing is not None else kc).float().sum().item()))
        for t,slot in enumerate(slots):
            if slot>=0:b,off=divmod(slot,128);expected_k[b,off]=source[t];expected_v[b,off]=source[t]+4
        if backing is not None:
            arr=backing.float().cpu().numpy().copy()
            np.testing.assert_array_equal(arr[:,:,:,:128].transpose(0,2,1,3),expected_k)
            np.testing.assert_array_equal(arr[:,:,:,128:].transpose(0,2,1,3),expected_v)
            assert backing.data_ptr()==base_ptr
        else:
            np.testing.assert_array_equal(kc.float().cpu().numpy(),expected_k)
            np.testing.assert_array_equal(vc.float().cpu().numpy(),expected_v)
        assert (kc.data_ptr(),vc.data_ptr())==ptrs
        assert (kc.stride(),vc.stride())==strides
    assert observed_sums[0]!=observed_sums[1]
    # Inputs/metadata remain caller-owned and unchanged.
    np.testing.assert_array_equal(key.float().cpu().numpy(),source)
    np.testing.assert_array_equal(value.float().cpu().numpy(),source+4)

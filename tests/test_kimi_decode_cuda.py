"""Kimi no-RoPE query/cache raw-bit and backing visibility CUDA checks."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


CASES=[(0,4,False,False),(1,1,False,False),(3,4,False,False),
       (5,3,True,False),(3,4,False,True),(4,2,True,True),(2,0,False,False),(1,3,True,True)]


@pytest.mark.parametrize('tokens,heads,strided,fp16',CASES)
def test_copy_and_cache_backing_bits(tokens,heads,strided,fp16):
    dtype=torch.float16 if fp16 else torch.bfloat16
    patterns=np.array([0,32768,1,32769,31744,64512,32767,65535,32705,32640,65408,15360],np.uint16).view(np.int16)
    qbits=np.resize(patterns,tokens*heads*512).reshape((heads,tokens,512)if strided else(tokens,heads,512))
    qn=torch.tensor(qbits,device='cuda').view(dtype)
    if strided:qn=qn.transpose(0,1)
    pwidth=80 if strided else 64;kwidth=80 if strided else 64
    pbits=np.resize(patterns[::-1],tokens*heads*pwidth).reshape(tokens,heads,pwidth)
    kbits=np.resize(patterns,tokens*kwidth).reshape(tokens,kwidth)
    pbase=torch.tensor(pbits,device='cuda').view(dtype);kbase=torch.tensor(kbits,device='cuda').view(dtype)
    qp=pbase[:,:,8:72]if strided else pbase;kp=kbase[:,8:72]if strided else kbase
    kvbits=np.resize(np.roll(patterns,2),tokens*512).reshape(tokens,512)
    kv=torch.tensor(kvbits,device='cuda').view(dtype)
    rawq=np.full(tokens*heads*576+16,13653,dtype=np.int16)
    qback=torch.tensor(rawq,device='cuda').view(dtype);out=qback[8:-8].view(tokens,heads,576)
    cache_shape=(2,9,584)if strided else(2,8,576)
    initial=np.resize(np.roll(patterns,4),np.prod(cache_shape)).reshape(cache_shape)
    cback=torch.tensor(initial,device='cuda').view(dtype);cache=cback[:,:8,:576]
    expected_cache=initial.copy();expected_q=rawq.copy()
    slots_np=np.arange(tokens,dtype=np.int64)*2
    if strided and tokens:slots_np[-1]=-1
    slots=torch.tensor(slots_np,device='cuda',dtype=torch.int64)
    ptrs=[x.data_ptr()for x in (qn,pbase,kbase,kv,qback,out,cback,cache,slots)]
    for step in range(2):
        if step:
            pbits=np.resize(np.roll(patterns,5),pbits.size).reshape(pbits.shape)
            kvbits=np.resize(np.roll(patterns,7),kvbits.size).reshape(kvbits.shape)
            pbase.copy_(torch.tensor(pbits,device='cuda').view(dtype));kv.copy_(torch.tensor(kvbits,device='cuda').view(dtype))
            slots_np=np.roll(slots_np,1).copy();slots.copy_(torch.tensor(slots_np,device='cuda'))
        assert torch.ops._C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(qn,qp,kv,kp,out,cache,slots,8)is None
        # Consume both outputs on CUDA immediately before reading full backing.
        qsum=int(out.view(torch.int16).to(torch.int32).sum().item())
        csum=int(cache.view(torch.int16).to(torch.int32).sum().item())
        logical_q=qbits.transpose(1,0,2)if strided else qbits
        logical_p=pbits[:,:,8:72]if strided else pbits
        logical_k=kbits[:,8:72]if strided else kbits
        joined=np.concatenate((logical_q,logical_p),axis=-1)
        expected_q[8:-8]=joined.reshape(-1)
        for t,slot in enumerate(slots_np):
            if slot>=0:
                expected_cache[slot//8,slot%8,:512]=kvbits[t]
                expected_cache[slot//8,slot%8,512:576]=logical_k[t]
        observed_q=qback.view(torch.int16).cpu().numpy();observed_c=cback.view(torch.int16).cpu().numpy()
        np.testing.assert_array_equal(observed_q,expected_q);np.testing.assert_array_equal(observed_c,expected_cache)
        assert qsum==int(joined.astype(np.int64).sum());assert csum==int(expected_cache[:,:8,:576].astype(np.int64).sum())
        assert ptrs==[x.data_ptr()for x in(qn,pbase,kbase,kv,qback,out,cback,cache,slots)]
        np.testing.assert_array_equal(qn.view(torch.int16).cpu().numpy(),logical_q)
        np.testing.assert_array_equal(kbase.view(torch.int16).cpu().numpy(),kbits)
        root=os.environ.get('B1_OUT')
        if root:
            stem=f'kimi_{tokens}_{heads}_{int(strided)}_{int(fp16)}_s{step}'
            np.save(Path(root)/(stem+'_q.npy'),observed_q,allow_pickle=False);np.save(Path(root)/(stem+'_cache.npy'),observed_c,allow_pickle=False)

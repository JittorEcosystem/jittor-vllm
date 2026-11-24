"""Paired raw-bit, output alias and pending-reader tests for context packing."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('tokens,heads,layout',[(0,3,'split'),(1,1,'packed'),(3,3,'split'),(7,4,'transposed')])
def test_context_bits_and_output_backing(dtype,tokens,heads,layout):
    patterns=np.array([0,32768,1,32769,31744,64512,32767,65535,32705,32640,65408,15360],np.uint16).view(np.int16)
    width=256 if layout=='split' else 128
    shape=(heads,tokens,width) if layout=='transposed' else (tokens,heads,width)
    bits=np.resize(patterns,np.prod(shape)).reshape(shape)
    base=torch.tensor(bits,device='cuda').view(dtype)
    nope=base.transpose(0,1) if layout=='transposed' else base[...,:128]
    pw=576 if layout=='split' else 64;offset=512 if layout=='split'else 0
    pebits=np.resize(np.roll(patterns,3),tokens*pw).reshape(tokens,pw)
    pebase=torch.tensor(pebits,device='cuda').view(dtype);pe=pebase[:,offset:offset+64]
    initial=np.full(tokens*heads*192+16,13653,np.int16)
    backing=torch.tensor(initial,device='cuda').view(dtype)
    out=backing[8:-8].view(tokens,heads,192);alias=out.view(tokens,heads,192)
    ptrs=[x.data_ptr() for x in(base,nope,pebase,pe,backing,out,alias)]
    previous=initial.copy()
    for step in range(2):
        if step:
            bits=np.roll(bits.reshape(-1),5).reshape(shape).copy()
            pebits=np.roll(pebits.reshape(-1),7).reshape(tokens,pw).copy()
            base.copy_(torch.tensor(bits,device='cuda').view(dtype))
            pebase.copy_(torch.tensor(pebits,device='cuda').view(dtype))
        # Do not materialize this clone before the external writer: it must
        # preserve old contents while a new CUDA reader sees the new write.
        old=backing.clone()
        assert torch.ops._C.fused_kimi_k3_mla_kv_concat(nope,pe,out) is None
        device_sum=int(alias.view(torch.int16).to(torch.int32).sum().item())
        np.testing.assert_array_equal(old.view(torch.int16).cpu().numpy(),previous)
        logical=bits.transpose(1,0,2) if layout=='transposed'else bits[...,:128]
        expected=np.concatenate((logical,np.broadcast_to(pebits[:,None,offset:offset+64],(tokens,heads,64))),axis=-1)
        current=initial.copy();current[8:-8]=expected.reshape(-1)
        observed=backing.view(torch.int16).cpu().numpy()
        np.testing.assert_array_equal(observed,current)
        np.testing.assert_array_equal(alias.view(torch.int16).cpu().numpy(),expected)
        np.testing.assert_array_equal(base.view(torch.int16).cpu().numpy(),bits)
        np.testing.assert_array_equal(pebase.view(torch.int16).cpu().numpy(),pebits)
        assert device_sum==int(expected.astype(np.int64).sum())
        assert ptrs==[x.data_ptr()for x in(base,nope,pebase,pe,backing,out,alias)]
        previous=current
        if os.environ.get('B1_OUT'):
            stem='context_%s_%d_%d_%s_s%d'%(str(dtype).split('.')[-1],tokens,heads,layout,step)
            np.save(Path(os.environ['B1_OUT'])/(stem+'_output.npy'),observed,allow_pickle=False)
            np.save(Path(os.environ['B1_OUT'])/(stem+'_nope.npy'),bits,allow_pickle=False)
            np.save(Path(os.environ['B1_OUT'])/(stem+'_pe.npy'),pebits,allow_pickle=False)

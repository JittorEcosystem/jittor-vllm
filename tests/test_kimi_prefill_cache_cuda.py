"""Paired frozen-bit Key/cache writes, original backing and lazy-reader order."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('tokens,heads,layout,slot_mode',[
    (0,2,'packed','mixed'),(1,1,'packed','negative'),(4,2,'split','mixed'),
    (5,3,'transposed','mixed'),(3,0,'packed','mixed'),(3,4,'split','valid')])
def test_prefill_key_and_cache_backing(dtype,tokens,heads,layout,slot_mode):
    patterns=np.array([0,32768,1,32769,31744,64512,32767,65535,32705,32640,65408,15360],np.uint16).view(np.int16)
    def bits(shape,shift):return np.resize(np.roll(patterns,shift),np.prod(shape)).reshape(shape)
    def tensor(x):return torch.tensor(x,device='cuda').view(dtype)
    qbits=bits((heads,tokens,192)if layout=='transposed'else(tokens,heads,192),1)
    qbase=tensor(qbits);q=qbase.transpose(0,1)if layout=='transposed'else qbase
    width=256 if layout=='split'else 128
    nbits=bits((heads,tokens,width)if layout=='transposed'else(tokens,heads,width),2)
    nbase=tensor(nbits);nope=nbase.transpose(0,1)if layout=='transposed'else nbase[...,:128]
    padded=layout!='packed';pw=80 if padded else 64;start=8 if padded else 0
    pbits=bits((tokens,pw),3);pbase=tensor(pbits);pe=pbase[:,start:start+64]
    lbits=bits((tokens,512),4);latent=tensor(lbits)
    out_initial=np.full(tokens*heads*192+16,13653,np.int16)
    obase=tensor(out_initial);out=obase[8:-8].view(tokens,heads,192);oalias=out.view(tokens,heads,192)
    cshape=(3,9,584)if padded else(3,8,576)
    cache_initial=bits(cshape,5);cbase=tensor(cache_initial);cache=cbase[:,:8,:576];calias=cache[:]
    slots_np=np.arange(tokens,dtype=np.int64)*3
    if slot_mode=='mixed':slots_np[::2]=-1
    if slot_mode=='negative':slots_np[:]=-1
    slots=torch.tensor(slots_np,device='cuda')
    all_tensors=(qbase,q,nbase,nope,pbase,pe,latent,obase,out,oalias,cbase,cache,calias,slots)
    ptrs=[x.data_ptr()for x in all_tensors]
    expected_out=out_initial.copy();expected_cache=cache_initial.copy()
    for step in range(2):
        if step:
            nbits=np.roll(nbits.reshape(-1),5).reshape(nbits.shape).copy()
            pbits=np.roll(pbits.reshape(-1),7).reshape(pbits.shape).copy()
            lbits=np.roll(lbits.reshape(-1),9).reshape(lbits.shape).copy()
            nbase.copy_(tensor(nbits));pbase.copy_(tensor(pbits));latent.copy_(tensor(lbits))
            slots_np=np.roll(slots_np,1).copy();slots.copy_(torch.tensor(slots_np,device='cuda'))
        old_out=obase.clone();old_cache=cbase.clone()
        assert torch.ops._C.fused_kimi_k3_mla_key_concat_kv_cache_insert(q,nope,pe,latent,out,cache,slots,8)is None
        output_sum=int(oalias.view(torch.int16).to(torch.int32).sum().item())
        cache_sum=int(calias.view(torch.int16).to(torch.int32).sum().item())
        np.testing.assert_array_equal(old_out.view(torch.int16).cpu().numpy(),expected_out)
        np.testing.assert_array_equal(old_cache.view(torch.int16).cpu().numpy(),expected_cache)
        logical=nbits.transpose(1,0,2)if layout=='transposed'else nbits[...,:128]
        shared=np.broadcast_to(pbits[:,None,start:start+64],(tokens,heads,64))
        joined=np.concatenate((logical,shared),axis=-1);expected_out[8:-8]=joined.reshape(-1)
        for t,slot in enumerate(slots_np):
            if slot>=0:
                expected_cache[slot//8,slot%8,:512]=lbits[t]
                expected_cache[slot//8,slot%8,512:576]=pbits[t,start:start+64]
        observed_out=obase.view(torch.int16).cpu().numpy();observed_cache=cbase.view(torch.int16).cpu().numpy()
        np.testing.assert_array_equal(observed_out,expected_out)
        np.testing.assert_array_equal(observed_cache,expected_cache)
        np.testing.assert_array_equal(qbase.view(torch.int16).cpu().numpy(),qbits)
        np.testing.assert_array_equal(nbase.view(torch.int16).cpu().numpy(),nbits)
        np.testing.assert_array_equal(pbase.view(torch.int16).cpu().numpy(),pbits)
        np.testing.assert_array_equal(latent.view(torch.int16).cpu().numpy(),lbits)
        assert output_sum==int(joined.astype(np.int64).sum())
        assert cache_sum==int(expected_cache[:,:8,:576].astype(np.int64).sum())
        assert ptrs==[x.data_ptr()for x in all_tensors]
        if os.environ.get('B1_OUT'):
            stem='prefill_%s_%d_%d_%s_%s_s%d'%(str(dtype).split('.')[-1],tokens,heads,layout,slot_mode,step)
            for name,array in [('output',observed_out),('cache',observed_cache),('query',qbits),('nope',nbits),('pe',pbits),('latent',lbits)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)

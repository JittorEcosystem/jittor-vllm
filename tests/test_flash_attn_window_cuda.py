"""Frozen causal-window CUDA, bottom-right masks, original backing and limits."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func


def reference(q,k,v,cu,used,table,left):
    result=np.zeros_like(q,dtype=np.float32);repeat=q.shape[1]//k.shape[2]
    for seq,length in enumerate(used):
        start,end=cu[seq:seq+2];qlen=end-start
        keys=k[table[seq]].reshape(-1,k.shape[2],k.shape[3])[:length]
        vals=v[table[seq]].reshape(-1,v.shape[2],v.shape[3])[:length]
        keys=np.repeat(keys,repeat,axis=1);vals=np.repeat(vals,repeat,axis=1)
        for row in range(qlen):
            pos=int(length)-int(qlen)+row
            lo=0 if left<0 else max(0,pos-left);hi=min(int(length),pos+1)
            if hi<=lo:continue
            score=np.einsum('hd,khd->hk',q[start+row],keys[lo:hi])*q.shape[-1]**-.5
            prob=np.exp(score-score.max(-1,keepdims=True));prob/=prob.sum(-1,keepdims=True)
            result[start+row]=np.einsum('hk,khd->hd',prob,vals[lo:hi])
    return result


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('left',[0,1,63,255])
def test_frozen_causal_windows_and_output_storage(dtype,left):
    rng=np.random.default_rng(61);cu=np.array([0,1,6,10],np.int32);used=np.array([65,17,2],np.int32)
    table=np.array([[9,2,7,1,10],[4,6,0,0,0],[8,0,0,0,0]],np.int32)
    kh=np.full((12,16,2,40),777.,np.float32);vh=kh.copy()
    for seq,length in enumerate(used):
        for token in range(length):
            block=table[seq,token//16];offset=token%16
            kh[block,offset]=rng.normal(size=(2,40)).astype(np.float32)/2
            vh[block,offset]=rng.normal(size=(2,40)).astype(np.float32)
    q=torch.tensor(rng.normal(size=(10,4,40)).astype(np.float32)/2,device='cuda',dtype=dtype)
    k=torch.tensor(kh,device='cuda',dtype=dtype);v=torch.tensor(vh,device='cuda',dtype=dtype)
    offsets=torch.tensor(cu,device='cuda');lengths=torch.tensor(used,device='cuda');pages=torch.tensor(table,device='cuda')
    backing=torch.full((12,4,40),-9.,device='cuda',dtype=dtype);output=backing[1:11];alias=output.view_as(output)
    ptr=[t.data_ptr()for t in(q,k,v,backing,output,alias)]
    inputs=[t.float().cpu().numpy().copy()for t in(k,v)]
    previous=backing.float().cpu().numpy().copy()
    for step in range(2):
        if step:q.copy_(-q)
        qh=q.float().cpu().numpy().copy();expected=reference(qh,inputs[0],inputs[1],cu,used,table,left)
        old=backing.clone()  # pending old reader before the external write
        result=flash_attn_varlen_func(q=q,k=k,v=v,out=output,cu_seqlens_q=offsets,
            seqused_k=lengths,max_seqlen_q=5,max_seqlen_k=65,softmax_scale=40**-.5,
            causal=True,window_size=(left,0),block_table=pages,fa_version=2)
        torch.cuda.synchronize();actual=backing.float().cpu().numpy()
        np.testing.assert_allclose(actual[1:11],expected,rtol=1e-2,atol=1.5e-2)
        np.testing.assert_array_equal(actual[[0,11]],-9.)
        np.testing.assert_array_equal(actual[7:9],0.)  # Q>K empty prefix
        np.testing.assert_array_equal(old.float().cpu().numpy(),previous)
        np.testing.assert_array_equal(alias.float().cpu().numpy(),actual[1:11])
        assert result is output and ptr==[t.data_ptr()for t in(q,k,v,backing,output,alias)]
        for t,before in zip((k,v),inputs):np.testing.assert_array_equal(t.float().cpu().numpy(),before)
        np.testing.assert_array_equal(q.float().cpu().numpy(),qh)
        for t,before in zip((offsets,lengths,pages),(cu,used,table)):
            np.testing.assert_array_equal(t.cpu().numpy(),before)
        previous=actual.copy()
        if os.environ.get('B1_OUT'):
            stem=f'window_{str(dtype).split(".")[-1]}_{left}_s{step}'
            for name,a in [('output',actual),('reference',expected),('q',qh),('k',inputs[0]),('v',inputs[1])]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),a,allow_pickle=False)

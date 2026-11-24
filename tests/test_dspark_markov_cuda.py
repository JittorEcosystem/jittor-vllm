"""Frozen FP32 candidate updates, public method, original storage and readers."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from torch import nn
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead

CASES=[(2,11,3,3,1.0,'stack'),(1,7,5,7,.5,'packed'),
       (3,19,17,5,-.75,'gap'),(2,13,33,6,.7,'random'),(1,7,3,3,0.,'zero_nan')]


@pytest.mark.parametrize('batch,vocab,rank,k,scale,layout',CASES)
@torch.inference_mode()
def test_candidate_update_keeps_values_logits_backing(batch,vocab,rank,k,scale,layout):
    rng=np.random.default_rng(20261124)
    w=(rng.normal(size=(vocab,rank))if layout=='random'else rng.integers(-32,33,size=(vocab,rank))/16).astype(np.float32)
    emb=(rng.normal(size=(batch,rank))if layout=='random'else rng.integers(-16,17,size=(batch,rank))/16).astype(np.float32)
    if layout=='zero_nan':w[:]=np.nan;emb[:]=np.inf
    idx=np.stack([rng.permutation(vocab)[:k]for _ in range(batch)]).astype(np.int64)
    initial=(rng.integers(-16,17,size=(batch,k))/16).astype(np.float32)
    values_raw=np.full((batch,2,k),99.,np.float32);values_raw[:,0,:]=initial
    values_back=torch.tensor(values_raw,device='cuda');values=values_back[:,0,:]
    width=vocab+5 if layout=='gap'else vocab
    logits_raw=np.full((batch,width),-99.,np.float32);logits_raw[:,:vocab]=-np.inf
    logits_back=torch.tensor(logits_raw,device='cuda');logits=logits_back[:,:vocab]
    logits_alias=logits.view(logits.shape);values_alias=values.view(values.shape)
    embedding=torch.tensor(emb,device='cuda');index=torch.tensor(idx,device='cuda');weights=torch.tensor(w,device='cuda')
    head=DSparkMarkovHead.__new__(DSparkMarkovHead);nn.Module.__init__(head)
    head.markov_w2=nn.Linear(rank,vocab,bias=False,dtype=torch.float32,device='cuda')
    head.markov_w2.weight.data.copy_(weights)
    ptrs=[x.data_ptr()for x in(values_back,values,logits_back,logits,head.markov_w2.weight)]
    expected_values=initial.copy();expected_logits=logits_raw.copy();previous_values=values_raw.copy();previous_logits=logits_raw.copy()
    for step in range(2):
        if step:
            idx=np.roll(idx,1,axis=1).copy();index.copy_(torch.tensor(idx,device='cuda'))
            emb=-emb;embedding.copy_(torch.tensor(emb,device='cuda'))
        old_values=values_back.clone();old_logits=logits_back.clone()
        result=head.apply_bias_gathered(embedding,logits,values,index,scale)
        torch.cuda.synchronize()
        if scale!=0:expected_values+=np.einsum('bkr,br->bk',w[idx],emb)*np.float32(scale)
        for row in range(batch):expected_logits[row,idx[row]]=expected_values[row]
        np.testing.assert_allclose(values_alias.cpu().numpy(),expected_values,rtol=1.3e-6,atol=1e-5)
        np.testing.assert_allclose(logits_alias.cpu().numpy(),expected_logits[:,:vocab],rtol=1.3e-6,atol=1e-5)
        np.testing.assert_array_equal(old_values.cpu().numpy(),previous_values)
        np.testing.assert_array_equal(old_logits.cpu().numpy(),previous_logits)
        np.testing.assert_array_equal(values_back.cpu().numpy()[:,1,:],values_raw[:,1,:])
        np.testing.assert_array_equal(logits_back.cpu().numpy()[:,vocab:],logits_raw[:,vocab:])
        np.testing.assert_array_equal(head.markov_w2.weight.cpu().numpy(),w)
        np.testing.assert_array_equal(embedding.cpu().numpy(),emb)
        np.testing.assert_array_equal(index.cpu().numpy(),idx)
        assert result is logits and ptrs==[x.data_ptr()for x in(values_back,values,logits_back,logits,head.markov_w2.weight)]
        previous_values=values_back.cpu().numpy().copy();previous_logits=logits_back.cpu().numpy().copy()
        if os.environ.get('B1_OUT'):
            stem=f'dspark_{batch}_{vocab}_{rank}_{k}_{scale}_{layout}_s{step}'
            for name,x in [('values',values_back),('logits',logits_back),('weight',head.markov_w2.weight),('embedding',embedding),('index',index)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),x.cpu().numpy(),allow_pickle=False)

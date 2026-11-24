"""Frozen-input Native/Jittor RoPE comparison; outputs are reference, not logits."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.rotary_embedding import get_rope

CASES=[('heads4d',True,64,64,torch.bfloat16),
       ('padded4d',False,80,32,torch.bfloat16),
       ('heads4d',True,80,32,torch.float32),
       ('heads3d',False,64,64,torch.float32),
       ('packed3d',True,64,64,torch.bfloat16),
       ('packed2d',True,64,32,torch.float32)]


@pytest.fixture(autouse=True)
def active_vllm_config():
    from vllm.config import VllmConfig,set_current_vllm_config
    with set_current_vllm_config(VllmConfig()):
        yield


@pytest.mark.parametrize('layout,neox,head,rotary,dtype',CASES)
@torch.inference_mode()
def test_frozen_head_layout_gqa_and_input_backing(layout,neox,head,rotary,dtype):
    batch,seq,qheads,kheads=2,3,5,2
    rng=np.random.default_rng(1729)
    positions=np.array([[0,7,2],[19,3,31]],np.int64)
    cache=np.concatenate([np.cos(np.arange(32,dtype=np.float32)[:,None]*np.arange(1,rotary//2+1,dtype=np.float32)[None,:]/32),
                          np.sin(np.arange(32,dtype=np.float32)[:,None]*np.arange(1,rotary//2+1,dtype=np.float32)[None,:]/32)],axis=1).astype(np.float32)
    def make(heads):
        width=head+8 if layout=='padded4d'else head
        raw=(rng.integers(-32,33,size=(batch,seq,heads,width)).astype(np.float32)/16)
        source=torch.tensor(raw,device='cuda',dtype=dtype)
        value=source[...,:head]
        if layout=='heads3d':value=value.reshape(batch*seq,heads,head)
        if layout=='packed3d':value=value.reshape(batch,seq,heads*head)
        if layout=='packed2d':value=value.reshape(batch*seq,heads*head)
        return source,value,raw
    qs,q,qraw=make(qheads);ks,k,kraw=make(kheads)
    pos=torch.tensor(positions,device='cuda');rope=get_rope(head,32,neox,{'rope_type':'default','rope_theta':10000,'partial_rotary_factor':rotary/head},dtype=dtype)
    rope=rope.to(dtype=dtype,device='cuda');rope.cos_sin_cache=torch.tensor(cache,device='cuda',dtype=dtype)
    qb=q.clone();kb=k.clone();ptrs=[x.data_ptr()for x in(qs,q,ks,k)]
    qo,ko=rope.forward_native(pos,q,k)
    torch.cuda.synchronize()
    def array(x):return x.float().cpu().numpy()
    np.testing.assert_array_equal(array(q),array(qb));np.testing.assert_array_equal(array(k),array(kb))
    assert ptrs==[x.data_ptr()for x in(qs,q,ks,k)]
    assert tuple(qo.shape)==tuple(q.shape)and tuple(ko.shape)==tuple(k.shape)
    assert qo.dtype==ko.dtype==dtype and qo.is_cuda and ko.is_cuda
    assert qo.data_ptr()!=q.data_ptr()and ko.data_ptr()!=k.data_ptr()
    assert np.isfinite(array(qo)).all()and np.isfinite(array(ko)).all()
    if rotary<head:
        np.testing.assert_array_equal(array(qo).reshape(batch,seq,qheads,head)[...,rotary:],array(q).reshape(batch,seq,qheads,head)[...,rotary:])
        np.testing.assert_array_equal(array(ko).reshape(batch,seq,kheads,head)[...,rotary:],array(k).reshape(batch,seq,kheads,head)[...,rotary:])
    # Include every padding element, using independent frozen NumPy inputs.
    np.testing.assert_array_equal(array(qs),qraw)
    np.testing.assert_array_equal(array(ks),kraw)
    if os.environ.get('B1_OUT'):
        stem=f'rope_{layout}_{neox}_{head}_{rotary}_{str(dtype).split(".")[-1]}'
        for name,x in [('q_input',q),('k_input',k),('cache',rope.cos_sin_cache),('positions',pos),('q_output',qo),('k_output',ko),('q_backing',qs),('k_backing',ks)]:
            np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array(x),allow_pickle=False)

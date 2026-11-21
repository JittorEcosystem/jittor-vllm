"""Exact semantic CUDA grouping/storage checks; Native order may differ."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


CASES=[(3,2,32,32,False,False,False),(17,3,8,4,True,False,True),
       (0,2,8,16,False,False,False),(33,4,8,64,False,True,False),
       (65,2,257,32,True,False,True),(256,16,160,128,True,False,False)]


def oracle(routes,experts,block,capacity,mapping):
    flat=routes.reshape(-1);local=flat.copy()
    valid=(flat>=0)&(flat<experts)
    if mapping is not None:local=np.where(valid,mapping[np.clip(flat,0,experts-1)],-1)
    valid=valid&(local>=0)&(local<experts)
    sorted_ids=np.full(capacity,flat.size,dtype=np.int32)
    expert_ids=np.full((capacity+block-1)//block,-1,dtype=np.int32);offset=0
    for e in range(experts):
        ids=np.flatnonzero(valid&(local==e));padded=((len(ids)+block-1)//block)*block
        sorted_ids[offset:offset+len(ids)]=ids
        expert_ids[offset//block:(offset+padded)//block]=e
        offset+=padded
    return sorted_ids,expert_ids,np.array([offset],dtype=np.int32),valid,local


@pytest.mark.parametrize('rows,topk,experts,block,pad,mapped,int64',CASES)
def test_grouping_storage_and_token_restoration(rows,topk,experts,block,pad,mapped,int64):
    rng=np.random.default_rng(58);npdtype=np.int64 if int64 else np.int32
    values=rng.integers(0,experts,size=(rows,topk),dtype=npdtype)
    if values.size>=3:values.flat[:3]=[-1,experts,experts+2]
    mapping=np.arange(experts,dtype=np.int32)
    if mapped:
        mapping[:]=-1;mapping[::2]=np.arange((experts+1)//2,dtype=np.int32)[::-1]
    route=torch.tensor(values,device='cuda',dtype=torch.int64 if int64 else torch.int32)
    expert_map=torch.tensor(mapping,device='cuda',dtype=torch.int32)if mapped else None
    capacity=values.size+experts*(block-1)
    if pad:capacity=((capacity+block-1)//block)*block
    if values.size<experts:capacity=min(values.size*block,capacity)
    sizes=[capacity,(capacity+block-1)//block,1]
    backing=[torch.full((n+2,),-99,device='cuda',dtype=torch.int32)for n in sizes]
    outputs=[x[1:n+1]for x,n in zip(backing,sizes)]
    pointers=[x.data_ptr()for x in [route,*backing,*outputs]]
    for step in range(2):
        if step:
            values=np.where((values>=0)&(values<experts),(values+1)%experts,values).astype(npdtype)
            route.copy_(torch.tensor(values,device='cuda',dtype=route.dtype))
        assert torch.ops._moe_C.moe_align_block_size(route,experts,block,*outputs,expert_map)is None
        int(outputs[2].sum().item())  # Immediate CUDA consumer, no explicit sync.
        actual=[x.cpu().numpy()for x in outputs]
        ref_ids,ref_exp,ref_total,valid,local=oracle(values,experts,block,capacity,mapping if mapped else None)
        np.testing.assert_array_equal(actual[1],ref_exp);np.testing.assert_array_equal(actual[2],ref_total)
        # Within-expert order is not prescribed by Native. Compare complete
        # group membership and padding, not an invented byte-order contract.
        for e in range(experts):
            positions=np.flatnonzero(np.repeat(ref_exp,block)[:capacity]==e)
            np.testing.assert_array_equal(np.sort(actual[0][positions]),np.sort(ref_ids[positions]))
        np.testing.assert_array_equal(actual[0][int(ref_total[0]):],ref_ids[int(ref_total[0]):])
        kept=actual[0][actual[0]<values.size]
        np.testing.assert_array_equal(np.sort(kept),np.flatnonzero(valid))
        # The original flat route IDs permit restoring each kept result exactly
        # once; this audits metadata, not GEMM or weight-layout correctness.
        for pos,token in enumerate(actual[0][:int(ref_total[0])]):
            if token<values.size:assert local[token]==actual[1][pos//block]
        for out,guard,raw in zip(outputs,backing,actual):
            np.testing.assert_array_equal(guard.cpu().numpy(),np.concatenate([[-99],raw,[-99]]))
        np.testing.assert_array_equal(route.cpu().numpy(),values)
        if mapped:np.testing.assert_array_equal(expert_map.cpu().numpy(),mapping)
        assert pointers==[x.data_ptr()for x in [route,*backing,*outputs]]
        root=os.environ.get('B1_OUT')
        if root:
            label=f'{rows}_{topk}_{experts}_{block}_{int(pad)}_{int(mapped)}_{int(int64)}_s{step}'
            for i,array in enumerate(actual):np.save(Path(root)/f'moe_{label}_o{i}.npy',array,allow_pickle=False)
            np.save(Path(root)/f'moe_{label}_routes.npy',values,allow_pickle=False)


def test_public_wrapper_postmap_keeps_global_groups():
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    values=np.array([[0,1],[2,3],[0,2]],dtype=np.int32);mapping=np.array([1,-1,0,-1],dtype=np.int32)
    routes=torch.tensor(values,device='cuda');mp=torch.tensor(mapping,device='cuda')
    actual=moe_align_block_size(routes,4,4,expert_map=mp,ignore_invalid_experts=False)
    capacity=values.size+4*3;raw,exp,total,_,_=oracle(values,4,4,capacity,None)
    np.testing.assert_array_equal(actual[1].cpu().numpy(),mapping[exp])
    np.testing.assert_array_equal(actual[2].cpu().numpy(),total)

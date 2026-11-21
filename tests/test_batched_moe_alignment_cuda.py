"""Independent exact-integer batched MoE layout/storage CUDA contracts."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


CASES=[(1,0,8),(5,8,4),(8,13,8),(7,16,32),
       (64,512,64),(160,13,8),(1024,1,8),(3,33,7)]


def expected(counts,maximum,block):
    capacity=len(counts)*((maximum+block-1)//block)*block
    sorted_ids=np.full(capacity,len(counts)*maximum,dtype=np.int32)
    experts=np.full(capacity//block,-1,dtype=np.int32);offset=0
    for e,n in enumerate(counts.tolist()):
        padded=((n+block-1)//block)*block
        sorted_ids[offset:offset+n]=e*maximum+np.arange(n,dtype=np.int32)
        experts[offset//block:(offset+padded)//block]=e
        offset+=padded
    return sorted_ids,experts,np.array([offset],dtype=np.int32)


@pytest.mark.parametrize('experts,maximum,block',CASES)
def test_batched_layout_full_backing_and_repeated_writes(experts,maximum,block):
    rng=np.random.default_rng(37)
    values=rng.integers(0,maximum+1,size=experts,dtype=np.int32)
    values[0]=0
    if experts>1:values[-1]=maximum
    counts=torch.tensor(values,device='cuda',dtype=torch.int32)
    shapes=[experts*((maximum+block-1)//block)*block,
            experts*((maximum+block-1)//block),1]
    backing=[torch.full((n+2,),-99,device='cuda',dtype=torch.int32)for n in shapes]
    outputs=[t[1:n+1]for t,n in zip(backing,shapes)]
    pointers=[t.data_ptr()for t in [counts,*backing,*outputs]]
    for step in range(2):
        if step:
            values=np.ascontiguousarray(maximum-values)
            counts.copy_(torch.tensor(values,device='cuda',dtype=torch.int32))
        assert torch.ops._moe_C.batched_moe_align_block_size(maximum,block,counts,*outputs)is None
        # Immediate CUDA readers before any explicit synchronization.
        sums=[int(t.sum().item())for t in outputs]
        refs=expected(values,maximum,block)
        for i,(out,guard,ref)in enumerate(zip(outputs,backing,refs)):
            actual=out.cpu().numpy()
            np.testing.assert_array_equal(actual,ref)
            np.testing.assert_array_equal(guard.cpu().numpy(),np.concatenate([[-99],ref,[-99]]))
            assert sums[i]==int(ref.astype(np.int64).sum())
            root=os.environ.get('B1_OUT')
            if root:np.save(Path(root)/f'batch_{experts}_{maximum}_{block}_step{step}_out{i}.npy',actual,allow_pickle=False)
        assert [t.data_ptr()for t in [counts,*backing,*outputs]]==pointers
        np.testing.assert_array_equal(counts.cpu().numpy(),values)

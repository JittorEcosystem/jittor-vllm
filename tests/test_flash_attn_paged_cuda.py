"""CUDA invariants for the public paged ABI, separate from official coverage."""
import numpy as np
import pytest
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_bottom_right_mask_pages_and_output_backing(dtype):
    q=torch.zeros((5,2,32),device="cuda",dtype=dtype)
    k=torch.zeros((4,16,1,32),device="cuda",dtype=dtype)
    source=np.full((4,16,1,32),777.,np.float32)
    source[3,:5]=np.array([2,4,6,8,10],np.float32)[:,None,None]
    source[1,:2]=np.array([10,20],np.float32)[:,None,None]
    v=torch.tensor(source,device="cuda",dtype=dtype)
    before=v.float().cpu().numpy().copy()
    table=torch.tensor([[3],[1]],device="cuda",dtype=torch.int32)
    cu=torch.tensor([0,1,5],device="cuda",dtype=torch.int32)
    used=torch.tensor([5,2],device="cuda",dtype=torch.int32)
    backing=torch.full((7,2,32),-9.,device="cuda",dtype=dtype)
    output=backing[1:6];ptr=output.data_ptr()
    result=flash_attn_varlen_func(q=q,k=k,v=v,out=output,cu_seqlens_q=cu,
        seqused_k=used,max_seqlen_q=4,max_seqlen_k=5,softmax_scale=32**-.5,
        causal=True,window_size=(-1,-1),block_table=table,fa_version=2)
    torch.cuda.synchronize()
    assert result is output and result.data_ptr()==ptr
    observed=backing.float().cpu().numpy()
    np.testing.assert_array_equal(observed[[0,6]],-9.)
    expected=np.broadcast_to(np.array([6,0,0,10,15],np.float32)[:,None,None],(5,2,32))
    np.testing.assert_array_equal(observed[1:6],expected)
    np.testing.assert_array_equal(v.float().cpu().numpy(),before)


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_legacy_packed_positional_path_unchanged(dtype):
    from jittor_vllm.flash_attn import flash_attn_varlen_func as packed
    q=torch.zeros((3,2,32),device="cuda",dtype=dtype)
    v=torch.tensor(np.broadcast_to(np.array([2,6,10],np.float32)[:,None,None],(3,2,32)).copy(),device="cuda",dtype=dtype)
    cu=torch.tensor([0,2,3],device="cuda",dtype=torch.int32)
    result=packed(q,q,v,cu,cu,causal=False)
    torch.cuda.synchronize()
    expected=np.broadcast_to(np.array([4,4,10],np.float32)[:,None,None],(3,2,32))
    np.testing.assert_array_equal(result.float().cpu().numpy(),expected)

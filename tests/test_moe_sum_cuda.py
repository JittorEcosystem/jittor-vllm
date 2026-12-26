"""Same-input CUDA reduction, pad filtering and output backing checks."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('layout,topk,hidden,route_kind',[
 ('contig',2,128,'none'),('transpose',3,17,'negative'),
 ('slice',8,32,'map32'),('contig',9,17,'map64')])
def test_ordered_sum_and_parent_storage(dtype,layout,topk,hidden,route_kind):
    m=3;rng=np.random.default_rng(73)
    shape=(m,hidden,topk)if layout=='transpose'else(m,topk*2 if layout=='slice'else topk,hidden)
    data=rng.standard_normal(shape).astype(np.float32)
    x=torch.tensor(data,dtype=dtype,device='cuda')
    if layout=='transpose':x=x.transpose(1,2)
    if layout=='slice':x=x[:,::2,:]
    routes=None;mapping=None;valid=np.ones((m,topk),dtype=bool)
    if route_kind!='none':
        ids=np.arange(m*topk,dtype=np.int64).reshape(m,topk)%4;ids[0,:]=-1;ids[1,0]=-1
        routes=torch.tensor(ids,dtype=torch.int64 if route_kind=='map64'else torch.int32,device='cuda')
        valid=ids>=0
        if route_kind.startswith('map'):
            mapping=torch.tensor([7,-1,0,-1],dtype=torch.int32,device='cuda')
            valid&=np.array([True,False,True,False])[np.maximum(ids,0)]
    backing=torch.full((m*hidden+2,),-99.,device='cuda',dtype=dtype);out=backing[1:-1].view(m,hidden)
    pointers=[t.data_ptr()for t in (x,out,backing)]
    # Alias exists before the write, and must see the same output afterwards.
    alias=out.view(-1)
    for step in range(2):
        arr=x.float().cpu().numpy().copy();expected=np.zeros((m,hidden),dtype=np.float32)
        for k in range(topk):expected+=np.where(valid[:,k,None],arr[:,k,:],np.float32(0))
        reference=torch.tensor(expected,dtype=dtype,device='cpu').float().numpy()
        assert _custom_ops.moe_sum(x,out,routes,mapping)is None
        # Immediate consumer is created before an explicit device sync.
        consumed=out.float()+1
        actual=out.float().cpu().numpy();np.testing.assert_array_equal(actual,reference)
        np.testing.assert_array_equal(consumed.cpu().numpy(),reference+1)
        np.testing.assert_array_equal(alias.float().cpu().numpy(),reference.reshape(-1))
        full=backing.float().cpu().numpy();assert full[0]==full[-1]==-99.
        np.testing.assert_array_equal(full[1:-1],reference.reshape(-1))
        assert [t.data_ptr()for t in (x,out,backing)]==pointers
        root=os.environ.get('B1_OUT')
        if root:np.save(Path(root)/f'sum_{str(dtype)}_{layout}_{topk}_{route_kind}_{step}.npy',actual,allow_pickle=False)
        if step==0:x.copy_(torch.tensor(np.ascontiguousarray(arr*-0.5),dtype=dtype,device='cuda'))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_unrouted_nonfinite_values_do_not_poison_output(dtype):
    x=torch.tensor([[[float('nan'),float('inf')],[2.,-3.]]],dtype=dtype,device='cuda')
    ids=torch.tensor([[-1,0]],dtype=torch.int64,device='cuda');out=torch.empty((1,2),dtype=dtype,device='cuda')
    assert _custom_ops.moe_sum(x,out,ids)is None
    np.testing.assert_array_equal(out.float().cpu().numpy(),[[2.,-3.]])

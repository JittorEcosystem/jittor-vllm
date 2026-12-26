"""Paired interval TopK: relative indices, exact scores and caller storage."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops

CASES=[(4,73,8,'packed','mixed'),(4,79,3,'columns','unique'),
       (4,83,8,'rowgap','unique'),(2,127,16,'transpose','unique'),
       (2,4099,33,'rowgap','ties'),(2,71,8,'packed','zeros'),
       (1,20000,2048,'packed','unique'),(1,32768,4096,'packed','unique'),
       (4,9,16,'rowgap','short_nonfinite'),(2,3011,3000,'packed','unique'),
       (12289,1,1,'packed','mixed'),(4,73,1,'columns','unique'),
       (2,79,16,'rowgap','unused_nonfinite'),(2,67,32,'packed','extremes')]


def call(logits,starts,ends,output,k):
    return torch.ops._C.top_k_per_row_prefill(logits,starts,ends,output,
        logits.shape[0],logits.stride(0),logits.stride(1),k)


@pytest.mark.parametrize('rows,cols,k,layout,kind',CASES)
def test_interval_selection_and_output_backing(rows,cols,k,layout,kind):
    rng=np.random.default_rng(41)
    logical=np.stack([rng.permutation(cols).astype(np.float32)/8-cols/16 for _ in range(rows)])
    starts=np.resize(np.array([0,1,3,5],np.int32),rows)%cols
    ends=np.full(rows,cols,np.int32)
    if kind=='mixed':
        ends=np.minimum(starts+np.resize(np.array([0,1,k,cols],np.int32),rows),cols)
    if kind=='ties':logical=(logical.astype(np.int32)%3).astype(np.float32)
    if kind=='zeros':logical[:]=0.;logical[:,1::2]=-0.
    if kind=='unused_nonfinite':
        starts[:]=3;ends[:]=cols-5;logical[:,:3]=np.nan;logical[:,cols-5:]=np.inf
    if kind=='extremes':
        bits=np.array([0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,0x7f7fffff,0xff7fffff,0x3f800000,0x3f800001],np.uint32)
        logical[:]=np.resize(bits.view(np.float32),(rows,cols))
    if kind=='short_nonfinite':logical[:]=np.nan;logical[:,1::2]=np.inf
    if layout=='packed':back=logical.copy()
    elif layout=='rowgap':back=np.full((rows,cols+16),-999.,np.float32);back[:,:cols]=logical
    elif layout=='columns':back=np.full((rows,2*cols+8),-999.,np.float32);back[:,4:4+2*cols:2]=logical
    else:back=logical.T.copy()
    source=torch.tensor(back.view(np.int32),device='cuda').view(torch.float32)
    if layout=='packed':logits=source
    elif layout=='rowgap':logits=source[:,:cols]
    elif layout=='columns':logits=source[:,4:4+2*cols:2]
    else:logits=source.transpose(0,1)
    first=torch.tensor(starts,device='cuda',dtype=torch.int32)
    last=torch.tensor(ends,device='cuda',dtype=torch.int32)
    initial=np.full(rows*k+16,-777,np.int32);backing=torch.tensor(initial,device='cuda')
    output=backing[8:-8].view(rows,k);alias=output.view(rows,k)
    tensors=(source,logits,first,last,backing,output,alias);ptrs=[t.data_ptr()for t in tensors]
    previous=initial.copy()
    for step in range(2):
        if step:
            starts=np.minimum(starts+1,ends);first.copy_(torch.tensor(starts,device='cuda'))
        old=backing.clone()
        assert call(logits,first,last,output,k)is None
        checksum=int(alias.sum().item())
        np.testing.assert_array_equal(old.cpu().numpy(),previous)
        actual=backing.cpu().numpy();indices=actual[8:-8].reshape(rows,k)
        np.testing.assert_array_equal(actual[:8],initial[:8]);np.testing.assert_array_equal(actual[-8:],initial[-8:])
        canonical=np.full((rows,k),np.nan,np.float32)
        for r,(begin,end) in enumerate(zip(starts,ends)):
            length=int(end-begin);count=min(k,length);good=indices[r,:count]
            assert len(set(good.tolist()))==count and np.all((good>=0)&(good<length))
            assert np.all(indices[r,count:]==-1)
            if length<=k:np.testing.assert_array_equal(good,np.arange(length,dtype=np.int32))
            else:
                expected=np.argsort(-logical[r,begin:end],kind='stable')[:k]
                np.testing.assert_array_equal(np.sort(logical[r,begin+good]),np.sort(logical[r,begin+expected]))
                if kind=='unique':assert set(good.tolist())==set(expected.tolist())
            canonical[r,:count]=np.sort(logical[r,begin+good])
        assert checksum==int(indices.astype(np.int64).sum())
        np.testing.assert_array_equal(source.view(torch.int32).cpu().numpy(),back.view(np.int32))
        np.testing.assert_array_equal(first.cpu().numpy(),starts);np.testing.assert_array_equal(last.cpu().numpy(),ends)
        assert ptrs==[t.data_ptr()for t in tensors]
        previous=actual.copy()
        if os.environ.get('B1_OUT'):
            stem='prefill_%d_%d_%d_%s_%s_s%d'%(rows,cols,k,layout,kind,step)
            for name,array in [('backing',actual),('input_bits',back.view(np.int32)),('starts',starts),('ends',ends),('scores',canonical)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)


@pytest.mark.parametrize('case',['negative_start','reversed','end_overflow','large_start','nan','inf','negative_inf'])
def test_invalid_data_before_any_write(case):
    # Native assumes valid ranges; only the adapter promises rejection.
    if os.environ.get('B1_ROLE')!='jittor':pytest.skip('adapter-only rejection contract')
    logits=torch.arange(32,device='cuda',dtype=torch.float32).view(2,16)
    starts=np.array([0,2],np.int32);ends=np.array([16,16],np.int32)
    if case=='negative_start':starts[1]=-1
    if case=='reversed':ends[1]=1
    if case=='end_overflow':ends[1]=17
    if case=='large_start':starts[1]=2**31-1
    if case in ('nan','inf','negative_inf'):logits[1,4]=dict(nan=np.nan,inf=np.inf,negative_inf=-np.inf)[case]
    first=torch.tensor(starts,device='cuda');last=torch.tensor(ends,device='cuda')
    initial=np.full(24,-777,np.int32);backing=torch.tensor(initial,device='cuda')
    output=backing[8:16].view(2,4);alias=output.view(2,4);old=backing.clone();ptrs=[t.data_ptr()for t in (backing,output,alias)]
    with pytest.raises(ValueError,match='rowStart'):call(logits,first,last,output,4)
    np.testing.assert_array_equal(backing.cpu().numpy(),initial)
    np.testing.assert_array_equal(old.cpu().numpy(),initial)
    np.testing.assert_array_equal(alias.cpu().numpy(),initial[8:16].reshape(2,4))
    assert ptrs==[t.data_ptr()for t in (backing,output,alias)]


@pytest.mark.parametrize('rows,cols',[(0,16),(2,0)])
def test_empty_adapter_ranges(rows,cols):
    if os.environ.get('B1_ROLE')!='jittor':pytest.skip('adapter empty launch contract')
    logits=torch.empty((rows,cols),device='cuda',dtype=torch.float32)
    starts=torch.zeros((rows,),device='cuda',dtype=torch.int32)
    ends=torch.zeros_like(starts)
    output=torch.full((rows,4),-777,device='cuda',dtype=torch.int32)
    ptr=output.data_ptr()
    assert call(logits,starts,ends,output,4)is None
    assert output.data_ptr()==ptr
    np.testing.assert_array_equal(output.cpu().numpy(),np.full((rows,4),-1,np.int32))

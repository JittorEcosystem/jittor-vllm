"""Paired prefix selection, speculative bounds, padding and original storage."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops

CASES=[(4,16,8,1,True,'packed','unique'),(4,73,3,2,False,'columns','unique'),
       (4,73,8,2,True,'rowgap','unique'),(2,127,16,1,False,'transpose','unique'),
       (2,4099,33,1,True,'rowgap','ties'),(1,20000,2048,1,False,'packed','unique'),
       (4,5,8,2,True,'rowgap','short_nonfinite')]


def _bounds(raw,nn,two_d):
    if two_d:return np.maximum(raw.reshape(-1).astype(np.int64),0)
    return np.maximum(np.repeat(raw.astype(np.int64),nn)-nn+np.tile(np.arange(nn),len(raw))+1,0)


@pytest.mark.parametrize('rows,cols,k,nn,two_d,layout,kind',CASES)
def test_prefix_selection_and_output_backing(rows,cols,k,nn,two_d,layout,kind):
    rng=np.random.default_rng(41)
    logical=np.stack([rng.permutation(cols).astype(np.float32)/8-cols/16 for _ in range(rows)])
    if kind=='ties':logical=(logical.astype(np.int32)%3).astype(np.float32)
    if kind=='short_nonfinite':logical[:]=np.nan;logical[:,1::2]=np.inf
    if two_d:
        raw=np.resize(np.array([0,min(3,cols),min(11,cols),cols],np.int32),rows).reshape(rows//nn,nn)
        if kind=='ties':raw[:]=cols
        if kind=='short_nonfinite':raw[0,0]=-2
    else:raw=np.linspace(max(nn,cols//2),cols,rows//nn,dtype=np.int32)
    if layout=='packed':back=logical.copy()
    elif layout=='rowgap':back=np.full((rows,cols+16),-999.,np.float32);back[:,:cols]=logical
    elif layout=='columns':back=np.full((rows,2*cols+8),-999.,np.float32);back[:,4:4+2*cols:2]=logical
    else:back=logical.T.copy()
    def tensor(x):return torch.tensor(x.view(np.int32),device='cuda').view(torch.float32)
    source=tensor(back)
    if layout=='packed':logits=source
    elif layout=='rowgap':logits=source[:,:cols]
    elif layout=='columns':logits=source[:,4:4+2*cols:2]
    else:logits=source.transpose(0,1)
    lengths=torch.tensor(raw,device='cuda',dtype=torch.int32)
    initial=np.full(rows*k+16,-777,np.int32);backing=torch.tensor(initial,device='cuda')
    output=backing[8:-8].view(rows,k);alias=output.view(rows,k)
    tensors=(source,logits,lengths,backing,output,alias);ptrs=[t.data_ptr()for t in tensors]
    previous=initial.copy()
    for step in range(2):
        if step:
            raw=np.roll(raw.reshape(-1),1).reshape(raw.shape).copy();lengths.copy_(torch.tensor(raw,device='cuda'))
        old=backing.clone()
        assert torch.ops._C.top_k_per_row_decode(logits,nn,lengths,output,rows,logits.stride(0),logits.stride(1),k)is None
        checksum=int(alias.sum().item())
        np.testing.assert_array_equal(old.cpu().numpy(),previous)
        actual=backing.cpu().numpy();indices=actual[8:-8].reshape(rows,k)
        np.testing.assert_array_equal(actual[:8],initial[:8]);np.testing.assert_array_equal(actual[-8:],initial[-8:])
        bounds=_bounds(raw,nn,two_d);canonical=np.full((rows,k),np.nan,np.float32)
        for r,end in enumerate(bounds):
            count=min(k,int(end));good=indices[r,:count]
            assert len(set(good.tolist()))==count and np.all((good>=0)&(good<end))
            assert np.all(indices[r,count:]==-1)
            if end<=k:np.testing.assert_array_equal(good,np.arange(end,dtype=np.int32))
            else:
                expected=np.argsort(-logical[r,:end],kind='stable')[:k]
                np.testing.assert_array_equal(np.sort(logical[r,good]),np.sort(logical[r,expected]))
                if kind=='unique':assert set(good.tolist())==set(expected.tolist())
            canonical[r,:count]=np.sort(logical[r,good])
        assert checksum==int(indices.astype(np.int64).sum())
        np.testing.assert_array_equal(source.view(torch.int32).cpu().numpy(),back.view(np.int32))
        np.testing.assert_array_equal(lengths.cpu().numpy(),raw)
        assert ptrs==[t.data_ptr()for t in tensors]
        previous=actual.copy()
        if os.environ.get('B1_OUT'):
            stem='topk_%d_%d_%d_%d_%d_%s_%s_s%d'%(rows,cols,k,nn,two_d,layout,kind,step)
            for name,array in [('backing',actual),('input_bits',back.view(np.int32)),('bounds',bounds),('scores',canonical)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)

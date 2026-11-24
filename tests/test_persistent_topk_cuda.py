"""Frozen CUDA persistent-ABI selection, reuse and original-storage checks."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
import vllm._custom_ops  # load Native extension / owned Adapter bindings


@pytest.mark.parametrize('rows,cols,k,shape,layout,kind',[
 (3,600,512,'1d','packed','unique'),(2,1500,512,'2d','gap','unique'),
 (2,2200,1024,'2d','packed','ties'),(2,4200,2048,'1d','gap','unique'),
 (1,17000,512,'2d','packed','unique'),(2,100,512,'2d','packed','short_nonfinite')])
def test_persistent_selection_and_backing(rows,cols,k,shape,layout,kind,max_seq_len=None):
    rng=np.random.default_rng(53)
    logical=np.stack([rng.permutation(cols).astype(np.float32)/8-cols/16 for _ in range(rows)])
    if kind=='ties':logical=(logical.astype(np.int32)%3).astype(np.float32)
    if kind=='short_nonfinite':logical[:]=np.nan
    host=np.full((rows,cols+16),-999.,np.float32)if layout=='gap'else logical.copy()
    host[:,:cols]=logical
    source=torch.tensor(host.view(np.int32),device='cuda').view(torch.float32)
    logits=source[:,:cols]
    raw=np.resize(np.array([0,min(cols,300),cols],np.int32),rows)
    if rows==1:raw[:]=cols
    if kind=='ties':raw[:]=cols
    if max_seq_len is not None:raw=np.minimum(raw,max_seq_len)
    lens_shape=(rows,)if shape=='1d'else(1,rows)
    lengths=torch.tensor(raw.reshape(lens_shape),device='cuda',dtype=torch.int32)
    initial=np.full(rows*k+16,-777,np.int32)
    backing=torch.tensor(initial,device='cuda');output=backing[8:-8].view(rows,k);alias=output.view_as(output)
    scratch=torch.full((1024*1024,),123,device='cuda',dtype=torch.uint8)
    ptrs=[x.data_ptr()for x in(source,lengths,backing,output,alias,scratch)]
    previous=initial.copy()
    for step in range(2):
        if step:
            raw=np.roll(raw,1).copy();lengths.copy_(torch.tensor(raw.reshape(lens_shape),device='cuda'))
        old=backing.clone()
        assert torch.ops._C.persistent_topk(logits,lengths,output,scratch,k,cols if max_seq_len is None else max_seq_len)is None
        checksum=int(alias.sum().item());torch.cuda.synchronize()
        actual=backing.cpu().numpy();indices=actual[8:-8].reshape(rows,k)
        np.testing.assert_array_equal(old.cpu().numpy(),previous)
        np.testing.assert_array_equal(actual[:8],initial[:8]);np.testing.assert_array_equal(actual[-8:],initial[-8:])
        scores=np.full((rows,k),np.nan,np.float32)
        for row,end in enumerate(raw):
            n=min(k,int(end));sel=indices[row,:n]
            assert len(set(sel.tolist()))==n and np.all((sel>=0)&(sel<end))
            assert np.all(indices[row,n:]==-1)
            if end<=k:np.testing.assert_array_equal(sel,np.arange(end,dtype=np.int32))
            else:
                ref=np.argsort(-logical[row,:end],kind='stable')[:k]
                np.testing.assert_array_equal(np.sort(logical[row,sel]),np.sort(logical[row,ref]))
                if kind=='unique':assert set(sel.tolist())==set(ref.tolist())
            scores[row,:n]=np.sort(logical[row,sel])
        assert checksum==int(indices.astype(np.int64).sum())
        np.testing.assert_array_equal(source.view(torch.int32).cpu().numpy(),host.view(np.int32))
        np.testing.assert_array_equal(lengths.cpu().numpy(),raw.reshape(lens_shape))
        assert ptrs==[x.data_ptr()for x in(source,lengths,backing,output,alias,scratch)]
        previous=actual.copy()
        if os.environ.get('B1_OUT'):
            stem='persistent_%d_%d_%d_%s_%s_%s_s%d'%(rows,cols,k,shape,layout,kind,step)
            if max_seq_len is not None:stem+='_max%d'%max_seq_len
            for name,array in [('backing',actual),('scores',scores),('input',host.view(np.int32)),('lengths',raw)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)


@pytest.mark.parametrize('cols,max_seq_len,k',[(32768,32768,2048),(32768,600,512),(600,32768,512)])
def test_independent_admission_boundaries(cols,max_seq_len,k):
    test_persistent_selection_and_backing(3,cols,k,'2d','gap','unique',max_seq_len)


@pytest.mark.parametrize('cols,max_seq_len',[(32769,600),(600,32769),(300000,600),(600,300000)])
def test_out_of_scope_rejected_before_writes(cols,max_seq_len):
    if os.environ.get('B1_ROLE')!='jittor':
        pytest.skip('Adapter Persistent admission policy, not a Native kernel limit')
    logits=torch.arange(cols,device='cuda',dtype=torch.float32).view(1,cols)
    lengths=torch.tensor([min(cols,600)],device='cuda',dtype=torch.int32)
    backing=torch.full((528,),-777,device='cuda',dtype=torch.int32)
    output=backing[8:-8].view(1,512);alias=output.view_as(output)
    workspace=torch.full((1024*1024,),123,device='cuda',dtype=torch.uint8)
    objects=(logits,lengths,backing,output,alias,workspace)
    ptrs=[x.data_ptr()for x in objects]
    old=[x.clone()for x in objects]
    with pytest.raises(NotImplementedError):
        torch.ops._C.persistent_topk(logits,lengths,output,workspace,512,max_seq_len)
    for x,y in zip(objects,old):np.testing.assert_array_equal(x.cpu().numpy(),y.cpu().numpy())
    assert ptrs==[x.data_ptr()for x in objects]

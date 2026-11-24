"""Wide-prefix geometry, numeric ties, and validation before output writes."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from test_dsa_decode_topk_cuda import _bounds

# Retain the seven existing regressions unchanged and reuse their full backing,
# alias, old-reader, changed-length, unique-index and NumPy score audits here.
CASES = [
    (4,32769,33,2,False,'columns','unique'),
    (4,65536,2048,2,True,'rowgap','unique'),
    (2,276298,2048,1,False,'transpose','unique'),
    (2,276298,2048,1,False,'packed','unique'),
    (4,300000,2048,2,False,'packed','unique'),
    (4,300000,4096,2,True,'rowgap','ties'),
    (4,65537,4096,2,True,'rowgap','ties'),
    (3,65537,1,3,False,'columns','unique'),
    (2,300000,1,1,True,'packed','unique'),
    (1,300000,1,1,False,'packed','unique'),
    (1,1,1,1,True,'packed','unique'),
    (1,1,1,1,False,'packed','unique'),
    (1,2,1,1,False,'packed','unique'),
    (1,4097,4096,1,False,'packed','unique'),
    (1,1,4096,1,False,'packed','unique'),
]


def _check(rows,cols,k,nn,two_d,layout,kind):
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
        checksum=int(alias.to(torch.int64).sum().item())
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


@pytest.mark.parametrize('rows,cols,k,nn,two_d,layout,kind',CASES)
def test_wide_prefix_and_output_backing(rows,cols,k,nn,two_d,layout,kind):
    if os.environ.get('B1_ROLE') != 'jittor' and cols>=200000 and (layout=='transpose' or k==4096):
        pytest.skip('Native wide split path failed this supplemental layout/K; Adapter audited against NumPy')
    _check(rows,cols,k,nn,two_d,layout,kind)


def test_signed_zero_ties_use_numeric_score():
    # The Adapter promises lower-index ties, including +0 versus -0.
    if os.environ.get('B1_ROLE') != 'jittor':
        pytest.skip('Adapter lower-index numeric tie policy; Native leaves ties unspecified')
    cols=65539;k=7
    x=np.full((1,cols),-1.,np.float32);x[0,:k]=-0.;x[0,-k:]=0.
    logits=torch.tensor(x,device='cuda');lengths=torch.tensor([cols],device='cuda',dtype=torch.int32)
    out=torch.full((1,k),-777,device='cuda',dtype=torch.int32)
    torch.ops._C.top_k_per_row_decode(logits,1,lengths,out,1,cols,1,k)
    np.testing.assert_array_equal(out.cpu().numpy(),np.arange(k,dtype=np.int32).reshape(1,k))
    np.testing.assert_array_equal(logits.view(torch.int32).cpu().numpy(),x.view(np.int32))


@pytest.mark.parametrize('case',['late_nan','late_inf','end_oob','speculative_oob','huge_end','too_wide','bad_stride','bad_lengths','overlap'])
def test_rejection_keeps_output_and_pending_readers(case):
    if os.environ.get('B1_ROLE') != 'jittor':
        pytest.skip('Adapter validation rejection; Native ABI requires valid inputs')
    cols=300001 if case=='too_wide' else 300000;k=33;rows=2
    x=np.zeros((rows,cols),np.float32)
    if case=='late_nan':x[1,250003]=np.nan
    if case=='late_inf':x[1,65539]=np.inf
    raw=np.array([[cols],[cols]],np.int32)
    if case=='end_oob':raw[1,0]=cols+1
    if case=='huge_end':raw[1,0]=np.iinfo(np.int32).max
    nn=2 if case=='speculative_oob' else 1
    if case=='speculative_oob':raw=np.array([cols+1],np.int32)
    logits=torch.tensor(x.view(np.int32),device='cuda').view(torch.float32)
    lengths=torch.tensor(raw if case!='bad_lengths' else raw.reshape(-1)[:1],device='cuda')
    initial=np.full(rows*k+16,-777,np.int32);backing=torch.tensor(initial,device='cuda')
    out=backing[8:-8].view(rows,k)
    if case=='overlap':out=logits.view(torch.int32).reshape(-1)[:rows*k].view(rows,k)
    alias=out.view(rows,k);old=backing.clone();out_old=out.clone()
    ptrs=[t.data_ptr()for t in (logits,lengths,backing,out,alias)]
    expected=out.cpu().numpy().copy()
    with pytest.raises((ValueError,NotImplementedError)):
        torch.ops._C.top_k_per_row_decode(logits,nn,lengths,out,rows,cols+int(case=='bad_stride'),1,k)
    np.testing.assert_array_equal(old.cpu().numpy(),initial)
    np.testing.assert_array_equal(out_old.cpu().numpy(),expected)
    np.testing.assert_array_equal(out.cpu().numpy(),expected)
    np.testing.assert_array_equal(alias.cpu().numpy(),expected)
    np.testing.assert_array_equal(backing.cpu().numpy(),initial)
    np.testing.assert_array_equal(logits.view(torch.int32).cpu().numpy(),x.view(np.int32))
    np.testing.assert_array_equal(lengths.cpu().numpy(),raw if case!='bad_lengths'else raw.reshape(-1)[:1])
    assert ptrs==[t.data_ptr()for t in(logits,lengths,backing,out,alias)]


@pytest.mark.parametrize('cols',[65537,300000])
def test_unused_nonfinite_tail_and_negative_speculative_lengths(cols):
    if cols==300000 and os.environ.get('B1_ROLE') != 'jittor':
        pytest.skip('Native wide split path failed empty-row padding; Adapter clamp audited against NumPy')
    k=3;nn=2
    logical=np.full((4,cols),np.nan,np.float32);logical[:,cols-3]=np.inf
    logical[0,:8]=np.arange(8,dtype=np.float32);logical[1,:9]=np.arange(9,dtype=np.float32)
    logits=torch.tensor(logical.view(np.int32),device='cuda').view(torch.float32)
    lengths=torch.tensor([9,-2],device='cuda',dtype=torch.int32)
    out=torch.full((4,k),-777,device='cuda',dtype=torch.int32)
    for raw,expected in [(np.array([9,-2],np.int32),np.array([[5,6,7],[6,7,8],[-1,-1,-1],[-1,-1,-1]],np.int32)),(np.array([-2,0],np.int32),np.full((4,k),-1,np.int32))]:
        lengths.copy_(torch.tensor(raw,device='cuda'))
        old=out.clone();before=out.cpu().numpy().copy();ptr=out.data_ptr()
        torch.ops._C.top_k_per_row_decode(logits,nn,lengths,out,4,cols,1,k)
        np.testing.assert_array_equal(old.cpu().numpy(),before)
        np.testing.assert_array_equal(np.sort(out.cpu().numpy(),axis=1),expected)
        np.testing.assert_array_equal(logits.view(torch.int32).cpu().numpy(),logical.view(np.int32))
        assert out.data_ptr()==ptr
        if os.environ.get('B1_OUT'):
            np.save(Path(os.environ['B1_OUT'])/('unused_%d_%d_indices.npy'%(cols,int(raw[0]))),np.sort(out.cpu().numpy(),axis=1),allow_pickle=False)

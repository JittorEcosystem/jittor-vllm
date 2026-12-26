"""Frozen bitwise oracle, caller storage, old readers and safety refusal."""
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('id_dtype',[torch.int32,torch.int64])
@pytest.mark.parametrize('metadata',[(10,13,2,20,23),(10,13,5,20,20),(10,13,2,11,14),
                                     (2**63-7,2**63-4,2,2**63-3,2**63-1)])
def test_bits_alias_guards_old_readers(dtype,id_dtype,metadata):
    if id_dtype == torch.int32 and metadata[0] > 2**31-1:
        pytest.skip('int32 cannot represent this int64 endpoint case')
    width=7; integer=torch.int32 if dtype==torch.float32 else torch.int16
    npint=np.int32 if dtype==torch.float32 else np.int16
    patterns=(np.array([0,0x80000000,1,0x7f800000,0xff800000,0x7fc12345,0xff812345,0x3f800000],np.uint32).view(np.int32)
              if dtype==torch.float32 else np.array([0,0x8000,1,0x7f80,0xff80,0x7fc1,0xffa3,0x3f80] if dtype==torch.bfloat16
                            else [0,32768,1,31744,64512,32705,32767,65535,15360],np.uint16).view(np.int16))
    bits=np.resize(patterns,8*width).reshape(8,width)
    wb=torch.tensor(np.concatenate((np.zeros(1,npint),bits.ravel(),np.zeros(1,npint))),device='cuda',dtype=integer)
    weight=wb[1:-1].view(dtype).reshape(8,width)
    a,b,p,c,d=metadata; limit=2**31-1 if id_dtype==torch.int32 else 2**63-1
    values=[-limit-1,-1,0,a-1,a,b-1,b,c-1,c,d-1,d,min(d+1,limit),a,limit]
    ids_np=np.array(values,dtype=np.int32 if id_dtype==torch.int32 else np.int64)
    ids=torch.tensor(ids_np,device='cuda',dtype=id_dtype)
    backing=torch.full((len(values)+2,width),2.,device='cuda',dtype=dtype)
    out=backing[1:-1]; alias=out.view(-1)
    before=backing.view(integer).cpu().numpy().copy()
    weight_before=wb.cpu().numpy().copy(); ids_before=ids.cpu().numpy().copy()
    pointers=tuple(t.data_ptr() for t in (out,alias,weight,wb,ids,backing))
    expected=np.stack([bits[i-a] if a<=i<b else bits[i-c+b-a+p] if c<=i<d else np.zeros(width,npint) for i in values])
    # All Host snapshots precede the pending reader; no host operation between
    # clone and external CUDA call may accidentally flush that reader.
    old=out.clone()
    assert torch.ops._C.vocab_parallel_embedding(out,ids,weight,*metadata) is None
    checksum=int(alias.view(integer).to(torch.int64).sum().item())
    observed=backing.view(integer).cpu().numpy()
    np.testing.assert_array_equal(observed[1:-1],expected)
    np.testing.assert_array_equal(observed[[0,-1]],before[[0,-1]])
    np.testing.assert_array_equal(old.view(integer).cpu().numpy(),before[1:-1])
    np.testing.assert_array_equal(wb.cpu().numpy(),weight_before)
    np.testing.assert_array_equal(ids.cpu().numpy(),ids_before)
    assert tuple(t.data_ptr() for t in (out,alias,weight,wb,ids,backing)) == pointers
    assert checksum == int(expected.astype(np.int64).sum())
    result=ops.vocab_parallel_embedding(ids,weight,*metadata)
    np.testing.assert_array_equal(result.view(integer).cpu().numpy(),expected)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_empty_ids(dtype):
    weight=torch.empty((0,7),dtype=dtype,device='cuda')
    ids=torch.empty((0,),dtype=torch.int64,device='cuda')
    result=ops.vocab_parallel_embedding(ids,weight,0,0,0,0,0)
    assert tuple(result.shape)==(0,7) and result.dtype==dtype


@pytest.mark.skipif(os.environ.get('B1_ROLE')!='jittor',reason='Adapter-only validation; Native does not guard metadata/overlap')
@pytest.mark.parametrize('case',['dtype','ids_dtype','shape','rank','contig','overlap_weight','overlap_ids','metadata','overflow','negative','cpu','zero_hidden'])
def test_adapter_refusal_preserves_output(case):
    out=torch.full((3,7),2.,device='cuda'); weight=torch.ones((8,7),device='cuda')
    ids=torch.tensor([10,20,-1],dtype=torch.int64,device='cuda'); metadata=[10,13,2,20,23]
    if case=='dtype': weight=weight.to(torch.float16)
    if case=='ids_dtype': ids=ids.to(torch.float32)
    if case=='shape': weight=torch.ones((8,8),device='cuda')
    if case=='rank': ids=ids.reshape(1,3)
    if case=='contig': weight=torch.ones((7,8),device='cuda').transpose(0,1)
    if case=='overlap_weight': out=weight[:3]
    if case=='overlap_ids': ids=out.view(torch.int32).reshape(-1)[:3]
    if case=='metadata': metadata[2]=3
    if case=='overflow': metadata[3]=2**63
    if case=='negative': metadata[2]=-1
    if case=='cpu': ids=ids.cpu()
    if case=='zero_hidden':
        out=torch.empty((3,0),device='cuda'); weight=torch.empty((8,0),device='cuda')
    before=out.cpu().numpy().copy(); ptr=out.data_ptr(); alias=out.view(-1)
    with pytest.raises((ValueError,NotImplementedError,RuntimeError)):
        torch.ops._C.vocab_parallel_embedding(out,ids,weight,*metadata)
    assert out.data_ptr()==alias.data_ptr()==ptr
    np.testing.assert_array_equal(out.cpu().numpy(),before)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('width',[1,7])
def test_more_than_65535_tokens(dtype,width):
    # A flattened launch must not inherit CUDA's 65535-block Y-axis limit.
    count=65537; integer=torch.int32 if dtype==torch.float32 else torch.int16
    npint=np.int32 if dtype==torch.float32 else np.int16
    bits=np.arange(8*width,dtype=npint).reshape(8,width)
    weight=torch.tensor(bits,device='cuda',dtype=integer).view(dtype)
    values=np.resize(np.array([-1,9,10,12,13,19,20,22,23,2**63-1],np.int64),count)
    ids=torch.tensor(values,device='cuda',dtype=torch.int64)
    backing=torch.full((count+2,width),2.,device='cuda',dtype=dtype)
    out=backing[1:-1]; ptr=out.data_ptr()
    before=backing.view(integer).cpu().numpy().copy()
    expected=np.stack([bits[i-10] if 10<=i<13 else bits[i-20+5] if 20<=i<23 else np.zeros(width,npint) for i in values])
    assert torch.ops._C.vocab_parallel_embedding(out,ids,weight,10,13,2,20,23) is None
    observed=backing.view(integer).cpu().numpy()
    np.testing.assert_array_equal(observed[1:-1],expected)
    np.testing.assert_array_equal(observed[[0,-1]],before[[0,-1]])
    assert out.data_ptr()==ptr

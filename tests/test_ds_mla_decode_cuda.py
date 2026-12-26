"""Frozen DS-MLA Decode ABI outputs, byte cache and caller storage."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops  # Load the original Native extension, as the official wrapper does.

NAME='fused_kimi_k3_mla_decode_q_concat_ds_mla_insert'


def bits(t):return t.view(torch.int16).cpu().numpy().copy()
def bytes_(t):return t.cpu().numpy().copy()


def fixture(tokens,heads,page,layout,negative=False):
    rng=np.random.default_rng(6317+tokens)
    def query(width):
        shape=(heads,tokens,width+16)if layout=='head_major'else(tokens,heads,width+16)
        raw=rng.integers(0,65536,shape,dtype=np.uint16)
        if raw.size:raw.reshape(-1)[:6]=[0,0x8000,0x7fc1,0xffc3,0x7f80,0xff80]
        base=torch.tensor(raw.view(np.int16),device='cuda',dtype=torch.int16).view(torch.bfloat16)
        view=base[...,8:width+8]
        if layout=='head_major':view=view.transpose(0,1)
        # Place NaN payloads and signed zeros inside the copied rows.
        if tokens and heads:
            payload=torch.tensor(np.array([0,0x8000,0x7fc1,0xffc3,0x7f80,0xff80],np.uint16).view(np.int16),device='cuda').view(torch.bfloat16)
            view[0,0,:6].copy_(payload)
        return base,view
    qnb,qn=query(512);qpb,qp=query(64)
    raw=rng.uniform(-3,3,(tokens,512)).astype(np.float32)
    if tokens:raw[0,:128]=0
    latent=torch.tensor(raw,device='cuda',dtype=torch.bfloat16)
    pebase=torch.tensor(rng.uniform(-2,2,(tokens,80)).astype(np.float32),device='cuda',dtype=torch.bfloat16)
    pe=pebase[:,8:72]
    blocks=max(2,(tokens+page-1)//page+1)
    cachebase=torch.full((blocks*(page+1)*672+32,),165,device='cuda',dtype=torch.uint8)
    container=cachebase[16:-16].view(blocks,page+1,672)
    cache=container[:,:page,:656]
    outbase=torch.full((tokens*heads*576+16,),-7.,device='cuda',dtype=torch.bfloat16)
    out=outbase[8:-8].view(tokens,heads,576)
    slot_np=np.arange(tokens,dtype=np.int64)
    slot_np[::2]=-1
    if negative:slot_np[:]=-1
    slots=torch.tensor(slot_np,device='cuda',dtype=torch.int64)
    return [qn,qp,latent,pe,out,cache,slots],(qnb,qpb,pebase,outbase,cachebase),slot_np


@pytest.mark.parametrize('tokens,heads,page,layout,negative',[
 (4,2,8,'packed',False),(9,3,1,'head_major',False),(3,1,4,'padded',True)])
def test_frozen_bits_bytes_aliases_and_two_updates(tokens,heads,page,layout,negative):
    args,bases,slot_np=fixture(tokens,heads,page,layout,negative)
    qn,qp,latent,pe,out,cache,slots=args
    qnb,qpb,pebase,outbase,cachebase=bases
    aliases=[out[:],cache[:]]
    pointers=[v.data_ptr()for v in (*args,*bases,*aliases)]
    frozen=[bits(v)for v in [qn,qp,latent,pe]]
    expected=np.concatenate(frozen[:2],axis=-1)
    old_cache=bytes_(cachebase);old_out=bits(outbase)
    fn=getattr(torch.ops._C,NAME)
    for step in range(2):
        if step:
            slot_np=np.roll(slot_np,1).copy()
            slots.copy_(torch.tensor(slot_np,device='cuda'))
        readers=[cachebase.clone(),cachebase.to(torch.int32)+7,outbase.clone()]
        assert fn(*args,page)is None
        actual=bits(aliases[0]);cache_array=bytes_(aliases[1]);all_cache=bytes_(cachebase)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(bytes_(readers[0]),old_cache)
        np.testing.assert_array_equal(bytes_(readers[1]),old_cache.astype(np.int32)+7)
        np.testing.assert_array_equal(bits(readers[2]),old_out)
        np.testing.assert_array_equal(bits(outbase)[:8],old_out[:8])
        np.testing.assert_array_equal(bits(outbase)[-8:],old_out[-8:])
        previous=old_cache[16:-16].reshape(-1,page+1,672)
        current=all_cache[16:-16].reshape(-1,page+1,672)
        active={int(s)for s in slot_np if s>=0}
        for block in range(current.shape[0]):
            for row in range(page+1):
                if row>=page or block*page+row not in active:
                    np.testing.assert_array_equal(current[block,row],previous[block,row])
                else:np.testing.assert_array_equal(current[block,row,656:],previous[block,row,656:])
        np.testing.assert_array_equal(all_cache[:16],old_cache[:16])
        np.testing.assert_array_equal(all_cache[-16:],old_cache[-16:])
        for token,slot in enumerate(slot_np):
            if slot>=0:np.testing.assert_array_equal(cache_array[slot//page,slot%page,528:].copy().view(np.int16),frozen[3][token])
        for tensor,original in zip([qn,qp,latent,pe],frozen):np.testing.assert_array_equal(bits(tensor),original)
        assert pointers==[v.data_ptr()for v in (*args,*bases,*aliases)]
        if os.environ.get('B1_OUT'):
            np.savez(Path(os.environ['B1_OUT'])/f'decode_{tokens}_{heads}_{page}_{layout}_{negative}_s{step}.npz',
                     query=actual,cache=all_cache,ql_nope=frozen[0],q_pe=frozen[1],latent=frozen[2],k_pe=frozen[3],slots=slot_np)
        old_cache=all_cache.copy();old_out=bits(outbase)


@pytest.mark.parametrize('case',['slot_upper','slot_duplicate','nonfinite','dtype','rope_pair','rope',
                                 'out_input_alias','cache_input_alias','out_cache_alias','block','cache_rows'])
def test_adapter_invalid_input_preserves_output_and_cache(case):
    if os.environ.get('B1_ROLE')!='jittor':pytest.skip('Adapter admission guards; not a safe Native negative-domain call')
    args,bases,_=fixture(4,2,8,'packed')
    page=8;kwargs={}
    if case=='slot_upper':args[6].copy_(torch.tensor([-1,0,-1,1000],device='cuda'))
    if case=='slot_duplicate':args[6].copy_(torch.tensor([-1,0,-1,0],device='cuda'))
    if case=='nonfinite':args[2][1,0]=float('nan')
    if case=='dtype':args[0]=args[0].to(torch.float16)
    if case=='rope_pair':kwargs['position_ids']=torch.zeros(4,dtype=torch.int64,device='cuda')
    if case=='rope':kwargs.update(position_ids=torch.zeros(4,dtype=torch.int64,device='cuda'),cos_sin_cache=torch.ones((1,64),device='cuda'))
    if case=='out_input_alias':
        shared=torch.zeros((4,2,576),device='cuda',dtype=torch.bfloat16)
        args[0]=shared[...,:512];args[4]=shared
    if case=='cache_input_alias':args[2]=bases[4][16:16+4096].view(torch.bfloat16).view(4,512)
    if case=='out_cache_alias':args[4]=bases[4][16:16+9216].view(torch.bfloat16).view(4,2,576)
    if case=='block':page=4
    if case=='cache_rows':args[5]=args[5][...,:655]
    before_out=bits(bases[3]);before_cache=bytes_(bases[4])
    actual_out_before=bits(args[4]);actual_cache_before=bytes_(args[5])
    with pytest.raises((ValueError,NotImplementedError)):
        getattr(torch.ops._C,NAME)(*args,page,**kwargs)
    np.testing.assert_array_equal(bits(bases[3]),before_out)
    np.testing.assert_array_equal(bytes_(bases[4]),before_cache)
    np.testing.assert_array_equal(bits(args[4]),actual_out_before)
    np.testing.assert_array_equal(bytes_(args[5]),actual_cache_before)


def test_adapter_empty_batch_preserves_guards():
    if os.environ.get('B1_ROLE')!='jittor':pytest.skip('Native zero-grid behavior is outside this adapter boundary check')
    args,bases,_=fixture(0,2,8,'packed')
    before=bytes_(bases[-1]);out=bits(bases[-2])
    assert getattr(torch.ops._C,NAME)(*args,8)is None
    np.testing.assert_array_equal(bytes_(bases[-1]),before)
    np.testing.assert_array_equal(bits(bases[-2]),out)


def test_pending_unmaterialized_output_and_cache_clones():
    args,bases,_=fixture(4,2,8,'packed')
    # Keep snapshots pending: no data_ptr/CPU read of these buffers beforehand.
    old_cache=bases[4].clone();old_out=bases[3].clone()
    assert getattr(torch.ops._C,NAME)(*args,8)is None
    np.testing.assert_array_equal(bytes_(old_cache),np.full(tuple(bases[4].shape),165,np.uint8))
    minus_seven=np.array([-7.],np.float32).view(np.uint32)[0]>>16
    np.testing.assert_array_equal(bits(old_out).view(np.uint16),np.full(tuple(bases[3].shape),minus_seven,np.uint16))

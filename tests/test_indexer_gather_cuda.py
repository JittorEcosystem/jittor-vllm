"""Real Native/Jittor raw-byte ABI tests; not an official FP8 roundtrip PASS."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


def array(t):
    return t.detach().cpu().numpy().copy()


def save(name, value):
    if os.environ.get('B1_OUT'):
        np.save(Path(os.environ['B1_OUT'])/(name+'.npy'), value)


def oracle(raw, table, cu, capacity, page):
    k = np.full((capacity,128),123,np.uint8)
    s = np.full((capacity,4),123,np.uint8)
    packed = raw.reshape(raw.shape[0],page*132)
    for row,(begin,end) in enumerate(zip(cu,cu[1:])):
        for token in range(int(begin),int(end)):
            local=token-int(begin);block=int(table[row,local//page]);offset=local%page
            k[token]=packed[block,offset*128:(offset+1)*128]
            s[token]=packed[block,page*128+offset*4:page*128+(offset+1)*4]
    return k,s


@pytest.mark.parametrize('page,counts,extra',[
    (4,[0,3,0,6],4),(16,[3,3,3],4),(64,[17],0),
    (64,[31],1),(64,[32],0),(64,[63],0),(64,[64],1),
    (64,[127],0),(64,[128],2),(64,[255],1),(64,[256],0),
    (64,[511],0),(64,[512],3),(64,[0,0],7),
])
@pytest.mark.parametrize('offset_view',[False,True])
@torch.inference_mode()
def test_raw_bytes_mapping_padding_and_storage(page,counts,extra,offset_view):
    blocks=12;width=max(1,max((n+page-1)//page for n in counts))
    cu=np.array([0]+list(np.cumsum(counts)),np.int32);capacity=int(cu[-1])+extra
    rng=np.random.default_rng(91+page+capacity)
    shape=(blocks,3,page,132) if offset_view else (blocks,page,132)
    data=rng.integers(0,256,shape,dtype=np.uint8)
    parent=torch.tensor(data,device='cuda');cache=parent[:,1] if offset_view else parent
    # Unused entries are intentionally invalid; only referenced blocks matter.
    table=np.full((len(counts),width),-123,np.int32)
    for r,n in enumerate(counts):
        used=(n+page-1)//page
        table[r,:used]=(np.arange(used)*5+r*3+2)%blocks
    bt=torch.tensor(table,device='cuda');boundaries=torch.tensor(cu,device='cuda')
    kp=torch.full((capacity+2,128),123,dtype=torch.uint8,device='cuda')
    sp=torch.full((capacity+2,4),123,dtype=torch.uint8,device='cuda')
    k=kp[1:capacity+1];scale=sp[1:capacity+1]
    aliases=(kp.view(-1),sp.view(-1));pointers=[x.data_ptr() for x in (cache,k,scale,*aliases)]
    raw=array(cache);before=array(parent);bt_before=array(bt);cu_before=array(boundaries)
    name=f'p{page}_n{capacity}_v{offset_view}_r{len(counts)}'
    for repeat in range(2):
        expected_k,expected_s=oracle(raw,table,cu,capacity,page)
        old_k=kp.clone();old_s=sp.clone()
        consumer_k=kp.to(torch.int32)+7;consumer_s=sp.to(torch.int32)+9
        previous_k=array(kp) if repeat else np.full((capacity+2,128),123,np.uint8)
        previous_s=array(sp) if repeat else np.full((capacity+2,4),123,np.uint8)
        assert ops.cp_gather_indexer_k_quant_cache(cache,k,scale,bt,boundaries) is None
        actual_k=array(k);actual_s=array(scale)
        np.testing.assert_array_equal(actual_k,expected_k)
        np.testing.assert_array_equal(actual_s,expected_s)
        np.testing.assert_array_equal(array(old_k),previous_k)
        np.testing.assert_array_equal(array(old_s),previous_s)
        np.testing.assert_array_equal(array(consumer_k),previous_k.astype(np.int32)+7)
        np.testing.assert_array_equal(array(consumer_s),previous_s.astype(np.int32)+9)
        for dest in (kp,sp):
            np.testing.assert_array_equal(array(dest)[[0,-1]],123)
        np.testing.assert_array_equal(array(aliases[0]),array(kp).reshape(-1))
        np.testing.assert_array_equal(array(aliases[1]),array(sp).reshape(-1))
        assert pointers==[x.data_ptr() for x in (cache,k,scale,*aliases)]
        np.testing.assert_array_equal(array(parent),before)
        np.testing.assert_array_equal(array(bt),bt_before)
        np.testing.assert_array_equal(array(boundaries),cu_before)
        save(name+f'_k{repeat}',actual_k);save(name+f'_scale{repeat}',actual_s)
        # Change request->physical mapping with the same shape for next call.
        active=table>=0;table[active]=(table[active]+1)%blocks
        bt=torch.tensor(table,device='cuda');bt_before=array(bt)
    save(name+'_cache',raw)


@pytest.mark.parametrize('page',[4,64])
@torch.inference_mode()
def test_existing_writer_to_gather_without_fp8_tensor(page):
    tokens=17;blocks=8
    values=(np.arange(tokens*128,dtype=np.float32).reshape(tokens,128)%193-96)/8
    k=torch.tensor(values,dtype=torch.bfloat16,device='cuda')
    cache=torch.full((blocks,page,132),19,dtype=torch.uint8,device='cuda')
    slots=np.arange(tokens,dtype=np.int64)
    mapping=torch.tensor(slots,device='cuda')
    ops.indexer_k_quant_and_cache(k,cache,mapping,128,'ue8m0')
    raw=array(cache)
    table=np.arange((tokens+page-1)//page,dtype=np.int32)[None,:]
    cu=np.array([0,tokens],np.int32)
    dst=torch.full((tokens+3,128),123,dtype=torch.uint8,device='cuda')
    scale=torch.full((tokens+3,4),123,dtype=torch.uint8,device='cuda')
    assert ops.cp_gather_indexer_k_quant_cache(cache,dst,scale,
        torch.tensor(table,device='cuda'),torch.tensor(cu,device='cuda')) is None
    ek,es=oracle(raw,table,cu,tokens+3,page)
    np.testing.assert_array_equal(array(dst),ek);np.testing.assert_array_equal(array(scale),es)
    np.testing.assert_array_equal(array(cache),raw)
    save(f'writer_p{page}_cache',raw);save(f'writer_p{page}_gather_k',array(dst));save(f'writer_p{page}_gather_scale',array(scale))


@pytest.mark.skipif(os.environ.get('B1_ROLE')!='jittor',
    reason='Adapter rejects unsafe or unsupported Native preconditions before stores')
@pytest.mark.parametrize('case',[
    'negative_block','upper_block','negative_cu','nonzero_start','descending_cu',
    'cu_over_capacity','table_too_short','table_rank','cu_shape','int64_table',
    'int64_cu','strided_table','strided_cu','wrong_cache_dtype','wrong_key_dtype',
    'wrong_scale_dtype','width','scale_shape','cache_shape','strided_cache',
    'strided_key','strided_scale','unaligned_cache','unaligned_key','unaligned_scale',
    'output_overlap','cache_overlap','table_overlap','cu_overlap','cpu_metadata',
    'zero_capacity','zero_requests',
])
@torch.inference_mode()
def test_rejected_domains_never_modify_buffers(case):
    cache=torch.full((3,64,132),19,dtype=torch.uint8,device='cuda')
    k=torch.full((4,128),123,dtype=torch.uint8,device='cuda')
    scale=torch.full((4,4),123,dtype=torch.uint8,device='cuda')
    table=torch.tensor([[0],[1]],dtype=torch.int32,device='cuda')
    cu=torch.tensor([0,2,4],dtype=torch.int32,device='cuda');reject=True
    if case=='negative_block':table=torch.tensor([[0],[-1]],dtype=torch.int32,device='cuda')
    elif case=='upper_block':table=torch.tensor([[0],[3]],dtype=torch.int32,device='cuda')
    elif case=='negative_cu':cu=torch.tensor([0,-1,4],dtype=torch.int32,device='cuda')
    elif case=='nonzero_start':cu=torch.tensor([1,2,4],dtype=torch.int32,device='cuda')
    elif case=='descending_cu':cu=torch.tensor([0,4,2],dtype=torch.int32,device='cuda')
    elif case=='cu_over_capacity':cu=torch.tensor([0,2,5],dtype=torch.int32,device='cuda')
    elif case=='table_too_short':cu=torch.tensor([0,65,65],dtype=torch.int32,device='cuda');k=torch.full((65,128),123,dtype=torch.uint8,device='cuda');scale=torch.full((65,4),123,dtype=torch.uint8,device='cuda')
    elif case=='table_rank':table=table.view(-1)
    elif case=='cu_shape':cu=cu[:2]
    elif case=='int64_table':table=table.to(torch.int64)
    elif case=='int64_cu':cu=cu.to(torch.int64)
    elif case=='strided_table':table=torch.zeros((2,2),dtype=torch.int32,device='cuda')[:,::2]
    elif case=='strided_cu':cu=torch.tensor([0,0,2,0,4,0],dtype=torch.int32,device='cuda')[::2]
    elif case=='wrong_cache_dtype':cache=cache.to(torch.int8)
    elif case=='wrong_key_dtype':k=k.to(torch.int8)
    elif case=='wrong_scale_dtype':scale=scale.to(torch.int32)
    elif case=='width':k=k[:,:64]
    elif case=='scale_shape':scale=scale[:3]
    elif case=='cache_shape':cache=cache[:,:,:128]
    elif case=='strided_cache':cache=torch.full((3,64,264),19,dtype=torch.uint8,device='cuda')[:,:,::2]
    elif case=='strided_key':k=torch.full((4,256),123,dtype=torch.uint8,device='cuda')[:,::2]
    elif case=='strided_scale':scale=torch.full((4,8),123,dtype=torch.uint8,device='cuda')[:,::2]
    elif case=='unaligned_cache':cache=torch.full((3*64*132+1,),19,dtype=torch.uint8,device='cuda')[1:].view(3,64,132)
    elif case=='unaligned_key':k=torch.full((4*128+1,),123,dtype=torch.uint8,device='cuda')[1:].view(4,128)
    elif case=='unaligned_scale':scale=torch.full((17,),123,dtype=torch.uint8,device='cuda')[1:].view(4,4)
    elif case=='output_overlap':scale=k.view(-1)[:16].view(4,4)
    elif case=='cache_overlap':k=cache.view(-1)[:512].view(4,128)
    elif case=='table_overlap':table=k.view(torch.int32).view(-1)[:2].view(2,1)
    elif case=='cu_overlap':cu=k.view(torch.int32).view(-1)[:3]
    elif case=='cpu_metadata':cu=cu.cpu()
    elif case=='zero_capacity':k=k[:0];scale=scale[:0];cu=torch.tensor([0,0,0],dtype=torch.int32,device='cuda');reject=False
    elif case=='zero_requests':table=table[:0];cu=cu[:1];reject=False
    tensors=(cache,k,scale,table,cu);before=[array(t) for t in tensors]
    ptrs=[t.data_ptr() for t in tensors];aliases=[t for t in tensors]
    if reject:
        with pytest.raises((ValueError,NotImplementedError)):
            ops.cp_gather_indexer_k_quant_cache(*tensors)
    else:assert ops.cp_gather_indexer_k_quant_cache(*tensors) is None
    assert ptrs==[t.data_ptr() for t in tensors]
    for t,alias,old in zip(tensors,aliases,before):
        np.testing.assert_array_equal(array(t),old);np.testing.assert_array_equal(array(alias),old)


# Exercise the same JIT helper used by the production search, without allocating
# a giant table or dereferencing a large CUDA address. The two inputs are i32;
# the helper must widen before evaluating the midpoint.
from vllm.triton_utils import triton, tl
from jittor_vllm.cuda_indexer_gather import _request_midpoint


@triton.jit
def _midpoint_boundary(PAIRS, RESULT, OLD, COUNT: tl.constexpr):
    i=tl.arange(0,16)
    lo=tl.load(PAIRS+2*i,mask=i<COUNT,other=0)
    hi=tl.load(PAIRS+2*i+1,mask=i<COUNT,other=0)
    value=_request_midpoint(lo,hi)
    tl.store(RESULT+i,value,mask=i<COUNT)
    # Preserve the reported old arithmetic counterexample, not a public op.
    tl.store(OLD+i,(lo+hi)//2,mask=i<COUNT)


@torch.inference_mode()
def test_production_midpoint_int32_limit_without_large_allocations():
    pairs=np.array([(0,0),(0,2147483647),(1073741823,1073741824),
                    (1073741824,1073741825),(2147483646,2147483647),
                    (2147483647,2147483647),(1,2147483647),(0,1)],np.int32)
    expected=np.array([int(lo)+(int(hi)-int(lo))//2 for lo,hi in pairs],np.int64)
    inp=torch.tensor(pairs,device='cuda');before=array(inp);ptr=inp.data_ptr()
    result=torch.full((len(pairs)+2,),-123,dtype=torch.int64,device='cuda')
    old=torch.empty((len(pairs),),dtype=torch.int32,device='cuda')
    target=result[1:-1];alias=result.view(-1);out_ptr=target.data_ptr()
    _midpoint_boundary[(1,)](inp,target,old,COUNT=len(pairs),num_warps=4)
    np.testing.assert_array_equal(array(target),expected)
    assert int(array(old)[3])==-1073741823
    np.testing.assert_array_equal(array(result)[[0,-1]],-123)
    np.testing.assert_array_equal(array(alias),array(result))
    np.testing.assert_array_equal(array(inp),before)
    assert inp.data_ptr()==ptr and target.data_ptr()==out_ptr
    save('midpoint_inputs',pairs);save('midpoint_safe',array(target));save('midpoint_original_overflow',array(old))

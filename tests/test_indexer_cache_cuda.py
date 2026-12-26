"""Real opaque FP8 bytes, scales and caller-owned backing of indexer writes."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops


def array(t):return t.detach().cpu().numpy().copy()
def save(name,a):
    if os.environ.get('B1_OUT'):np.save(Path(os.environ['B1_OUT'])/(name+'.npy'),a)


@pytest.mark.parametrize('page',[1,4,64])
@pytest.mark.parametrize('offset_view',[False,True])
@torch.inference_mode()
def test_quantized_bytes_scale_layout_and_backing(page,offset_view):
    blocks=16;capacity=blocks*page;tokens=min(11,capacity)
    rng=np.random.default_rng(44)
    values=rng.normal(size=(tokens,128)).astype(np.float32)
    values[0]=0.;values[0,1::2]=-0.;values[1]*=1e-7;values[5]*=1e30
    values[3]*=448.;values[4]=np.resize(np.array([1.0625,-1.0625,1.1875,-1.1875,448.,-448.,0.,-0.],dtype=np.float32),128)
    slots=np.array([capacity-1,0,-1]+list(range(1,tokens-2)),dtype=np.int64)
    k=torch.tensor(values,dtype=torch.bfloat16,device='cuda');mapping=torch.tensor(slots,dtype=torch.int64,device='cuda')
    parent=torch.full((blocks,3, page,132) if offset_view else (blocks,page,132),19,dtype=torch.uint8,device='cuda')
    cache=parent[:,1] if offset_view else parent
    alias=parent.view(-1);ptr=cache.data_ptr();identity=id(cache);before=array(parent);key_before=k.float().cpu().numpy().copy();slots_before=array(mapping)
    snapshots=[]
    for repeat in range(3):
        if repeat==2:
            k=torch.tensor(values*2,dtype=torch.bfloat16,device='cuda')
            key_before=k.float().cpu().numpy().copy()
        previous=array(parent)
        old=parent.clone();consumer=parent.to(torch.int32)+3
        assert ops.indexer_k_quant_and_cache(k,cache,mapping,128,'ue8m0') is None
        current=array(parent);snapshots.append(current)
        assert id(cache)==identity and cache.data_ptr()==ptr
        np.testing.assert_array_equal(array(alias),current.reshape(-1))
        np.testing.assert_array_equal(array(old),previous)
        np.testing.assert_array_equal(array(consumer),previous.astype(np.int32)+3)
        np.testing.assert_array_equal(array(mapping),slots_before)
        np.testing.assert_array_equal(k.float().cpu().numpy(),key_before)
        target=current[:,1].reshape(blocks,-1) if offset_view else current.reshape(blocks,-1)
        untouched=np.ones((blocks,page*132),dtype=bool)
        for i,slot in enumerate(slots):
            if slot<0:continue
            b,t=divmod(int(slot),page)
            untouched[b,t*128:t*128+128]=False
            untouched[b,page*128+t*4:page*128+(t+1)*4]=False
            scale=target[b,page*128+t*4:page*128+(t+1)*4].copy().view(np.float32)[0]
            assert np.isfinite(scale) and scale>0
            assert (scale.view(np.uint32)&np.uint32(0x7fffff))==0
            assert np.max(np.abs(key_before[i]).astype(np.float64))/float(scale)<=448.00001
        np.testing.assert_array_equal(target[untouched],np.full(int(untouched.sum()),19,np.uint8))
        if offset_view:
            np.testing.assert_array_equal(current[:,0],before[:,0]);np.testing.assert_array_equal(current[:,2],before[:,2])
        # Row4 has amax448 (or896 on overwrite): nearest-even E4M3 ties.
        b,t=divmod(int(slots[4]),page)
        np.testing.assert_array_equal(target[b,t*128:t*128+8],np.array([0x38,0xb8,0x3a,0xba,0x7e,0xfe,0,0x80],np.uint8))
        if repeat==1:np.testing.assert_array_equal(current,snapshots[0])
        if repeat==2:assert not np.array_equal(current,snapshots[0])
        save(f'p{page}_v{offset_view}_keys{repeat}',key_before)
        save(f'p{page}_v{offset_view}_parent{repeat}',current)
        save(f'p{page}_v{offset_view}_cache{repeat}',array(cache))
    save(f'p{page}_v{offset_view}_keys',key_before);save(f'p{page}_v{offset_view}_slots',slots_before)


@pytest.mark.skipif(os.environ.get('B1_ROLE')!='jittor',reason='Adapter rejection of unsafe/unsupported domains, not Native undefined-input execution')
@pytest.mark.parametrize('case',['negative_padding','upper','duplicate','int32_slots','short_slots','fp16','fp32','q64','format','nan','inf','key_shape','strided_key','cache_dtype','cache_shape','page','strided_cache','unaligned_cache','cpu_slot','empty'])
@torch.inference_mode()
def test_guarded_domains_preserve_cache(case):
    k=torch.ones((2,128),dtype=torch.bfloat16,device='cuda');cache=torch.full((2,4,132),19,dtype=torch.uint8,device='cuda')
    slots=torch.tensor([0,1],dtype=torch.int64,device='cuda');q=128;fmt='ue8m0';expect_error=True
    if case=='negative_padding':slots=torch.tensor([-1,-99],dtype=torch.int64,device='cuda');expect_error=False
    elif case=='upper':slots=torch.tensor([0,8],dtype=torch.int64,device='cuda')
    elif case=='duplicate':slots=torch.tensor([1,1],dtype=torch.int64,device='cuda')
    elif case=='int32_slots':slots=slots.to(torch.int32)
    elif case=='short_slots':slots=slots[:1]
    elif case=='fp16':k=k.to(torch.float16)
    elif case=='fp32':k=k.to(torch.float32)
    elif case=='q64':q=64
    elif case=='format':fmt='float32'
    elif case=='nan':k[0,0]=float('nan')
    elif case=='inf':k[0,0]=float('inf')
    elif case=='key_shape':k=torch.ones((2,64),dtype=torch.bfloat16,device='cuda')
    elif case=='strided_key':k=torch.ones((2,256),dtype=torch.bfloat16,device='cuda')[:,::2]
    elif case=='cache_dtype':cache=cache.to(torch.int8)
    elif case=='cache_shape':cache=cache[:,:,:128]
    elif case=='page':cache=torch.full((2,3,132),19,dtype=torch.uint8,device='cuda')
    elif case=='strided_cache':cache=torch.full((2,4,264),19,dtype=torch.uint8,device='cuda')[:,:,::2]
    elif case=='unaligned_cache':cache=torch.full((2*4*132+1,),19,dtype=torch.uint8,device='cuda')[1:].view(2,4,132)
    elif case=='cpu_slot':slots=slots.cpu()
    elif case=='empty':k=k[:0];slots=slots[:0];expect_error=False
    before=array(cache);alias=cache;ptr=cache.data_ptr()
    if expect_error:
        with pytest.raises((ValueError,NotImplementedError)):
            ops.indexer_k_quant_and_cache(k,cache,slots,q,fmt)
    else:assert ops.indexer_k_quant_and_cache(k,cache,slots,q,fmt) is None
    assert ptr==cache.data_ptr()==alias.data_ptr()
    np.testing.assert_array_equal(array(cache),before)
    np.testing.assert_array_equal(array(alias),before)


@pytest.mark.parametrize('bad_format',[np.array('ue8m0'),7],ids=['numpy_scalar_string','integer'])
@torch.inference_mode()
def test_format_type_errors_preserve_backing(bad_format):
    k=torch.ones((2,128),dtype=torch.bfloat16,device='cuda')
    cache=torch.full((2,4,132),19,dtype=torch.uint8,device='cuda')
    slots=torch.tensor([0,1],dtype=torch.int64,device='cuda')
    before=array(cache);alias=cache.view(-1);ptr=cache.data_ptr()
    with pytest.raises((TypeError,RuntimeError)):
        ops.indexer_k_quant_and_cache(k,cache,slots,128,bad_format)
    assert cache.data_ptr()==ptr==alias.data_ptr()
    np.testing.assert_array_equal(array(cache),before)
    np.testing.assert_array_equal(array(alias),before.reshape(-1))

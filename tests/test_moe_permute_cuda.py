"""Frozen metadata, scratch backing, sequential reduction and rejection cases."""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import MoEPermuteScratch,moe_permute,moe_unpermute


def array(t):return t.detach().float().cpu().numpy().copy()
def save(n,a):
    if os.environ.get('B1_OUT'):np.save(Path(os.environ['B1_OUT'])/(n+'.npy'),a)


@pytest.mark.parametrize('tokens,width,topk,experts',[(4,128,4,16),(1,128,2,16),(7,128,6,16),(33,2048,2,64),(5,7168,8,64),(1025,128,6,64),(4997,128,8,256),(5000,128,8,256)])
@pytest.mark.parametrize('scratch',[False,True])
@torch.inference_mode()
def test_frozen_sort_offsets_scratch_and_unpermute(tokens,width,topk,experts,scratch):
    rng=np.random.default_rng(45)
    x=torch.tensor(rng.normal(size=(tokens,width)).astype(np.float32),device='cuda',dtype=torch.bfloat16)
    x_before=array(x);routes=np.stack([rng.choice(experts,size=topk,replace=False) for _ in range(tokens)]).astype(np.int32)
    extra=min(3,5000-tokens)
    state=MoEPermuteScratch(tokens+extra,topk,experts,experts,x.device,width,x.dtype) if scratch else None
    fields=['permuted_hidden_states','expert_first_token_offset','permuted_idx','inv_permuted_idx','permuted_experts_id','sorted_row_idx','topk_ids_for_sort']
    if state:
        for n in fields:getattr(state,n).fill_(77)
        pointers={n:getattr(state,n).data_ptr() for n in fields}
    for rep,shift in enumerate([0,0,1]):
        ids=(routes+shift)%experts;mapping=torch.tensor(ids,device='cuda',dtype=torch.int32)
        previous={n:array(getattr(state,n)) for n in fields} if state else {}
        old={n:getattr(state,n).clone() for n in fields} if state else {}
        result=moe_permute(x,None,mapping,experts,scratch=state)
        perm,scale,offsets,inv,order=result;assert scale is None
        expected_order=np.argsort(ids.reshape(-1),kind='stable').astype(np.int32)
        sorted_ids=ids.reshape(-1)[expected_order]
        expected_inv=np.argsort(expected_order).astype(np.int32)
        expected_offsets=np.searchsorted(sorted_ids,np.arange(experts+1))
        np.testing.assert_array_equal(array(perm),x_before[expected_order//topk])
        np.testing.assert_array_equal(array(offsets),expected_offsets)
        np.testing.assert_array_equal(array(inv),expected_inv)
        np.testing.assert_array_equal(array(order),expected_order)
        np.testing.assert_array_equal(array(x),x_before)
        tag=f'{tokens}_{width}_{topk}_{experts}_{scratch}_{rep}'
        for n,t in zip(['perm','offsets','inv','order'],[perm,offsets,inv,order]):save(tag+'_'+n,array(t))
        if state:
            for n in fields:assert getattr(state,n).data_ptr()==pointers[n]
            np.testing.assert_array_equal(array(state.permuted_experts_id)[:tokens*topk],sorted_ids)
            np.testing.assert_array_equal(array(state.sorted_row_idx)[:tokens*topk],expected_order)
            np.testing.assert_array_equal(array(state.topk_ids_for_sort),np.full((tokens+extra)*topk,77))
            for n in ['permuted_idx','inv_permuted_idx','permuted_experts_id','sorted_row_idx']:
                np.testing.assert_array_equal(array(getattr(state,n))[tokens*topk:],np.full(extra*topk,77))
            np.testing.assert_array_equal(array(state.permuted_hidden_states)[tokens*topk*width:],np.full(extra*topk*width,77))
            for n in fields:np.testing.assert_array_equal(array(old[n]),previous[n])
            for n in ['permuted_experts_id','sorted_row_idx','topk_ids_for_sort']:save(tag+'_'+n,array(getattr(state,n)))
        gemm=rng.normal(size=(tokens*topk,width)).astype(np.float32)
        if tokens>1024:
            # Large-row storage fixtures use bounded magnitudes; the two
            # original5000-row tests retain their unmodified random GEMM data.
            gemm *= np.float32(0.125)
        values=torch.tensor(gemm,device='cuda',dtype=torch.bfloat16)
        weights=torch.tensor(rng.uniform(-1,1,size=(tokens,topk)).astype(np.float32),device='cuda')
        out=torch.full_like(x,19.);alias=out.view(-1);ptr=out.data_ptr();old=out.clone();consumer=out.float()+3
        assert moe_unpermute(out,values,weights,inv,offsets) is None
        actual=array(out);assert out.data_ptr()==ptr==alias.data_ptr()
        np.testing.assert_array_equal(array(alias),actual.reshape(-1))
        np.testing.assert_array_equal(array(old),np.full((tokens,width),19.))
        np.testing.assert_array_equal(array(consumer),np.full((tokens,width),22.))
        expected=(array(values)[expected_inv].reshape(tokens,topk,width).astype(np.float64)*array(weights)[:,:,None]).sum(1)
        np.testing.assert_allclose(actual,expected,atol=.02,rtol=0)
        assert np.isfinite(actual).all()
        save(tag+'_gemm',array(values));save(tag+'_weights',array(weights));save(tag+'_unpermute',actual)


@torch.inference_mode()
def test_native_fma_cancellation_order():
    src=torch.tensor([[-1.]*8,[1+2**-7]*8],dtype=torch.bfloat16,device='cuda')
    weights=torch.tensor([[.50390625+2**-24,.5+2**-24]],dtype=torch.float32,device='cuda')
    inv=torch.tensor([0,1],dtype=torch.int32,device='cuda');out=torch.zeros((1,8),dtype=torch.bfloat16,device='cuda')
    moe_unpermute(out,src,weights,inv,None)
    np.testing.assert_array_equal(array(out),np.full((1,8),2**-31,np.float32));save('fma_cancellation',array(out))


@pytest.mark.skipif(os.environ.get('B1_ROLE')!='jittor',reason='Adapter-only unsupported/unsafe-domain rejection, Native undefined inputs not launched')
@pytest.mark.parametrize('case',['negative','upper','noncanonical','ep','dtype','layout','offset_dtype','map_dtype','output_shape','overlap','zero','topk','inverse_negative','inverse_upper','weights_dtype','partial_offsets'])
@torch.inference_mode()
def test_invalid_before_output_writes(case):
    from vllm import _custom_ops
    x=torch.ones((1,128),dtype=torch.bfloat16,device='cuda');ids=torch.tensor([[0,1]],dtype=torch.int32,device='cuda');canonical=torch.tensor([[0,1]],dtype=torch.int32,device='cuda')
    out=torch.full((2,128),19,dtype=torch.bfloat16,device='cuda');offsets=torch.full((17,),19,dtype=torch.int64,device='cuda');inv=torch.full((1,2),19,dtype=torch.int32,device='cuda');order=torch.full((2,),19,dtype=torch.int32,device='cuda');e=16;local=16;k=2;expert_map=None
    if case=='negative':ids=torch.tensor([[-1,1]],dtype=torch.int32,device='cuda')
    elif case=='upper':ids=torch.tensor([[0,16]],dtype=torch.int32,device='cuda')
    elif case=='noncanonical':canonical=torch.tensor([[1,0]],dtype=torch.int32,device='cuda')
    elif case=='ep':local=8
    elif case=='dtype':x=x.float()
    elif case=='layout':x=torch.ones((1,256),dtype=torch.bfloat16,device='cuda')[:,::2]
    elif case=='offset_dtype':offsets=offsets.to(torch.int32)
    elif case=='map_dtype':inv=inv.to(torch.int64)
    elif case=='output_shape':out=out[:1]
    elif case=='overlap':x=out[:1]
    elif case=='zero':x=x[:0];ids=ids[:0];canonical=canonical[:0]
    elif case=='topk':k=1
    outputs=[out,offsets,inv,order];before=[array(t) for t in outputs];pointers=[t.data_ptr() for t in outputs]
    with pytest.raises((ValueError,NotImplementedError)):
        if case.startswith('inverse_') or case in ('weights_dtype','partial_offsets'):
            weights=torch.ones((1,2),dtype=torch.float32,device='cuda');badinv=torch.tensor([-1 if case=='inverse_negative' else 0,2 if case=='inverse_upper' else 1],dtype=torch.int32,device='cuda')
            if case=='weights_dtype':weights=weights.to(torch.bfloat16)
            off=torch.tensor([0,1],dtype=torch.int64,device='cuda') if case=='partial_offsets' else None
            moe_unpermute(out[:1],torch.ones((2,128),dtype=torch.bfloat16,device='cuda'),weights,badinv,off)
        else:
            torch.ops._moe_C.moe_permute(x,ids,canonical,expert_map,e,local,k,out,offsets,inv,order)
    for t,a,p in zip(outputs,before,pointers):assert t.data_ptr()==p;np.testing.assert_array_equal(array(t),a)


@torch.inference_mode()
def test_unpermute_nonfinite_masks_and_zero_sign():
    src=torch.tensor([[float('nan'),float('inf'),-float('inf'),0.,-0.,1e38,1e-38,2.],[1.,1.,1.,0.,-0.,3.,-2.,-1.]],dtype=torch.bfloat16,device='cuda')
    weights=torch.tensor([[0.,1.]],dtype=torch.float32,device='cuda')
    inv=torch.tensor([0,1],dtype=torch.int32,device='cuda');out=torch.zeros((1,8),dtype=torch.bfloat16,device='cuda')
    moe_unpermute(out,src,weights,inv,None)
    actual=array(out)
    np.testing.assert_array_equal(np.isnan(actual),[[True,True,True,False,False,False,False,False]])
    np.testing.assert_array_equal(actual[:,3:],[[0.,0.,3.,-2.,-1.]])
    assert not np.signbit(actual[0,3:5]).any()
    save('nonfinite_output',actual)


@pytest.mark.skipif(os.environ.get('B1_ROLE')!='jittor', reason='Adapter-only range rejection; do not launch undefined Native metadata')
@pytest.mark.parametrize('operation', ['permute', 'unpermute'])
@torch.inference_mode()
def test_large_domain_rejected_before_output_writes(operation):
    import vllm._custom_ops
    tokens, width, topk, experts = 5001, 8, 2, 16
    x = torch.ones((tokens, width), dtype=torch.bfloat16, device='cuda')
    ids = torch.zeros((tokens, topk), dtype=torch.int32, device='cuda')
    canonical = torch.arange(tokens*topk, dtype=torch.int32, device='cuda').view(tokens, topk)
    permuted = torch.full((tokens*topk, width), 19., dtype=torch.bfloat16, device='cuda')
    offsets = torch.full((experts+1,), 19, dtype=torch.int64, device='cuda')
    inverse = torch.full((tokens, topk), 19, dtype=torch.int32, device='cuda')
    order = torch.full((tokens*topk,), 19, dtype=torch.int32, device='cuda')
    output = torch.full_like(x, 23.)
    weights = torch.ones((tokens, topk), dtype=torch.float32, device='cuda')
    tensors = [x, ids, canonical, permuted, offsets, inverse, order, output, weights]
    aliases = [t.view(-1) for t in tensors]
    old = [t.clone() for t in tensors]
    before = [array(t) for t in tensors]
    pointers = [t.data_ptr() for t in tensors+aliases]
    with pytest.raises(NotImplementedError):
        if operation == 'permute':
            torch.ops._moe_C.moe_permute(x, ids, canonical, None, experts, experts, topk,
                                       permuted, offsets, inverse, order)
        else:
            torch.ops._moe_C.moe_unpermute(permuted, weights, inverse.view(-1), None, topk, output)
    for tensor, alias, reader, previous in zip(tensors, aliases, old, before):
        np.testing.assert_array_equal(array(tensor), previous)
        np.testing.assert_array_equal(array(alias), previous.reshape(-1))
        np.testing.assert_array_equal(array(reader), previous)
    assert pointers == [t.data_ptr() for t in tensors+aliases]
    assert torch.ops._moe_C.moe_permute_sort_workspace_size(40000, experts) == 0
    with pytest.raises(ValueError):
        torch.ops._moe_C.moe_permute_sort_workspace_size(40001, experts)

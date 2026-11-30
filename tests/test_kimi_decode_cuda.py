"""Kimi no-RoPE query/cache raw-bit and backing visibility CUDA checks."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


CASES=[(0,4,False,False),(1,1,False,False),(3,4,False,False),
       (5,3,True,False),(3,4,False,True),(4,2,True,True),(2,0,False,False),(1,3,True,True)]


@pytest.mark.parametrize('tokens,heads,strided,fp16',CASES)
def test_copy_and_cache_backing_bits(tokens,heads,strided,fp16):
    dtype=torch.float16 if fp16 else torch.bfloat16
    patterns=np.array([0,32768,1,32769,31744,64512,32767,65535,32705,32640,65408,15360],np.uint16).view(np.int16)
    qbits=np.resize(patterns,tokens*heads*512).reshape((heads,tokens,512)if strided else(tokens,heads,512))
    qn=torch.tensor(qbits,device='cuda').view(dtype)
    if strided:qn=qn.transpose(0,1)
    pwidth=80 if strided else 64;kwidth=80 if strided else 64
    pbits=np.resize(patterns[::-1],tokens*heads*pwidth).reshape(tokens,heads,pwidth)
    kbits=np.resize(patterns,tokens*kwidth).reshape(tokens,kwidth)
    pbase=torch.tensor(pbits,device='cuda').view(dtype);kbase=torch.tensor(kbits,device='cuda').view(dtype)
    qp=pbase[:,:,8:72]if strided else pbase;kp=kbase[:,8:72]if strided else kbase
    kvbits=np.resize(np.roll(patterns,2),tokens*512).reshape(tokens,512)
    kv=torch.tensor(kvbits,device='cuda').view(dtype)
    rawq=np.full(tokens*heads*576+16,13653,dtype=np.int16)
    qback=torch.tensor(rawq,device='cuda').view(dtype);out=qback[8:-8].view(tokens,heads,576)
    cache_shape=(2,9,584)if strided else(2,8,576)
    initial=np.resize(np.roll(patterns,4),np.prod(cache_shape)).reshape(cache_shape)
    cback=torch.tensor(initial,device='cuda').view(dtype);cache=cback[:,:8,:576]
    expected_cache=initial.copy();expected_q=rawq.copy()
    slots_np=np.arange(tokens,dtype=np.int64)*2
    if strided and tokens:slots_np[-1]=-1
    slots=torch.tensor(slots_np,device='cuda',dtype=torch.int64)
    ptrs=[x.data_ptr()for x in (qn,pbase,kbase,kv,qback,out,cback,cache,slots)]
    for step in range(2):
        if step:
            pbits=np.resize(np.roll(patterns,5),pbits.size).reshape(pbits.shape)
            kvbits=np.resize(np.roll(patterns,7),kvbits.size).reshape(kvbits.shape)
            pbase.copy_(torch.tensor(pbits,device='cuda').view(dtype));kv.copy_(torch.tensor(kvbits,device='cuda').view(dtype))
            slots_np=np.roll(slots_np,1).copy();slots.copy_(torch.tensor(slots_np,device='cuda'))
        assert torch.ops._C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(qn,qp,kv,kp,out,cache,slots,8)is None
        # Consume both outputs on CUDA immediately before reading full backing.
        qsum=int(out.view(torch.int16).to(torch.int32).sum().item())
        csum=int(cache.view(torch.int16).to(torch.int32).sum().item())
        logical_q=qbits.transpose(1,0,2)if strided else qbits
        logical_p=pbits[:,:,8:72]if strided else pbits
        logical_k=kbits[:,8:72]if strided else kbits
        joined=np.concatenate((logical_q,logical_p),axis=-1)
        expected_q[8:-8]=joined.reshape(-1)
        for t,slot in enumerate(slots_np):
            if slot>=0:
                expected_cache[slot//8,slot%8,:512]=kvbits[t]
                expected_cache[slot//8,slot%8,512:576]=logical_k[t]
        observed_q=qback.view(torch.int16).cpu().numpy();observed_c=cback.view(torch.int16).cpu().numpy()
        np.testing.assert_array_equal(observed_q,expected_q);np.testing.assert_array_equal(observed_c,expected_cache)
        assert qsum==int(joined.astype(np.int64).sum());assert csum==int(expected_cache[:,:8,:576].astype(np.int64).sum())
        assert ptrs==[x.data_ptr()for x in(qn,pbase,kbase,kv,qback,out,cback,cache,slots)]
        np.testing.assert_array_equal(qn.view(torch.int16).cpu().numpy(),logical_q)
        np.testing.assert_array_equal(kbase.view(torch.int16).cpu().numpy(),kbits)
        root=os.environ.get('B1_OUT')
        if root:
            stem=f'kimi_{tokens}_{heads}_{int(strided)}_{int(fp16)}_s{step}'
            np.save(Path(root)/(stem+'_q.npy'),observed_q,allow_pickle=False);np.save(Path(root)/(stem+'_cache.npy'),observed_c,allow_pickle=False)


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('tokens,heads,layout',[(0,2,'packed'),(1,1,'packed'),(4,2,'padded'),(5,3,'transposed'),(3,0,'packed')])
def test_rope_decode_frozen_backing(dtype,tokens,heads,layout):
    rng=np.random.default_rng(20481+tokens)
    def make(x):return torch.tensor(x,device='cuda',dtype=dtype)if x.size else torch.empty(x.shape,device='cuda',dtype=dtype)
    def bits(x):return x.view(torch.int16).cpu().numpy().copy()
    tol={'rtol':.016 if dtype==torch.bfloat16 else .001,'atol':1e-5} # fixed Native defaults
    def rotate(x,pos,table):
        a=x.float();c=table[pos,:32];s=table[pos,32:]
        while c.ndim<a.ndim:c=c.unsqueeze(1);s=s.unsqueeze(1)
        even=a[...,::2];odd=a[...,1::2]
        return torch.stack((even*c-odd*s,even*s+odd*c),dim=-1).flatten(-2).to(dtype)
    qshape=(heads,tokens,528)if layout=='transposed'else(tokens,heads,528)
    qnb=make(rng.uniform(-2,2,qshape).astype(np.float32));qn=(qnb.transpose(0,1)if layout=='transposed'else qnb)[...,:512]
    pshape=(heads,tokens,80)if layout=='transposed'else(tokens,heads,80)
    qpb=make(rng.uniform(-3,3,pshape).astype(np.float32));qp=(qpb.transpose(0,1)if layout=='transposed'else qpb)[...,8:72]
    kv=make(rng.uniform(-2,2,(tokens,512)).astype(np.float32));kpb=make(rng.uniform(-3,3,(tokens,80)).astype(np.float32));kp=kpb[:,8:72]
    payload=np.resize(np.array([0,-32768,1,-1,32705,31744,-1024,15360],np.int16),tokens*heads*512).reshape(tokens,heads,512)
    qn.copy_(torch.tensor(payload,device='cuda').view(dtype))
    ob=make(np.full(tokens*heads*576+16,-7,np.float32));out=ob[8:-8].view(tokens,heads,576);oa=out[:]
    cb=make(np.full((3,9,584),-9,np.float32));cache=cb[:,:8,:576];ca=cache[:]
    slots_np=np.resize(np.array([0,-1,9,23,-7],np.int64),tokens);slots=torch.tensor(slots_np,device='cuda')
    pos_np=np.resize(np.array([0,31,7,13,1],np.int64),tokens);pos=torch.tensor(pos_np,device='cuda')
    table_np=rng.uniform(-1,1,(32,64)).astype(np.float32);table_np[0,:32]=1;table_np[0,32:]=0;table_np[31,:32]=-.5;table_np[31,32:]=.5
    table=torch.tensor(table_np,device='cuda')
    monitored=(qnb,qn,qpb,qp,kv,kpb,kp,ob,out,oa,cb,cache,ca,slots,pos,table)
    ptrs=[x.data_ptr()for x in monitored];readonly=[bits(x)for x in (qnb,qpb,kv,kpb)]
    for step in range(2):
        if step:
            slots_np=np.roll(slots_np,1).copy();slots.copy_(torch.tensor(slots_np,device='cuda'))
            pos_np=np.roll(pos_np,1).copy();pos.copy_(torch.tensor(pos_np,device='cuda'))
        before_o=bits(ob);before_c=bits(cb);expected_old=out[...,512:].float().cpu().numpy().copy()+np.float32(.25)
        q_expected=rotate(qp,pos,table);k_expected=rotate(kp,pos,table)
        oldo=ob.clone();oldc=cb.clone();oldexpr=out[...,512:].float()+.25
        assert torch.ops._C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(qn,qp,kv,kp,out,cache,slots,8,pos,table)is None
        torch.testing.assert_close(oa[...,512:],q_expected,**tol)
        np.testing.assert_array_equal(bits(oa[...,:512]),payload)
        np.testing.assert_array_equal(bits(oldo),before_o);np.testing.assert_array_equal(bits(oldc),before_c);np.testing.assert_array_equal(oldexpr.cpu().numpy(),expected_old)
        np.testing.assert_array_equal(bits(ob)[:8],before_o[:8]);np.testing.assert_array_equal(bits(ob)[-8:],before_o[-8:])
        for block in range(3):
            for row in range(9):
                matches=np.flatnonzero(slots_np==block*8+row)if row<8 else[]
                if len(matches):
                    t=int(matches[0]);np.testing.assert_array_equal(bits(ca[block,row,:512]),bits(kv)[t]);torch.testing.assert_close(ca[block,row,512:],k_expected[t],**tol)
                    np.testing.assert_array_equal(bits(cb[block,row,576:]),before_c[block,row,576:])
                else:np.testing.assert_array_equal(bits(cb[block,row]),before_c[block,row])
        for x,y in zip((qnb,qpb,kv,kpb),readonly):np.testing.assert_array_equal(bits(x),y)
        np.testing.assert_array_equal(slots.cpu().numpy(),slots_np);np.testing.assert_array_equal(pos.cpu().numpy(),pos_np);np.testing.assert_array_equal(table.cpu().numpy(),table_np)
        assert ptrs==[x.data_ptr()for x in monitored]
        if os.environ.get('B1_OUT'):
            stem='decode_rope_%s_%d_%d_%s_s%d'%(str(dtype).split('.')[-1],tokens,heads,layout,step)
            for name,x in [('out',ob.float().cpu().numpy()),('cache',cb.float().cpu().numpy()),('out_bits',bits(ob)),('cache_bits',bits(cb)),('qn',readonly[0]),('qp',readonly[1]),('kv',readonly[2]),('kp',readonly[3]),('slots',slots_np),('positions',pos_np),('table',table_np)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),x,allow_pickle=False)


@pytest.mark.parametrize('case',['pos_negative','pos_upper','slot_upper','slot_duplicate','pos_dtype','pos_stride','table_dtype','table_stride','out_alias_qn','out_alias_cache','table_alias_output','pos_alias_cache'])
def test_rope_decode_invalid_before_write(case):
    if not os.environ.get('JITTOR_TORCH_SHIM'):
        pytest.skip('Adapter safety admission for Native unsafe caller preconditions')
    qn=torch.ones((3,2,512),device='cuda',dtype=torch.bfloat16);qp=torch.ones((3,2,64),device='cuda',dtype=torch.bfloat16)
    kv=torch.ones((3,512),device='cuda',dtype=torch.bfloat16);kp=torch.ones((3,64),device='cuda',dtype=torch.bfloat16)
    out=torch.full((3,2,576),-7,device='cuda',dtype=torch.bfloat16);cache=torch.full((3,8,576),-9,device='cuda',dtype=torch.bfloat16)
    slots=torch.tensor([0,3,9],device='cuda',dtype=torch.int64);pos=torch.tensor([0,7,31],device='cuda',dtype=torch.int64);table=torch.ones((32,64),device='cuda',dtype=torch.float32)
    if case=='pos_negative':pos=torch.tensor([-1,7,31],device='cuda',dtype=torch.int64)
    if case=='pos_upper':pos=torch.tensor([0,7,32],device='cuda',dtype=torch.int64)
    if case=='slot_upper':slots=torch.tensor([0,3,24],device='cuda',dtype=torch.int64)
    if case=='slot_duplicate':slots=torch.tensor([0,0,9],device='cuda',dtype=torch.int64)
    if case=='pos_dtype':pos=pos.to(torch.int32)
    if case=='pos_stride':pos=torch.zeros((6,),device='cuda',dtype=torch.int64)[::2]
    if case=='table_dtype':table=table.to(torch.bfloat16)
    if case=='table_stride':table=torch.ones((32,80),device='cuda',dtype=torch.float32)[:,:64]
    if case=='out_alias_qn':qn=out[...,:512]
    if case=='out_alias_cache':out=cache.view(-1)[:3*2*576].view(3,2,576)
    if case=='table_alias_output':table=out.view(torch.float32).view(-1)[:64].view(1,64);pos=pos*0
    if case=='pos_alias_cache':pos=cache.view(torch.int64).view(-1)[:3]
    monitored=(qn,qp,kv,kp,out,cache,slots,pos,table);ptrs=[x.data_ptr()for x in monitored]
    before=[x.contiguous().view(torch.uint8).cpu().numpy().copy()for x in monitored]
    with pytest.raises((ValueError,NotImplementedError)):
        torch.ops._C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(qn,qp,kv,kp,out,cache,slots,8,pos,table)
    assert ptrs==[x.data_ptr()for x in monitored]
    for x,y in zip(monitored,before):np.testing.assert_array_equal(x.contiguous().view(torch.uint8).cpu().numpy(),y)


def test_rope_decode_extension_preserves_no_rope():
    test_copy_and_cache_backing_bits(4,2,True,True)


@pytest.mark.parametrize('tokens,heads,dtype',[(1,65534,torch.bfloat16),(1,65535,torch.bfloat16),(1,65536,torch.bfloat16),(2,65535,torch.bfloat16),(0,65535,torch.bfloat16),(3,0,torch.bfloat16),(1,65535,torch.float16)])
def test_rope_grid_boundaries_original_backing(tokens,heads,dtype):
    # Full arrays have distinct token/head values. Two rotations catch repeated
    # tasks; mixed slots and the extra head check cache work across grid rounds.
    rows=(np.arange(tokens,dtype=np.float32)[:,None,None]*8+(np.arange(heads,dtype=np.float32)[None,:,None]%7)+1)
    prefix=512;width=prefix+64
    def make(x):return torch.tensor(x,device='cuda',dtype=dtype)if x.size else torch.empty(x.shape,device='cuda',dtype=dtype)
    def bits(x):return x.contiguous().view(torch.int16).cpu().numpy().copy()
    source_np=np.broadcast_to(rows+1,(tokens,heads,prefix)).copy();nope=make(source_np)
    query_np=np.broadcast_to(rows,(tokens,heads,64)).copy();query=make(query_np)
    pe_np=np.broadcast_to(np.arange(tokens,dtype=np.float32)[:,None]*8+1,(tokens,64)).copy();pe=make(pe_np)
    latent_np=np.broadcast_to(np.arange(tokens,dtype=np.float32)[:,None]*8+4,(tokens,512)).copy();latent=make(latent_np)
    ob=torch.full((tokens*heads*width+16,),-7,device='cuda',dtype=dtype);out=ob[8:-8].view(tokens,heads,width);oa=out[:]
    cb=torch.full((2,9,584),-9,device='cuda',dtype=dtype);cache=cb[:,:8,:576];ca=cache[:]
    slot_np=np.arange(tokens,dtype=np.int64)*3
    if tokens:slot_np[0]=15
    if tokens>1:slot_np[1]=-1
    if tokens>2:slot_np[2]=0
    slots=torch.tensor(slot_np,device='cuda');pos_np=np.arange(tokens,dtype=np.int64)%2;pos=torch.tensor(pos_np,device='cuda')
    table_np=np.concatenate((np.array([[0]*32,[-1]*32],np.float32),np.array([[1]*32,[0]*32],np.float32)),axis=1);table=torch.tensor(table_np,device='cuda')
    args=(nope,query,latent,pe,out,cache,slots)
    monitored=(*args,oa,cb,ca,pos,table);ptrs=[x.data_ptr()for x in monitored]
    immutable=(nope,query,pe,latent)
    originals=[bits(x)for x in immutable]
    expected_q=query_np.copy();expected_out=np.full((tokens,heads,width),-7,np.float32);expected_cache=np.full((2,9,584),-9,np.float32)
    for step in range(2):
        if step:slot_np=np.roll(slot_np,1).copy();slots.copy_(torch.tensor(slot_np,device='cuda'))
        before_q=bits(query);before_o=bits(ob);before_c=bits(cb)
        expected_old=expected_out[...,prefix:].copy()+np.float32(.25)
        oldq=query.clone();oldo=ob.clone();oldc=cb.clone();oldexpr=out[...,prefix:].float()+.25
        assert torch.ops._C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(*args,8,pos,table)is None
        # Consume original aliases before the old readers.
        output_np=oa.float().cpu().numpy();cache_np=ca.float().cpu().numpy()
        qnew=query.float().cpu().numpy()
        rotated_pe=pe_np.copy()
        for t in range(tokens):
            c,s=table_np[pos_np[t],0],table_np[pos_np[t],32]
            tail=expected_q[t,...,0:];even=tail[...,::2].copy();odd=tail[...,1::2].copy()
            tail[...,::2]=even*c-odd*s;tail[...,1::2]=even*s+odd*c
            rotated_pe[t,::2]=pe_np[t,::2]*c-pe_np[t,1::2]*s
            rotated_pe[t,1::2]=pe_np[t,::2]*s+pe_np[t,1::2]*c
        expected_out[...,:prefix]=source_np
        expected_out[...,prefix:]=expected_q
        np.testing.assert_array_equal(output_np,expected_out)
        np.testing.assert_array_equal(qnew,query_np)
        for t,slot in enumerate(slot_np):
            if slot>=0:
                expected_cache[slot//8,slot%8,:512]=latent_np[t]
                expected_cache[slot//8,slot%8,512:576]=rotated_pe[t]
        np.testing.assert_array_equal(cache_np,expected_cache[:,:8,:576])
        np.testing.assert_array_equal(cb.float().cpu().numpy(),expected_cache)
        np.testing.assert_array_equal(bits(oldq),before_q);np.testing.assert_array_equal(bits(oldo),before_o);np.testing.assert_array_equal(bits(oldc),before_c)
        np.testing.assert_array_equal(oldexpr.cpu().numpy(),expected_old)
        np.testing.assert_array_equal(bits(ob)[:8],before_o[:8]);np.testing.assert_array_equal(bits(ob)[-8:],before_o[-8:])
        for x,original in zip(immutable,originals):np.testing.assert_array_equal(bits(x),original)
        assert ptrs==[x.data_ptr()for x in monitored]
        np.testing.assert_array_equal(pos.cpu().numpy(),pos_np);np.testing.assert_array_equal(slots.cpu().numpy(),slot_np);np.testing.assert_array_equal(table.cpu().numpy(),table_np)
        if os.environ.get('B1_OUT'):
            stem='grid_%d_%d_%s_s%d'%(tokens,heads,str(dtype).split('.')[-1],step)
            np.savez_compressed(Path(os.environ['B1_OUT'])/(stem+'.npz'),query=bits(query),nope=bits(nope),pe=bits(pe),latent=bits(latent),output=bits(ob),cache=bits(cb),slots=slot_np,positions=pos_np,table=table_np)
        expected_q=query_np.copy()

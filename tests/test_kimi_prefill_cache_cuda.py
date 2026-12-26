"""Paired frozen-bit Key/cache writes, original backing and lazy-reader order."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm import _custom_ops


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('tokens,heads,layout,slot_mode',[
    (0,2,'packed','mixed'),(1,1,'packed','negative'),(4,2,'split','mixed'),
    (5,3,'transposed','mixed'),(3,0,'packed','mixed'),(3,4,'split','valid')])
def test_prefill_key_and_cache_backing(dtype,tokens,heads,layout,slot_mode):
    patterns=np.array([0,32768,1,32769,31744,64512,32767,65535,32705,32640,65408,15360],np.uint16).view(np.int16)
    def bits(shape,shift):return np.resize(np.roll(patterns,shift),np.prod(shape)).reshape(shape)
    def tensor(x):return torch.tensor(x,device='cuda').view(dtype)
    qbits=bits((heads,tokens,192)if layout=='transposed'else(tokens,heads,192),1)
    qbase=tensor(qbits);q=qbase.transpose(0,1)if layout=='transposed'else qbase
    width=256 if layout=='split'else 128
    nbits=bits((heads,tokens,width)if layout=='transposed'else(tokens,heads,width),2)
    nbase=tensor(nbits);nope=nbase.transpose(0,1)if layout=='transposed'else nbase[...,:128]
    padded=layout!='packed';pw=80 if padded else 64;start=8 if padded else 0
    pbits=bits((tokens,pw),3);pbase=tensor(pbits);pe=pbase[:,start:start+64]
    lbits=bits((tokens,512),4);latent=tensor(lbits)
    out_initial=np.full(tokens*heads*192+16,13653,np.int16)
    obase=tensor(out_initial);out=obase[8:-8].view(tokens,heads,192);oalias=out.view(tokens,heads,192)
    cshape=(3,9,584)if padded else(3,8,576)
    cache_initial=bits(cshape,5);cbase=tensor(cache_initial);cache=cbase[:,:8,:576];calias=cache[:]
    slots_np=np.arange(tokens,dtype=np.int64)*3
    if slot_mode=='mixed':slots_np[::2]=-1
    if slot_mode=='negative':slots_np[:]=-1
    slots=torch.tensor(slots_np,device='cuda')
    all_tensors=(qbase,q,nbase,nope,pbase,pe,latent,obase,out,oalias,cbase,cache,calias,slots)
    ptrs=[x.data_ptr()for x in all_tensors]
    expected_out=out_initial.copy();expected_cache=cache_initial.copy()
    for step in range(2):
        if step:
            nbits=np.roll(nbits.reshape(-1),5).reshape(nbits.shape).copy()
            pbits=np.roll(pbits.reshape(-1),7).reshape(pbits.shape).copy()
            lbits=np.roll(lbits.reshape(-1),9).reshape(lbits.shape).copy()
            nbase.copy_(tensor(nbits));pbase.copy_(tensor(pbits));latent.copy_(tensor(lbits))
            slots_np=np.roll(slots_np,1).copy();slots.copy_(torch.tensor(slots_np,device='cuda'))
        old_out=obase.clone();old_cache=cbase.clone()
        assert torch.ops._C.fused_kimi_k3_mla_key_concat_kv_cache_insert(q,nope,pe,latent,out,cache,slots,8)is None
        output_sum=int(oalias.view(torch.int16).to(torch.int32).sum().item())
        cache_sum=int(calias.view(torch.int16).to(torch.int32).sum().item())
        np.testing.assert_array_equal(old_out.view(torch.int16).cpu().numpy(),expected_out)
        np.testing.assert_array_equal(old_cache.view(torch.int16).cpu().numpy(),expected_cache)
        logical=nbits.transpose(1,0,2)if layout=='transposed'else nbits[...,:128]
        shared=np.broadcast_to(pbits[:,None,start:start+64],(tokens,heads,64))
        joined=np.concatenate((logical,shared),axis=-1);expected_out[8:-8]=joined.reshape(-1)
        for t,slot in enumerate(slots_np):
            if slot>=0:
                expected_cache[slot//8,slot%8,:512]=lbits[t]
                expected_cache[slot//8,slot%8,512:576]=pbits[t,start:start+64]
        observed_out=obase.view(torch.int16).cpu().numpy();observed_cache=cbase.view(torch.int16).cpu().numpy()
        np.testing.assert_array_equal(observed_out,expected_out)
        np.testing.assert_array_equal(observed_cache,expected_cache)
        np.testing.assert_array_equal(qbase.view(torch.int16).cpu().numpy(),qbits)
        np.testing.assert_array_equal(nbase.view(torch.int16).cpu().numpy(),nbits)
        np.testing.assert_array_equal(pbase.view(torch.int16).cpu().numpy(),pbits)
        np.testing.assert_array_equal(latent.view(torch.int16).cpu().numpy(),lbits)
        assert output_sum==int(joined.astype(np.int64).sum())
        assert cache_sum==int(expected_cache[:,:8,:576].astype(np.int64).sum())
        assert ptrs==[x.data_ptr()for x in all_tensors]
        if os.environ.get('B1_OUT'):
            stem='prefill_%s_%d_%d_%s_%s_s%d'%(str(dtype).split('.')[-1],tokens,heads,layout,slot_mode,step)
            for name,array in [('output',observed_out),('cache',observed_cache),('query',qbits),('nope',nbits),('pe',pbits),('latent',lbits)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)


@pytest.mark.parametrize('api',['reference','fused'])
@pytest.mark.parametrize('tokens,heads,page,padded',[(1,1,1,False),(33,2,8,False),(7,3,4,True)])
def test_ds_mla_native_byte_layout_and_backing(api,tokens,heads,page,padded):
    # Shared frozen BF16 inputs. Quantized bytes are compared across real
    # Native/Jittor runs, not generated by an Adapter reference implementation.
    rng=np.random.default_rng(3107+tokens)
    def tensor(shape):
        x=rng.standard_normal(shape).astype(np.float32)
        return torch.tensor(x,device='cuda',dtype=torch.bfloat16)
    blocks=max(3,(tokens+page-1)//page+1)
    q=tensor((tokens,heads,192));nope=tensor((tokens,heads,128))
    pb=tensor((tokens,80 if padded else 64));pe=pb[:,8:72]if padded else pb
    latent=tensor((tokens,512))
    if tokens:
        # Zero tiles exercise FLT_MIN scales; BF16 signed zero/RoPE payloads
        # are copied as bits. Wider exponent tiles and exact ties are frozen.
        x=np.zeros((tokens,512),np.float32)
        for i in range(tokens):
            x[i]=np.resize(np.array([0.,-0.,1.,-1.,.5,-.5,2.,-2.],np.float32),512)
            if i%3:x[i]*=2.**((i%9)-4)
        x[0,:128]=0
        if tokens>1:x[1:,128:]=rng.standard_normal((tokens-1,384)).astype(np.float32)
        # The first active slot includes a zero tile.
        if tokens>1:x[1,:128]=0
        if tokens>2:x[2,:128]=np.resize(np.array([2.**-133,-2.**-133,2.**-126,-2.**-126],np.float32),128)
        if tokens>4:x[4,384:]=np.resize(np.array([float.fromhex('0x1.fep127'),-float.fromhex('0x1.fep127')],np.float32),128)
        latent.copy_(torch.tensor(x,device='cuda',dtype=torch.bfloat16))
    rows=page+1 if padded else page;width=672 if padded else 656
    base=torch.full((blocks,rows,width),165,device='cuda',dtype=torch.uint8)
    cache=base[:,:page,:656];alias=cache[:]
    outbase=torch.full((tokens*heads*192+16,),-7.,device='cuda',dtype=torch.bfloat16)
    out=outbase[8:-8].view(tokens,heads,192);outalias=out[:]
    slot_np=np.arange(tokens,dtype=np.int64)
    if tokens:slot_np[::3]=-1
    slots=torch.tensor(slot_np,device='cuda');scale=torch.tensor([9.],device='cuda')
    ptrs=[t.data_ptr()for t in (q,nope,pb,latent,base,cache,alias,outbase,out,outalias,slots)]
    qbits=q.view(torch.int16).cpu().numpy().copy();nbits=nope.view(torch.int16).cpu().numpy().copy()
    pbits=pb.view(torch.int16).cpu().numpy().copy();lbits=latent.view(torch.int16).cpu().numpy().copy()
    previous=base.cpu().numpy().copy();previous_out=outbase.view(torch.int16).cpu().numpy().copy()
    for step in range(2):
        if step and tokens:
            slot_np=np.roll(slot_np,1).copy();slots.copy_(torch.tensor(slot_np,device='cuda'))
        old=base.clone();old_expr=base.to(torch.int32)+7;old_out=outbase.clone()
        if api=='reference':
            assert torch.ops._C_cache_ops.concat_and_cache_mla(latent,pe,cache,slots,'fp8_ds_mla',scale)is None
        else:
            assert torch.ops._C.fused_kimi_k3_mla_key_concat_ds_mla_insert(q,nope,pe,latent,out,cache,slots,page)is None
        # First postcall reads are aliases. Older readers must retain old data.
        observed=alias.cpu().numpy();allcache=base.cpu().numpy()
        np.testing.assert_array_equal(old.cpu().numpy(),previous)
        np.testing.assert_array_equal(old_expr.cpu().numpy(),previous.astype(np.int32)+7)
        np.testing.assert_array_equal(old_out.view(torch.int16).cpu().numpy(),previous_out)
        active={int(s)for s in slot_np if s>=0}
        before=previous.copy()
        for block in range(blocks):
            for row in range(rows):
                if row>=page or block*page+row not in active:
                    np.testing.assert_array_equal(allcache[block,row],before[block,row])
                elif padded:np.testing.assert_array_equal(allcache[block,row,656:],before[block,row,656:])
        logical_pe=pbits[:,8:72]if padded else pbits
        for t,slot in enumerate(slot_np):
            if slot>=0:
                row=observed[slot//page,slot%page]
                np.testing.assert_array_equal(row[528:].copy().view(np.int16),logical_pe[t])
                scales=row[512:528].copy().view(np.float32)
                assert np.isfinite(scales).all()and(scales>0).all()
        if api=='fused':
            expected=np.concatenate((nbits,np.broadcast_to(logical_pe[:,None,:],(tokens,heads,64))),axis=-1)
            np.testing.assert_array_equal(outalias.view(torch.int16).cpu().numpy(),expected)
        else:np.testing.assert_array_equal(outbase.view(torch.int16).cpu().numpy(),previous_out)
        for actual,expected in [(q,qbits),(nope,nbits),(pb,pbits),(latent,lbits)]:
            np.testing.assert_array_equal(actual.view(torch.int16).cpu().numpy(),expected)
        assert ptrs==[t.data_ptr()for t in (q,nope,pb,latent,base,cache,alias,outbase,out,outalias,slots)]
        previous=allcache.copy();previous_out=outbase.view(torch.int16).cpu().numpy().copy()
        if os.environ.get('B1_OUT'):
            stem='ds_%s_%d_%d_%d_%s_s%d'%(api,tokens,heads,page,padded,step)
            for name,array in [('cache',allcache),('out',previous_out),('q',qbits),('nope',nbits),('pe',pbits),('latent',lbits),('slots',slot_np)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),array,allow_pickle=False)


@pytest.mark.parametrize('api',['reference','fused'])
@pytest.mark.parametrize('case',['slot_upper','slot_duplicate','slot_dtype','latent_nonfinite','latent_inf','cache_stride','cache_alias','key_output_alias','rope'])
def test_ds_mla_invalid_metadata_rejected_before_write(api,case):
    if not os.environ.get('JITTOR_TORCH_SHIM'):
        pytest.skip('Adapter safety rejection for Native caller preconditions')
    t,h=3,2
    q=torch.ones((t,h,192),device='cuda',dtype=torch.bfloat16)
    nope=torch.ones((t,h,128),device='cuda',dtype=torch.bfloat16)
    pe=torch.ones((t,64),device='cuda',dtype=torch.bfloat16)
    latent=torch.ones((t,512),device='cuda',dtype=torch.bfloat16)
    base=torch.full((3,4,656),165,device='cuda',dtype=torch.uint8);cache=base[:]
    out=torch.full((t,h,192),-7.,device='cuda',dtype=torch.bfloat16)
    slots=torch.tensor([0,1,2],device='cuda',dtype=torch.int64)
    scale=torch.ones((1,),device='cuda');kwargs={}
    if case=='slot_upper':slots=torch.tensor([0,12,2],device='cuda',dtype=torch.int64)
    if case=='slot_duplicate':slots=torch.tensor([1,1,2],device='cuda',dtype=torch.int64)
    if case=='slot_dtype':slots=slots.to(torch.int32)
    if case=='latent_nonfinite':latent.fill_(float('nan'))
    if case=='latent_inf':latent.fill_(float('inf'))
    if case=='cache_stride':cache=base[:,:,::2]
    if case=='cache_alias':
        # Genuine shared storage, aligned BF16 input overlaps byte output.
        latent=base.view(torch.bfloat16).view(-1)[:t*512].view(t,512)
    if case=='key_output_alias':
        if api=='reference':scale=base.view(torch.float32).view(-1)[:1]
        else:out=q
    if case=='rope':
        if api=='reference':kwargs['kv_cache_dtype']='fp8'
        else:kwargs={'position_ids':torch.zeros((t,),device='cuda',dtype=torch.int64),'cos_sin_cache':torch.ones((4,64),device='cuda')}
    monitored=(base,out,q,nope,pe,latent,slots,scale)
    ptrs=[x.data_ptr()for x in monitored]
    before=[x.view(torch.uint8).cpu().numpy().copy()for x in monitored]
    with pytest.raises((ValueError,NotImplementedError)):
        if api=='reference':
            torch.ops._C_cache_ops.concat_and_cache_mla(latent,pe,cache,slots,kwargs.get('kv_cache_dtype','fp8_ds_mla'),scale)
        else:
            torch.ops._C.fused_kimi_k3_mla_key_concat_ds_mla_insert(q,nope,pe,latent,out,cache,slots,4,**kwargs)
    assert ptrs==[x.data_ptr()for x in monitored]
    for x,expected in zip(monitored,before):np.testing.assert_array_equal(x.view(torch.uint8).cpu().numpy(),expected)


@pytest.mark.parametrize('api',['reference','fused'])
def test_ds_mla_empty_adapter_does_not_write(api):
    if not os.environ.get('JITTOR_TORCH_SHIM'):
        pytest.skip('Native zero-grid reference launch is separately preserved as failure')
    q=torch.empty((0,2,192),device='cuda',dtype=torch.bfloat16)
    nope=torch.empty((0,2,128),device='cuda',dtype=torch.bfloat16)
    pe=torch.empty((0,64),device='cuda',dtype=torch.bfloat16)
    latent=torch.empty((0,512),device='cuda',dtype=torch.bfloat16)
    cache=torch.full((2,4,656),165,device='cuda',dtype=torch.uint8)
    slots=torch.empty((0,),device='cuda',dtype=torch.int64);out=torch.empty_like(q)
    ptr=cache.data_ptr()
    if api=='reference':torch.ops._C_cache_ops.concat_and_cache_mla(latent,pe,cache,slots,'fp8_ds_mla',torch.ones((1,),device='cuda'))
    else:torch.ops._C.fused_kimi_k3_mla_key_concat_ds_mla_insert(q,nope,pe,latent,out,cache,slots,4)
    assert cache.data_ptr()==ptr
    np.testing.assert_array_equal(cache.cpu().numpy(),np.full((2,4,656),165,np.uint8))


@pytest.mark.parametrize('padding_slots',[False,True])
def test_ds_mla_reference_prefix_slot_count(padding_slots):
    rng=np.random.default_rng(108)
    # Reference ABI takes tokens from slots, allowing unused input tails.
    latent=torch.tensor(rng.uniform(-4,4,(7,512)).astype(np.float32),device='cuda',dtype=torch.bfloat16)
    pe=torch.tensor(rng.uniform(-4,4,(7,64)).astype(np.float32),device='cuda',dtype=torch.bfloat16)
    slots_np=np.array([-1,-9,-2,-1,-3]if padding_slots else[7,0,-1,4,2],np.int64)
    slots=torch.tensor(slots_np,device='cuda');scale=torch.tensor([123.],device='cuda')
    base=torch.full((2,4,656),173,device='cuda',dtype=torch.uint8);alias=base[:]
    ptr=base.data_ptr();before=base.clone()
    assert torch.ops._C_cache_ops.concat_and_cache_mla(latent,pe,base,slots,'fp8_ds_mla',scale)is None
    observed=alias.cpu().numpy()
    np.testing.assert_array_equal(before.cpu().numpy(),np.full((2,4,656),173,np.uint8))
    assert base.data_ptr()==alias.data_ptr()==ptr
    for i in range(8):
        if i not in slots_np:np.testing.assert_array_equal(observed[i//4,i%4],np.full((656,),173,np.uint8))
    if os.environ.get('B1_OUT'):
        for name,x in [('cache',observed),('latent',latent.view(torch.int16).cpu().numpy()),('pe',pe.view(torch.int16).cpu().numpy()),('scale',scale.cpu().numpy()),('slots',slots_np)]:
            np.save(Path(os.environ['B1_OUT'])/('ds_ref_prefix_%s_%s.npy'%(padding_slots,name)),x,allow_pickle=False)


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('tokens,heads,layout',[(0,2,'packed'),(1,1,'packed'),(4,2,'padded'),(5,3,'transposed'),(3,0,'packed')])
def test_rope_frozen_values_and_original_backing(dtype,tokens,heads,layout):
    rng=np.random.default_rng(19937+tokens)
    def make(x):
        # Native tensor(np.empty) carries zero strides; construct an actual
        # packed empty buffer so this case exercises the accepted empty ABI.
        return torch.tensor(x,device='cuda',dtype=dtype)if x.size else torch.empty(x.shape,device='cuda',dtype=dtype)
    def bits(x):return x.view(torch.int16).cpu().numpy().copy()
    # Explicit fixed Native defaults; compat assert_close has different defaults.
    tolerances={'rtol':.016 if dtype==torch.bfloat16 else .001,'atol':1e-5}
    def rotate(x,pos,table):
        a=x.to(torch.float32);c=table[pos,:32];s=table[pos,32:]
        while c.ndim<a.ndim:c=c.unsqueeze(1);s=s.unsqueeze(1)
        even=a[...,::2];odd=a[...,1::2]
        return torch.stack((even*c-odd*s,even*s+odd*c),dim=-1).flatten(-2).to(dtype)
    qshape=(heads,tokens,208)if layout=='transposed'else(tokens,heads,208)
    qb=make(rng.uniform(-3,3,qshape).astype(np.float32));qv=qb.transpose(0,1)if layout=='transposed'else qb
    q=qv[...,:192];qa=q[:]
    # All source NoPE/latent bits are copied exactly; Q NoPE is never written.
    payload=np.resize(np.array([0,-32768,1,-1,32705,31744,-1024,15360],np.int16),tokens*heads*128).reshape(tokens,heads,128)
    q[...,:128].copy_(torch.tensor(payload,device='cuda').view(dtype))
    nshape=(heads,tokens,144)if layout=='transposed'else(tokens,heads,144)
    nb=make(rng.uniform(-2,2,nshape).astype(np.float32));nv=nb.transpose(0,1)if layout=='transposed'else nb
    nope=nv[...,:128];nope.copy_(torch.tensor(payload,device='cuda').view(dtype))
    pb=make(rng.uniform(-3,3,(tokens,80)).astype(np.float32));pe=pb[:,8:72]
    latent=make(rng.uniform(-3,3,(tokens,512)).astype(np.float32))
    ob=make(np.full(tokens*heads*192+16,-7,np.float32));out=ob[8:-8].view(tokens,heads,192);oa=out[:]
    cb=make(np.full((3,9,584),-9,np.float32));cache=cb[:,:8,:576];ca=cache[:]
    slots_np=np.resize(np.array([0,-1,9,23,-7],np.int64),tokens);slots=torch.tensor(slots_np,device='cuda')
    positions_np=np.resize(np.array([0,31,7,13,1],np.int64),tokens);positions=torch.tensor(positions_np,device='cuda')
    # Include exact identity/sign and cancellation-sensitive coefficients.
    table_np=rng.uniform(-1,1,(32,64)).astype(np.float32)
    table_np[0,:32]=1;table_np[0,32:]=0;table_np[31,:32]=-.5;table_np[31,32:]=.5
    table=torch.tensor(table_np,device='cuda')
    monitored=(qb,q,qa,nb,nope,pb,pe,latent,ob,out,oa,cb,cache,ca,slots,positions,table)
    pointers=[x.data_ptr()for x in monitored]
    q_initial=bits(qb);nope_bits=bits(nb);pe_bits=bits(pb);latent_bits=bits(latent)
    for step in range(2):
        previous_q=bits(qb);previous_o=bits(ob);previous_c=bits(cb)
        expected_old_expr=qb[...,128:192].float().cpu().numpy().copy()+np.float32(.25)
        q_expected=rotate(q[...,128:192],positions,table);p_expected=rotate(pe,positions,table)
        oldq=qb.clone();oldo=ob.clone();oldc=cb.clone();oldexpr=qb[...,128:192].float()+.25
        assert torch.ops._C.fused_kimi_k3_mla_key_concat_kv_cache_insert(q,nope,pe,latent,out,cache,slots,8,positions,table)is None
        # First post-call reads are through aliases of the original backing.
        torch.testing.assert_close(qa[...,128:192],q_expected,**tolerances)
        parent=qb.transpose(0,1)if layout=='transposed'else qb
        torch.testing.assert_close(parent[...,128:192],q_expected,**tolerances)
        torch.testing.assert_close(oa[...,128:],p_expected[:,None,:].expand(tokens,heads,64),**tolerances)
        np.testing.assert_array_equal(bits(qa[...,:128]),payload)
        np.testing.assert_array_equal(bits(oa[...,:128]),payload)
        np.testing.assert_array_equal(bits(oldq),previous_q);np.testing.assert_array_equal(bits(oldo),previous_o);np.testing.assert_array_equal(bits(oldc),previous_c)
        np.testing.assert_array_equal(oldexpr.cpu().numpy(),expected_old_expr)
        np.testing.assert_array_equal(bits(ob)[:8],previous_o[:8]);np.testing.assert_array_equal(bits(ob)[-8:],previous_o[-8:])
        for block in range(3):
            for row in range(9):
                slot=block*8+row
                matches=np.flatnonzero(slots_np==slot)if row<8 else[]
                if len(matches):
                    t=int(matches[0]);np.testing.assert_array_equal(bits(ca[block,row,:512]),latent_bits[t])
                    torch.testing.assert_close(ca[block,row,512:],p_expected[t],**tolerances)
                    np.testing.assert_array_equal(bits(cb[block,row,576:]),previous_c[block,row,576:])
                else:np.testing.assert_array_equal(bits(cb[block,row]),previous_c[block,row])
        # Padded Q tails and all read-only inputs survive both calls.
        np.testing.assert_array_equal(bits(qb)[...,192:],q_initial[...,192:])
        for x,expected in [(nb,nope_bits),(pb,pe_bits),(latent,latent_bits)]:np.testing.assert_array_equal(bits(x),expected)
        np.testing.assert_array_equal(positions.cpu().numpy(),positions_np);np.testing.assert_array_equal(slots.cpu().numpy(),slots_np);np.testing.assert_array_equal(table.cpu().numpy(),table_np)
        assert pointers==[x.data_ptr()for x in monitored]
        if os.environ.get('B1_OUT'):
            stem='rope_%s_%d_%d_%s_s%d'%(str(dtype).split('.')[-1],tokens,heads,layout,step)
            for name,x in [('q',qb.float().cpu().numpy()),('out',ob.float().cpu().numpy()),('cache',cb.float().cpu().numpy()),('q_bits',bits(qb)),('out_bits',bits(ob)),('cache_bits',bits(cb)),('nope',nope_bits),('pe',pe_bits),('latent',latent_bits),('slots',slots_np),('positions',positions_np),('table',table_np)]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),x,allow_pickle=False)


@pytest.mark.parametrize('case',[
    'pos_negative','pos_upper','slot_upper','slot_duplicate','pos_dtype','pos_stride',
    'table_dtype','table_stride','q_overlap','q_inner','q_alias_out','q_alias_nope','table_alias_q'])
def test_rope_rejection_precedes_all_writes(case):
    if not os.environ.get('JITTOR_TORCH_SHIM'):
        pytest.skip('Adapter admission for Native unsafe caller preconditions; no invalid Native launch')
    q=torch.ones((3,2,192),device='cuda',dtype=torch.bfloat16)
    nope=torch.ones((3,2,128),device='cuda',dtype=torch.bfloat16)
    pe=torch.ones((3,64),device='cuda',dtype=torch.bfloat16)
    latent=torch.ones((3,512),device='cuda',dtype=torch.bfloat16)
    out=torch.full_like(q,-7);cache=torch.full((3,8,576),-9,device='cuda',dtype=torch.bfloat16)
    slots=torch.tensor([0,3,9],device='cuda',dtype=torch.int64)
    pos=torch.tensor([0,7,31],device='cuda',dtype=torch.int64);table=torch.ones((32,64),device='cuda',dtype=torch.float32)
    if case=='pos_negative':pos=torch.tensor([-1,7,31],device='cuda',dtype=torch.int64)
    if case=='pos_upper':pos=torch.tensor([0,7,32],device='cuda',dtype=torch.int64)
    if case=='slot_upper':slots=torch.tensor([0,3,24],device='cuda',dtype=torch.int64)
    if case=='slot_duplicate':slots=torch.tensor([0,0,9],device='cuda',dtype=torch.int64)
    if case=='pos_dtype':pos=pos.to(torch.int32)
    if case=='pos_stride':pos=torch.zeros((6,),device='cuda',dtype=torch.int64)[::2]
    if case=='table_dtype':table=table.to(torch.bfloat16)
    if case=='table_stride':table=torch.ones((32,80),device='cuda',dtype=torch.float32)[:,:64]
    if case=='q_overlap':
        q=q.as_strided((3,2,192),(192,192,1))
        if tuple(q.stride())!=(192,192,1):
            pytest.skip('Framework materializes as_strided; genuine overlapping-row fixture unavailable')
    if case=='q_inner':q=torch.ones((3,2,384),device='cuda',dtype=torch.bfloat16)[...,::2]
    if case=='q_alias_out':out=q
    if case=='q_alias_nope':nope=q[...,:128]
    if case=='table_alias_q':table=q.view(torch.float32).view(-1)[:64].view(1,64);pos=pos*0
    monitored=(q,nope,pe,latent,out,cache,slots,pos,table)
    ptrs=[x.data_ptr()for x in monitored]
    before=[x.contiguous().view(torch.uint8).cpu().numpy().copy()for x in monitored]
    with pytest.raises((ValueError,NotImplementedError)):
        torch.ops._C.fused_kimi_k3_mla_key_concat_kv_cache_insert(q,nope,pe,latent,out,cache,slots,8,pos,table)
    assert ptrs==[x.data_ptr()for x in monitored]
    for x,expected in zip(monitored,before):np.testing.assert_array_equal(x.contiguous().view(torch.uint8).cpu().numpy(),expected)


def test_rope_extension_preserves_no_rope_dispatch():
    test_prefill_key_and_cache_backing(torch.bfloat16,4,2,'split','mixed')


@pytest.mark.parametrize('tokens,heads,dtype',[(1,65534,torch.bfloat16),(1,65535,torch.bfloat16),(1,65536,torch.bfloat16),(2,65535,torch.bfloat16),(0,65535,torch.bfloat16),(3,0,torch.bfloat16),(1,65535,torch.float16)])
def test_rope_grid_boundaries_original_backing(tokens,heads,dtype):
    # Full arrays have distinct token/head values. Two rotations catch repeated
    # tasks; mixed slots and the extra head check cache work across grid rounds.
    rows=(np.arange(tokens,dtype=np.float32)[:,None,None]*8+(np.arange(heads,dtype=np.float32)[None,:,None]%7)+1)
    prefix=128;width=prefix+64
    def make(x):return torch.tensor(x,device='cuda',dtype=dtype)if x.size else torch.empty(x.shape,device='cuda',dtype=dtype)
    def bits(x):return x.contiguous().view(torch.int16).cpu().numpy().copy()
    source_np=np.broadcast_to(rows+1,(tokens,heads,prefix)).copy();nope=make(source_np)
    query_np=np.broadcast_to(rows,(tokens,heads,192)).copy();query=make(query_np)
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
    args=(query,nope,pe,latent,out,cache,slots)
    monitored=(*args,oa,cb,ca,pos,table);ptrs=[x.data_ptr()for x in monitored]
    immutable=(nope,pe,latent)
    originals=[bits(x)for x in immutable]
    expected_q=query_np.copy();expected_out=np.full((tokens,heads,width),-7,np.float32);expected_cache=np.full((2,9,584),-9,np.float32)
    for step in range(2):
        if step:slot_np=np.roll(slot_np,1).copy();slots.copy_(torch.tensor(slot_np,device='cuda'))
        before_q=bits(query);before_o=bits(ob);before_c=bits(cb)
        expected_old=expected_out[...,prefix:].copy()+np.float32(.25)
        oldq=query.clone();oldo=ob.clone();oldc=cb.clone();oldexpr=out[...,prefix:].float()+.25
        assert torch.ops._C.fused_kimi_k3_mla_key_concat_kv_cache_insert(*args,8,pos,table)is None
        # Consume original aliases before the old readers.
        output_np=oa.float().cpu().numpy();cache_np=ca.float().cpu().numpy()
        qnew=query.float().cpu().numpy()
        rotated_pe=pe_np.copy()
        for t in range(tokens):
            c,s=table_np[pos_np[t],0],table_np[pos_np[t],32]
            tail=expected_q[t,...,128:];even=tail[...,::2].copy();odd=tail[...,1::2].copy()
            tail[...,::2]=even*c-odd*s;tail[...,1::2]=even*s+odd*c
            rotated_pe[t,::2]=pe_np[t,::2]*c-pe_np[t,1::2]*s
            rotated_pe[t,1::2]=pe_np[t,::2]*s+pe_np[t,1::2]*c
        expected_out[...,:prefix]=source_np
        expected_out[...,prefix:]=np.broadcast_to(rotated_pe[:,None,:],(tokens,heads,64))
        np.testing.assert_array_equal(output_np,expected_out)
        np.testing.assert_array_equal(qnew,expected_q)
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

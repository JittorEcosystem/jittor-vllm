"""DSV4 original CUDA kernel: values, ties, live outputs and launch rejection."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.fused_moe.router import dsv4_topk as module


def array(tensor):
    return tensor.cpu().numpy().copy()


def reference(raw, bias, scale):
    scores = np.empty_like(raw)
    linear = raw > 20
    scores[linear] = np.sqrt(raw[linear])
    scores[~linear] = np.sqrt(np.log(np.float32(1) + np.exp(raw[~linear])))
    ids = np.argsort(-(scores + bias), axis=1, kind='stable')[:, :6]
    selected = np.take_along_axis(scores, ids, axis=1)
    denominator = selected.sum(axis=1, keepdims=True)
    weights = selected * (np.float32(scale) / np.where(denominator > 0, denominator, 1))
    return weights, ids


@pytest.mark.parametrize('experts', [256, 384])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.uint32, torch.int64])
@pytest.mark.parametrize('scale', [0., 1.5, -1.25])
def test_selection_values_and_live_storage(experts, index_dtype, scale):
    raw = np.random.default_rng(4213 + experts).normal(size=(9, experts)).astype(np.float32)
    raw[0] = 0.
    raw[1] = -1000.
    raw[2] = np.linspace(-30, 30, experts, dtype=np.float32)
    raw[3] = 20.
    raw[8] = -10.
    raw[8, :8] = 3.
    bias = np.linspace(-.01, .01, experts, dtype=np.float32)
    bias[:8] = 0.
    backing = torch.full((raw.size + 6,), -91., dtype=torch.float32, device='cuda')
    logits = backing[3:-3].view(raw.shape)
    logits.copy_(torch.tensor(raw, device='cuda'))
    bias_backing = torch.full((experts + 4,), -92., dtype=torch.float32, device='cuda')
    correction = bias_backing[2:-2]
    correction.copy_(torch.tensor(bias, device='cuda'))
    aliases = [logits.view(-1), correction.view(-1)]
    inputs = [logits, correction, backing, bias_backing]
    pointers = [t.data_ptr() for t in inputs + aliases]
    before = [array(t) for t in inputs]
    old_readers = [t.clone() for t in inputs]
    weights, ids = module.dsv4_topk(logits, correction, index_dtype, scale)
    consumer = weights + 1.
    actual_weights, actual_ids = array(weights), array(ids)
    expected_weights, expected_ids = reference(raw, bias, scale)
    np.testing.assert_array_equal(actual_ids, expected_ids.astype(actual_ids.dtype))
    np.testing.assert_allclose(actual_weights, expected_weights, rtol=2e-5, atol=2e-5)
    assert np.isfinite(actual_weights).all()
    assert weights.dtype == torch.float32 and ids.dtype == index_dtype
    assert tuple(weights.shape) == tuple(ids.shape) == (9, 6)
    assert weights.device == ids.device == logits.device
    next_weights, next_ids = module.dsv4_topk(logits, correction, index_dtype, scale)
    assert next_weights.data_ptr() != weights.data_ptr()
    assert next_ids.data_ptr() != ids.data_ptr()
    np.testing.assert_array_equal(array(next_weights), actual_weights)
    np.testing.assert_array_equal(array(next_ids), actual_ids)
    np.testing.assert_array_equal(array(weights), actual_weights)
    np.testing.assert_array_equal(array(ids), actual_ids)
    np.testing.assert_array_equal(array(consumer), actual_weights + 1.)
    for tensor, previous, reader in zip(inputs, before, old_readers):
        np.testing.assert_array_equal(array(tensor).view(np.uint32), previous.view(np.uint32))
        np.testing.assert_array_equal(array(reader).view(np.uint32), previous.view(np.uint32))
    for alias, previous in zip(aliases, before[:2]):
        np.testing.assert_array_equal(array(alias), previous.reshape(-1))
    assert pointers == [t.data_ptr() for t in inputs + aliases]
    if os.environ.get('B1_OUT'):
        stem = f'dsv4_{experts}_{index_dtype}_{scale}'
        for name, value in [('weights', actual_weights), ('ids', actual_ids),
                            ('input', before[0]), ('bias', before[1])]:
            np.save(Path(os.environ['B1_OUT']) / (stem + '_' + name + '.npy'), value, allow_pickle=False)


@pytest.mark.parametrize('experts', [256, 384])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.uint32, torch.int64])
def test_empty_batch_shape_dtype_and_device(experts, index_dtype):
    logits = torch.empty((0, experts), dtype=torch.float32, device='cuda')
    bias = torch.zeros(experts, dtype=torch.float32, device='cuda')
    weights, ids = module.dsv4_topk(logits, bias, index_dtype, 1.5)
    assert tuple(weights.shape) == tuple(ids.shape) == (0, 6)
    assert weights.dtype == torch.float32 and ids.dtype == index_dtype
    assert weights.device == ids.device == logits.device


@pytest.mark.parametrize('case', ['missing_block', 'missing_experts', 'duplicate_experts'])
def test_invalid_binding_rejected_before_output_write(case):
    logits = torch.ones((1, 256), dtype=torch.float32, device='cuda')
    bias = torch.zeros(256, dtype=torch.float32, device='cuda')
    weights = torch.full((1, 6), -77., dtype=torch.float32, device='cuda')
    ids = torch.full((1, 6), -88, dtype=torch.int32, device='cuda')
    aliases = [weights.view(-1), ids.view(-1)]
    tensors = [logits, bias, weights, ids, *aliases]
    pointers = [t.data_ptr() for t in tensors]
    before = [array(t) for t in tensors]
    args = [logits, bias, weights, ids, 1.5]
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False, num_warps=1)
    if case == 'missing_block':
        kwargs.pop('BLOCK_N')
    if case == 'missing_experts':
        kwargs.pop('NUM_EXPERTS')
    if case == 'duplicate_experts':
        args += [256, 256, False]
    with pytest.raises(TypeError):
        module._dsv4_topk_kernel[(1,)](*args, **kwargs)
    for tensor, previous in zip(tensors, before):
        np.testing.assert_array_equal(array(tensor), previous)
    assert pointers == [t.data_ptr() for t in tensors]


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('tokens,qsize,kvsize,layout',[(0,192,576,'packed'),(1,192,576,'split'),(17,192,576,'split'),(3,7,33,'split'),(257,256,512,'packed')])
def test_qkv_rmsnorm_frozen_inputs(dtype,tokens,qsize,kvsize,layout):
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    rng=np.random.default_rng(4323+tokens)
    raw=rng.uniform(-4,4,(tokens,qsize+kvsize+8)).astype(np.float32)
    if tokens:raw[0]=0
    base=torch.tensor(raw,device='cuda',dtype=dtype)if tokens else torch.empty(raw.shape,device='cuda',dtype=dtype)
    q=base[:,:qsize];kv=base[:,qsize:qsize+kvsize]
    if layout=='packed':q=q.contiguous();kv=kv.contiguous()
    qw=torch.tensor(rng.uniform(-2,2,qsize).astype(np.float32),device='cuda',dtype=dtype)
    kw=torch.tensor(rng.uniform(-2,2,kvsize).astype(np.float32),device='cuda',dtype=dtype)
    inputs=[base,q,kv,qw,kw];aliases=[q[:],kv[:]]
    before=[t.view(torch.int16).cpu().numpy().copy()for t in inputs]
    ptrs=[t.data_ptr()for t in inputs+aliases];old=[t.clone()for t in inputs]
    outputs=[]
    for step in range(2):
        qo,ko=fused_q_kv_rmsnorm(q,kv,qw,kw,1.e-6)
        assert tuple(qo.stride())==(qsize,1)and tuple(ko.stride())==(kvsize,1)
        assert qo.dtype==ko.dtype==dtype and qo.device==ko.device==q.device
        consumer=qo.float()+.75
        def ref(x,w):
            f=x.float();return(f*torch.rsqrt((f*f).mean(dim=-1,keepdim=True)+1.e-6)*w.float()).to(dtype)
        torch.testing.assert_close(qo,ref(q,qw),rtol=1.e-2,atol=1.e-2)
        torch.testing.assert_close(ko,ref(kv,kw),rtol=1.e-2,atol=1.e-2)
        qa,ka=array(qo.float()),array(ko.float())
        assert np.isfinite(qa).all()and np.isfinite(ka).all()
        np.testing.assert_array_equal(array(consumer),qa+.75)
        for out in outputs:
            np.testing.assert_array_equal(array(out[0].float()),out[2]);np.testing.assert_array_equal(array(out[1].float()),out[3])
            if tokens:assert qo.data_ptr()!=out[0].data_ptr()and ko.data_ptr()!=out[1].data_ptr()
        outputs.append((qo,ko,qa,ka))
        if os.environ.get('B1_OUT'):
            stem='qkv_%s_%d_%d_%d_%s_s%d'%(str(dtype).split('.')[-1],tokens,qsize,kvsize,layout,step)
            for name,value in [('qout',qa),('kvout',ka),('qin',array(q.float())),('kvin',array(kv.float())),('qw',array(qw.float())),('kw',array(kw.float()))]:
                np.save(Path(os.environ['B1_OUT'])/(stem+'_'+name+'.npy'),value,allow_pickle=False)
    for t,b,r in zip(inputs,before,old):
        np.testing.assert_array_equal(t.view(torch.int16).cpu().numpy(),b)
        np.testing.assert_array_equal(r.view(torch.int16).cpu().numpy(),b)
    assert ptrs==[t.data_ptr()for t in inputs+aliases]
    for alias,b in zip(aliases,before[1:3]):np.testing.assert_array_equal(alias.view(torch.int16).cpu().numpy(),b)


@pytest.mark.parametrize('case',['rank','token_count','inner_stride','weight_stride'])
def test_qkv_rmsnorm_invalid_public_inputs_preserve_storage(case):
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    q=torch.ones((2,192),device='cuda',dtype=torch.bfloat16)
    kv=torch.ones((2,576),device='cuda',dtype=torch.bfloat16)
    qw=torch.ones((192,),device='cuda',dtype=torch.bfloat16)
    kw=torch.ones((576,),device='cuda',dtype=torch.bfloat16)
    if case=='rank':q=q.view(-1)
    if case=='token_count':kv=kv[:1]
    if case=='inner_stride':q=q[:,::2]
    if case=='weight_stride':qw=qw[::2]
    tensors=[q,kv,qw,kw];ptrs=[t.data_ptr()for t in tensors];before=[array(t.float())for t in tensors]
    with pytest.raises(AssertionError):fused_q_kv_rmsnorm(q,kv,qw,kw,1.e-6)
    assert ptrs==[t.data_ptr()for t in tensors]
    for t,b in zip(tensors,before):np.testing.assert_array_equal(array(t.float()),b)


def _kda_save(stem, values):
    if os.environ.get('B1_OUT'):
        for name, value in values.items():
            np.save(Path(os.environ['B1_OUT']) / (stem + '_' + name + '.npy'), value, allow_pickle=False)


@pytest.mark.parametrize('real,batch,slots', [(0,0,1),(0,1,3),(1,1,1),(1,2,3),(31,33,5),(32,32,3),(33,65,3),(65,65,1)])
def test_kda_staging_frozen_values_persistent_storage_and_old_readers(real, batch, slots):
    from vllm.models.kimi_k3.nvidia import kda_metadata as kda
    # Noncontiguous input/output views retain real backing and guard columns.
    source = torch.arange(max(real,1) * (slots+4), dtype=torch.int32, device='cuda').reshape(max(real,1), slots+4)
    states = source[:real,:slots]
    query = torch.tensor(np.arange(real+1,dtype=np.int32)*slots, device='cuda')
    accepted = torch.tensor(np.arange(real,dtype=np.int32)%slots+1, device='cuda') if real else torch.empty((0,),dtype=torch.int32,device='cuda')
    state_backing = torch.full((batch,slots+2),-77,dtype=torch.int32,device='cuda')
    staged = state_backing[:,1:-1]
    qback = torch.full((batch+3,),-88,dtype=torch.int32,device='cuda');qout=qback[1:-1]
    aback = torch.full((batch+2,),-99,dtype=torch.int32,device='cuda');aout=aback[1:-1]
    tensors=[source,states,query,accepted,state_backing,staged,qback,qout,aback,aout]
    aliases=[staged[:],qout[:],aout[:]]
    before=[array(t)for t in tensors]
    pointers=[t.data_ptr()for t in tensors+aliases]
    expected_state=np.zeros((batch,slots),dtype=np.int32)
    expected_state[:real]=np.arange(max(real,1)*(slots+4),dtype=np.int32).reshape(max(real,1),slots+4)[:real,:slots]
    expected_query=np.full(batch+1,real*slots,dtype=np.int32);expected_query[:real+1]=np.arange(real+1,dtype=np.int32)*slots
    expected_accepted=np.ones(batch,dtype=np.int32);expected_accepted[:real]=np.arange(real,dtype=np.int32)%slots+1
    # These are deliberately not evaluated before the external write.
    old_readers=[t.clone()for t in tensors]
    assert kda.stage_spec_decode_metadata(states,query,accepted,staged,qout,aout,num_spec_decodes=real) is None
    consumer=staged+17
    actual=[array(staged),array(qout),array(aout)]
    for value,expected in zip(actual,[expected_state,expected_query,expected_accepted]):np.testing.assert_array_equal(value,expected)
    np.testing.assert_array_equal(array(consumer),expected_state+17)
    for alias,expected in zip(aliases,actual):np.testing.assert_array_equal(array(alias),expected)
    for reader,expected in zip(old_readers,before):np.testing.assert_array_equal(array(reader),expected)
    for tensor,expected in zip(tensors[:4],before[:4]):np.testing.assert_array_equal(array(tensor),expected)
    np.testing.assert_array_equal(array(state_backing)[:,[0,-1]],np.full((batch,2),-77,dtype=np.int32))
    assert array(qback)[0]==array(qback)[-1]==-88 and array(aback)[0]==array(aback)[-1]==-99
    # Reuse identical output objects for a second write; old consumers stay old.
    previous=staged.clone();previous_q=qout.clone();previous_a=aout.clone()
    kda.stage_spec_decode_metadata(states,query,accepted,staged,qout,aout,num_spec_decodes=0)
    for t,e in zip([previous,previous_q,previous_a],actual):np.testing.assert_array_equal(array(t),e)
    np.testing.assert_array_equal(array(staged),np.zeros((batch,slots),np.int32))
    np.testing.assert_array_equal(array(qout),np.zeros(batch+1,np.int32))
    np.testing.assert_array_equal(array(aout),np.ones(batch,np.int32))
    assert pointers==[t.data_ptr()for t in tensors+aliases]
    _kda_save(f'kda_stage_{real}_{batch}_{slots}',dict(state=actual[0],query=actual[1],accepted=actual[2],source=before[0],second_state=array(staged),second_query=array(qout),second_accepted=array(aout)))


@pytest.mark.parametrize('rows,slots',[(1,1),(31,3),(32,5),(33,3),(65,3)])
def test_kda_aligned_gather_strides_and_inputs_unchanged(rows,slots):
    from vllm.models.kimi_k3.nvidia import kda_metadata as kda
    from vllm.v1.kv_cache_interface import MambaSpec
    source=np.arange(rows*128,dtype=np.int32).reshape(rows,128)
    storage=torch.tensor(source,device='cuda');table=storage[:,::2]
    lengths=np.resize(np.array([-1,0,1,15,16,17,31,32,33,511,512,513],dtype=np.int32),rows)
    seqback=torch.tensor(np.column_stack([lengths,np.full(rows,-33,np.int32)]),device='cuda');seq=seqback[:,0]
    spec=MambaSpec(block_size=16,shapes=((16,64),),dtypes=(torch.float16,),num_speculative_blocks=slots-1)
    inputs=[storage,table,seqback,seq];before=[array(t)for t in inputs];ptr=[t.data_ptr()for t in inputs]
    readers=[t.clone()for t in inputs]
    out=kda._mamba_get_block_table_tensor(table,seq,spec,'align')
    expected=np.empty((rows,slots),np.int32)
    for row in range(rows):
        start=max((int(lengths[row])-1)//16,0)
        expected[row]=source[row,2*(start+np.arange(slots))]
    actual=array(out);np.testing.assert_array_equal(actual,expected)
    assert out.dtype==table.dtype and out.device==table.device
    consumer=out+1;np.testing.assert_array_equal(array(consumer),expected+1)
    other=kda._mamba_get_block_table_tensor(table,seq,spec,'align')
    assert other.data_ptr()!=out.data_ptr();np.testing.assert_array_equal(array(other),expected)
    for mode in ['all','none']:assert kda._mamba_get_block_table_tensor(table,seq,spec,mode) is table
    for t,b,r in zip(inputs,before,readers):np.testing.assert_array_equal(array(t),b);np.testing.assert_array_equal(array(r),b)
    assert ptr==[t.data_ptr()for t in inputs]
    _kda_save(f'kda_align_{rows}_{slots}',dict(output=actual,source=source,lengths=lengths))


@pytest.mark.parametrize('name', ['_stage_spec_decode_metadata_kernel','_get_aligned_state_indices_kernel'])
@pytest.mark.parametrize('case', ['missing_pdl','missing_size','duplicate_pdl'])
def test_kda_invalid_binding_rejected_without_writes(name,case):
    from vllm.models.kimi_k3.nvidia import kda_metadata as kda
    stage='stage' in name
    inputs=[torch.full((4,4),7,dtype=torch.int32,device='cuda')for _ in range(6 if stage else 3)]
    tensors=inputs+[t[:]for t in inputs];before=[array(t)for t in tensors];ptrs=[t.data_ptr()for t in tensors]
    args=inputs+([4,1,4,1,2,4]if stage else[4,1,1,4,1,4])
    kw=dict(NUM_STATE_SLOTS=3,BLOCK_STATE_SLOTS=4,BLOCK_ROWS=32,launch_pdl=False)
    kw.update(NULL_STATE_ID=0)if stage else kw.update(CACHE_BLOCK_SIZE=16)
    if case=='missing_pdl':kw.pop('launch_pdl')
    if case=='missing_size':kw.pop('NUM_STATE_SLOTS')
    if case=='duplicate_pdl':
        args+=[3,4,0,32,False]if stage else[16,3,4,32,False]
        kw={'launch_pdl':False}
    # The delegated public bridge wraps missing-argument TypeError in RuntimeError.
    with pytest.raises((TypeError,RuntimeError),match='(launch_pdl|NUM_STATE_SLOTS|multiple)'):getattr(kda,name)[(1,)](*args,**kw,num_warps=1)
    for t,b in zip(tensors,before):np.testing.assert_array_equal(array(t),b)
    assert ptrs==[t.data_ptr()for t in tensors]


def test_kda_positional_stage_keeps_old_readers_and_backing():
    from vllm.models.kimi_k3.nvidia import kda_metadata as kda
    s=torch.tensor([[4,5,6]],dtype=torch.int32,device='cuda')
    q=torch.tensor([0,3],dtype=torch.int32,device='cuda')
    a=torch.tensor([2],dtype=torch.int32,device='cuda')
    outs=[torch.full((2,3),-7,dtype=torch.int32,device='cuda'),torch.full((3,),-8,dtype=torch.int32,device='cuda'),torch.full((2,),-9,dtype=torch.int32,device='cuda')]
    aliases=[t[:]for t in outs];pointers=[t.data_ptr()for t in outs+aliases]
    before=[array(t)for t in outs];old=[t.clone()for t in outs]
    # Native returns a CompiledKernel handle; the public Jittor bridge returns None.
    # The owned wrapper preserves its backend's return (covered by Host contract).
    kda._stage_spec_decode_metadata_kernel[(1,)](s,q,a,*outs,3,1,3,1,1,2,3,4,0,32,False,num_warps=1)
    for t,e in zip(outs,[np.array([[4,5,6],[0,0,0]],np.int32),np.array([0,3,3],np.int32),np.array([2,1],np.int32)]):np.testing.assert_array_equal(array(t),e)
    for t,e in zip(old,before):np.testing.assert_array_equal(array(t),e)
    for alias,t in zip(aliases,outs):np.testing.assert_array_equal(array(alias),array(t))
    assert pointers==[t.data_ptr()for t in outs+aliases]


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('row_size,padding', [(7, 0), (1031, 17)])
def test_gather_initial_states_frozen_copy_and_lifecycle(dtype, index_dtype, row_size, padding):
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states
    raw = (np.arange(5 * (row_size + padding), dtype=np.float32) % 257 - 128).reshape(5, -1) / 8
    backing = torch.tensor(raw, dtype=dtype, device='cuda')
    state = backing[:, :row_size]
    ids = torch.tensor([4, 99, -7, 99, 0, 99, 2, 99], dtype=index_dtype, device='cuda')
    flags = torch.tensor([True, False, False, False, True, False, True, False], dtype=torch.bool, device='cuda')
    indices, has = ids[::2], flags[::2]
    inputs = [backing, state, ids, indices, flags, has]
    before = [array(t.float()) for t in inputs]
    pointers = [t.data_ptr() for t in inputs]
    old_readers = [t.clone() for t in inputs]
    out = gather_initial_states(state, indices, has)
    expected = raw[[4, 0, 0, 2], :row_size].copy()
    expected[1] = 0
    actual = array(out.float())
    np.testing.assert_array_equal(actual, expected)
    assert out.dtype == dtype and out.device == state.device
    assert out.data_ptr() not in pointers
    alias, old_output = out[:], out.clone()
    consumer = out + 1
    second = gather_initial_states(state, indices, has)
    assert second.data_ptr() != out.data_ptr()
    for t in [out, alias, old_output, second]: np.testing.assert_array_equal(array(t.float()), expected)
    np.testing.assert_array_equal(array(consumer.float()), expected + 1)
    for t, old, b in zip(inputs, old_readers, before):
        np.testing.assert_array_equal(array(t.float()), b)
        np.testing.assert_array_equal(array(old.float()), b)
    assert pointers == [t.data_ptr() for t in inputs]
    assert np.isfinite(actual).all()
    _kda_save(f'gather_initial_states_{str(dtype).split(".")[-1]}_{str(index_dtype).split(".")[-1]}_{row_size}', dict(output=actual, backing=raw, indices=array(indices), flags=array(has)))


@pytest.mark.parametrize('flags', [[True, True, True], [False, False, False]])
def test_gather_initial_states_uniform_masks(flags):
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states
    state = torch.tensor(np.arange(15, dtype=np.float32).reshape(3, 5), device='cuda')
    ids = [2, 0, 2] if flags[0] else [-1, 2147483647, -123]
    out = gather_initial_states(state, torch.tensor(ids, dtype=torch.int64, device='cuda'), torch.tensor(flags, device='cuda'))
    expected = np.arange(15, dtype=np.float32).reshape(3, 5)[[2, 0, 2]] if flags[0] else np.zeros((3, 5), np.float32)
    np.testing.assert_array_equal(array(out), expected)
    _kda_save(f'gather_initial_states_mask_{flags[0]}', dict(output=array(out)))


@pytest.mark.parametrize('case', ['state_rank', 'index_rank', 'flag_shape', 'index_dtype', 'flag_dtype', 'row_stride'])
def test_gather_initial_states_public_invalid_input_no_writes(case):
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states
    state = torch.ones((3, 7), device='cuda')
    indices = torch.tensor([2, 0], dtype=torch.int32, device='cuda')
    has = torch.tensor([True, False], device='cuda')
    if case == 'state_rank': state = state[0]
    if case == 'index_rank': indices = indices.view(1, 2)
    if case == 'flag_shape': has = has[:1]
    if case == 'index_dtype': indices = indices.float()
    if case == 'flag_dtype': has = has.to(torch.int32)
    if case == 'row_stride': state = state[:, ::2]
    inputs = [state, indices, has]; before = [array(t.float()) for t in inputs]; pointers = [t.data_ptr() for t in inputs]
    with pytest.raises(AssertionError): gather_initial_states(state, indices, has)
    for t, b in zip(inputs, before): np.testing.assert_array_equal(array(t.float()), b)
    assert pointers == [t.data_ptr() for t in inputs]


@pytest.mark.parametrize('case', ['missing_pdl', 'missing_size', 'duplicate_pdl'])
def test_gather_initial_states_bad_kernel_binding_no_writes(case):
    from vllm.model_executor.layers.mamba.ops import gather_initial_states as g
    state = torch.ones((3, 7), device='cuda')
    indices = torch.tensor([2, 0], dtype=torch.int32, device='cuda')
    has = torch.tensor([True, False], device='cuda')
    output = torch.full((2, 7), -17., device='cuda')
    args = [state, indices, has, output, 7, 1, 1]
    kw = dict(row_size=7, BLOCK_SIZE=8, launch_pdl=False)
    if case == 'missing_pdl': kw.pop('launch_pdl')
    if case == 'missing_size': kw.pop('row_size')
    if case == 'duplicate_pdl': args += [7, 8, False]; kw = {'launch_pdl': False}
    inputs = [state, indices, has, output, output[:]]
    before = [array(t.float()) for t in inputs]; pointers = [t.data_ptr() for t in inputs]
    with pytest.raises((TypeError, RuntimeError), match='(launch_pdl|row_size|multiple)'):
        g._gather_initial_states_kernel[(1, 2)](*args, **kw, num_warps=8)
    for t, b in zip(inputs, before): np.testing.assert_array_equal(array(t.float()), b)
    assert pointers == [t.data_ptr() for t in inputs]


@pytest.mark.parametrize('heads,gate,dtype',[(2,False,torch.float32),(2,True,torch.float32),(48,True,torch.float32),(2,True,torch.bfloat16)])
def test_kda_recurrent_launch_frozen_state_strides_and_old_readers(heads,gate,dtype):
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import fused_recurrent_kda_fwd
    rng=np.random.default_rng(731);tokens=4;dim=16
    arrays=[rng.standard_normal((1,tokens,heads*dim+5)).astype(np.float32)*.2 for _ in range(3)]
    backs=[torch.tensor(a,dtype=dtype,device='cuda') for a in arrays]
    q,k,v=[b[:,:,:heads*dim].view(1,tokens,heads,dim) for b in backs]
    rawg=-np.abs(rng.standard_normal((1,tokens,heads,dim)).astype(np.float32))*.05
    g=torch.tensor(rawg,dtype=dtype,device='cuda')
    beta=torch.full((1,tokens,heads),.4,dtype=dtype,device='cuda')
    alog=torch.zeros(heads,device='cuda') if gate else None
    bias=torch.full((heads,dim),.1,device='cuda') if gate else None
    initial=rng.standard_normal((5,heads*dim*dim+17)).astype(np.float32)*.1
    stateback=torch.tensor(initial,device='cuda');state=stateback[:,:heads*dim*dim].view(5,heads,dim,dim)
    cu=torch.tensor([0,2,4],dtype=torch.int32,device='cuda')
    idback=torch.tensor([[1,2,99],[3,4,99]],dtype=torch.int32,device='cuda');indices=idback[:,:2]
    outback=torch.full((1,tokens,heads*dim+11),-19.,dtype=dtype,device='cuda');out=outback[:,:,:heads*dim].view(1,tokens,heads,dim)
    inputs=backs+[g,beta,cu,idback]+([alog,bias] if gate else [])
    before=[array(t.float())for t in inputs];pointers=[t.data_ptr()for t in inputs+[stateback,state,outback,out]]
    old=[t.clone()for t in [stateback,outback]];old_expr=[t+1 for t in [stateback,outback]]
    aliases=[state[:],out[:]]
    output,final=fused_recurrent_kda_fwd(q,k,v,g,beta,initial_state=state,cu_seqlens=cu,ssm_state_indices=indices,use_gate_in_kernel=gate,A_log=alog,dt_bias=bias,lower_bound=-5. if gate else None,use_beta_sigmoid_in_kernel=gate,out=out)
    assert output is out and final is state
    actual=array(out.float());actual_state=array(state)
    assert np.isfinite(actual).all()and np.isfinite(actual_state).all()
    for t,b in zip(inputs,before):np.testing.assert_array_equal(array(t.float()),b)
    assert pointers==[t.data_ptr()for t in inputs+[stateback,state,outback,out]]
    for alias,t in zip(aliases,[state,out]):np.testing.assert_array_equal(array(alias.float()),array(t.float()))
    np.testing.assert_array_equal(array(old[0]),initial)
    np.testing.assert_array_equal(array(old[1].float()),np.full((1,tokens,heads*dim+11),-19,np.float32))
    np.testing.assert_array_equal(array(old_expr[0]),initial+1)
    np.testing.assert_array_equal(array(old_expr[1].float()),np.full((1,tokens,heads*dim+11),-18,np.float32))
    np.testing.assert_array_equal(array(stateback)[:,-17:],initial[:,-17:])
    np.testing.assert_array_equal(array(outback.float())[:,:,-11:],np.full((1,tokens,11),-19,np.float32))
    np.testing.assert_array_equal(array(state)[0],initial[0,:heads*dim*dim].reshape(heads,dim,dim))
    consumer=out.float()*2;np.testing.assert_array_equal(array(consumer),actual*2)
    fresh=torch.tensor(initial,device='cuda')[:,:heads*dim*dim].view(5,heads,dim,dim)
    again,again_state=fused_recurrent_kda_fwd(q,k,v,g,beta,initial_state=fresh,cu_seqlens=cu,ssm_state_indices=indices,use_gate_in_kernel=gate,A_log=alog,dt_bias=bias,lower_bound=-5. if gate else None,use_beta_sigmoid_in_kernel=gate)
    np.testing.assert_array_equal(array(again.float()),actual);np.testing.assert_array_equal(array(again_state),actual_state)
    _kda_save(f'kda_recurrent_launch_{heads}_{gate}_{str(dtype).split(".")[-1]}',dict(output=actual,state=actual_state,initial=initial,q=array(q.float()),g=array(g.float())))


@pytest.mark.parametrize('slot',[0,-1])
def test_kda_recurrent_launch_null_state_is_not_written(slot):
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import fused_recurrent_kda_fwd
    q=torch.ones((1,1,2,16),device='cuda');state=torch.full((2,2,16,16),.25,device='cuda')
    cu=torch.tensor([0,1],dtype=torch.int32,device='cuda');ids=torch.tensor([slot],dtype=torch.int32,device='cuda')
    before=array(state);pointer=state.data_ptr();old=state.clone()
    out,final=fused_recurrent_kda_fwd(q,q,q,q,torch.ones((1,1,2),device='cuda'),initial_state=state,cu_seqlens=cu,ssm_state_indices=ids)
    assert final is state and state.data_ptr()==pointer
    np.testing.assert_array_equal(array(out),np.zeros((1,1,2,16),np.float32))
    np.testing.assert_array_equal(array(state),before);np.testing.assert_array_equal(array(old),before)
    _kda_save(f'kda_recurrent_launch_null_{slot}',dict(output=array(out),state=array(state)))


@pytest.mark.parametrize('case',['missing_stage','missing_size','duplicate_stage'])
def test_kda_recurrent_launch_invalid_binding_without_writes(case):
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent as m
    tensor=torch.ones((1,1,2,16),device='cuda');state=torch.full((2,2,16,16),.25,device='cuda')
    cu=torch.tensor([0,1],dtype=torch.int32,device='cuda');ids=torch.tensor([1],dtype=torch.int32,device='cuda')
    kw=dict(q=tensor,k=tensor,v=tensor,g=tensor,beta=tensor,A_log=None,dt_bias=None,out=tensor,state=state,cu_seqlens=cu,state_indices=ids,num_accepted_tokens=None,lower_bound=None,scale=.25,N=1,T=1,H=2,K=16,V=16,BK=16,BV=8,stride_qkv_token=32,stride_g_token=32,stride_beta_token=2,stride_out_token=32,stride_state_token=512,stride_indices_seq=1,IS_SPEC_DECODING=False,USE_QK_L2NORM_IN_KERNEL=True,USE_GATE_IN_KERNEL=False,APPLY_BETA_SIGMOID=False,HAS_DT_BIAS=False,USE_LOWER_BOUND=False,num_stages=2,launch_pdl=False)
    args=[]
    if case=='missing_stage':kw.pop('num_stages')
    if case=='missing_size':kw.pop('H')
    if case=='duplicate_stage':args=list(kw.values());kw={'num_stages':2,'launch_pdl':False}
    inputs=[tensor,state,cu,ids];before=[array(t.float())for t in inputs];pointers=[t.data_ptr()for t in inputs]
    # Bypass only the outer heuristics to test the real leaf binding boundary.
    with pytest.raises((TypeError,RuntimeError),match='(num_stages|H|multiple)'):
        m.fused_recurrent_kda_fwd_kernel.fn.run(*args,**kw,grid=(4,),warmup=False,num_warps=1)
    for t,b in zip(inputs,before):np.testing.assert_array_equal(array(t.float()),b)
    assert pointers==[t.data_ptr()for t in inputs]


@pytest.mark.parametrize('lower,stride',[(-5.,1),(None,8)])
def test_kda_recurrent_launch_packed_state_old_readers(lower,stride):
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import fused_recurrent_kda_packed_decode
    rng=np.random.default_rng(613);n=2;heads=2;dim=16
    packed=torch.tensor(rng.standard_normal((n,3*heads*dim+1)).astype(np.float32)*.1,dtype=torch.bfloat16,device='cuda')
    mixed=packed[:,:3*heads*dim]
    g=torch.tensor(rng.standard_normal((1,n,heads,dim)).astype(np.float32)*.1,dtype=torch.bfloat16,device='cuda')
    beta=torch.tensor(rng.standard_normal((1,n,heads)).astype(np.float32)*.1,dtype=torch.bfloat16,device='cuda')
    alog=torch.zeros(heads,device='cuda');bias=torch.full((heads,dim),.1,device='cuda')
    initial=rng.standard_normal((n+1,heads*dim*dim+17)).astype(np.float32)*.1
    backing=torch.tensor(initial,device='cuda');state=backing[:,:heads*dim*dim].view(n+1,heads,dim,dim)
    idsback=torch.tensor(np.tile(np.arange(1,n+1,dtype=np.int32)[:,None],(1,stride)),device='cuda');ids=idsback[:,0]
    inputs=[packed,g,beta,alog,bias,idsback];before=[array(t.float())for t in inputs];pointers=[t.data_ptr()for t in inputs+[state,backing]]
    alias=state[:];old=backing.clone();old_expr=backing+1
    out,final=fused_recurrent_kda_packed_decode(mixed,g,beta,alog,bias,lower,state,ids)
    assert final is state and out.data_ptr()not in pointers
    np.testing.assert_array_equal(array(alias),array(state))
    np.testing.assert_array_equal(array(old),initial);np.testing.assert_array_equal(array(old_expr),initial+1)
    np.testing.assert_array_equal(array(backing)[:,-17:],initial[:,-17:])
    np.testing.assert_array_equal(array(state)[0],initial[0,:heads*dim*dim].reshape(heads,dim,dim))
    assert pointers==[t.data_ptr()for t in inputs+[state,backing]]
    for t,b in zip(inputs,before):np.testing.assert_array_equal(array(t.float()),b)
    _kda_save(f'kda_recurrent_launch_packed_{lower}_{stride}',dict(output=array(out.float()),state=array(state),initial=initial))

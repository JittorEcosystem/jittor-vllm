"""DS-MLA decode metadata, original buffers, and public registry ownership."""
from types import SimpleNamespace
from uuid import uuid4
import math

import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import custom_ops, ds_mla_cache as api


class Tensor(jt.Var):
    def __init__(self, shape, ptr, dtype='bfloat16'):
        self.shape,self.ptr,self.dtype=tuple(shape),ptr,dtype
        self.device,self.is_cuda,self.contiguous='cuda:0',True,True
        self.strides=tuple(math.prod(shape[i+1:])for i in range(len(shape)))
    def stride(self,i=None):return self.strides if i is None else self.strides[i]
    def data_ptr(self):return self.ptr
    def numel(self):return math.prod(self.shape)
    def element_size(self):return {'int64':8,'uint8':1}.get(self.dtype,2)
    def is_contiguous(self):return self.contiguous
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return SimpleNamespace(tolist=lambda:self.values)
    def __getitem__(self,index):return self


def inputs(tokens=4,heads=2):
    shapes=[(tokens,heads,512),(tokens,heads,64),(tokens,512),(tokens,64),
            (tokens,heads,576),(2,8,656),(tokens,)]
    args=[Tensor(s,(i+1)*1048576,'uint8'if i==5 else'int64'if i==6 else'bfloat16')for i,s in enumerate(shapes)]
    args[6].values=[-1,0,-1,5][:tokens]
    return args


@pytest.fixture
def admitted(monkeypatch):
    events=[]
    monkeypatch.setattr(api,'_cuda',lambda ts:events.append(('cuda',ts)))
    monkeypatch.setattr(api.jt,'isfinite',lambda x:SimpleNamespace(all=lambda:SimpleNamespace(item=lambda:True)),raising=False)
    monkeypatch.setattr(api.jt,'sync_all',lambda *xs:events.append(('sync',xs)),raising=False)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch_decode=lambda *xs:events.append(('launch',xs))))
    return events


@pytest.mark.parametrize('layout',['packed','head_major','padded','empty'])
def test_original_buffers_metadata_then_sync_then_launch(admitted,layout):
    args=inputs(0 if layout=='empty'else 4)
    if layout=='head_major':args[0].strides=(512,2048,1);args[1].strides=(64,256,1)
    if layout=='padded':args[0].strides=(1040,520,1);args[1].strides=(144,72,1);args[3].strides=(80,1);args[5].strides=(5520,672,1)
    assert api.decode_insert(*args,8)is None
    assert admitted==[('cuda',tuple(args))]+([]if layout=='empty'else[('sync',(True,)),('launch',tuple(args)+(4,))])


@pytest.mark.parametrize('case,error',[
 ('q_rank',ValueError),('q_width',ValueError),('q_dtype',ValueError),('qpe_shape',ValueError),
 ('out_shape',ValueError),('out_packing',ValueError),('latent_prefix',ValueError),('pe_prefix',ValueError),
 ('latent_dtype',ValueError),('latent_packing',ValueError),('cache_dtype',ValueError),('cache_shape',ValueError),
 ('cache_rows',NotImplementedError),('cache_blocks',NotImplementedError),('cache_alignment',NotImplementedError),
 ('q_overlap',NotImplementedError),('q_inner',NotImplementedError),('q_alignment',NotImplementedError),
 ('q_stride_alignment',NotImplementedError),('block',ValueError),('bool_block',ValueError),
 ('slot_dtype',ValueError),('slot_shape',ValueError),('slot_packing',ValueError),
 ('slot_upper',ValueError),('slot_duplicate',ValueError),('latent_nonfinite',NotImplementedError),
 ('out_input_alias',ValueError),('cache_input_alias',ValueError),('outputs_alias',ValueError),
 ('rope_pair',ValueError),('rope',NotImplementedError)])
def test_invalid_before_sync_or_launch(admitted,monkeypatch,case,error):
    args=inputs();block=8;pos=cos=None
    if case=='q_rank':args[0].shape=(4,1024)
    if case=='q_width':args[0].shape=(4,2,128)
    if case=='q_dtype':args[0].dtype='float16'
    if case=='qpe_shape':args[1].shape=(4,1,64)
    if case=='out_shape':args[4].shape=(4,2,192)
    if case=='out_packing':args[4].contiguous=False
    if case=='latent_prefix':args[2].shape=(5,512)
    if case=='pe_prefix':args[3].shape=(5,64)
    if case=='latent_dtype':args[2].dtype='float16'
    if case=='latent_packing':args[2].contiguous=False
    if case=='cache_dtype':args[5].dtype='bfloat16'
    if case=='cache_shape':args[5].shape=(2,8,576)
    if case=='cache_rows':args[5].strides=(5248,655,1)
    if case=='cache_blocks':args[5].strides=(656,656,1)
    if case=='cache_alignment':args[5].ptr+=1
    if case=='q_overlap':args[0].strides=(512,512,1)
    if case=='q_inner':args[0].strides=(2048,1024,2)
    if case=='q_alignment':args[0].ptr+=2
    if case=='q_stride_alignment':args[0].strides=(1042,520,1)
    if case=='block':block=4
    if case=='bool_block':block=True
    if case=='slot_dtype':args[6].dtype='int32'
    if case=='slot_shape':args[6].shape=(4,1)
    if case=='slot_packing':args[6].contiguous=False
    if case=='slot_upper':args[6].values=[-1,0,-1,16]
    if case=='slot_duplicate':args[6].values=[-1,0,-1,0]
    if case=='latent_nonfinite':monkeypatch.setattr(api.jt,'isfinite',lambda x:SimpleNamespace(all=lambda:SimpleNamespace(item=lambda:False)))
    if case=='out_input_alias':args[4].ptr=args[0].ptr
    if case=='cache_input_alias':args[5].ptr=args[2].ptr
    if case=='outputs_alias':args[5].ptr=args[4].ptr
    if case=='rope_pair':pos=object()
    if case=='rope':pos=cos=object()
    with pytest.raises(error):api.decode_insert(*args,block,pos,cos)
    assert all(event[0]=='cuda'for event in admitted)


def test_exact_native_schema_and_owned_rollback(monkeypatch):
    assert api.DECODE_SCHEMA==('fused_kimi_k3_mla_decode_q_concat_ds_mla_insert(Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, int cache_block_size, Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()')
    assert (api.DECODE_NAME,api.DECODE_SCHEMA)in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS[api.DECODE_NAME]is api.decode_insert
    monkeypatch.setattr(jt,'Function',type('NoAutograd',(),{}),raising=False)
    from jittor.compat.torch import library
    dispatcher=library._OpsDispatcher(None)
    monkeypatch.setattr(library,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=library)
    key=('ds-decode-registry',uuid4().hex)
    with tx.runtime_hook(key):
        assert api.DECODE_NAME in custom_ops.register(target)
    op=dispatcher._C._ops[api.DECODE_NAME]
    assert op._schema=='_C::'+api.DECODE_SCHEMA
    assert op._implementations['CompositeExplicitAutograd']is api.decode_insert
    with pytest.raises(tx.TransactionConflict,match='existing _C operator'):
        with tx.runtime_hook(('ds-decode-foreign',uuid4().hex)):custom_ops.register(target)
    assert dispatcher._C._ops[api.DECODE_NAME]is op
    tx.release_runtime_hooks(key)
    assert dispatcher._namespaces=={}


@pytest.mark.parametrize('tokens,heads,accepted',[
 ((1<<31)-1,1,True),(1<<31,1,False),(1,65535,True),(1,65536,False)])
def test_grid_boundaries_use_opaque_metadata_only(admitted,monkeypatch,tokens,heads,accepted):
    args=inputs(tokens,heads)
    # These are metadata-only tensors, not allocations or full-domain evidence.
    monkeypatch.setattr(api,'_disjoint',lambda *xs:None)
    monkeypatch.setattr(api,'_values',lambda *xs:None)
    if accepted:
        assert api.decode_insert(*args,8)is None
        assert admitted[-1]==('launch',tuple(args)+(tokens,))
    else:
        with pytest.raises(NotImplementedError,match='grid exceeds'):api.decode_insert(*args,8)
        assert all(event[0]=='cuda'for event in admitted)


@pytest.mark.parametrize('case,error',[('backend',NotImplementedError),('cpu',NotImplementedError),
                                      ('device',ValueError),('sm86',NotImplementedError)])
def test_shared_ds_cuda_admission_remains_active(monkeypatch,case,error):
    import torch
    args=inputs()
    monkeypatch.setattr(api.jt.capability,'accelerator',lambda name:SimpleNamespace(enabled=case!='backend',evidence={'build_backend':'cuda'}))
    monkeypatch.setattr(torch,'cuda',SimpleNamespace(get_device_capability=lambda device:(8,6)if case=='sm86'else(8,9)),raising=False)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    with pytest.raises(error):api.decode_insert(*args,8)


def test_ds_mla_stride0_and_lazy_capacity_read_order(admitted,monkeypatch):
    # _metadata reads latent.stride(0) directly rather than stride()[:-1].
    args=inputs()
    orig_stride=args[2].stride
    def fail_stride0(axis=None):
        if axis==0:
            raise RuntimeError('latent stride(0) failed')
        return orig_stride(axis)
    args[2].stride=fail_stride0
    with pytest.raises(RuntimeError,match='latent stride\\(0\\) failed'):
        api.decode_insert(*args,8)

    # All-negative padding slots do not read cache.shape inside _values.
    args=inputs()
    args[6].values=[-1,-1,-1,-1]
    armed={'on':False}
    real_disjoint=api._disjoint
    def arm_disjoint(*a,**kw):
        real_disjoint(*a,**kw)
        armed['on']=True
    monkeypatch.setattr(api,'_disjoint',arm_disjoint)
    class GuardCache(Tensor):
        @property
        def shape(self):
            if armed['on']:
                raise ValueError('cache shape read unexpectedly')
            return self._shape
        @shape.setter
        def shape(self,v):
            self._shape=v
    c=GuardCache(args[5].shape,args[5].ptr,args[5].dtype)
    args[5]=c
    assert api.decode_insert(*args,8)is None

    # Active slots read slot_mapping before reading cache.shape.
    args=inputs()
    armed['on']=False
    c2=GuardCache(args[5].shape,args[5].ptr,args[5].dtype)
    args[5]=c2
    def fail_slots():
        raise RuntimeError('slot copy failed')
    args[6].numpy=fail_slots
    with pytest.raises(RuntimeError,match='slot copy failed'):
        api.decode_insert(*args,8)

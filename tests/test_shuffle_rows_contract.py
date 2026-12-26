"""Private MoE ABI guards and real transaction ownership; opaque tensors."""
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import moe_ops as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', ptr=10000):
        self.shape,self.dtype,self.ptr = shape,dtype,ptr
        self.device,self.is_cuda,self.contiguous = 'cuda:0',True,True
    def is_contiguous(self): return self.contiguous
    def data_ptr(self): return self.ptr
    def numel(self):
        n=1
        for x in self.shape:n*=x
        return n
    def element_size(self): return 4 if self.dtype in ('float32','int32') else 2


def inputs():return [Tensor((3,40)),Tensor((8,),'int32',20000),Tensor((8,40),ptr=30000)]


def test_original_storage_is_forwarded_without_rebinding(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    monkeypatch.setattr(ops,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert ops.shuffle_rows(*args) is None
    assert calls==[tuple(args)] and [x.data_ptr()for x in args]==[10000,20000,30000]


@pytest.mark.parametrize('case,error',[
    ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
    ('dtype',NotImplementedError),('mixed',NotImplementedError),('map_dtype',ValueError),
    ('rank',ValueError),('rows',ValueError),('width',ValueError),
    ('unaligned',RuntimeError),('stride',NotImplementedError),('overlap_input',ValueError),('overlap_map',ValueError)])
def test_invalid_call_rejected_before_launch(monkeypatch,case,error):
    args=inputs();monkeypatch.setattr(ops,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('invalid metadata reached launch')
    monkeypatch.setattr(ops,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    if case=='dtype':args[0].dtype=args[2].dtype='int32'
    if case=='mixed':args[2].dtype='bfloat16'
    if case=='map_dtype':args[1].dtype='int64'
    if case=='rank':args[1].shape=(2,4)
    if case=='rows':args[2].shape=(7,40)
    if case=='width':args[2].shape=(8,48)
    if case=='unaligned':args[0].shape=(3,37);args[2].shape=(8,37)
    if case=='stride':args[0].contiguous=False
    if case=='overlap_input':args[2].ptr=10004
    if case=='overlap_map':args[2].ptr=20004
    with pytest.raises(error):ops.shuffle_rows(*args)


def test_zero_output_does_not_launch(monkeypatch):
    args=[Tensor((3,40)),Tensor((0,),'int32',20000),Tensor((0,40),ptr=30000)]
    monkeypatch.setattr(ops,'_native_cuda',lambda:True)
    def refuse(name):raise AssertionError('empty output launched')
    monkeypatch.setattr(ops,'import_module',refuse)
    assert ops.shuffle_rows(*args) is None


def test_public_registry_ownership_and_rollback(monkeypatch):
    monkeypatch.setattr(jt,'Function',type('NoAutograd',(),{}),raising=False)
    from jittor.compat.torch import library as api
    dispatcher=api._OpsDispatcher(None)
    monkeypatch.setattr(api,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=api);name='moe-rows-'+uuid4().hex
    with tx.runtime_hook(name):assert ops.register(target)==('topk_softplus_sqrt','shuffle_rows','moe_lora_align_block_size','moe_align_block_size','batched_moe_align_block_size','moe_sum','topk_softmax','topk_sigmoid','grouped_topk')+tuple(x[0] for x in ops._PERMUTE_OPERATORS)
    assert dispatcher._moe_C.topk_softplus_sqrt._schema=='_moe_C::'+ops._ROUTER_SCHEMA
    assert dispatcher._moe_C.topk_softplus_sqrt._implementations['CompositeExplicitAutograd'] is ops.topk_softplus_sqrt
    assert dispatcher._moe_C.moe_lora_align_block_size._schema=='_moe_C::'+ops.LORA_ALIGN_SCHEMA
    assert dispatcher._moe_C.moe_lora_align_block_size._implementations['CompositeExplicitAutograd'] is ops.moe_lora_align_block_size
    router_bound=dispatcher._moe_C.topk_softplus_sqrt
    assert router_bound._implementations['CompositeExplicitAutograd'] is ops.topk_softplus_sqrt
    bound=dispatcher._moe_C.shuffle_rows
    assert bound._schema=='_moe_C::'+ops._SCHEMA
    assert bound._implementations['CompositeExplicitAutograd'] is ops.shuffle_rows
    assert dispatcher._moe_C.moe_align_block_size._schema=='_moe_C::'+ops._ALIGN_SCHEMA
    assert dispatcher._moe_C.moe_align_block_size._implementations['CompositeExplicitAutograd'] is ops.moe_align_block_size
    assert dispatcher._moe_C.batched_moe_align_block_size._schema=='_moe_C::'+ops._BATCHED_SCHEMA
    assert dispatcher._moe_C.batched_moe_align_block_size._implementations['CompositeExplicitAutograd'] is ops.batched_moe_align_block_size
    assert dispatcher._moe_C.moe_sum._schema=='_moe_C::'+ops._SUM_SCHEMA
    assert dispatcher._moe_C.moe_sum._implementations['CompositeExplicitAutograd'] is ops.moe_sum
    assert dispatcher._moe_C.moe_sum._implementations['Meta'] is ops._moe_sum_meta
    assert dispatcher._moe_C.topk_softmax._schema=='_moe_C::'+ops._TOPK_SOFTMAX_SCHEMA
    assert dispatcher._moe_C.topk_softmax._implementations['CompositeExplicitAutograd'] is ops.topk_softmax
    assert dispatcher._moe_C.topk_sigmoid._schema=='_moe_C::'+ops.TOPK_SIGMOID_SCHEMA
    assert dispatcher._moe_C.topk_sigmoid._implementations['CompositeExplicitAutograd'] is ops.topk_sigmoid
    assert dispatcher._moe_C.grouped_topk._schema=='_moe_C::'+ops.GROUPED_TOPK_SCHEMA
    assert dispatcher._moe_C.grouped_topk._implementations['CompositeExplicitAutograd'] is ops.grouped_topk
    for op_name,schema,implementation in ops._PERMUTE_OPERATORS:
        op=getattr(dispatcher._moe_C,op_name)
        assert op._schema=='_moe_C::'+schema
        assert op._implementations['CompositeExplicitAutograd'] is implementation
    tx.release_runtime_hooks(name)
    assert dispatcher._namespaces=={}


def test_foreign_registration_and_unowned_registry_rejected():
    foreign=object();ns=SimpleNamespace(_ops={'shuffle_rows':foreign})
    target=SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C':ns}))
    with pytest.raises(tx.TransactionConflict):ops.register(target)
    assert ns._ops['shuffle_rows']is foreign
    target=SimpleNamespace(ops=SimpleNamespace(_namespaces={}),library=SimpleNamespace(Library=lambda *a:SimpleNamespace(_transactional_registry=False)))
    with pytest.raises(RuntimeError,match='owned registry'):ops.register(target)

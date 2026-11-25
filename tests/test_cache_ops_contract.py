"""Private cache ABI and publication safety; real storage tests use CUDA."""
from types import SimpleNamespace
import uuid

import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import cache_ops as cache


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', device='cuda:0', strides=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith('cuda')
        n = 1; result = []
        for size in self.shape[::-1]:
            result.insert(0, n); n *= size
        self.strides = tuple(strides or result)
    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]


def inputs():
    return [Tensor((3,2,128)), Tensor((3,2,128)), Tensor((2,128,2,128)),
            Tensor((2,128,2,128)), Tensor((3,), 'int64'), 'auto', Tensor(()), Tensor(())]


@pytest.fixture(autouse=True)
def reset_kernel():
    cache._upstream.cache_clear()
    yield
    cache._upstream.cache_clear()


@pytest.mark.parametrize('strides', [(65536,512,256,1), (65536,256,32768,1)])
def test_private_binding_forwards_original_views(monkeypatch, strides):
    args = inputs();args[2].strides = args[3].strides = strides
    calls = []
    monkeypatch.setattr(cache, '_native_cuda', lambda: True)
    def pinned(key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale):
        calls.append((key,value,key_cache,value_cache,slot_mapping,kv_cache_dtype,k_scale,v_scale))
    monkeypatch.setattr(cache, 'import_module', lambda name: SimpleNamespace(triton_reshape_and_cache_flash=pinned))
    assert cache.reshape_and_cache_flash(*args) is None
    assert calls == [tuple(args)]


@pytest.mark.parametrize('case,error', [('quantized',NotImplementedError),('cpu',NotImplementedError),
    ('device',ValueError),('dtype',NotImplementedError),('shape',ValueError),
    ('slots',ValueError),('input_stride',NotImplementedError),('cache_stride',NotImplementedError)])
def test_invalid_input_rejected_before_kernel_import(monkeypatch, case, error):
    args = inputs();monkeypatch.setattr(cache, '_native_cuda', lambda: True)
    def refuse(name):raise AssertionError('invalid call must not import kernel')
    monkeypatch.setattr(cache, 'import_module', refuse)
    if case=='quantized':args[5]='fp8'
    if case=='cpu':args[0]=Tensor((3,2,128), device='cpu')
    if case=='device':args[1].device='cuda:1'
    if case=='dtype':args[1].dtype='float16'
    if case=='shape':args[3].shape=(2,128,3,128)
    if case=='slots':args[4].dtype='int32'
    if case=='input_stride':args[0].strides=(512,129,1)
    if case=='cache_stride':args[3].strides=(1,1,1,1)
    with pytest.raises(error):cache.reshape_and_cache_flash(*args)


def test_pinned_signature_drift_rejected(monkeypatch):
    monkeypatch.setattr(cache, '_native_cuda', lambda: True)
    monkeypatch.setattr(cache, 'import_module', lambda name: SimpleNamespace(triton_reshape_and_cache_flash=lambda changed: None))
    with pytest.raises(RuntimeError,match='signature changed'):cache.reshape_and_cache_flash(*inputs())


def test_registration_uses_real_public_ledger_and_rolls_back(monkeypatch):
    # Host's opaque Jittor double intentionally has no numerical/autograd API.
    # Library defines an unused autograd wrapper at import; its inert base must
    # never execute. The registry and transaction ledger below are real code.
    class NoAutograd:
        def __call__(self, *args, **kwargs):
            raise AssertionError('host registry test must not execute autograd')
    monkeypatch.setattr(jt, 'Function', NoAutograd, raising=False)
    from jittor.compat.torch import library as api
    dispatcher=api._OpsDispatcher(None)
    monkeypatch.setattr(api, '_library_state', lambda: {'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher, library=api)
    name='test_cache_binding_'+uuid.uuid4().hex
    with tx.runtime_hook(name):
        assert cache.register(target)==('reshape_and_cache_flash','concat_mla_q',cache._GATHER_NAME,cache._INDEXER_NAME,cache._INDEXER_GATHER_NAME,cache._DS_NAME)
    op=dispatcher._C_cache_ops.reshape_and_cache_flash
    assert op._schema=='_C_cache_ops::'+cache._SCHEMA
    assert op._implementations['CompositeExplicitAutograd'] is cache.reshape_and_cache_flash
    assert dispatcher._C_cache_ops.concat_mla_q._implementations['CompositeExplicitAutograd'] is cache.concat_mla_q
    assert dispatcher._C_cache_ops.gather_and_maybe_dequant_cache._implementations['CompositeExplicitAutograd'] is cache.gather_cache
    assert dispatcher._C_cache_ops.gather_and_maybe_dequant_cache._schema == '_C_cache_ops::'+cache._GATHER_SCHEMA
    assert dispatcher._C_cache_ops.indexer_k_quant_and_cache._implementations['CompositeExplicitAutograd'] is cache.write_indexer_cache
    assert dispatcher._C_cache_ops.indexer_k_quant_and_cache._schema == '_C_cache_ops::'+cache._INDEXER_SCHEMA
    assert dispatcher._C_cache_ops.cp_gather_indexer_k_quant_cache._schema == "_C_cache_ops::"+cache._INDEXER_GATHER_SCHEMA
    assert dispatcher._C_cache_ops.cp_gather_indexer_k_quant_cache._implementations["CompositeExplicitAutograd"] is cache.gather_indexer_cache
    assert dispatcher._C_cache_ops.concat_and_cache_mla._schema == "_C_cache_ops::"+cache._DS_SCHEMA
    assert dispatcher._C_cache_ops.concat_and_cache_mla._implementations["CompositeExplicitAutograd"] is cache.concat_ds_cache
    tx.release_runtime_hooks(name)
    assert dispatcher._namespaces=={}


@pytest.mark.parametrize('name',[cache._NAME,'concat_mla_q',cache._GATHER_NAME,cache._INDEXER_NAME,cache._INDEXER_GATHER_NAME,cache._DS_NAME])
def test_foreign_operator_is_not_replaced(name):
    foreign=object();ops=SimpleNamespace(_namespaces={'_C_cache_ops':SimpleNamespace(_ops={name:foreign})})
    with pytest.raises(tx.TransactionConflict,match='existing cache operator'):
        cache.register(SimpleNamespace(ops=ops))
    assert ops._namespaces['_C_cache_ops']._ops[name] is foreign


def test_unowned_registry_is_rejected():
    target=SimpleNamespace(ops=SimpleNamespace(_namespaces={}),library=SimpleNamespace(Library=lambda *args:SimpleNamespace(_transactional_registry=False)))
    with pytest.raises(RuntimeError,match='owned registry'):cache.register(target)

"""Metadata refusal and public transactional ownership for vocabulary ABI."""
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import custom_ops, vocab_embedding as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', ptr=10000):
        self.shape, self.dtype, self.ptr = shape, dtype, ptr
        self.device, self.is_cuda, self.contiguous = 'cuda:0', True, True
    def is_contiguous(self): return self.contiguous
    def data_ptr(self): return self.ptr
    def numel(self):
        n = 1
        for x in self.shape: n *= x
        return n
    def element_size(self): return 8 if self.dtype == 'int64' else 4


def inputs():
    return [Tensor((3,7)), Tensor((3,), 'int64', 20000),
            Tensor((8,7), ptr=30000), 10, 13, 2, 20, 23]


def test_original_storage_and_metadata_forwarded(monkeypatch):
    args = inputs(); calls = []
    monkeypatch.setattr(ops, '_native_cuda', lambda: True)
    monkeypatch.setattr(jt, 'sync_all', lambda wait: calls.append(wait), raising=False)
    monkeypatch.setattr(ops, 'import_module', lambda name: SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert ops.embedding(*args) is None
    assert calls == [True, tuple(args)]


@pytest.mark.parametrize('case,error',[
    ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
    ('dtype',NotImplementedError),('mixed',NotImplementedError),('ids_dtype',ValueError),
    ('rank',ValueError),('rows',ValueError),('width',ValueError),('stride',NotImplementedError),
    ('overlap_weight',ValueError),('overlap_ids',ValueError),('negative',ValueError),
    ('inverted_org',ValueError),('inverted_added',ValueError),('capacity',ValueError),
    ('overflow',ValueError),('bool',ValueError),('float',ValueError),('grid',ValueError),('zero_hidden',ValueError)])
def test_invalid_before_sync_or_launch(monkeypatch, case, error):
    args = inputs()
    monkeypatch.setattr(ops, '_native_cuda', lambda:case != 'backend')
    def refuse(*args): raise AssertionError('invalid metadata reached execution')
    monkeypatch.setattr(jt, 'sync_all', refuse, raising=False)
    monkeypatch.setattr(ops, 'import_module', refuse)
    if case == 'cpu': args[0].is_cuda = False
    if case == 'device': args[1].device = 'cuda:1'
    if case == 'dtype': args[0].dtype = args[2].dtype = 'int32'
    if case == 'mixed': args[0].dtype = 'float16'
    if case == 'ids_dtype': args[1].dtype = 'float32'
    if case == 'rank': args[1].shape = (1,3)
    if case == 'rows': args[0].shape = (2,7)
    if case == 'width': args[0].shape = (3,8)
    if case == 'stride': args[2].contiguous = False
    if case == 'overlap_weight': args[0].ptr = 30004
    if case == 'overlap_ids': args[0].ptr = 20004
    if case == 'negative': args[5] = -1
    if case == 'inverted_org': args[4] = 9
    if case == 'inverted_added': args[7] = 19
    if case == 'capacity': args[5] = 3
    if case == 'overflow': args[6] = 2**63
    if case == 'bool': args[3] = True
    if case == 'float': args[3] = 10.0
    if case == 'zero_hidden': args[0].shape=(3,0); args[2].shape=(8,0)
    if case == 'grid': args[0].shape=(2**31,7); args[1].shape=(2**31,)
    with pytest.raises(error): ops.embedding(*args)


def test_empty_does_not_launch(monkeypatch):
    args = inputs(); args[0].shape=(0,7); args[1].shape=(0,)
    monkeypatch.setattr(ops, '_native_cuda', lambda: True)
    monkeypatch.setattr(ops, 'import_module', lambda name:pytest.fail('empty launch'))
    assert ops.embedding(*args) is None


def test_schema_owned_registration_rollback(monkeypatch):
    monkeypatch.setattr(jt,'Function',type('NoAutograd',(),{}),raising=False)
    from jittor.compat.torch import library as api
    dispatcher=api._OpsDispatcher(None)
    monkeypatch.setattr(api,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=api); name='vocab-'+uuid4().hex
    with tx.runtime_hook(name):
        assert 'vocab_parallel_embedding' in custom_ops.register(target)
    bound=dispatcher._C.vocab_parallel_embedding
    assert bound._schema == '_C::'+ops.SCHEMA
    assert bound._implementations['CompositeExplicitAutograd'] is ops.embedding
    tx.release_runtime_hooks(name)
    assert dispatcher._namespaces == {}


def test_foreign_binding_refused():
    foreign=object(); ns=SimpleNamespace(_ops={'vocab_parallel_embedding':foreign})
    target=SimpleNamespace(ops=SimpleNamespace(_namespaces={'_C':ns}),library=SimpleNamespace(Library=lambda *a:None))
    with pytest.raises(tx.TransactionConflict):
        with tx.runtime_hook('vocab-foreign-'+uuid4().hex): custom_ops.register(target)
    assert ns._ops['vocab_parallel_embedding'] is foreign

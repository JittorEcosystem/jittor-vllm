"""Opaque private vocabulary ABI guards and owned registration."""
from types import SimpleNamespace
from uuid import uuid4
import jittor as jt
import pytest
from jittor.compat import transaction as tx
from jittor_vllm import vocab_embedding as vocab,custom_ops


class Tensor(jt.Var):
    def __init__(self,shape,dtype='float32',device='cuda:0',contiguous=True):
        self.shape,self.dtype,self.device=tuple(shape),dtype,device
        self.is_cuda=device.startswith('cuda');self.contiguous=contiguous
    def is_contiguous(self):return self.contiguous


def inputs():return [Tensor((9,5)),Tensor((9,),'int32'),Tensor((7,5)),10,13,2,100,102]


def test_private_lookup_forwards_original_output_weight_and_shards(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(vocab,'_native_cuda',lambda:True)
    monkeypatch.setattr(vocab,'import_module',lambda name: SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert vocab.vocab_parallel_embedding(*args) is None
    assert calls==[tuple(args)]


@pytest.mark.parametrize('case,error',[('backend',NotImplementedError),('cpu',NotImplementedError),
 ('device',ValueError),('weightdtype',NotImplementedError),('outputdtype',NotImplementedError),
 ('idsdtype',ValueError),('shape',ValueError),('stride',NotImplementedError),
 ('bounds',ValueError),('capacity',ValueError),('metadata_type',TypeError)])
def test_invalid_metadata_rejected_before_kernel(monkeypatch,case,error):
    args=inputs();monkeypatch.setattr(vocab,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('invalid call reached kernel import')
    monkeypatch.setattr(vocab,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    if case=='weightdtype':args[2].dtype='int8'
    if case=='outputdtype':args[0].dtype='float16'
    if case=='idsdtype':args[1].dtype='float32'
    if case=='shape':args[0].shape=(8,5)
    if case=='stride':args[2].contiguous=False
    if case=='bounds':args[4]=9
    if case=='capacity':args[2].shape=(6,5)
    if case=='metadata_type':args[3]=10.
    with pytest.raises(error):vocab.vocab_parallel_embedding(*args)


def test_empty_input_does_not_launch(monkeypatch):
    args=inputs();args[0].shape=(0,5);args[1].shape=(0,)
    monkeypatch.setattr(vocab,'_native_cuda',lambda:True)
    def refuse(name):raise AssertionError('empty input launched kernel')
    monkeypatch.setattr(vocab,'import_module',refuse)
    assert vocab.vocab_parallel_embedding(*args)is None


def test_real_registry_owns_new_op_and_rolls_back(monkeypatch):
    class NoAutograd:
        def __call__(self,*args,**kwargs):raise AssertionError('opaque host must not compute')
    monkeypatch.setattr(jt,'Function',NoAutograd,raising=False)
    from jittor.compat.torch import library
    dispatcher=library._OpsDispatcher(None)
    monkeypatch.setattr(library,'_library_state',lambda:{'dispatcher':dispatcher})
    target=SimpleNamespace(ops=dispatcher,library=library)
    with tx.runtime_hook(('vocab-op',uuid4().hex))as owner:
        assert 'vocab_parallel_embedding'in custom_ops.register(target)
        assert dispatcher._C.vocab_parallel_embedding._implementations['CompositeExplicitAutograd']is vocab.vocab_parallel_embedding
        owner.rollback()
    assert dispatcher._namespaces=={}


def test_foreign_vocab_binding_is_not_replaced():
    foreign=object();namespace=SimpleNamespace(_ops={'vocab_parallel_embedding':foreign})
    target=SimpleNamespace(ops=SimpleNamespace(_namespaces={'_C':namespace}),library=SimpleNamespace(Library=object))
    with tx.runtime_hook(('foreign-vocab',uuid4().hex))as owner:
        with pytest.raises(tx.TransactionConflict):custom_ops.register(target)
        owner.rollback()
    assert namespace._ops['vocab_parallel_embedding']is foreign

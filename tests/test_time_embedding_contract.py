"""Voxtral constructor routing/source ownership; real CUDA is audited separately."""
import hashlib
import inspect
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
import pytest
import jittor as jt
from jittor.compat.transaction import runtime_hook, TransactionConflict
from jittor_vllm import time_embedding as patch


class Value(jt.Var):
    def __init__(self, values, *, device='cuda:0', dtype=None):
        self.values = np.asarray(values, dtype=dtype)
        self.device = device
        self.is_cuda = device.startswith('cuda')
        self.dtype = 'float32' if self.values.dtype == np.float32 else str(self.values.dtype)
        self.shape = self.values.shape
    def float(self):
        return Value(self.values.astype(np.float32), device=self.device)
    def __rmul__(self, other):
        return Value(np.multiply(np.float32(other), self.values, dtype=np.float32), device=self.device)
    def __mul__(self, other):
        rhs = other.values if isinstance(other, Value) else np.float32(other)
        return Value(np.multiply(self.values, rhs, dtype=np.float32), device=self.device)


class Torch:
    float32 = 'float32'
    def arange(self, n, device):
        return Value(np.arange(n, dtype=np.int64), device=device)
    def tensor(self, x, dtype, device):
        assert dtype == self.float32
        return Value(np.float32(x), device=device)
    def exp(self, x):
        return Value(np.exp(x.values, dtype=np.float32), device=x.device)


def fixture(monkeypatch, *, device='cuda:0', dtype='float32', size=1536, fail=False):
    calls=[]
    class TimeEmbedding:
        def __init__(self, dim, theta=10000.0):
            calls.append(('original',dim,theta))
            if fail:raise ValueError('original constructor failure')
            self.dim=dim;self.theta=theta
            self.inv_freq=Value(np.zeros(size,np.float32),device=device)
            self.inv_freq.dtype=dtype
        def forward(self,t):return t
        def register_buffer(self,name,value,persistent):
            calls.append(('register',name,persistent));setattr(self,name,value)
    module=SimpleNamespace(TimeEmbedding=TimeEmbedding,torch=Torch())
    sources=[(module,'module', 'MODULE_SOURCE_SHA256'),
             (TimeEmbedding.__init__,'init','INIT_SOURCE_SHA256'),
             (TimeEmbedding.forward,'forward','FORWARD_SOURCE_SHA256')]
    monkeypatch.setattr(inspect,'getsource',lambda obj:next(s for target,s,_ in sources if obj is target))
    for _,source,constant in sources:monkeypatch.setattr(patch,constant,hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(patch,'_native_cuda',lambda:True)
    return module,calls


def test_native_rounding_sequence_constructor_and_rollback(monkeypatch):
    module,calls=fixture(monkeypatch);original=module.TimeEmbedding.__init__;forward=module.TimeEmbedding.forward
    with runtime_hook(('time-frequency',uuid4().hex)) as owner:
        assert patch.patch_time_embedding(module)
        assert not patch.patch_time_embedding(module)
        obj=module.TimeEmbedding(3072)
        assert calls==[('original',3072,10000.0),('register','inv_freq',False)]
        assert obj.inv_freq.shape==(1536,) and obj.inv_freq.dtype=='float32'
        # Regression: Native CUDA uses rounded reciprocal multiplication, which
        # differs from direct division at this first nonzero exponent.
        product=np.float32(-np.log(10000.0))
        reciprocal=np.float32(1.0/1536)
        native=np.float32(product*reciprocal)
        direct=np.float32(product/np.float32(1536))
        assert native.view(np.uint32)!=direct.view(np.uint32)
        expected=np.exp(native,dtype=np.float32)
        assert obj.inv_freq.values[1].view(np.uint32)==expected.view(np.uint32)
        sentinel=object();assert obj.forward(sentinel)is sentinel
        assert module.TimeEmbedding.forward is forward
        owner.rollback()
    assert module.TimeEmbedding.__init__ is original
    assert not hasattr(module.TimeEmbedding,patch._MARKER)


@pytest.mark.parametrize('case',['cpu','dtype','size','backend','dim','theta','subclass'])
def test_outside_declared_time_frequency_scope_keeps_original(monkeypatch,case):
    module,calls=fixture(monkeypatch,device='cpu' if case=='cpu' else 'cuda:0',dtype='float16' if case=='dtype' else 'float32',size=8 if case=='size' else 1536)
    if case=='backend':monkeypatch.setattr(patch,'_native_cuda',lambda:False)
    with runtime_hook(('time-outside',uuid4().hex)) as owner:
        assert patch.patch_time_embedding(module)
        cls=type('Subclass',(module.TimeEmbedding,),{}) if case=='subclass' else module.TimeEmbedding
        cls(64 if case=='dim' else 3072,5000.0 if case=='theta' else 10000.0)
        assert len(calls)==1 and calls[0][0]=='original'
        owner.rollback()


@pytest.mark.parametrize('case',['module_source','init_source','forward_source','init_signature','forward_signature'])
def test_source_or_signature_drift_is_rejected_before_mutation(monkeypatch,case):
    module,_=fixture(monkeypatch)
    if case.endswith('_source'):monkeypatch.setattr(patch,{'module_source':'MODULE_SOURCE_SHA256','init_source':'INIT_SOURCE_SHA256','forward_source':'FORWARD_SOURCE_SHA256'}[case],'0'*64)
    elif case=='init_signature':
        def changed(self,dim,theta=10000.0,other=None):pass
        module.TimeEmbedding.__init__=changed
    else:
        def changed(self,t,other=None):pass
        module.TimeEmbedding.forward=changed
    before=module.TimeEmbedding.__init__
    with pytest.raises(RuntimeError,match='source/signature changed'):patch.patch_time_embedding(module)
    assert module.TimeEmbedding.__init__ is before
    assert not hasattr(module.TimeEmbedding,patch._MARKER)


def test_original_exception_propagates_and_transaction_restores(monkeypatch):
    module,_=fixture(monkeypatch,fail=True);original=module.TimeEmbedding.__init__
    with pytest.raises(ValueError,match='original constructor failure'):
        with runtime_hook(('time-original-error',uuid4().hex)):
            patch.patch_time_embedding(module);module.TimeEmbedding(3072)
    assert module.TimeEmbedding.__init__ is original
    assert not hasattr(module.TimeEmbedding,patch._MARKER)


def test_external_constructor_replacement_is_preserved_on_conflict(monkeypatch):
    module,_=fixture(monkeypatch)
    def foreign(self,dim,theta=10000.0):pass
    with pytest.raises(TransactionConflict):
        with runtime_hook(('time-conflict',uuid4().hex)):
            patch.patch_time_embedding(module);module.TimeEmbedding.__init__=foreign;raise ValueError('rollback')
    assert module.TimeEmbedding.__init__ is foreign

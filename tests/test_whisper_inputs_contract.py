"""Whisper-only batch shape routing and transaction contracts, not tensor math."""
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
from jittor.compat.transaction import runtime_hook, TransactionConflict
import pytest

from jittor_vllm import whisper_inputs as patch


class Feature(jt.Var):
    def __init__(self, shape=(80,17), *, device='cuda', dtype='fp32', identity=None):
        self.shape=shape;self.ndim=len(shape);self.is_cuda=device=='cuda';self.dtype=dtype
        self.identity=object() if identity is None else identity
    def unsqueeze(self, axis):
        assert axis==0
        return Feature((1,*self.shape),device='cuda' if self.is_cuda else 'cpu',
                       dtype=self.dtype,identity=self.identity)
    def __iter__(self):
        for _ in range(self.shape[0]):
            yield Feature(self.shape[1:],device='cuda' if self.is_cuda else 'cpu',
                          dtype=self.dtype,identity=self.identity)


def module_fixture(monkeypatch):
    trace=[]
    class Encoder:
        def __init__(self):
            self.conv1=object();self.conv2=object();self.weight=object()
        def forward(self,input_features):
            trace.append(input_features)
            features=list(input_features)
            if features and all(x.ndim==2 for x in features):
                raise ValueError('original Conv1d needs N,C,L')
            return ('original-output',features)
    original=Encoder.forward
    module=SimpleNamespace(WhisperEncoder=Encoder)
    monkeypatch.setattr(patch,'_native_cuda',lambda:True)
    monkeypatch.setattr(patch.inspect,'getsource',lambda _: 'pinned source')
    monkeypatch.setattr(patch,'_FORWARD_SOURCE_SHA256',
                        patch.hashlib.sha256(b'pinned source').hexdigest())
    return module,trace,original


@pytest.mark.parametrize('container',['tensor','list'])
@pytest.mark.parametrize('dtype',['fp32','fp16','bf16'])
def test_model_owned_shape_only_preserves_storage_and_rolls_back(monkeypatch,container,dtype):
    module,trace,original=module_fixture(monkeypatch);enc=module.WhisperEncoder()
    x=Feature((2,80,17),dtype=dtype) if container=='tensor' else [Feature(dtype=dtype),Feature(dtype=dtype)]
    before=dict(vars(enc));tensor_members=dict(vars(Feature))
    with pytest.raises(ValueError,match='N,C,L'):original(enc,x)
    trace.clear()
    with runtime_hook(('whisper-inputs',uuid4().hex)) as owner:
        assert patch.patch_encoder_inputs(module)
        assert not patch.patch_encoder_inputs(module)
        result=enc.forward(x)
        assert result[0]=='original-output'
        incoming=result[1]
        assert len(incoming)==2 and all(v.shape==(1,80,17) and v.dtype==dtype for v in incoming)
        expected=list(x)
        assert [v.identity for v in incoming]==[v.identity for v in expected]
        assert dict(vars(enc))==before and dict(vars(Feature))==tensor_members
        owner.rollback()
    assert module.WhisperEncoder.forward is original
    assert not hasattr(module.WhisperEncoder,patch._MARKER)


@pytest.mark.parametrize('case',['batched_list','empty','foreign','cpu','backend'])
def test_outside_unbatched_cuda_scope_delegates_original(monkeypatch,case):
    module,trace,original=module_fixture(monkeypatch);enc=module.WhisperEncoder()
    x=[Feature((2,80,17))]
    if case=='empty':x=[]
    if case=='foreign':x=(Feature((2,80,17)),)
    if case=='cpu':x=[Feature(device='cpu')]
    if case=='backend':
        x=[Feature()];monkeypatch.setattr(patch,'_native_cuda',lambda:False)
    with runtime_hook(('whisper-outside',uuid4().hex)) as owner:
        assert patch.patch_encoder_inputs(module)
        if case in ['cpu','backend']:
            with pytest.raises(ValueError):enc.forward(x)
        else:enc.forward(x)
        assert trace==[x] and trace[0] is x
        owner.rollback()


@pytest.mark.parametrize('case',['source','signature'])
def test_source_or_signature_drift_rejected_before_mutation(monkeypatch,case):
    module,trace,original=module_fixture(monkeypatch)
    if case=='source':monkeypatch.setattr(patch.inspect,'getsource',lambda _:'changed source')
    else:
        def changed(self,input_features,other):pass
        module.WhisperEncoder.forward=changed
    before=module.WhisperEncoder.forward
    with pytest.raises(RuntimeError,match='source/signature changed'):patch.patch_encoder_inputs(module)
    assert module.WhisperEncoder.forward is before
    assert not hasattr(module.WhisperEncoder,patch._MARKER)


def test_foreign_replacement_is_not_overwritten_on_rollback(monkeypatch):
    module,trace,original=module_fixture(monkeypatch)
    foreign=lambda self,input_features:None
    with pytest.raises(TransactionConflict):
        with runtime_hook(('whisper-conflict',uuid4().hex)):
            assert patch.patch_encoder_inputs(module)
            module.WhisperEncoder.forward=foreign
            raise ValueError('trigger rollback through normal exceptional exit')
    assert module.WhisperEncoder.forward is foreign

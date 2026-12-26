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


class CausalFeature(Feature):
    """Opaque rank metadata, never a substitute for convolution numerics."""
    def numel(self):
        size = 1
        for dimension in self.shape:
            size *= dimension
        return size

    def unsqueeze(self, axis):
        assert axis == 0
        return CausalFeature((1, *self.shape),
                             device='cuda' if self.is_cuda else 'cpu',
                             dtype=self.dtype, identity=self.identity)

    def squeeze(self, axis):
        assert axis == 0 and self.shape[0] == 1
        return CausalFeature(self.shape[1:],
                             device='cuda' if self.is_cuda else 'cpu',
                             dtype=self.dtype, identity=self.identity)


def causal_module_fixture(monkeypatch):
    trace = []

    class CausalConv:
        def __init__(self):
            self.weight = object()
            self.bias = object()

        def forward(self, x):
            trace.append(x)
            return x

    def pad(x, paddings, mode='constant', value=0.0):
        return x

    def forward_conv(self, input_features):
        return input_features

    module = SimpleNamespace(WhisperCausalConv1d=CausalConv, _pad1d=pad,
                             WhisperCausalEncoder=SimpleNamespace(
                                 forward_conv=forward_conv),
                             torch=SimpleNamespace(float32='fp32',
                                                   float16='fp16',
                                                   bfloat16='bf16'))
    original = CausalConv.forward
    pinned = [(module, 'module source', '_CAUSAL_MODULE_SOURCE_SHA256'),
              (original, 'conv source', '_CAUSAL_CONV_SOURCE_SHA256'),
              (pad, 'pad source', '_CAUSAL_PAD_SOURCE_SHA256'),
              (forward_conv, 'encoder source', '_CAUSAL_ENCODER_SOURCE_SHA256')]

    def getsource(obj):
        return next(source for target, source, _ in pinned if obj is target)

    monkeypatch.setattr(patch.inspect, 'getsource', getsource)
    for _, source, constant in pinned:
        monkeypatch.setattr(patch, constant,
                            patch.hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(patch, '_native_cuda', lambda: True)
    return module, trace, original


@pytest.mark.parametrize('dtype', ['fp32', 'fp16', 'bf16'])
def test_causal_singleton_route_preserves_owner_and_rolls_back(monkeypatch, dtype):
    module, trace, original = causal_module_fixture(monkeypatch)
    conv = module.WhisperCausalConv1d()
    x = CausalFeature((4, 9), dtype=dtype)
    before = dict(vars(conv))
    input_before = dict(vars(x))
    tensor_members = dict(vars(jt.Var))
    with runtime_hook(('causal-whisper-input', uuid4().hex)) as owner:
        assert patch.patch_causal_conv_inputs(module)
        installed = module.WhisperCausalConv1d.forward
        assert not patch.patch_causal_conv_inputs(module)
        assert module.WhisperCausalConv1d.forward is installed
        y = conv.forward(x)
        assert len(trace) == 1 and trace[0].shape == (1, 4, 9)
        assert trace[0].identity is x.identity
        assert y.shape == x.shape and y.dtype == x.dtype
        assert y.identity is x.identity
        assert vars(conv) == before and vars(x) == input_before
        assert vars(jt.Var) == tensor_members
        owner.rollback()
    assert module.WhisperCausalConv1d.forward is original
    assert not hasattr(module.WhisperCausalConv1d, patch._CAUSAL_MARKER)


@pytest.mark.parametrize('dtype', ['fp32', 'fp16', 'bf16'])
@pytest.mark.parametrize('case', ['rank3', 'rank1', 'zero_frames',
                                 'zero_channels', 'cpu', 'fp64', 'int32',
                                 'foreign', 'backend'])
def test_causal_outside_floating_nonempty_rank2_delegates_identity(monkeypatch, case, dtype):
    module, trace, original = causal_module_fixture(monkeypatch)
    x = CausalFeature((4, 9), dtype=dtype)
    if case == 'rank3': x = CausalFeature((1, 4, 9), dtype=dtype)
    if case == 'rank1': x = CausalFeature((9,), dtype=dtype)
    if case == 'zero_frames': x = CausalFeature((4, 0), dtype=dtype)
    if case == 'zero_channels': x = CausalFeature((0, 9), dtype=dtype)
    if case == 'cpu': x = CausalFeature((4, 9), device='cpu', dtype=dtype)
    if case in ('fp64', 'int32'): x = CausalFeature((4, 9), dtype=case)
    if case == 'foreign': x = object()
    if case == 'backend': monkeypatch.setattr(patch, '_native_cuda', lambda: False)
    with runtime_hook(('causal-whisper-outside', uuid4().hex)) as owner:
        assert patch.patch_causal_conv_inputs(module)
        assert module.WhisperCausalConv1d().forward(x) is x
        assert trace == [x] and trace[0] is x
        owner.rollback()
    assert module.WhisperCausalConv1d.forward is original


@pytest.mark.parametrize('case', ['module_source', 'conv_source', 'pad_source',
                                 'encoder_source', 'conv_signature',
                                 'pad_signature', 'encoder_signature',
                                 'unavailable_source'])
def test_causal_all_source_and_signature_guards_precede_mutation(monkeypatch, case):
    module, trace, original = causal_module_fixture(monkeypatch)
    if case.endswith('_source') and case != 'unavailable_source':
        names = {'module_source': '_CAUSAL_MODULE_SOURCE_SHA256',
                 'conv_source': '_CAUSAL_CONV_SOURCE_SHA256',
                 'pad_source': '_CAUSAL_PAD_SOURCE_SHA256',
                 'encoder_source': '_CAUSAL_ENCODER_SOURCE_SHA256'}
        monkeypatch.setattr(patch, names[case], 'changed')
    elif case == 'unavailable_source':
        def unavailable(_): raise OSError('source unavailable')
        monkeypatch.setattr(patch.inspect, 'getsource', unavailable)
    else:
        def changed(self, x, extra): pass
        if case == 'conv_signature': module.WhisperCausalConv1d.forward = changed
        if case == 'pad_signature': module._pad1d = changed
        if case == 'encoder_signature': module.WhisperCausalEncoder.forward_conv = changed
    before = module.WhisperCausalConv1d.forward
    with pytest.raises(RuntimeError, match='source/signature changed'):
        patch.patch_causal_conv_inputs(module)
    assert module.WhisperCausalConv1d.forward is before
    assert not hasattr(module.WhisperCausalConv1d, patch._CAUSAL_MARKER)
    assert not trace


def test_causal_exceptional_exit_restores_method_and_marker(monkeypatch):
    module, trace, original = causal_module_fixture(monkeypatch)
    with pytest.raises(ValueError, match='trigger rollback'):
        with runtime_hook(('causal-whisper-rollback', uuid4().hex)):
            assert patch.patch_causal_conv_inputs(module)
            raise ValueError('trigger rollback')
    assert module.WhisperCausalConv1d.forward is original
    assert not hasattr(module.WhisperCausalConv1d, patch._CAUSAL_MARKER)


def test_causal_foreign_replacement_survives_conflict(monkeypatch):
    module, trace, original = causal_module_fixture(monkeypatch)
    foreign = lambda self, x: None
    with pytest.raises(TransactionConflict):
        with runtime_hook(('causal-whisper-conflict', uuid4().hex)):
            assert patch.patch_causal_conv_inputs(module)
            module.WhisperCausalConv1d.forward = foreign
            raise ValueError('trigger rollback')
    assert module.WhisperCausalConv1d.forward is foreign


def test_causal_callback_registration_and_absent_target():
    assert patch.PATCHES['vllm.model_executor.models.whisper'] is patch.patch_encoder_inputs
    assert patch.PATCHES['vllm.model_executor.models.whisper_causal'] is patch.patch_causal_conv_inputs
    assert not patch.patch_causal_conv_inputs(SimpleNamespace())

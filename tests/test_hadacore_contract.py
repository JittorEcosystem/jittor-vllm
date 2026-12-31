"""Hadacore source identity, public storage delegation and refusal boundaries."""
import hashlib
import math
import sys
from types import SimpleNamespace

import jittor as jt
import pytest

from jittor_vllm import custom_ops, hadacore


class Tensor(jt.Var):
    def __init__(self):
        self.shape, self.dtype = (2, 128), 'bfloat16'
        self.is_cuda, self.device, self.contiguous, self.ptr = True, 'cuda:0', True, 4096
        self.events = []

    def is_contiguous(self): return self.contiguous
    def numel(self): return math.prod(self.shape)
    def data_ptr(self): return self.ptr
    def sync(self): self.events.append('publish')


def activate(monkeypatch):
    monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True, evidence={'build_backend': 'cuda'})))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(
        get_device_capability=lambda device: (8, 9))))


def test_original_storage_is_explicit_output_after_read_barrier(monkeypatch):
    activate(monkeypatch)
    x = Tensor()
    monkeypatch.setattr(jt, 'sync_all', lambda value: x.events.append(('readers', value)), raising=False)
    def code(**kw):
        assert kw['inputs'] == kw['outputs'] == [x]
        assert 'cudaStreamPerThread' in kw['cuda_src']
        assert 'ScalarType::BFloat16' in kw['cuda_src']
        assert kw['cuda_header'] is hadacore.CUDA_HEADER
        x.events.append('kernel')
    monkeypatch.setattr(jt, 'code', code, raising=False)
    assert hadacore.transform(x, True) is x
    assert x.events == [('readers', True), 'kernel', 'publish']
    assert custom_ops._IMPLEMENTATIONS['hadacore_transform'] is hadacore.transform
    assert ('hadacore_transform', hadacore.SCHEMA) in custom_ops._OPERATORS
    assert hadacore.SCHEMA == 'hadacore_transform(Tensor! x, bool inplace) -> Tensor'


def test_view_storage_uses_token_launch_without_rebind(monkeypatch):
    activate(monkeypatch)
    x = Tensor()
    x._base = object()
    monkeypatch.setattr(jt, 'sync_all', lambda value: x.events.append(('readers', value)), raising=False)
    token = SimpleNamespace(sync=lambda: x.events.append('token_publish'))
    def code(shape, dtype, inputs, **kw):
        assert shape == (1,) and dtype == 'int32' and inputs == [x]
        assert 'outputs' not in kw
        assert 'const_cast<in0_type*>(in0_p)' in kw['cuda_src']
        assert 'ScalarType::BFloat16' in kw['cuda_src']
        assert kw['cuda_header'] is hadacore.CUDA_HEADER
        x.events.append('view_kernel')
        return token
    monkeypatch.setattr(jt, 'code', code, raising=False)
    assert hadacore.transform(x, True) is x
    assert x.events == [('readers', True), 'view_kernel', 'token_publish']


@pytest.mark.parametrize('case', ['backend', 'cpu', 'false', 'truthy', 'dtype', 'scalar',
                                  'empty', 'width', 'width_max', 'stride', 'alignment', 'capacity', 'sm'])
def test_invalid_metadata_does_not_schedule_or_write(monkeypatch, case):
    activate(monkeypatch)
    x, inplace = Tensor(), True
    if case == 'backend':
        monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
            SimpleNamespace(enabled=False, evidence={})))
    if case == 'cpu': x.is_cuda = False
    if case == 'false': inplace = False
    if case == 'truthy': inplace = 1
    if case == 'dtype': x.dtype = 'float32'
    if case == 'scalar': x.shape = ()
    if case == 'empty': x.shape = (0, 128)
    if case == 'width': x.shape = (2, 129)
    if case == 'width_max': x.shape = (1, 65536)
    if case == 'stride': x.contiguous = False
    if case == 'alignment': x.ptr += 2
    if case == 'capacity': x.shape = (2**24, 128)
    if case == 'sm': sys.modules['torch'].cuda.get_device_capability = lambda device: (7, 5)
    def refuse(*args, **kwargs): raise AssertionError('invalid input scheduled CUDA work')
    monkeypatch.setattr(jt, 'sync_all', refuse, raising=False)
    monkeypatch.setattr(jt, 'code', refuse, raising=False)
    with pytest.raises((ValueError, NotImplementedError)):
        hadacore.transform(x, inplace)
    assert not x.events


def test_pinned_tensorcore_numerical_body_and_license():
    source = hadacore.CUDA_HEADER
    body = source[source.index('constexpr int launch_configs_big'):source.index('constexpr int64_t ceil_div')]
    # Undo the sole dtype spelling/string-literal glue changes before comparing
    # this region to vLLM 98dff2a8's original CUDA bytes.
    body = body.replace('ScalarType', 'torch::headeronly::ScalarType').replace(r'\x40p0', '@p0')
    assert hashlib.sha256(body.encode()).hexdigest() == 'af775a853ed05437fa3af7e3eacc00dbd046d83e84075b24af2eafd62a21a10a'
    assert 'Copyright 2024 Meta' in source
    assert 'Redistribution and use in source and binary forms' in source
    assert 'THIS SOFTWARE IS PROVIDED' in source

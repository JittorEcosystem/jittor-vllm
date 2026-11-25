"""Metadata and routing contracts for the interleaved SwiGLU-OAI ABI."""
from types import SimpleNamespace

import jittor as jt
import pytest

from jittor_vllm import custom_ops, swiglu_oai as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', ptr=1000):
        self.shape, self.dtype, self.ptr = shape, dtype, ptr
        self.device, self.is_cuda, self.contiguous = 'cuda:0', True, True

    def is_contiguous(self):
        return self.contiguous

    def numel(self):
        import math
        return math.prod(self.shape)

    def data_ptr(self):
        return self.ptr

    def element_size(self):
        return 4 if self.dtype == 'float32' else 2


def activate(monkeypatch):
    monkeypatch.setattr(jt, 'sync_all', lambda *args: None, raising=False)
    monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True, evidence={'build_backend': 'cuda'})))


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('parameters', [(), (1.25, 3.)])
def test_default_and_custom_parameters_reach_original_output(monkeypatch, dtype, parameters):
    activate(monkeypatch)
    out, x, calls = Tensor((2, 3, 17), dtype, 10000), Tensor((2, 3, 34), dtype), []
    monkeypatch.setattr(ops, 'import_module', lambda name:
        SimpleNamespace(launch=lambda *args: calls.append((name, args))))
    assert ops.swigluoai_and_mul(out, x, *parameters) is None
    assert calls == [('jittor_vllm.cuda_swiglu_oai',
                      (out, x, *(parameters or (1.702, 7.))))]
    assert ('swigluoai_and_mul', ops.SCHEMA) in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['swigluoai_and_mul'] is ops.swigluoai_and_mul
    assert ops.SCHEMA == ('swigluoai_and_mul(Tensor! out, Tensor input, '
                          'float alpha=1.702, float limit=7.) -> ()')


@pytest.mark.parametrize('case,error', [
    ('backend', NotImplementedError), ('cpu', NotImplementedError),
    ('dtype', NotImplementedError), ('out_dtype', NotImplementedError),
    ('shape', ValueError), ('odd', ValueError), ('scalar', ValueError),
    ('device', ValueError), ('input_stride', NotImplementedError),
    ('output_stride', NotImplementedError), ('overlap', ValueError),
    ('alpha_negative', ValueError), ('limit_negative', ValueError),
    ('alpha_nan', ValueError), ('limit_nan', ValueError),
    ('alpha_inf', ValueError), ('limit_inf', ValueError),
    ('alpha_zero', ValueError), ('limit_zero', ValueError)])
def test_invalid_metadata_never_imports_kernel(monkeypatch, case, error):
    activate(monkeypatch)
    out, x, alpha, limit = Tensor((2, 17), ptr=10000), Tensor((2, 34)), 1.702, 7.
    def refuse(name):
        raise AssertionError('invalid metadata reached kernel')
    monkeypatch.setattr(ops, 'import_module', refuse)
    if case == 'backend':
        monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
            SimpleNamespace(enabled=False, evidence={})))
    if case == 'cpu': x.is_cuda = False
    if case == 'dtype': x.dtype = 'int32'
    if case == 'out_dtype': out.dtype = 'float16'
    if case == 'shape': out.shape = (2, 18)
    if case == 'odd': x.shape = (2, 35)
    if case == 'scalar': x.shape = ()
    if case == 'device': out.device = 'cuda:1'
    if case == 'input_stride': x.contiguous = False
    if case == 'output_stride': out.contiguous = False
    if case == 'overlap': out.ptr = x.ptr + 4
    if case.startswith('alpha_'):
        alpha = {'negative': -1., 'nan': float('nan'), 'inf': float('inf'), 'zero': 0.}[case[6:]]
    if case.startswith('limit_'):
        limit = {'negative': -1., 'nan': float('nan'), 'inf': float('inf'), 'zero': 0.}[case[6:]]
    with pytest.raises(error):
        ops.swigluoai_and_mul(out, x, alpha, limit)


def test_activation_patch_preserves_swiglu_oai_cuda_binding():
    from jittor_vllm import layers
    name = 'vllm.model_executor.layers.activation'
    class OAI:
        def forward_native(self, x): return 'expression'
        def forward_cuda(self, x): return 'private binding'
    class Other:
        def forward_native(self, x): return 'other expression'
        def forward_cuda(self, x): return 'unavailable kernel'
    OAI.__module__ = Other.__module__ = name
    original = OAI.forward_cuda
    module = SimpleNamespace(__name__=name, SwigluOAIAndMul=OAI, Other=Other)
    assert layers.patch_activations(module)
    assert OAI.forward_cuda is original
    assert Other.forward_cuda is Other.forward_native
    assert not layers.patch_activations(module)

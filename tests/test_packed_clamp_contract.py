"""Bounded parameter and output ownership contracts for packed SwiGLU."""
from types import SimpleNamespace

import jittor as jt
import pytest

from jittor_vllm import custom_ops, packed_clamp as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', ptr=1000):
        self.shape, self.dtype, self.ptr = shape, dtype, ptr
        self.device, self.is_cuda, self.contiguous = 'cuda:0', True, True

    def is_contiguous(self): return self.contiguous
    def data_ptr(self): return self.ptr
    def element_size(self): return 4 if self.dtype == 'float32' else 2
    def numel(self):
        import math
        return math.prod(self.shape)


def activate(monkeypatch):
    monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True, evidence={'build_backend': 'cuda'})))


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_exact_abi_narrows_parameters_and_retains_result(monkeypatch, dtype):
    activate(monkeypatch)
    result, x, calls = Tensor((2, 3, 17), dtype, 10000), Tensor((2, 3, 34), dtype), []
    monkeypatch.setattr(ops, 'import_module', lambda name:
        SimpleNamespace(launch=lambda *args: calls.append((name, args))))
    assert ops.silu_and_mul_with_clamp(result, x, 7.00000001) is None
    assert ops.silu_and_mul_with_clamp(result, x, 7., 1.702, -.375) is None
    assert calls == [('jittor_vllm.cuda_packed_clamp', (result, x, 7., 1., 0.)),
                     ('jittor_vllm.cuda_packed_clamp',
                      (result, x, 7., ops._fp32(1.702, 'alpha'), -.375))]
    assert ('silu_and_mul_with_clamp', ops.SCHEMA) in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['silu_and_mul_with_clamp'] is ops.silu_and_mul_with_clamp
    assert ops.SCHEMA == ('silu_and_mul_with_clamp(Tensor! result, Tensor input, '
                          'float limit, float alpha=1.0, float beta=0.0) -> ()')


@pytest.mark.parametrize('case,error', [
    ('backend', NotImplementedError), ('cpu', NotImplementedError),
    ('dtype', NotImplementedError), ('out_dtype', NotImplementedError),
    ('shape', ValueError), ('odd', ValueError), ('scalar', ValueError),
    ('device', ValueError), ('stride', NotImplementedError), ('overlap', ValueError),
    ('nonexact_half', NotImplementedError), ('nonexact_bf16', NotImplementedError),
    ('limit_negative', ValueError), ('alpha_zero', ValueError),
    ('alpha_nan', ValueError), ('beta_inf', ValueError),
    ('alpha_underflow', ValueError), ('beta_overflow', ValueError)])
def test_invalid_metadata_never_imports_kernel(monkeypatch, case, error):
    activate(monkeypatch)
    result, x = Tensor((2, 17), ptr=10000), Tensor((2, 34))
    limit, alpha, beta = 7., 1., 0.
    def refuse(name): raise AssertionError('invalid metadata reached kernel')
    monkeypatch.setattr(ops, 'import_module', refuse)
    if case == 'backend':
        monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
            SimpleNamespace(enabled=False, evidence={})))
    if case == 'cpu': x.is_cuda = False
    if case == 'dtype': x.dtype = 'int32'
    if case == 'out_dtype': result.dtype = 'float16'
    if case == 'shape': result.shape = (2, 18)
    if case == 'odd': x.shape = (2, 35)
    if case == 'scalar': x.shape = ()
    if case == 'device': result.device = 'cuda:1'
    if case == 'stride': result.contiguous = False
    if case == 'overlap': result.ptr = x.ptr + 4
    if case.startswith('nonexact_'):
        result.dtype = x.dtype = 'float16' if case == 'nonexact_half' else 'bfloat16'
        limit = 7.1
    if case == 'limit_negative': limit = -7.
    if case == 'alpha_zero': alpha = 0.
    if case == 'alpha_nan': alpha = float('nan')
    if case == 'beta_inf': beta = float('inf')
    if case == 'alpha_underflow': alpha = 1e-100
    if case == 'beta_overflow': beta = 1e100
    with pytest.raises(error):
        ops.silu_and_mul_with_clamp(result, x, limit, alpha, beta)


def test_empty_result_does_not_launch(monkeypatch):
    activate(monkeypatch)
    def refuse(name): raise AssertionError('empty input launched kernel')
    monkeypatch.setattr(ops, 'import_module', refuse)
    assert ops.silu_and_mul_with_clamp(Tensor((0, 17)), Tensor((0, 34)), 7.) is None


def test_activation_patch_preserves_packed_clamp_cuda_binding():
    from jittor_vllm import layers
    name = 'vllm.model_executor.layers.activation'
    class Clamp:
        def forward_native(self, x): return 'expression'
        def forward_cuda(self, x): return 'private binding'
    class Other:
        def forward_native(self, x): return 'other expression'
        def forward_cuda(self, x): return 'unavailable kernel'
    Clamp.__module__ = Other.__module__ = name
    original = Clamp.forward_cuda
    module = SimpleNamespace(__name__=name, SiluAndMulWithClamp=Clamp, Other=Other)
    assert layers.patch_activations(module)
    assert Clamp.forward_cuda is original
    assert Other.forward_cuda is Other.forward_native
    assert not layers.patch_activations(module)

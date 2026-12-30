"""Metadata guards and owned ABI; CUDA data checks live in the runtime suite."""
import inspect
from types import SimpleNamespace

import jittor as jt
import pytest

from jittor_vllm import custom_ops, int8_group_quant as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', ptr=10000):
        self.shape, self.dtype, self.ptr = shape, dtype, ptr
        self.device, self.is_cuda, self.contiguous = 'cuda:0', True, True

    def is_contiguous(self): return self.contiguous
    def numel(self):
        import math
        return math.prod(self.shape)
    def data_ptr(self): return self.ptr
    def element_size(self): return {'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1}[self.dtype]


def activate(monkeypatch):
    monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
        SimpleNamespace(enabled=True, evidence={'build_backend': 'cuda'})))


def inputs():
    return Tensor((2, 128)), Tensor((2, 128), 'int8', 20000), Tensor((2, 2), ptr=30000)


def test_exact_buffers_and_parameters_reach_pinned_kernel(monkeypatch):
    activate(monkeypatch)
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kw): calls.append((grid, args, kw))
            return launch
    monkeypatch.setattr(ops, '_upstream_kernel', lambda: Kernel())
    args = inputs()
    assert ops.quantize(*args, 64, 1e-10, -128., 127.) is None
    assert calls == [((4,), (*args, 64, 64, 1e-10),
                      {'int8_min': -128., 'int8_max': 127., 'BLOCK': 64,
                       'num_warps': 1, 'num_stages': 1})]
    assert ('per_token_group_quant_int8', ops.SCHEMA) in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['per_token_group_quant_int8'] is ops.quantize
    assert ops.SCHEMA == ('per_token_group_quant_int8(Tensor input, Tensor! output_q, Tensor! '
                          'output_s, int group_size, float eps, float int8_min, float int8_max) -> ()')


@pytest.mark.parametrize('case,error', [
    ('backend', NotImplementedError), ('cpu', NotImplementedError),
    ('device', ValueError), ('input_dtype', NotImplementedError),
    ('output_dtype', NotImplementedError), ('scale_dtype', NotImplementedError),
    ('rank', ValueError), ('shape', ValueError), ('scale_shape', ValueError),
    ('empty', ValueError), ('group', NotImplementedError), ('bool_group', NotImplementedError),
    ('stride', NotImplementedError), ('output_stride', NotImplementedError),
    ('overlap', ValueError), ('bounds', ValueError), ('eps_zero', ValueError),
    ('eps_inf', ValueError), ('eps_nan', ValueError), ('eps_underflow', ValueError)])
def test_invalid_metadata_refused_before_kernel(monkeypatch, case, error):
    activate(monkeypatch)
    args = list(inputs()); group, eps, lower = 64, 1e-10, -128.
    def refuse(): raise AssertionError('invalid inputs reached the kernel')
    monkeypatch.setattr(ops, '_upstream_kernel', refuse)
    if case == 'backend':
        monkeypatch.setattr(jt, 'capability', SimpleNamespace(accelerator=lambda name:
            SimpleNamespace(enabled=False, evidence={})))
    if case == 'cpu': args[0].is_cuda = False
    if case == 'device': args[1].device = 'cuda:1'
    if case == 'input_dtype': args[0].dtype = 'int8'
    if case == 'output_dtype': args[1].dtype = 'float32'
    if case == 'scale_dtype': args[2].dtype = 'float16'
    if case == 'rank': args[0].shape = (256,)
    if case == 'shape': args[1].shape = (1, 256)
    if case == 'scale_shape': args[2].shape = (4, 1)
    if case == 'empty': args[0].shape = (0, 128)
    if case == 'group': group = 32
    if case == 'bool_group': group = True
    if case == 'stride': args[0].contiguous = False
    if case == 'output_stride': args[2].contiguous = False
    if case == 'overlap': args[1].ptr = args[0].ptr + 4
    if case == 'bounds': lower = -127.
    if case.startswith('eps_'):
        eps = {'zero': 0., 'inf': float('inf'), 'nan': float('nan'), 'underflow': 1e-45}[case[4:]]
    with pytest.raises(error): ops.quantize(*args, group, eps, lower, 127.)


def test_changed_upstream_source_is_rejected(monkeypatch):
    ops._upstream_kernel.cache_clear()
    monkeypatch.setattr(ops, 'import_module', lambda name:
        SimpleNamespace(_per_token_group_quant_int8=SimpleNamespace(fn=object())))
    monkeypatch.setattr(inspect, 'getsource', lambda fn: 'changed implementation')
    with pytest.raises(RuntimeError, match='source changed'): ops._upstream_kernel()
    ops._upstream_kernel.cache_clear()

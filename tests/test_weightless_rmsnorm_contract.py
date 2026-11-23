"""Weightless RMSNorm compensates with a per-call device-local unit vector."""
from contextlib import nullcontext
from types import SimpleNamespace

import jittor as jt
import pytest
import torch

from jittor_vllm import custom_ops as ops


class Tensor(jt.Var):
    def __init__(self, shape, dtype, device='cuda:1'):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.casts, self.copies = [], []

    def cast(self, dtype):
        result = Tensor(self.shape, dtype, self.device)
        self.casts.append((dtype, result))
        return result

    def copy_(self, value):
        self.copies.append(value)
        return self


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('shape', [(2, 17), (2, 3, 128)])
def test_none_allocates_only_hidden_vector_on_input_device_each_call(monkeypatch, dtype, shape):
    allocations, calls, results = [], [], []
    def ones(size, *, dtype, device):
        value = Tensor((size,), dtype, device)
        allocations.append((size, dtype, device, value))
        return value
    def rms_norm(x, weight, epsilon):
        calls.append((x, weight, epsilon))
        value = Tensor(x.shape, x.dtype, x.device)
        results.append(value)
        return value
    monkeypatch.setattr(torch, 'ones', ones, raising=False)
    monkeypatch.setattr(jt, 'nn', SimpleNamespace(rms_norm=rms_norm), raising=False)
    monkeypatch.setattr(jt, 'no_grad', nullcontext, raising=False)
    x, out = Tensor(shape, dtype), Tensor(shape, dtype)
    for _ in range(2):
        assert ops._rms_norm(out, x, None, 1e-6) is None
    assert [item[:3] for item in allocations] == [(shape[-1], dtype, x.device)] * 2
    assert allocations[0][3] is not allocations[1][3]
    assert len(out.copies) == 2 and not x.copies
    for index, (value, weight, epsilon) in enumerate(calls):
        unit = allocations[index][3]
        assert epsilon == 1e-6
        if dtype == 'float32':
            assert value is x and weight is unit
            assert out.copies[index] is results[index]
        else:
            assert value is x.casts[index][1] and value.dtype == 'float32'
            assert weight is unit.casts[0][1] and weight.dtype == 'float32'
            assert results[index].casts[0][0] == dtype
            assert out.copies[index] is results[index].casts[0][1]


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_existing_weight_never_allocates_unit_vector(monkeypatch, dtype):
    def refuse(*args, **kwargs):
        raise AssertionError('non-None weight allocated a unit vector')
    calls = []
    x, weight = Tensor((2, 17), dtype), Tensor((17,), dtype)
    def rms_norm(value, scale, epsilon):
        calls.append((value, scale, epsilon))
        return Tensor(value.shape, value.dtype)
    monkeypatch.setattr(torch, 'ones', refuse, raising=False)
    monkeypatch.setattr(jt, 'nn', SimpleNamespace(rms_norm=rms_norm), raising=False)
    ops._rms_norm_value(x, weight, 1e-5)
    value, scale, epsilon = calls[0]
    assert epsilon == 1e-5
    if dtype == 'float32':
        assert value is x and scale is weight
    else:
        assert value is x.casts[0][1] and scale is weight.casts[0][1]

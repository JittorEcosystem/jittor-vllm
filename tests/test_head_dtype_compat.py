"""Ownership, dtype routing and conservative boundaries for the vLLM head patch."""
from types import SimpleNamespace
from uuid import uuid4
import math

import jittor as jt
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import head_dtype


class FakeTensor(jt.Var):
    def __init__(self, dtype, shape, trace, name, device='cuda:0'):
        self.dtype, self.shape, self.trace = dtype, tuple(shape), trace
        self.name, self.device = name, device
        self.is_cuda = device.startswith('cuda')

    def to(self, dtype):
        self.trace.append(('cast', self.name, self.dtype, dtype))
        return FakeTensor(dtype, self.shape, self.trace, self.name, self.device)

    def reshape(self, *shape):
        shape = tuple(math.prod(self.shape) // math.prod(x for x in shape if x != -1)
                      if x == -1 else x for x in shape)
        return FakeTensor(self.dtype, shape, self.trace, self.name, self.device)

    def t(self):
        return FakeTensor(self.dtype, self.shape[::-1], self.trace, self.name, self.device)

    def __add__(self, other):
        assert self.dtype == other.dtype == 'fp32'
        self.trace.append(('bias', self.dtype, other.dtype))
        return self


def fixture_module():
    calls = []
    class Embedding: pass
    class Linear: pass
    class Processor:
        head_dtype = 'fp32'
        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            calls.append(('upstream',))
            return 'upstream-result'
    def mm(x, y, out=None):
        calls.append(('mm', x.dtype, y.dtype, x.shape, y.shape))
        assert x.dtype == y.dtype == 'fp32'
        return FakeTensor('fp32', (x.shape[0], y.shape[1]), calls, 'output')
    torch = SimpleNamespace(mm=mm, float16='fp16', bfloat16='bf16', float32='fp32')
    module = SimpleNamespace(LogitsProcessor=Processor, torch=torch,
                             UnquantizedEmbeddingMethod=Embedding,
                             UnquantizedLinearMethod=Linear)
    return module, calls


@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])
@pytest.mark.parametrize('with_bias', [False, True])
def test_fp32_head_casts_operands_and_restores_owned_method(monkeypatch, dtype, with_bias):
    module, calls = fixture_module()
    monkeypatch.setattr(head_dtype, '_native_cuda_active', lambda runtime: True)
    cls = module.LogitsProcessor
    original, original_mm = cls._apply_head, module.torch.mm
    x = FakeTensor(dtype, (2, 2, 16), calls, 'hidden')
    w = FakeTensor(dtype, (5, 16), calls, 'weight')
    head = SimpleNamespace(weight=w, quant_method=module.UnquantizedEmbeddingMethod())
    bias = FakeTensor(dtype, (5,), calls, 'bias') if with_bias else None
    with runtime_hook(('head-dtype', uuid4().hex)) as owner:
        assert head_dtype.patch_logits_processor(module)
        installed = cls._apply_head
        assert not head_dtype.patch_logits_processor(module)
        assert cls._apply_head is installed
        result = cls()._apply_head(head, x, bias)
        assert result.dtype == 'fp32' and result.shape == (2, 2, 5)
        assert ('mm', 'fp32', 'fp32', (4, 16), (16, 5)) in calls
        assert x.dtype == w.dtype == dtype
        assert module.torch.mm is original_mm
        assert ('upstream',) not in calls
        owner.rollback()
    assert cls._apply_head is original
    assert not hasattr(cls, '_jittor_fp32_head_operand_cast')


@pytest.mark.parametrize('case', ['cpu', 'dtype', 'head', 'quantized', 'device', 'backend'])
def test_outside_target_paths_delegate_unchanged(monkeypatch, case):
    module, calls = fixture_module()
    monkeypatch.setattr(head_dtype, '_native_cuda_active', lambda runtime: case != 'backend')
    dtype = 'fp32' if case == 'dtype' else 'bf16'
    device = 'cpu' if case == 'cpu' else 'cuda:0'
    x = FakeTensor(dtype, (4, 16), calls, 'hidden', device)
    w = FakeTensor(dtype, (5, 16), calls, 'weight', 'cuda:1' if case == 'device' else device)
    quant = object() if case == 'quantized' else module.UnquantizedLinearMethod()
    proc = module.LogitsProcessor()
    if case == 'head': proc.head_dtype = 'fp16'
    with runtime_hook(('head-delegate', uuid4().hex)) as owner:
        assert head_dtype.patch_logits_processor(module)
        assert proc._apply_head(SimpleNamespace(weight=w, quant_method=quant), x, None) == 'upstream-result'
        assert calls == [('upstream',)]
        owner.rollback()


def test_native_mm_out_dtype_support_keeps_original():
    module, _ = fixture_module()
    def native_mm(x, y, *, out_dtype=None):
        raise AssertionError('not executing numerical code')
    module.torch.mm = native_mm
    original = module.LogitsProcessor._apply_head
    assert not head_dtype.patch_logits_processor(module)
    assert module.LogitsProcessor._apply_head is original


def test_upstream_signature_change_rejected_before_mutation():
    module, _ = fixture_module()
    def changed(self, lm_head, hidden_states, embedding_bias, new_required): pass
    module.LogitsProcessor._apply_head = changed
    with pytest.raises(RuntimeError, match='signature changed'):
        head_dtype.patch_logits_processor(module)
    assert module.LogitsProcessor._apply_head is changed
    assert not hasattr(module.LogitsProcessor, '_jittor_fp32_head_operand_cast')

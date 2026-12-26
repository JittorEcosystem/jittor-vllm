"""The compiled fused RMSNorm ABI writes both caller-owned buffers."""
from types import SimpleNamespace

import jittor as jt

from jittor_vllm import custom_ops as ops


def test_fused_outputs_copy_into_the_original_two_buffers(monkeypatch):
    events = []
    class Buffer:
        def __init__(self, name): self.name = name
        def copy_(self, value):
            events.append(('copy', self.name, value))
            return self
        def assign(self, value):
            raise AssertionError('the private ABI must preserve caller storage')
    x, residual, weight = Buffer('input'), Buffer('residual'), object()
    normalized, carried = object(), object()
    def fused(value, previous, scale, epsilon):
        events.append(('compute', value, previous, scale, epsilon))
        return normalized, carried
    monkeypatch.setattr(jt, 'nn', SimpleNamespace(fused_add_rms_norm=fused), raising=False)
    assert ops._fused_add_rms_norm(x, residual, weight, 1e-6) is None
    assert events == [('compute', x, residual, weight, 1e-6),
                      ('copy', 'input', normalized), ('copy', 'residual', carried)]

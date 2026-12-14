"""Private op writeback/routing contracts; genuine Tensor checks are separate."""
from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from jittor_vllm import custom_ops as ops


def test_acl_helper_uses_real_copy_not_storage_rebind(monkeypatch):
    events = []
    @contextmanager
    def no_grad():
        events.append('enter')
        try:
            yield
        finally:
            events.append('exit')
    def fused(x, residual, weight, epsilon):
        events.append(('fused', x, residual, weight, epsilon))
        return 'normalized', 'sum'
    class Destination:
        def __init__(self, name): self.name = name
        def copy_(self, value): events.append((self.name, value)); return self
        def assign(self, value): raise AssertionError('storage rebind forbidden')
    monkeypatch.setattr(ops.jt, 'no_grad', no_grad, raising=False)
    monkeypatch.setattr(ops.jt, 'nn', SimpleNamespace(fused_add_rms_norm=fused), raising=False)
    x, r = Destination('x'), Destination('residual')
    assert ops._acl_fused_add_rms_norm(x, r, 'weight', 1e-5) is None
    assert events == ['enter', ('fused', x, r, 'weight', 1e-5),
                      ('x', 'normalized'), ('residual', 'sum'), 'exit']


def test_acl_copy_error_propagates_and_no_grad_exits(monkeypatch):
    events = []
    @contextmanager
    def no_grad():
        try: yield
        finally: events.append('exit')
    class Destination:
        def copy_(self, value): raise RuntimeError('copy failed')
    monkeypatch.setattr(ops.jt, 'no_grad', no_grad, raising=False)
    monkeypatch.setattr(ops.jt, 'nn', SimpleNamespace(fused_add_rms_norm=lambda *a: (1, 2)), raising=False)
    with pytest.raises(RuntimeError, match='copy failed'):
        ops._acl_fused_add_rms_norm(Destination(), Destination(), None, 1e-5)
    assert events == ['exit']


@pytest.mark.parametrize('acl', [False, True])
def test_routing_preserves_non_target_original_branch(monkeypatch, acl):
    from jittor_vllm import version_contract
    monkeypatch.setattr(version_contract, 'acl_variant_selected', lambda: acl)
    calls = []
    class Destination:
        def assign(self, value): calls.append(value)
    monkeypatch.setattr(ops, '_acl_fused_add_rms_norm', lambda *a: calls.append('acl'))
    monkeypatch.setattr(ops.jt, 'nn', SimpleNamespace(fused_add_rms_norm=lambda *a: ('x', 'r')), raising=False)
    ops._fused_add_rms_norm(Destination(), Destination(), None, 1e-5)
    assert calls == (['acl'] if acl else ['x', 'r'])

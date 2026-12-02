"""Pinned update launch ownership and argument contracts; no tensor execution."""
import hashlib
import inspect
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
import pytest
from jittor.compat.transaction import TransactionConflict, runtime_hook
from jittor_vllm import causal_conv1d_update_launch as op


class Tensor(jt.Var):
    def __init__(self, cuda=True):
        self.is_cuda = cuda


@pytest.fixture
def boundary(monkeypatch):
    tl = SimpleNamespace(constexpr=object())
    source = 'def kernel(' + ','.join(p + (': tl.constexpr' if p in op._CONSTEXPR else '')
                                     for p in op._PARAMETERS) + '):\n    pass\n'
    ns = {'tl': tl}
    exec(compile(source, '<causal update fixture>', 'exec'), ns)
    class Kernel:
        fn = staticmethod(ns['kernel'])
        signature = inspect.signature(fn)
        do_not_specialize_on_alignment = ['num_cache_lines']
        def __init__(self): self.calls = []
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.calls.append((grid, args, kwargs))
                return 'original-result'
            return launch
    kernel = Kernel()
    module = SimpleNamespace(_causal_conv1d_update_kernel=kernel, tl=tl,
                             current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False))
    monkeypatch.setattr(op.inspect, 'getsource', lambda obj: source if callable(obj) else 'module')
    monkeypatch.setattr(op, '_MODULE_SHA256', hashlib.sha256(b'module').hexdigest())
    monkeypatch.setattr(op, '_KERNEL_SHA256', hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(op, '_native_cuda', lambda: True)
    syncs = []
    monkeypatch.setattr(op.jt, 'sync_all', lambda: syncs.append(len(kernel.calls)), raising=False)
    values = {p: Tensor() if p in op._TENSORS else None if p in op._OPTIONAL_TENSORS
              else False if p == 'launch_pdl' else 3 for p in op._PARAMETERS}
    return module, kernel, values, syncs


def owner():
    return runtime_hook(('causal-update-test', uuid4().hex))


@pytest.mark.parametrize('keywords', [False, True])
@pytest.mark.parametrize('optional', [False, True])
def test_binding_storage_identity_sync_order_and_owned_rollback(boundary, keywords, optional):
    module, kernel, values, syncs = boundary
    if optional: values.update({p: Tensor() for p in op._OPTIONAL_TENSORS})
    args = tuple(values.values())[:28] if not keywords else ()
    kw = dict(list(values.items())[28:]) if not keywords else values.copy()
    grid = lambda meta: (3, 4)
    with owner() as tx:
        assert op.patch_causal_conv1d_update_launch(module)
        wrapper = module._causal_conv1d_update_kernel
        assert wrapper.fn is kernel.fn and wrapper.signature is kernel.signature
        assert wrapper.do_not_specialize_on_alignment is kernel.do_not_specialize_on_alignment
        assert wrapper[grid](*args, **kw, num_warps=4, num_stages=2) == 'original-result'
        assert kernel.calls == [(grid, tuple(values.values()), dict(num_warps=4, num_stages=2))]
        assert syncs == [0]
        assert not op.patch_causal_conv1d_update_launch(module)
        tx.rollback()
    assert module._causal_conv1d_update_kernel is kernel


@pytest.mark.parametrize('case', ['pdl_true', 'missing_pdl', 'other_backend', 'pdl_platform',
                                  'cpu', 'optional_cpu', 'foreign', 'positional'])
def test_outside_scope_delegates_without_sync(boundary, monkeypatch, case):
    module, kernel, values, syncs = boundary
    if case == 'pdl_true': values['launch_pdl'] = True
    if case == 'missing_pdl': values.pop('launch_pdl')
    if case == 'other_backend': monkeypatch.setattr(op, '_native_cuda', lambda: False)
    if case == 'pdl_platform': module.current_platform.is_arch_support_pdl = lambda: True
    if case == 'cpu': values['x_ptr'] = Tensor(False)
    if case == 'optional_cpu': values['bias_ptr'] = Tensor(False)
    if case == 'foreign': values['o_ptr'] = object()
    args, kw = (tuple(values.values()), {}) if case == 'positional' else ((), values)
    with owner() as tx:
        op.patch_causal_conv1d_update_launch(module)
        module._causal_conv1d_update_kernel[(1,)](*args, **kw)
        assert kernel.calls == [((1,), args, kw)]
        assert syncs == []
        tx.rollback()


@pytest.mark.parametrize('case', ['missing_dim', 'duplicate_pdl'])
def test_invalid_binding_never_syncs_or_writes(boundary, case):
    module, kernel, values, syncs = boundary
    args = ()
    if case == 'missing_dim': values.pop('dim')
    else: args = tuple(values.values())
    with owner() as tx:
        op.patch_causal_conv1d_update_launch(module)
        with pytest.raises(TypeError): module._causal_conv1d_update_kernel[(1,)](*args, **values)
        assert not kernel.calls and not syncs
        tx.rollback()


@pytest.mark.parametrize('case', ['module_source', 'kernel_source', 'signature', 'annotation', 'default'])
def test_source_guards_leave_original_intact(boundary, monkeypatch, case):
    module, kernel, _, syncs = boundary
    if case == 'module_source': monkeypatch.setattr(op, '_MODULE_SHA256', '0'*64)
    elif case == 'kernel_source': monkeypatch.setattr(op, '_KERNEL_SHA256', '0'*64)
    elif case == 'signature': kernel.signature = inspect.Signature()
    else:
        params = list(kernel.signature.parameters.values())
        params[-1] = params[-1].replace(**({'annotation': object()} if case == 'annotation' else {'default': False}))
        kernel.fn.__signature__ = kernel.signature = kernel.signature.replace(parameters=params)
    with owner():
        with pytest.raises(RuntimeError, match='source/signature changed'):
            op.patch_causal_conv1d_update_launch(module)
    assert module._causal_conv1d_update_kernel is kernel and not syncs


def test_foreign_owner_preserved_on_rollback(boundary):
    module, _, _, _ = boundary
    foreign = object()
    with pytest.raises(TransactionConflict):
        with owner():
            op.patch_causal_conv1d_update_launch(module)
            module._causal_conv1d_update_kernel = foreign
            raise ValueError('rollback')
    assert module._causal_conv1d_update_kernel is foreign
    assert not op.patch_causal_conv1d_update_launch(SimpleNamespace())

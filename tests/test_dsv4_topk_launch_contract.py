"""Owned DSV4 launch remapping; opaque tensors, no numerical execution."""
import hashlib
import inspect
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
import pytest
from jittor.compat.transaction import TransactionConflict, runtime_hook
from jittor_vllm import dsv4_topk_launch as impl


SOURCE = """def kernel(gating_output_ptr, correction_bias_ptr, topk_weights_ptr,
           topk_ids_ptr, routed_scaling_factor, NUM_EXPERTS: tl.constexpr,
           BLOCK_N: tl.constexpr, launch_pdl: tl.constexpr):
    pass
"""


class Tensor(jt.Var):
    def __init__(self, cuda=True):
        self.is_cuda = cuda


class Kernel:
    def __init__(self, fn):
        self.fn = fn
        self.signature = inspect.signature(fn)
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            return 'original-result'
        return launch


@pytest.fixture
def kernel(monkeypatch):
    tl = SimpleNamespace(constexpr=object())
    namespace = {'tl': tl}
    exec(compile(SOURCE, '<DSV4 metadata fixture>', 'exec'), namespace)
    original = Kernel(namespace['kernel'])
    module = SimpleNamespace(_dsv4_topk_kernel=original, tl=tl,
                             current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False))
    monkeypatch.setattr(impl.inspect, 'getsource', lambda obj: SOURCE if callable(obj) else 'module')
    monkeypatch.setattr(impl, '_MODULE_SHA256', hashlib.sha256(b'module').hexdigest())
    monkeypatch.setattr(impl, '_KERNEL_SHA256', hashlib.sha256(SOURCE.encode()).hexdigest())
    monkeypatch.setattr(impl, '_native_cuda', lambda: True)
    return module, original


def owner():
    return runtime_hook(('dsv4-launch-test', uuid4().hex))


def arguments():
    return [Tensor() for _ in range(4)] + [1.5]


@pytest.mark.parametrize('all_keywords', [False, True])
def test_original_arguments_grid_options_and_result(kernel, all_keywords):
    module, original = kernel
    args = arguments()
    with owner() as transaction:
        assert impl.patch_dsv4_launch(module)
        wrapper = module._dsv4_topk_kernel
        assert wrapper.fn is original.fn and wrapper.signature is original.signature
        if all_keywords:
            kw = dict(zip(impl._PARAMETERS, args + [384, 512, False]))
            result = wrapper[(9,)](**kw, num_warps=1, num_stages=2)
        else:
            result = wrapper[(9,)](*args, NUM_EXPERTS=384, BLOCK_N=512,
                                   launch_pdl=False, num_warps=1, num_stages=2)
        assert result == 'original-result'
        assert original.calls == [((9,), tuple(args + [384, 512, False]),
                                   {'num_warps': 1, 'num_stages': 2})]
        assert not impl.patch_dsv4_launch(module)
        transaction.rollback()
    assert module._dsv4_topk_kernel is original


@pytest.mark.parametrize('index', range(4))
@pytest.mark.parametrize('kind', ['cpu', 'non_tensor'])
def test_outside_cuda_tensor_scope_delegates_unchanged(kernel, index, kind):
    module, original = kernel
    args = arguments()
    args[index] = Tensor(False) if kind == 'cpu' else object()
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False, num_warps=1)
    with owner() as transaction:
        impl.patch_dsv4_launch(module)
        module._dsv4_topk_kernel[(1,)](*args, **kwargs)
        assert original.calls == [((1,), tuple(args), kwargs)]
        transaction.rollback()


@pytest.mark.parametrize('case', ['true', 'missing', 'other_backend', 'pdl_platform'])
def test_other_launch_paths_are_not_rewritten(kernel, monkeypatch, case):
    module, original = kernel
    args = arguments()
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False)
    if case == 'true':
        kwargs['launch_pdl'] = True
    if case == 'missing':
        kwargs.pop('launch_pdl')
    if case == 'other_backend':
        monkeypatch.setattr(impl, '_native_cuda', lambda: False)
    if case == 'pdl_platform':
        module.current_platform.is_arch_support_pdl = lambda: True
    with owner() as transaction:
        impl.patch_dsv4_launch(module)
        module._dsv4_topk_kernel[(1,)](*args, **kwargs)
        assert original.calls == [((1,), tuple(args), kwargs)]
        transaction.rollback()


@pytest.mark.parametrize('case', ['missing_block', 'missing_experts', 'duplicate_experts'])
def test_bad_binding_rejected_before_original_launch(kernel, case):
    module, original = kernel
    args = arguments()
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False)
    if case == 'missing_block':
        kwargs.pop('BLOCK_N')
    if case == 'missing_experts':
        kwargs.pop('NUM_EXPERTS')
    if case == 'duplicate_experts':
        args += [256, 256, False]
    with owner() as transaction:
        impl.patch_dsv4_launch(module)
        with pytest.raises(TypeError):
            module._dsv4_topk_kernel[(1,)](*args, **kwargs)
        assert original.calls == []
        transaction.rollback()


@pytest.mark.parametrize('case', ['module_source', 'kernel_source', 'signature', 'annotation', 'default'])
def test_drift_rejected_without_partial_installation(kernel, monkeypatch, case):
    module, original = kernel
    if case == 'module_source':
        monkeypatch.setattr(impl, '_MODULE_SHA256', '0' * 64)
    if case == 'kernel_source':
        monkeypatch.setattr(impl, '_KERNEL_SHA256', '0' * 64)
    if case == 'signature':
        original.signature = inspect.Signature()
    if case == 'annotation':
        original.fn.__annotations__['launch_pdl'] = object()
        original.signature = inspect.signature(original.fn)
    if case == 'default':
        original.fn.__defaults__ = (False,)
        original.signature = inspect.signature(original.fn)
    with owner():
        with pytest.raises(RuntimeError, match='source/signature changed'):
            impl.patch_dsv4_launch(module)
        assert module._dsv4_topk_kernel is original


def test_foreign_replacement_not_clobbered_on_rollback(kernel):
    module, _ = kernel
    foreign = object()
    with pytest.raises(TransactionConflict):
        with owner():
            impl.patch_dsv4_launch(module)
            module._dsv4_topk_kernel = foreign
            raise ValueError('force rollback')
    assert module._dsv4_topk_kernel is foreign


def test_module_without_cuda_kernel_is_not_modified():
    module = SimpleNamespace()
    assert impl.patch_dsv4_launch(module) is False
    assert vars(module) == {}

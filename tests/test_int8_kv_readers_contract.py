"""Host ownership and delegation checks; numerical/storage checks run on CUDA."""
from enum import IntEnum
import hashlib
import inspect
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
from jittor.compat.transaction import TransactionConflict, runtime_hook
from jittor_vllm import int8_kv_readers as patch


class Tensor:
    def __init__(self, dtype='float16', cuda=True):
        self.dtype = dtype
        self.is_cuda = cuda
        self.shape = ()
        self.device = 'cuda:0'


class Mode(IntEnum):
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3
    INT4_PER_TOKEN_HEAD = 4


SOURCE = '''def triton_reshape_and_cache_flash_per_token_head_quant(
    key: torch.Tensor, value: torch.Tensor, key_cache: torch.Tensor,
    value_cache: torch.Tensor, k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor, slot_mapping: torch.Tensor, kv_quant_mode: KVQuantMode,
):
    """Original fixture, standing in for the unchanged upstream dispatcher."""
    trace.append(('kernel', key, value, key_cache, value_cache, k_scale_cache,
                  v_scale_cache, slot_mapping, kv_quant_mode))
    return result
'''


def fixture(monkeypatch):
    module = ModuleType('int8_kv_fixture')
    module.torch = SimpleNamespace(Tensor=Tensor, int8='int8')
    module.KVQuantMode = Mode
    module.trace = []
    module.result = object()
    module._reshape_cache_per_token_head = object()
    exec(compile(SOURCE, '<int8 KV contract fixture>', 'exec'), vars(module))
    original = getattr(module, patch._NAME)
    monkeypatch.setattr(patch.inspect, 'getsource', lambda obj: SOURCE)
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()
    monkeypatch.setattr(patch, '_FUNCTION_SHA256', digest)
    monkeypatch.setattr(patch, '_MODULE_SHA256', digest)
    monkeypatch.setattr(patch, '_native_cuda', lambda: True)
    monkeypatch.setattr(patch.jt, 'Var', Tensor)
    monkeypatch.setattr(patch.jt, 'sync_all', lambda force: module.trace.append(('sync', force)), raising=False)
    args = [Tensor(), Tensor(), Tensor('int8'), Tensor('int8'),
            Tensor('float32'), Tensor('float32'), Tensor('int64'), Mode.INT8_PER_TOKEN_HEAD]
    return module, original, args


def test_cuda_order_forwarding_identity_marker_and_rollback(monkeypatch):
    module, original, args = fixture(monkeypatch)
    kernel = module._reshape_cache_per_token_head
    before = set(vars(module))
    with runtime_hook(('int8-kv', uuid4().hex)) as owner:
        assert patch.patch_int8_kv_readers(module)
        wrapped = getattr(module, patch._NAME)
        assert getattr(wrapped, patch._MARKER) is wrapped
        assert not patch.patch_int8_kv_readers(module)
        assert inspect.signature(wrapped) == inspect.signature(original)
        assert wrapped.__doc__ == original.__doc__
        assert wrapped.__annotations__ == original.__annotations__
        assert wrapped.__wrapped__ is original
        assert wrapped(*args) is module.result
        assert wrapped(**dict(zip((*patch._TENSORS, 'kv_quant_mode'), args))) is module.result
        assert module.trace == [('sync', True), ('kernel', *args)] * 2
        assert module._reshape_cache_per_token_head is kernel
        assert set(vars(module)) == before
        owner.rollback()
    assert getattr(module, patch._NAME) is original
    assert not hasattr(original, patch._MARKER)


@pytest.mark.parametrize('index', range(7))
@pytest.mark.parametrize('case', ['cpu', 'non_tensor'])
def test_every_tensor_must_be_native_cuda(monkeypatch, index, case):
    module, _, args = fixture(monkeypatch)
    if case == 'cpu': args[index].is_cuda = False
    else: args[index] = object()
    with runtime_hook(('int8-kv', uuid4().hex)):
        patch.patch_int8_kv_readers(module)
        assert getattr(module, patch._NAME)(*args) is module.result
    assert module.trace == [('kernel', *args)]


@pytest.mark.parametrize('case', ['backend', 'fp8', 'int4', 'key_dtype', 'value_dtype'])
def test_out_of_scope_calls_delegate_without_sync(monkeypatch, case):
    module, _, args = fixture(monkeypatch)
    if case == 'backend': monkeypatch.setattr(patch, '_native_cuda', lambda: False)
    elif case == 'fp8': args[-1] = Mode.FP8_PER_TOKEN_HEAD
    elif case == 'int4': args[-1] = Mode.INT4_PER_TOKEN_HEAD
    else: args[2 if case == 'key_dtype' else 3].dtype = 'float8'
    with runtime_hook(('int8-kv', uuid4().hex)):
        patch.patch_int8_kv_readers(module)
        assert getattr(module, patch._NAME)(*args) is module.result
    assert module.trace == [('kernel', *args)]


@pytest.mark.parametrize('case', ['missing', 'duplicate', 'unknown', 'extra'])
def test_invalid_call_shape_never_synchronizes_or_calls_original(monkeypatch, case):
    module, _, args = fixture(monkeypatch)
    with runtime_hook(('int8-kv', uuid4().hex)):
        patch.patch_int8_kv_readers(module)
        call = getattr(module, patch._NAME)
        with pytest.raises(TypeError):
            if case == 'missing': call(*args[:-1])
            elif case == 'duplicate': call(*args, key=args[0])
            elif case == 'unknown': call(*args, unknown=True)
            else: call(*args, object())
    assert module.trace == []


@pytest.mark.parametrize('case', ['module_source', 'function_source', 'name', 'default', 'kind', 'annotation', 'return'])
def test_complete_signature_and_source_drift_reject_before_install(monkeypatch, case):
    module, original, _ = fixture(monkeypatch)
    if case == 'module_source': monkeypatch.setattr(patch, '_MODULE_SHA256', '0'*64)
    elif case == 'function_source': monkeypatch.setattr(patch, '_FUNCTION_SHA256', '0'*64)
    else:
        sig = inspect.signature(original); params = list(sig.parameters.values())
        if case == 'name': params[0] = params[0].replace(name='changed')
        elif case == 'default': params[-1] = params[-1].replace(default=Mode.INT8_PER_TOKEN_HEAD)
        elif case == 'kind': params[-1] = params[-1].replace(kind=inspect.Parameter.KEYWORD_ONLY)
        elif case == 'annotation': params[0] = params[0].replace(annotation=int)
        if case == 'return': sig = sig.replace(return_annotation=object)
        else: sig = sig.replace(parameters=params)
        original.__signature__ = sig
    with runtime_hook(('int8-kv', uuid4().hex)):
        with pytest.raises(RuntimeError, match='source/signature changed'):
            patch.patch_int8_kv_readers(module)
    assert getattr(module, patch._NAME) is original
    assert not hasattr(original, patch._MARKER)
    assert not module.trace


def test_external_replacement_conflict_retains_foreign_function(monkeypatch):
    module, _, _ = fixture(monkeypatch)
    foreign = lambda *a, **kw: None
    with pytest.raises(TransactionConflict):
        with runtime_hook(('int8-kv', uuid4().hex)):
            patch.patch_int8_kv_readers(module)
            setattr(module, patch._NAME, foreign)
            raise ValueError('trigger rollback')
    assert getattr(module, patch._NAME) is foreign


def test_native_cuda_capability_requires_real_cuda_build(monkeypatch):
    for enabled, backend, expected in [(True, 'cuda', True), (False, 'cuda', False),
                                        (True, 'rocm', False), (True, None, False)]:
        cap = SimpleNamespace(enabled=enabled, evidence={'build_backend': backend})
        monkeypatch.setattr(patch.jt, 'capability', SimpleNamespace(accelerator=lambda name: cap), raising=False)
        assert patch._native_cuda() is expected


def empty_args(args):
    for t, shape in zip(args[:7], [(0,2,16), (0,2,8), (2,4,2,16),
                                   (2,4,2,8), (2,4,2), (2,4,2), (0,)]):
        t.shape = shape
    return args


def test_valid_empty_batch_matches_native_zero_grid_noop(monkeypatch):
    module, _, args = fixture(monkeypatch)
    empty_args(args)
    with runtime_hook(('int8-kv-empty', uuid4().hex)):
        patch.patch_int8_kv_readers(module)
        assert getattr(module, patch._NAME)(*args) is None
    assert module.trace == [('sync', True)]


@pytest.mark.parametrize('index,field,value', [
    (0, 'shape', (0, 16)), (1, 'shape', (1, 2, 8)),
    (1, 'shape', (0, 3, 8)), (0, 'dtype', 'int32'),
    (1, 'dtype', 'float32'), (2, 'shape', (2, 4, 3, 16)),
    (3, 'shape', (2, 4, 2, 16)), (4, 'shape', (2, 4, 3)),
    (5, 'dtype', 'float16'), (6, 'shape', (1,)),
    (6, 'dtype', 'int32'), (5, 'device', 'cuda:1'),
])
def test_empty_boundary_does_not_swallow_invalid_layouts(monkeypatch, index, field, value):
    module, _, args = fixture(monkeypatch)
    empty_args(args)
    setattr(args[index], field, value)
    with runtime_hook(('int8-kv-empty', uuid4().hex)):
        patch.patch_int8_kv_readers(module)
        assert getattr(module, patch._NAME)(*args) is module.result
    assert module.trace == [('sync', True), ('kernel', *args)]


@pytest.mark.parametrize('field,size', [('key',65), ('key',1048577), ('value',65), ('heads',9)])
def test_empty_outside_verified_domain_keeps_original_compile_checks(monkeypatch, field, size):
    module, _, args = fixture(monkeypatch)
    empty_args(args)
    if field == 'key':
        args[0].shape = (0,2,size)
        args[2].shape = (2,4,2,size)
    elif field == 'value':
        args[1].shape = (0,2,size)
        args[3].shape = (2,4,2,size)
    else:
        for i in (0,1): args[i].shape = (0,size,args[i].shape[-1])
        for i in (2,3): args[i].shape = (2,4,size,args[i].shape[-1])
        for i in (4,5): args[i].shape = (2,4,size)
    with runtime_hook(('int8-kv-empty', uuid4().hex)):
        patch.patch_int8_kv_readers(module)
        assert getattr(module, patch._NAME)(*args) is module.result
    assert module.trace == [('sync', True), ('kernel', *args)]

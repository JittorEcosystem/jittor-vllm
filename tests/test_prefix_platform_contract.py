"""Host contracts for the source-guarded CUDA-only prefix dispatcher."""
import builtins
import hashlib
import inspect
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
from jittor.compat.transaction import TransactionConflict, runtime_hook
from jittor_vllm import prefix_platform as patch

SOURCE = '''def chunked_prefill_paged_decode(
    query, key, value, output, kv_cache_dtype, key_cache, value_cache,
    block_table, query_start_loc, seq_lens, max_seq_len, max_query_len,
    k_scale, v_scale, alibi_slopes=None, sliding_window=None, sm_scale=None,
    output_scale=None, sinks=None, is_block_table_ptr: bool=False, causal: bool=True,
):
    """Dispatcher fixture with the exact guarded platform probe."""
    head_size = 24
    block_size = 32
    num_queries_per_kv = 1
''' + ''.join('    '+line+'\n' for line in patch._PROBE.splitlines()) + '''    bound = locals()
    return kernel(tuple(bound[name] for name in parameters), use_custom)
'''


def fixture(monkeypatch):
    module = ModuleType('prefix_fixture')
    calls = []
    module.events = []
    module.kernel = lambda args, custom: module.events.append('kernel') or calls.append((args, custom)) or 'kernel'
    def sync(force):
        assert force is True
        module.events.append('sync')
    monkeypatch.setattr(patch.jt, 'sync_all', sync, raising=False)
    module.parameters = patch._PARAMETERS
    module.current_platform = SimpleNamespace(is_cuda=lambda: True)
    exec(compile(SOURCE, '<prefix fixture>', 'exec'), vars(module))
    original = module.chunked_prefill_paged_decode
    # Only the fixture's source identity is overridden. Production guards are
    # exercised against the real pinned module in the paired CUDA runs.
    monkeypatch.setattr(patch.inspect, 'getsource', lambda obj: SOURCE)
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()
    monkeypatch.setattr(patch, '_MODULE_SHA256', digest)
    monkeypatch.setattr(patch, '_FUNCTION_SHA256', digest)
    imported = []
    real_import = builtins.__import__
    def import_probe(name, *args, **kwargs):
        if name == 'vllm.platforms.rocm':
            imported.append(name)
            return SimpleNamespace(use_rocm_custom_paged_attention=lambda *a: True)
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', import_probe)
    return module, original, calls, imported


def arguments():
    return [SimpleNamespace(dtype='float16')] + [object() for _ in range(13)]


def test_cuda_arguments_defaults_identity_live_globals_and_rollback(monkeypatch):
    module, original, calls, imported = fixture(monkeypatch)
    original_kernel = module.kernel
    args = arguments()
    with runtime_hook('prefix-'+str(uuid4())) as owner:
        assert patch.patch_prefix_platform(module)
        wrapped = module.chunked_prefill_paged_decode
        assert not patch.patch_prefix_platform(module)
        assert inspect.signature(wrapped) == inspect.signature(original)
        assert wrapped.__doc__ == original.__doc__
        assert wrapped.__annotations__ == original.__annotations__
        assert module.kernel is original_kernel
        assert wrapped(*args) == 'kernel'
        assert calls[-1] == (tuple(args)+(None, None, None, None, None, False, True), False)
        options = dict(alibi_slopes=object(), sliding_window=7, sm_scale=0.5,
                       output_scale=object(), sinks=object(), is_block_table_ptr=True, causal=False)
        assert wrapped(**dict(zip(patch._PARAMETERS, args)), **options) == 'kernel'
        assert calls[-1] == (tuple(args)+tuple(options.values()), False)
        module.kernel = lambda *a: 'new kernel binding'
        assert wrapped(*args) == 'new kernel binding'
        assert imported == []
        assert module.events == ['sync', 'kernel', 'sync', 'kernel', 'sync']
        owner.rollback()
    assert module.chunked_prefill_paged_decode is original
    assert not hasattr(module, patch._MARKER)


@pytest.mark.parametrize('cuda', [False, True])
def test_platform_dispatch_preserves_original_import_path(monkeypatch, cuda):
    module, original, calls, imported = fixture(monkeypatch)
    module.current_platform.is_cuda = lambda: cuda
    with runtime_hook('prefix-'+str(uuid4())):
        patch.patch_prefix_platform(module)
        assert module.chunked_prefill_paged_decode(*arguments()) == 'kernel'
        assert calls[-1][1] is (not cuda)
        assert bool(imported) is (not cuda)
        assert module.events == (['sync', 'kernel'] if cuda else ['kernel'])


@pytest.mark.parametrize('invalid', ['missing', 'unknown', 'duplicate'])
def test_argument_errors_do_not_reach_output_or_kernel(monkeypatch, invalid):
    module, _, calls, imported = fixture(monkeypatch)
    with runtime_hook('prefix-'+str(uuid4())):
        patch.patch_prefix_platform(module)
        call = module.chunked_prefill_paged_decode
        with pytest.raises(TypeError):
            if invalid == 'missing': call()
            elif invalid == 'unknown': call(*arguments(), unknown=True)
            else: call(*arguments(), query=object())
        assert not calls and not imported and not module.events


@pytest.mark.parametrize('drift', ['module', 'function', 'defaults', 'signature', 'globals', 'probe'])
def test_guards_reject_before_publication(monkeypatch, drift):
    module, original, _, _ = fixture(monkeypatch)
    if drift == 'module': monkeypatch.setattr(patch, '_MODULE_SHA256', '0'*64)
    elif drift == 'function': monkeypatch.setattr(patch, '_FUNCTION_SHA256', '0'*64)
    elif drift == 'defaults': original.__defaults__ = (None,)*7
    elif drift == 'signature': original.__signature__ = inspect.Signature()
    elif drift == 'globals': module = SimpleNamespace(**vars(module))
    else:
        source = SOURCE.replace('query.dtype, head_size', 'query.dtype, 128')
        monkeypatch.setattr(patch.inspect, 'getsource', lambda obj: source)
        digest = hashlib.sha256(source.encode()).hexdigest()
        monkeypatch.setattr(patch, '_MODULE_SHA256', digest)
        monkeypatch.setattr(patch, '_FUNCTION_SHA256', digest)
    with runtime_hook('prefix-'+str(uuid4())):
        with pytest.raises(RuntimeError): patch.patch_prefix_platform(module)
        assert module.chunked_prefill_paged_decode is original
        assert not hasattr(module, patch._MARKER)


def test_foreign_replacement_is_reported_without_overwrite(monkeypatch):
    module, _, _, _ = fixture(monkeypatch)
    foreign = lambda *a: 'foreign'
    with pytest.raises(TransactionConflict):
        with runtime_hook('prefix-'+str(uuid4())):
            patch.patch_prefix_platform(module)
            module.chunked_prefill_paged_decode = foreign
            with pytest.raises(TransactionConflict): patch.patch_prefix_platform(module)
            raise ValueError('request rollback')
    assert module.chunked_prefill_paged_decode is foreign

"""Private PDL refusal, untouched ordinary calls, drift and public rollback."""
import hashlib
from types import SimpleNamespace
from uuid import uuid4

import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import lora_pdl as patch


CASES = [(patch.patch_expand, '_lora_expand_kernel'),
         (patch.patch_shrink, '_lora_shrink_kernel')]


def fixture(monkeypatch, name):
    calls = []
    def fn(x, USE_GDC, launch_pdl):
        pass
    def original(*args, **kwargs):
        calls.append((args, kwargs.copy()))
        return 'original-result'
    kernel = SimpleNamespace(fn=fn, run=original)
    module = SimpleNamespace(**{name: kernel})
    sources = {id(module): 'pinned module', id(fn): 'pinned kernel'}
    monkeypatch.setattr(patch.inspect, 'getsource', lambda obj: sources[id(obj)])
    monkeypatch.setitem(patch._SOURCES, name, tuple(
        hashlib.sha256(sources[id(obj)].encode()).hexdigest() for obj in (module, fn)))
    monkeypatch.setattr(patch, '_native_cuda', lambda: True)
    return module, kernel, original, calls, sources


@pytest.mark.parametrize('install,name', CASES)
def test_false_default_arguments_options_and_storage_are_unchanged(monkeypatch, install, name):
    module, kernel, original, calls, _ = fixture(monkeypatch, name)
    tensor = object()
    with runtime_hook(('lora-pdl', uuid4().hex)) as hook:
        assert install(module)
        wrapped = kernel.run
        assert not install(module) and kernel.run is wrapped
        assert kernel.run(tensor, False, launch_pdl=False, grid=(1,), warmup=False) == 'original-result'
        assert kernel.run(tensor, False, False, grid=(2,)) == 'original-result'
        assert kernel.run(tensor, grid=(3,)) == 'original-result'
        assert calls == [((tensor, False), {'launch_pdl': False, 'grid': (1,), 'warmup': False}),
                         ((tensor, False, False), {'grid': (2,)}),
                         ((tensor,), {'grid': (3,)})]
        hook.rollback()
    assert kernel.run is original and not hasattr(kernel, patch._MARKER)


@pytest.mark.parametrize('install,name', CASES)
@pytest.mark.parametrize('positional', [False, True])
def test_true_refused_before_any_original_launcher_call(monkeypatch, install, name, positional):
    module, kernel, original, calls, _ = fixture(monkeypatch, name)
    with runtime_hook(('lora-pdl-refusal', uuid4().hex)):
        install(module)
        with pytest.raises(RuntimeError, match='does not support PDL'):
            if positional:
                kernel.run(object(), True, True, grid=(1,))
            else:
                kernel.run(object(), True, launch_pdl=True, grid=(1,))
        assert not calls


@pytest.mark.parametrize('install,name', CASES)
def test_other_backend_retains_original_true_call(monkeypatch, install, name):
    module, kernel, original, calls, _ = fixture(monkeypatch, name)
    monkeypatch.setattr(patch, '_native_cuda', lambda: False)
    with runtime_hook(('lora-pdl-other-backend', uuid4().hex)):
        install(module)
        token = object()
        assert kernel.run(token, True, launch_pdl=True) == 'original-result'
        assert calls == [((token, True), {'launch_pdl': True})]


@pytest.mark.parametrize('install,name', CASES)
@pytest.mark.parametrize('drift', ['module', 'kernel', 'signature'])
def test_unknown_source_or_signature_refused_without_mutation(monkeypatch, install, name, drift):
    module, kernel, original, calls, sources = fixture(monkeypatch, name)
    if drift == 'module':
        sources[id(module)] += ' changed'
    elif drift == 'kernel':
        sources[id(kernel.fn)] += ' changed'
    else:
        def changed(x, new_parameter):
            pass
        kernel.fn = changed
    with pytest.raises(RuntimeError, match='source/signature changed'):
        install(module)
    assert kernel.run is original and not hasattr(kernel, patch._MARKER) and not calls

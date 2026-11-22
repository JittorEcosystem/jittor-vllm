import types

from jittor_vllm import model_loader


def test_eager_model_loader_does_not_request_meta_storage():
    calls = []
    module = types.ModuleType("vllm.model_executor.model_loader.utils")
    module.record_metadata_for_reloading = lambda model: calls.append(model)

    assert model_loader.skip_layerwise_reload_metadata(module)
    marker = object()
    assert module.record_metadata_for_reloading(marker) is None
    assert calls == []
    assert not model_loader.skip_layerwise_reload_metadata(module)


# Exact pinned vLLM placeholder; this fixture has no tensor operations.
_STAGE_SOURCE = 'class StageMissingLayer(nn.Module):\n    def __init__(self, stage_name: str, module: nn.Module | None = None) -> None:\n        super().__init__()\n\n        self.stage_name = stage_name\n\n        # Don\'t register this as a child module in order to\n        # avoid missing keys when loading weights\n        self.__dict__["module"] = module\n\n    def __getattr__(self, name: str):\n        return getattr(self.__dict__["module"], name)\n\n    def __call__(self, *args, **kwargs):\n        raise RuntimeError(f"{self} should not be called")\n\n    def extra_repr(self) -> str:\n        return f"stage_name={self.stage_name!r}"\n'


def _stage_fixture(monkeypatch):
    import linecache
    from types import SimpleNamespace
    class Module:
        def __init__(self): pass
    name = 'vllm.model_executor.models.utils'
    filename = __file__ + ':pinned-stage'
    monkeypatch.setitem(linecache.cache, filename,
                        (len(_STAGE_SOURCE), None, _STAGE_SOURCE.splitlines(True), filename))
    namespace = {'nn': SimpleNamespace(Module=Module), '__name__': name}
    exec(compile(_STAGE_SOURCE, filename, 'exec'), namespace)
    module = types.ModuleType(name)
    module.StageMissingLayer = namespace['StageMissingLayer']
    monkeypatch.setattr(model_loader.jt, 'Module', Module, raising=False)
    return module, Module


def test_stage_binding_retains_metadata_and_existing_instances_on_rollback(monkeypatch):
    from uuid import uuid4
    from jittor.compat.transaction import runtime_hook
    module, Module = _stage_fixture(monkeypatch)
    original = module.StageMissingLayer
    original_methods = dict(vars(original))
    delegate = Module()
    delegate.answer = 42
    with runtime_hook(('stage-placeholder', uuid4().hex)) as owner:
        assert model_loader.patch_stage_missing_layer(module)
        candidate = module.StageMissingLayer
        assert not model_loader.patch_stage_missing_layer(module)
        assert module.StageMissingLayer is candidate
        layer = candidate('language_model', delegate)
        assert isinstance(layer, original)
        assert layer.module is delegate and layer.answer == 42
        assert not any(isinstance(value, Module) for value in vars(layer).values())
        assert candidate('empty').module is None
        assert dict(vars(original)) == original_methods
        import pytest
        with pytest.raises(RuntimeError, match='should not be called'):
            layer(None)
        owner.rollback()
    assert module.StageMissingLayer is original
    assert not hasattr(module, model_loader._STAGE_MARKER)
    assert layer.module is delegate and layer.answer == 42
    assert dict(vars(original)) == original_methods


import pytest


@pytest.mark.parametrize('method', ['__init__', '__getattr__', '__call__', 'extra_repr'])
def test_stage_source_drift_fails_before_class_replacement(monkeypatch, method):
    module, _ = _stage_fixture(monkeypatch)
    original = module.StageMissingLayer
    source = model_loader.inspect.getsource
    monkeypatch.setattr(model_loader.inspect, 'getsource',
                        lambda fn: source(fn) + ('# changed' if fn is getattr(original, method) else ''))
    with pytest.raises(RuntimeError, match='source/signature changed'):
        model_loader.patch_stage_missing_layer(module)
    assert module.StageMissingLayer is original
    assert not hasattr(module, model_loader._STAGE_MARKER)


@pytest.mark.parametrize('change', ['signature', 'module'])
def test_stage_identity_and_signature_drift_rejected(monkeypatch, change):
    module, _ = _stage_fixture(monkeypatch)
    original = module.StageMissingLayer
    if change == 'signature':
        def init(self, stage_name, module=None, new_argument=None): pass
        original.__init__ = init
    else:
        original.__module__ = 'another_library'
    with pytest.raises(RuntimeError, match='source/signature changed'):
        model_loader.patch_stage_missing_layer(module)
    assert module.StageMissingLayer is original


def test_stage_foreign_module_implementation_unchanged(monkeypatch):
    module, _ = _stage_fixture(monkeypatch)
    class Foreign: pass
    module.StageMissingLayer = Foreign
    assert not model_loader.patch_stage_missing_layer(module)
    assert module.StageMissingLayer is Foreign


def test_stage_rollback_reports_external_class_replacement(monkeypatch):
    from uuid import uuid4
    from jittor.compat.transaction import runtime_hook, TransactionConflict
    module, _ = _stage_fixture(monkeypatch)
    replacement = object()
    with pytest.raises(TransactionConflict):
        with runtime_hook(('stage-conflict', uuid4().hex)) as owner:
            assert model_loader.patch_stage_missing_layer(module)
            module.StageMissingLayer = replacement
            owner.rollback()
    assert module.StageMissingLayer is replacement

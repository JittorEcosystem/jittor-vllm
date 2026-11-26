import contextlib
import hashlib
import types

import pytest

from jittor.compat import transaction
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


@pytest.fixture
def replicated_loader(tmp_path, monkeypatch):
    # Routing/ownership only. No tensor operation is implemented by this fixture.
    module = types.ModuleType(model_loader._VOCAB_MODULE)
    path = tmp_path / "vocab_parallel_embedding.py"
    source = """class VocabParallelEmbedding:
    def weight_loader(self, param, loaded_weight):
        return self.observe(param, loaded_weight)
class ParallelLMHead(VocabParallelEmbedding):
    pass
class UnquantizedEmbeddingMethod:
    pass
"""
    path.write_text(source)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), vars(module))
    monkeypatch.setattr(model_loader, "_VOCAB_SOURCE_SHA256",
                        hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(model_loader, "_acl_active", lambda jt: True)
    monkeypatch.setenv("JT_BACKEND", "acl")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    state = {"grad": True, "calls": []}

    @contextlib.contextmanager
    def no_grad():
        previous = state["grad"]
        state["grad"] = False
        try:
            yield
        finally:
            state["grad"] = previous

    module.torch = types.SimpleNamespace(no_grad=no_grad)
    owner = module.ParallelLMHead()
    owner.disable_tp = True
    owner.tp_size = 1
    owner.quant_method = module.UnquantizedEmbeddingMethod()
    owner.weight = types.SimpleNamespace(output_dim=0)

    def observe(param, loaded):
        state["calls"].append((param, loaded, state["grad"]))
        return loaded

    owner.observe = observe
    return module, owner, state, path


def test_acl_replicated_loader_scope_and_idempotence(replicated_loader):
    module, owner, state, _ = replicated_loader
    loaded = object()
    assert model_loader.patch_acl_replicated_weight_loader(module)
    assert owner.weight_loader(owner.weight, loaded) is loaded
    assert state["calls"] == [(owner.weight, loaded, False)]
    assert state["grad"] is True
    assert not model_loader.patch_acl_replicated_weight_loader(module)
    assert model_loader.PATCHES[module.__name__] is model_loader.patch_acl_replicated_weight_loader


@pytest.mark.parametrize("prior", [False, True])
def test_acl_replicated_loader_restores_grad_on_error(replicated_loader, prior):
    module, owner, state, _ = replicated_loader
    model_loader.patch_acl_replicated_weight_loader(module)
    state["grad"] = prior
    error = AssertionError("original shape rejection")

    def reject(param, loaded):
        assert state["grad"] is False
        raise error

    owner.observe = reject
    with pytest.raises(AssertionError) as caught:
        owner.weight_loader(owner.weight, object())
    assert caught.value is error
    assert state["grad"] is prior


@pytest.mark.parametrize("other", ["tp", "enabled_tp", "packed", "other_param", "quantized", "output_dim", "embedding"])
def test_acl_replicated_loader_keeps_other_paths(replicated_loader, other):
    module, owner, state, _ = replicated_loader
    model_loader.patch_acl_replicated_weight_loader(module)
    param = owner.weight
    if other == "tp":
        owner.tp_size = 2
    elif other == "enabled_tp":
        owner.disable_tp = False
    elif other == "packed":
        param.packed_dim = 0
    elif other == "other_param":
        param = types.SimpleNamespace(output_dim=0)
    elif other == "quantized":
        owner.quant_method = object()
    elif other == "output_dim":
        param.output_dim = None
    else:
        owner.__class__ = module.VocabParallelEmbedding
    loaded = object()
    assert owner.weight_loader(param, loaded) is loaded
    assert state["calls"] == [(param, loaded, True)]


@pytest.mark.parametrize("selected", [False, True])
def test_non_acl_loader_is_untouched(replicated_loader, monkeypatch, selected):
    module, _, _, _ = replicated_loader
    original = module.VocabParallelEmbedding.weight_loader
    if selected:
        monkeypatch.setattr(model_loader, "_acl_active", lambda jt: False)
    else:
        monkeypatch.setenv("JT_BACKEND", "cuda")
    assert not model_loader.patch_acl_replicated_weight_loader(module)
    assert module.VocabParallelEmbedding.weight_loader is original


def test_loader_rechecks_backend_at_call(replicated_loader, monkeypatch):
    module, owner, state, _ = replicated_loader
    model_loader.patch_acl_replicated_weight_loader(module)
    monkeypatch.setattr(model_loader, "_acl_active", lambda jt: False)
    owner.weight_loader(owner.weight, None)
    assert state["calls"][0][2] is True


@pytest.mark.parametrize("wrong", ["source", "owner", "live_code"])
def test_acl_replicated_loader_rejects_wrong_source(replicated_loader, wrong):
    module, _, _, path = replicated_loader
    original = module.VocabParallelEmbedding.weight_loader
    if wrong == "source":
        path.write_text(path.read_text() + "# different source\n")
    elif wrong == "owner":
        module.__name__ = "unreviewed.vocab"
    else:
        namespace = dict(vars(module))
        exec(compile(path.read_text(), str(path), "exec"), namespace)
        other = namespace["VocabParallelEmbedding"].weight_loader
        original.__code__ = other.__code__.replace(co_consts=(None, "changed"))
    with pytest.raises(RuntimeError, match="source|live code"):
        model_loader.patch_acl_replicated_weight_loader(module)


def test_acl_replicated_loader_detects_replacement(replicated_loader):
    module, _, _, _ = replicated_loader
    model_loader.patch_acl_replicated_weight_loader(module)
    module.VocabParallelEmbedding.weight_loader = lambda *args: None
    with pytest.raises(RuntimeError, match="replaced externally"):
        model_loader.patch_acl_replicated_weight_loader(module)


def test_acl_replicated_loader_rolls_back_both_owned_attributes(replicated_loader):
    module, _, _, _ = replicated_loader
    layer = module.VocabParallelEmbedding
    original = layer.weight_loader
    owner = "test.replicated.loader"
    try:
        with transaction.runtime_hook(owner):
            assert model_loader.patch_acl_replicated_weight_loader(module)
        assert layer.weight_loader is not original
    finally:
        transaction.release_runtime_hooks(owner)
    assert layer.weight_loader is original
    assert model_loader._REPLICATED_LOADER_PATCH not in vars(layer)

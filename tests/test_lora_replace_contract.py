"""Local helper ownership, drift rejection and untouched out-of-scope calls."""
import inspect
from types import SimpleNamespace
from uuid import uuid4
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import lora_replace as patch

SOURCE = '''def replace_submodule(
    model: nn.Module, module_name: str, new_module: nn.Module
) -> nn.Module:
    """Replace a submodule in a model with a new module."""
    parent = model.get_submodule(".".join(module_name.split(".")[:-1]))
    target_name = module_name.split(".")[-1]
    setattr(parent, target_name, new_module)
    return new_module
'''


class Module:
    pass


class Sequential(Module):
    def __init__(self): self.children = {'leaf': Module()}; self.trace = []
    def named_children(self): return list(self.children.items())
    def add_module(self, name, value): self.trace.append((name, value)); self.children[name] = value


def fixture(monkeypatch):
    calls = []
    def original(model, module_name, new_module): calls.append((model, module_name, new_module)); return 'original'
    mod = SimpleNamespace(nn=SimpleNamespace(Module=Module, Sequential=Sequential), replace_submodule=original)
    monkeypatch.setattr(inspect, 'getsource', lambda fn: SOURCE)
    monkeypatch.setattr(patch, '_native_cuda', lambda: True)
    return mod, original, calls


def test_named_child_replaced_and_owner_rolled_back(monkeypatch):
    mod, original, calls = fixture(monkeypatch); parent = Sequential(); child = Module()
    paths = []; root = SimpleNamespace(get_submodule=lambda name: paths.append(name) or parent)
    with runtime_hook(('lora-replace', uuid4().hex)) as owner:
        assert patch.patch_replace(mod)
        wrapper = mod.replace_submodule
        assert not patch.patch_replace(mod) and mod.replace_submodule is wrapper
        for _ in range(2): assert wrapper(root, 'block.leaf', child) is child
        assert parent.children['leaf'] is child and parent.trace == [('leaf', child)] * 2
        assert paths == ['block', 'block'] and calls == []
        owner.rollback()
    assert mod.replace_submodule is original and not hasattr(mod, patch._MARKER)


@pytest.mark.parametrize('case', ['backend', 'plain_parent', 'missing_child', 'non_module'])
def test_outside_named_replacement_keeps_original(monkeypatch, case):
    mod, original, calls = fixture(monkeypatch); parent = Sequential(); value = Module()
    if case == 'backend': monkeypatch.setattr(patch, '_native_cuda', lambda: False)
    if case == 'plain_parent': parent = Module()
    if case == 'missing_child': parent.children.clear()
    if case == 'non_module': value = object()
    root = SimpleNamespace(get_submodule=lambda name: parent)
    with runtime_hook(('lora-outside', uuid4().hex)) as owner:
        patch.patch_replace(mod)
        assert mod.replace_submodule(root, 'leaf', value) == 'original'
        assert calls == [(root, 'leaf', value)]
        if isinstance(parent, Sequential): assert parent.trace == []
        owner.rollback()


@pytest.mark.parametrize('case', ['source', 'signature'])
def test_source_drift_refused_without_mutation(monkeypatch, case):
    mod, original, calls = fixture(monkeypatch)
    if case == 'source': monkeypatch.setattr(inspect, 'getsource', lambda fn: SOURCE + '# changed')
    else:
        def changed(model, module_name, new_module, extra): pass
        mod.replace_submodule = changed
    before = mod.replace_submodule
    with pytest.raises(RuntimeError, match='source/signature changed'): patch.patch_replace(mod)
    assert mod.replace_submodule is before and not hasattr(mod, patch._MARKER)

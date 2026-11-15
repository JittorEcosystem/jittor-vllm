"""The Qwen3 pooling wrapper must not retain discarded generation weights."""

from contextlib import contextmanager
import gc
import sys
import types
import weakref

from jittor_vllm import pooling_conversion


def test_qwen3_pooling_discards_output_and_preserves_backbone(monkeypatch):
    active_hooks = []

    @contextmanager
    def register_hook(hook):
        active_hooks.append(hook)
        try:
            yield
        finally:
            active_hooks.remove(hook)

    monkeypatch.setitem(
        sys.modules, "torch.nn.modules.module",
        types.SimpleNamespace(
            register_module_module_registration_hook=register_hook))

    class Module:
        def __setattr__(self, name, value):
            if isinstance(value, Module):
                for hook in tuple(active_hooks):
                    replacement = hook(self, name, value)
                    if replacement is not None:
                        value = replacement
            object.__setattr__(self, name, value)

        def named_parameters(self):
            for name, value in vars(self).items():
                if isinstance(value, Parameter):
                    yield name, value
                elif isinstance(value, Module):
                    for child_name, child_value in value.named_parameters():
                        yield name + "." + child_name, child_value

    class Parameter:
        pass

    class StageMissingLayer(Module):
        def __init__(self, stage_name, module=None):
            self.stage_name = stage_name
            self.__dict__["module"] = module

    class ParallelLMHead(Module):
        def __init__(self):
            self.weight = Parameter()

        def tie_weights(self, embed_tokens):
            self.weight = embed_tokens.weight
            return self

    class LogitsProcessor(Module):
        pass

    LogitsProcessor.__module__ = "vllm.model_executor.layers.logits_processor"
    ParallelLMHead.__module__ = (
        "vllm.model_executor.layers.vocab_parallel_embedding")

    Qwen3ForCausalLM = type(
        "Qwen3ForCausalLM", (Module,),
        {"__module__": "vllm.model_executor.models.qwen3"})

    class Embedding(Qwen3ForCausalLM):
        is_pooling_model = True

    original_calls = []

    @contextmanager
    def original(owner, placeholder, *, targets=None):
        original_calls.append((owner, placeholder, targets))
        yield

    source = types.SimpleNamespace(
        no_init_weights=original,
        StageMissingLayer=StageMissingLayer,
        LogitsProcessor=LogitsProcessor,
        ParallelLMHead=ParallelLMHead)
    assert pooling_conversion.patch_qwen3_pooling_conversion(source)
    assert not pooling_conversion.patch_qwen3_pooling_conversion(source)

    owner = Embedding()
    owner.model = Module()
    owner.model.embed_tokens = Module()
    owner.model.embed_tokens.weight = Parameter()
    head = ParallelLMHead()
    head_reference = weakref.ref(head)
    with source.no_init_weights(
            owner, lambda child: StageMissingLayer("output", child),
            targets=(LogitsProcessor, ParallelLMHead)):
        owner.lm_head = head
        owner.lm_head = owner.lm_head.tie_weights(owner.model.embed_tokens)
        owner.logits_processor = LogitsProcessor()
    del head
    gc.collect()

    assert head_reference() is None
    assert isinstance(owner.lm_head, StageMissingLayer)
    assert isinstance(owner.logits_processor, StageMissingLayer)
    assert owner.lm_head.__dict__["module"] is None
    assert owner.logits_processor.__dict__["module"] is None
    assert list(owner.named_parameters()) == [
        ("model.embed_tokens.weight", owner.model.embed_tokens.weight)]
    assert active_hooks == []
    assert original_calls == []

    other = Module()
    with source.no_init_weights(other, lambda child: child, targets=None):
        pass
    assert original_calls == [(other, original_calls[0][1], None)]

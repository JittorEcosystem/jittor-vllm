"""Discard Qwen3 generation-only outputs during vLLM pooling conversion.

vLLM's automatic embedding wrapper uses ``to('meta')`` on the LM head and
logits processor before putting them in StageMissingLayer. Jittor does not
have meta storage. The pooling path never computes logits, so for this exact
model and conversion we keep the missing-layer marker without retaining the
discarded modules or any of their parameters.
"""

from contextlib import contextmanager

from jittor.compat.transaction import set_attr


def patch_qwen3_pooling_conversion(module):
    if getattr(module, "_jittor_qwen3_pooling_conversion", False):
        return False

    original = module.no_init_weights
    missing_layer = module.StageMissingLayer
    expected_targets = (
        ("vllm.model_executor.layers.logits_processor", "LogitsProcessor"),
        ("vllm.model_executor.layers.vocab_parallel_embedding", "ParallelLMHead"),
    )

    class DiscardedOutput(missing_layer):
        """A generation-only output, with no tensor or submodule retained."""

        def __init__(self):
            super().__init__("output", None)

        def tie_weights(self, embed_tokens):
            # Qwen3's tied head only assigns its weight from embed_tokens and
            # returns the head. The head is absent from the pooling model, so
            # the embedding parameter itself must remain untouched.
            del embed_tokens
            return self

    @contextmanager
    def no_init_weights(owner, placeholder, *, targets=None):
        qwen3_embedding = (
            getattr(type(owner), "is_pooling_model", False)
            and any(cls.__module__ == "vllm.model_executor.models.qwen3"
                    and cls.__name__ == "Qwen3ForCausalLM"
                    for cls in type(owner).__mro__)
            and targets is not None
            and tuple((cls.__module__, cls.__name__) for cls in targets)
            == expected_targets
        )
        if not qwen3_embedding:
            with original(owner, placeholder, targets=targets):
                yield
            return

        from torch.nn.modules.module import register_module_module_registration_hook

        def discard_unused_output(parent, name, child):
            del name
            if isinstance(parent, targets):
                raise RuntimeError(
                    "Qwen3 pooling output has nested modules; cannot discard "
                    "them without checking their ownership")
            if isinstance(child, targets):
                return DiscardedOutput()
            return child

        with register_module_module_registration_hook(discard_unused_output):
            yield

    set_attr(module, "no_init_weights", no_init_weights)
    set_attr(module, "_jittor_qwen3_pooling_conversion", True)
    return True


PATCHES = {
    "vllm.model_executor.models.utils": patch_qwen3_pooling_conversion,
}

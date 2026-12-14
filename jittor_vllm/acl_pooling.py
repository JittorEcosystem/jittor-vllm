"""Retire unused Qwen3 pooling output stages without claiming meta support.

The original pooling placeholder keeps its source module for attribute/method
forwarding. Drop only that retired module's parameter reference, never the
Tensor's storage: tied input embeddings may still own and use the same Tensor.
This is not an implementation of Module.to('meta').
"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
import sys

from jittor.compat.transaction import set_attr

from .acl_greedy import FLAG
from .version_contract import acl_variant_selected

TARGET_MODULE = "vllm.model_executor.models.utils"
SOURCE_SHA256 = "745e79363f54b16666ea40e8ac84bf9ddcba630bd04710e305a1dc1d74333954"
SOURCES = {
    "vllm.model_executor.models.utils": "745e79363f54b16666ea40e8ac84bf9ddcba630bd04710e305a1dc1d74333954",
    "vllm.model_executor.models.adapters": "cac8e153a149ca962a856f8c937ef6845b5dc276cf741cd9333f72317919dbd9",
    "vllm.model_executor.models.qwen3": "6ade9b12f4c7a4d670fe2e4dd778049bbe0a94fe2ba61a149d9706587a280e28",
    "vllm.model_executor.layers.vocab_parallel_embedding": "9801f63a41b499b4e462ebca6ac8e48566d55b7dbe3f24f90fe144c22a6c6200",
    "vllm.model_executor.layers.logits_processor": "6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f",
    "vllm.model_executor.model_loader.weight_tying": "8b950c56edb5f7586b522d13a045c415d391ce715e4590b16dbdf073e38a7af4",
    "vllm.config.model": "de2309f4f710f04588ac0835e1cfd215e1310bcb136bf53142685c926256a27c",
    "vllm.transformers_utils.config": "315910877bd3c8f62f1f3ce99518444c004b3a27eaf4e9dec7f508f7c0f4db3d",
    "vllm.transformers_utils.utils": "c8fbb1dcd871f867ef1e937cc291d7105917091d2bf3ec76a5cdc5b2de70fef7",
}
FRAMEWORK_SOURCES = {
    "compat/torch/nn_modules.py": "40c8ba7b45efc674bfd770852f50a6ee53eb117a0760b39cc1848414b9d92657",
    "compat/torch/installers/nn/module_methods.py": "544e9d6a1cf0df02d461579164d87d02b7858b13342f53b2ef173df96973cb23",
}
_MARKER = "_jittor_acl_retired_pooling_stage"


def _selected():
    from . import acl_pooling_engine
    # The explicit matched-Meta HTTP profile uses upstream's original
    # no_init_weights with genuine public Meta transfer, not legacy retirement.
    return (acl_variant_selected() and os.environ.get(FLAG) == "1"
            and not acl_pooling_engine.selected())


def _source(module, expected):
    path = Path(inspect.getfile(module)).resolve(strict=True)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise RuntimeError("ACL pooling source changed: " + module.__name__)
    return source, path


def _providers(module, original):
    import torch
    import jittor as jt
    from jittor.compat.torch import namespace_owner
    from .acl_platform import _require_acl
    from .acl_single_rank import _verify_function
    _require_acl()
    if namespace_owner(torch) is not jt:
        raise RuntimeError("ACL pooling requires Jittor-owned Torch")
    import vllm.model_executor.models.adapters as adapters
    import vllm.model_executor.models.qwen3 as qwen
    import vllm.model_executor.layers.vocab_parallel_embedding as embedding
    import vllm.model_executor.layers.logits_processor as logits
    import vllm.model_executor.model_loader.weight_tying as tying
    import vllm.config.model as model_config
    import vllm.transformers_utils.config as hf_config
    import vllm.transformers_utils.utils as hf_utils
    sources = {}
    for owner in (module, adapters, qwen, embedding, logits, tying,
                  model_config, hf_config, hf_utils):
        if sys.modules.get(owner.__name__) is not owner:
            raise RuntimeError("ACL pooling module owner changed")
        sources[owner.__name__] = _source(owner, SOURCES[owner.__name__])
    wrapped = getattr(original, "__wrapped__", None)
    if wrapped is None:
        raise RuntimeError("ACL pooling contextmanager owner changed")
    _verify_function(module, "no_init_weights", *sources[module.__name__], fn=wrapped)
    # Verify the real public reference-release and registration implementations.
    root = Path(inspect.getfile(jt)).resolve().parent
    for fn, relative in (
        (torch.nn.Module.register_parameter, "compat/torch/installers/nn/module_methods.py"),
        (module.register_module_module_registration_hook, "compat/torch/nn_modules.py"),
    ):
        path = (root / relative).resolve(strict=True)
        source = path.read_bytes()
        if not path.is_relative_to(root) or hashlib.sha256(source).hexdigest() != FRAMEWORK_SOURCES[relative]:
            raise RuntimeError("ACL pooling public API source changed: " + relative)
        owner = sys.modules.get(fn.__module__)
        if owner is None or vars(owner).get(fn.__name__) is not fn:
            raise RuntimeError("ACL pooling public API owner changed")
        _verify_function(owner, fn.__name__, source, path, fn=fn)
    if module.register_module_module_registration_hook is not torch.nn.modules.module.register_module_module_registration_hook:
        raise RuntimeError("ACL pooling registration API identity changed")
    return qwen.Qwen3ForCausalLM, embedding.ParallelLMHead, embedding.UnquantizedEmbeddingMethod, logits.LogitsProcessor


def _check_config(config):
    model = config.model_config
    parallel = config.parallel_config
    untied = model.word_embeddings_untied_by_checkpoint
    # Upstream sets this flag when a tied config ships a separate checkpoint
    # head, including a byte-identical redundant copy. It is not a request to
    # execute that head: pooling retires it before AutoWeightsLoader/retying.
    # Accept only the consistent state produced by the pinned upstream path.
    if untied is True:
        hf_config = getattr(model, "hf_config", None)
        get_text_config = getattr(hf_config, "get_text_config", None)
        if (getattr(hf_config, "tie_word_embeddings", None) is not False
                or not callable(get_text_config)
                or getattr(get_text_config(), "tie_word_embeddings", None) is not False):
            raise RuntimeError("ACL pooling checkpoint untying state is inconsistent")
    elif untied is not False:
        raise RuntimeError("ACL pooling checkpoint untying flag must be bool")
    if (model.runner_type != "pooling" or model.convert_type != "embed"
            or list(model.architectures) != ["Qwen3ForCausalLM"]
            or model.quantization is not None or config.quant_config is not None
            or config.lora_config is not None
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1):
        raise RuntimeError("ACL pooling retirement requires unquantized single-rank Qwen3 embed without LoRA and with consistent checkpoint tying")


def _retire_hook(parent, placeholder, stage_type, head_type, method_type, logits_type):
    def hook(owner, name, child):
        if owner is not parent or name not in ("lm_head", "logits_processor"):
            return None
        expected = head_type if name == "lm_head" else logits_type
        if type(child) is not expected:
            raise RuntimeError("ACL pooling output stage type changed: " + name)
        if list(child.named_children()) or list(child.named_buffers()):
            raise RuntimeError("ACL pooling output stage has unexpected children/buffers")
        parameters = dict(child.named_parameters(recurse=False))
        if name == "lm_head":
            weight = getattr(child, "weight", None)
            if (set(parameters) != {"weight"} or parameters["weight"] is not weight
                    or weight.requires_grad or child.bias is not None
                    or child.quant_config is not None or type(child.quant_method) is not method_type
                    or tuple(weight.shape) != (child.num_embeddings_per_partition, child.embedding_dim)):
                raise RuntimeError("ACL pooling output weight layout changed")
        elif parameters:
            raise RuntimeError("ACL pooling logits stage has unexpected parameters")
        # Construct and verify the actual upstream placeholder BEFORE mutation.
        retired = placeholder(child)
        if (type(retired) is not stage_type or retired.stage_name != "output"
                or vars(retired).get("module") is not child):
            raise RuntimeError("ACL pooling placeholder changed")
        if name == "lm_head":
            child.register_parameter("weight", None)
            if child.weight is not None or list(child.named_parameters()):
                raise RuntimeError("ACL pooling failed to release retired head references")
        return retired
    return hook


def patch_pooling_retirement(module):
    if not _selected() or getattr(module, _MARKER, False):
        return False
    original = module.no_init_weights

    @wraps(original)
    @contextmanager
    def no_init_weights(parent, placeholder, *, targets=None):
        is_qwen = any(base.__module__ == "vllm.model_executor.models.qwen3"
                      and base.__name__ == "Qwen3ForCausalLM"
                      for base in type(parent).__mro__)
        if (not _selected() or getattr(parent, "is_pooling_model", False) is not True
                or not is_qwen):
            with original(parent, placeholder, targets=targets):
                yield
            return
        if vars(module).get("no_init_weights") is not no_init_weights:
            raise RuntimeError("ACL pooling context owner changed or was rolled back")
        qwen_type, head_type, method_type, logits_type = _providers(module, original)
        # Other model families retain their original (including refusal) path.
        if not isinstance(parent, qwen_type):
            with original(parent, placeholder, targets=targets):
                yield
            return
        from vllm.config import get_current_vllm_config
        _check_config(get_current_vllm_config())
        if targets != (logits_type, head_type):
            raise RuntimeError("ACL pooling target set changed")
        hook = _retire_hook(parent, placeholder, module.StageMissingLayer,
                            head_type, method_type, logits_type)
        # Registration order matters: the original hook sees the real
        # StageMissingLayer returned by this hook, not the discarded head.
        with module.register_module_module_registration_hook(hook):
            with original(parent, placeholder, targets=targets):
                yield

    set_attr(module, "no_init_weights", no_init_weights)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET_MODULE: patch_pooling_retirement}

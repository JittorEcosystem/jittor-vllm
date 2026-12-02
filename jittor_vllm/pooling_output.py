"""CPU-only metadata for output heads discarded by selected pooling models.

This is not a meta Tensor implementation. Values of the discarded head are
undefined and cannot be executed, just as the original StageMissingLayer.
"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import inspect
from pathlib import Path

import jittor as jt
from jittor.compat.transaction import set_attr

_SOURCE = '0a12c9a6636a8a786df3c8e53539303e458bc6aea2f72041919f3068ca8c735f'
_INTERNLM_INIT_SOURCE = 'e61974b79a3f56a3d5f104f84f4d81a1223ebab52afce3065e4e26b0600b047a'
_QWEN_RERANKER_SOURCES = {
    '_create_pooling_model_cls': (
        ('orig_cls',),
        'b89dd17ca02633aa0e64d2ed37f4d39c9422cbda32c7ad30d7a8cdd430a04b7a'),
    'load_weights_using_from_2_way_softmax': (
        ('model', 'weights'),
        '7d71099452c82851129c9b80a932b19fdcc3db4e135fcd4362e962dd287b77af'),
    'seq_cls_model_loader': (
        ('model', 'weights'),
        'd863b26fab3f0edf999f55b2163ec0972d97cc80720497552cd4c060de3e2e8a'),
}
_QWEN_INIT_SOURCE = '0f64c8f839513b87a8482ca63335c8ab9f6440ed47d1990bdc1f00bb5bd7603c'
_MARKER = '_jittor_qwen_pooling_output_metadata'

_NEMOTRON_CONFIG_SHA256 = '34d45f095f896f950db008c19e2bb4c935fc2866f71212c0cd26022eb1167d7b'
_NEMOTRON_REVISION = '828765652b05bd439c9789d2a6d093db1caa1443'
_NEMOTRON_MODEL = 'nvidia/llama-nemotron-rerank-1b-v2'
_NEMOTRON_FILES = {
    'llama': '4382826f4fa9eee0a8270feae4ceef78d39e625c79fe83872bc16ed9d4d208a1',
    'adapters': 'cac8e153a149ca962a856f8c937ef6845b5dc276cf741cd9333f72317919dbd9',
    'vocab': '9801f63a41b499b4e462ebca6ac8e48566d55b7dbe3f24f90fe144c22a6c6200',
}
_NEMOTRON_METHODS = {
    ('llama', 'LlamaForCausalLM.__init__'): (
        ('self', 'vllm_config', 'prefix', 'layer_type'),
        'defbaf7cd714f3475762d6b89236d6f42c68551790b363e5268a4b180d339df4'),
    ('llama', 'LlamaForCausalLM.load_weights'): (
        ('self', 'weights'),
        'd4d42b84a9a5efaf7dd4ece19912c68e194f5f56349e2fde781adc77173c9e74'),
    ('adapters', '_create_pooling_model_cls'): _QWEN_RERANKER_SOURCES['_create_pooling_model_cls'],
    ('adapters', 'as_seq_cls_model'): (
        ('cls',), 'e2dc7497a81157ae98a1bd5fd756da5041593de661b44b960d60f53a6959cb17'),
    ('vocab', 'UnquantizedEmbeddingMethod.tie_weights'): (
        ('self', 'layer', 'embed_tokens'),
        '2fe281cf2315a2484e9f88a753d51de72799f672c20f0a4d9cd536793d085884'),
    ('vocab', 'ParallelLMHead.tie_weights'): (
        ('self', 'embed_tokens'),
        '3a7c25a489026c744819eda3ce461f32ab87891f7849bae3d528a084180313bb'),
}


def _nemotron_model_identity(model_config):
    model = str(getattr(model_config, 'model', ''))
    if model == _NEMOTRON_MODEL:
        return getattr(model_config, 'revision', None) == _NEMOTRON_REVISION
    config_file = Path(model) / 'config.json'
    return (config_file.is_file() and config_file.stat().st_size <= 65536
            and hashlib.sha256(config_file.read_bytes()).hexdigest()
            == _NEMOTRON_CONFIG_SHA256)


def _nemotron_scope(module, config):
    """Only the reviewed original tied Nemotron classifier, never a causal LM."""
    mc = config.model_config
    hf = mc.hf_config
    parallel = getattr(config, 'parallel_config', None)
    if not (
        getattr(hf, 'architectures', None) == ['LlamaBidirectionalForSequenceClassification']
        and getattr(hf, 'model_type', None) == 'llama_bidirec'
        and mc.convert_type == 'none'
        and str(mc.dtype) == 'torch.float32'
        and (getattr(mc, 'head_dtype', None) is None
             or str(mc.head_dtype) == 'torch.float32')
        and getattr(mc, 'quantization', None) is None
        and getattr(hf, 'quantization_config', None) is None
        and getattr(parallel, 'tensor_parallel_size', None) == 1
        and getattr(parallel, 'pipeline_parallel_size', None) == 1
        and getattr(hf, 'hidden_size', None) == 2048
        and getattr(hf, 'num_hidden_layers', None) == 16
        and getattr(hf, 'num_attention_heads', None) == 32
        and getattr(hf, 'num_key_value_heads', None) == 8
        and getattr(hf, 'head_dim', None) == 64
        and getattr(hf, 'intermediate_size', None) == 8192
        and getattr(hf, 'vocab_size', None) == 128256
        and getattr(hf, 'num_labels', None) == 1
        and getattr(hf, 'tie_word_embeddings', None) is True
        and getattr(hf, 'pooling', None) == 'avg'
        and getattr(hf, 'classifier_from_token', None) is None
        and getattr(hf, 'method', None) is None
        and _nemotron_model_identity(mc)
    ):
        return False
    from vllm.model_executor.models import llama, adapters
    from vllm.model_executor.layers import vocab_parallel_embedding as vocab
    if type(module) is not llama.LlamaBidirectionalForSequenceClassification:
        return False
    sources = {'llama': llama, 'adapters': adapters, 'vocab': vocab}
    for name, expected in _NEMOTRON_FILES.items():
        if hashlib.sha256(Path(inspect.getfile(sources[name])).read_bytes()).hexdigest() != expected:
            raise RuntimeError('vLLM Nemotron initializer/loader source changed')
    for (name, path), (parameters, expected) in _NEMOTRON_METHODS.items():
        original = sources[name]
        for part in path.split('.'):
            original = getattr(original, part)
        if (tuple(inspect.signature(original).parameters) != parameters
                or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != expected):
            raise RuntimeError('vLLM Nemotron initializer/loader source/signature changed')
    return True




def _qwen_reranker_scope(module, config, qwen_cls):
    """Select only the initial discarded head, not the later real LM head.

    The fixed upstream loader reconstructs a real tied LM head *after* the
    no_init_weights context, loads the checkpoint and derives the scalar score
    weight from the real yes/no rows. None of that loader is replaced here.
    """
    mc = config.model_config
    hf = mc.hf_config
    parallel = getattr(config, 'parallel_config', None)
    if not (
        isinstance(module, qwen_cls)
        and mc.convert_type == 'classify'
        and str(mc.dtype) == 'torch.float32'
        and (getattr(mc, 'head_dtype', None) is None
             or str(mc.head_dtype) == 'torch.float32')
        and getattr(parallel, 'tensor_parallel_size', None) == 1
        and getattr(parallel, 'pipeline_parallel_size', None) == 1
        and getattr(hf, 'architectures', None) == ['Qwen3ForSequenceClassification']
        and getattr(hf, 'model_type', None) == 'qwen3'
        and getattr(hf, 'is_original_qwen3_reranker', None) is True
        and getattr(hf, 'classifier_from_token', None) == ['no', 'yes']
        and getattr(hf, 'method', None) == 'from_2_way_softmax'
        and getattr(hf, 'num_labels', None) == 1
        and getattr(hf, 'hidden_size', None) == 1024
        and getattr(hf, 'num_hidden_layers', None) == 28
        and getattr(hf, 'num_attention_heads', None) == 16
        and getattr(hf, 'num_key_value_heads', None) == 8
        and getattr(hf, 'head_dim', None) == 128
        and getattr(hf, 'intermediate_size', None) == 3072
        and getattr(hf, 'vocab_size', None) == 151669
        and getattr(hf, 'tie_word_embeddings', None) is True
    ):
        return False
    from vllm.model_executor.models import adapters
    for name, (parameters, source) in _QWEN_RERANKER_SOURCES.items():
        original = getattr(adapters, name)
        if (tuple(inspect.signature(original).parameters) != parameters
                or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
                != source):
            raise RuntimeError('vLLM Qwen3 reranker helper source/signature changed')
    init = qwen_cls.__init__
    if (tuple(inspect.signature(init).parameters) != ('self', 'vllm_config', 'prefix')
            or hashlib.sha256(inspect.getsource(init).encode()).hexdigest()
            != _QWEN_INIT_SOURCE):
        raise RuntimeError('vLLM Qwen3 reranker initializer source/signature changed')
    return True


def _scope(module, targets):
    cap = jt.capability.accelerator('cuda')
    if not cap.enabled or cap.evidence.get('build_backend') != 'cuda':
        return None
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead, UnquantizedEmbeddingMethod,
    )
    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    config = get_current_vllm_config_or_none()
    if (targets != (LogitsProcessor, ParallelLMHead)
            or config is None or config.model_config is None
            or config.model_config.runner_type != 'pooling'
            or config.quant_config is not None):
        return None
    model_config = config.model_config
    vision = (isinstance(module, Qwen3VLForConditionalGeneration)
              and model_config.convert_type == 'embed')
    hf = model_config.hf_config
    reward = (isinstance(module, Qwen3ForCausalLM)
              and model_config.convert_type == 'classify'
              and str(model_config.dtype) == 'torch.float32'
              and getattr(hf, 'architectures', None) == ['Qwen3ForSequenceClassification']
              and getattr(hf, 'model_type', None) == 'qwen3'
              and getattr(hf, 'num_labels', None) == 1
              and getattr(hf, 'hidden_size', None) == 1024
              and getattr(hf, 'num_hidden_layers', None) == 28
              and getattr(hf, 'vocab_size', None) == 151936
              and getattr(hf, 'classifier_from_token', None) is None
              and getattr(hf, 'method', None) is None)
    reranker = _qwen_reranker_scope(module, config, Qwen3ForCausalLM)
    nemotron = _nemotron_scope(module, config)
    if not (vision or reward or reranker or nemotron):
        # This built-in token reward architecture discards the same causal-LM
        # head while retaining its real token embedding and scalar v_head.
        if (getattr(hf, 'model_type', None) != 'internlm2'
                or getattr(hf, 'architectures', None) != ['InternLM2ForRewardModel']):
            return None
        from vllm.model_executor.models.internlm2 import InternLM2ForRewardModel
        parallel = getattr(config, 'parallel_config', None)
        token_reward = (
            type(module) is InternLM2ForRewardModel
            and model_config.convert_type == 'none'
            and str(model_config.dtype) == 'torch.float32'
            and str(model_config.head_dtype) == 'torch.float32'
            and getattr(parallel, 'tensor_parallel_size', None) == 1
            and getattr(parallel, 'pipeline_parallel_size', None) == 1
            and getattr(hf, 'hidden_size', None) == 2048
            and getattr(hf, 'num_hidden_layers', None) == 24
            and getattr(hf, 'vocab_size', None) == 92544
            and getattr(hf, 'num_attention_heads', None) == 16
            and getattr(hf, 'num_key_value_heads', None) == 8
            and getattr(hf, 'reward_token_id', None) == 92527
            and getattr(hf, 'tie_word_embeddings', None) is False)
        if not token_reward:
            return None
        init = InternLM2ForRewardModel.__init__
        if (tuple(inspect.signature(init).parameters)
                != ('self', 'vllm_config', 'prefix', 'model_type')
                or hashlib.sha256(inspect.getsource(init).encode()).hexdigest()
                != _INTERNLM_INIT_SOURCE):
            raise RuntimeError('vLLM InternLM2 reward initializer source/signature changed')
    return LogitsProcessor, ParallelLMHead, UnquantizedEmbeddingMethod


def _replace_discarded_head(head, torch, classes):
    """Detach only the discarded head's references, never a shared embedding.

    Return original references for context failure rollback. CPU empty tensors
    depend only on shape/dtype, not on the source values or their device graph.
    """
    logits_cls, head_cls, method_cls = classes
    parameters = dict(head.named_parameters(recurse=False))
    if list(head.children()) or list(head.named_buffers(recurse=False)):
        raise NotImplementedError('discarded pooling head has unsupported child/buffer state')
    if type(head) is logits_cls:
        if parameters:
            raise NotImplementedError('discarded LogitsProcessor unexpectedly owns parameters')
        return {}
    if (type(head) is not head_cls or head.quant_config is not None
            or type(head.quant_method) is not method_cls
            or 'weight' not in parameters or set(parameters) - {'weight', 'bias'}):
        raise NotImplementedError('only unquantized pooling output heads are adapted')
    replacements = {}
    for name, old in parameters.items():
        if (not isinstance(old, torch.nn.Parameter) or old.requires_grad
                or old.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or old.ndim != (2 if name == 'weight' else 1)):
            raise NotImplementedError('discarded pooling parameter metadata is unsupported')
        attributes = {key: value for key, value in vars(old).items()
                      if not key.startswith('_')}
        if set(attributes) - {'input_dim', 'output_dim', 'weight_loader'}:
            raise NotImplementedError('discarded pooling parameter has unknown metadata')
        new = torch.nn.Parameter(
            torch.empty(tuple(old.shape), dtype=old.dtype, device='cpu'),
            requires_grad=False)
        for key, value in attributes.items():
            setattr(new, key, value)
        replacements[name] = new
    try:
        for name, new in replacements.items():
            head.register_parameter(name, new)
    except BaseException:
        for name, old in parameters.items():
            head.register_parameter(name, old)
        raise
    return parameters


def patch_pooling_output_metadata(module):
    if getattr(module, _MARKER, False):
        return False
    original = module.no_init_weights
    if (tuple(inspect.signature(original).parameters)
            != ('module', 'placeholder', 'targets')
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != _SOURCE):
        raise RuntimeError('vLLM pooling no_init_weights source/signature changed')

    @wraps(original)
    @contextmanager
    def no_init_weights(owner, placeholder, *, targets=None):
        classes = _scope(owner, targets)
        if classes is None:
            with original(owner, placeholder, targets=targets) as result:
                yield result
            return
        import torch
        from torch.nn.modules.module import register_module_module_registration_hook
        changed = []

        def hook(parent, name, child):
            if type(parent) in classes[:2]:
                raise NotImplementedError('discarded pooling head acquired a child module')
            if isinstance(child, classes[:2]):
                previous = _replace_discarded_head(child, torch, classes)
                changed.append((child, previous))
                return placeholder(child)
            return child

        try:
            with register_module_module_registration_hook(hook):
                yield
        except BaseException:
            for child, previous in reversed(changed):
                for name, old in previous.items():
                    child.register_parameter(name, old)
            raise

    set_attr(module, 'no_init_weights', no_init_weights)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.models.utils': patch_pooling_output_metadata}

"""Metadata for unquantized heads discarded by vLLM pooling conversion.

The pinned no_init_weights contract marks these outputs as unavailable. Only
those marked heads receive non-executable CPU metadata; the embedding and real
classifier/score weights retain their original device and loader.
"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_SOURCE = '0a12c9a6636a8a786df3c8e53539303e458bc6aea2f72041919f3068ca8c735f'
_MARKER = '_jittor_qwen_pooling_output_metadata'


def _scope(module, targets):
    """Use the public pooling/target contract, independently of model identity."""
    del module
    cap = jt.capability.accelerator('cuda')
    if not cap.enabled or cap.evidence.get('build_backend') != 'cuda':
        return None
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead, UnquantizedEmbeddingMethod,
    )
    config = get_current_vllm_config_or_none()
    if (targets != (LogitsProcessor, ParallelLMHead)
            or config is None or config.model_config is None
            or config.model_config.runner_type != 'pooling'
            or config.quant_config is not None
            or getattr(config.model_config, 'quantization', None) is not None):
        return None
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

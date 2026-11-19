"""vLLM FP32 LM-head projection on frontends without mm(out_dtype=...).

Convert the operands before multiplication, so the projection never rounds to
FP16/BF16. This allocates FP32 operand copies for this opt-in head mode; do not
cache converted parameters across weight updates or change torch.mm globally.
"""
import inspect
from functools import wraps

import jittor as jt
from jittor.compat.transaction import set_attr

from .buffers import _native_cuda_active

_MARKER = '_jittor_fp32_head_operand_cast'


def patch_logits_processor(module):
    cls = getattr(module, 'LogitsProcessor', None)
    if cls is None or getattr(cls, _MARKER, False):
        return False
    torch = module.torch
    try:
        mm_parameters = inspect.signature(torch.mm).parameters
    except (TypeError, ValueError):
        return False
    if ('out_dtype' in mm_parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in mm_parameters.values())):
        return False
    original = cls._apply_head
    if tuple(inspect.signature(original).parameters) != (
            'self', 'lm_head', 'hidden_states', 'embedding_bias'):
        raise RuntimeError('vLLM LogitsProcessor._apply_head signature changed')
    unquantized = (module.UnquantizedEmbeddingMethod,
                   module.UnquantizedLinearMethod)

    @wraps(original)
    def apply_head(self, lm_head, hidden_states, embedding_bias):
        weight = getattr(lm_head, 'weight', None)
        if not (
                _native_cuda_active(jt)
                and self.head_dtype == torch.float32
                and isinstance(hidden_states, jt.Var)
                and isinstance(weight, jt.Var)
                and hidden_states.dtype in (torch.float16, torch.bfloat16)
                and hidden_states.is_cuda and weight.is_cuda
                and hidden_states.device == weight.device
                and weight.dtype == hidden_states.dtype
                and isinstance(lm_head.quant_method, unquantized)):
            return original(self, lm_head, hidden_states, embedding_bias)
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = torch.mm(flat.to(torch.float32), weight.t().to(torch.float32))
        if embedding_bias is not None:
            logits = logits + embedding_bias.to(torch.float32)
        return logits.reshape(*hidden_states.shape[:-1], -1)

    set_attr(cls, '_apply_head', apply_head)
    set_attr(cls, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.layers.logits_processor': patch_logits_processor}

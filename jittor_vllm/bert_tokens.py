"""Bert's packed token-type decode on the Jittor CUDA frontend.

Keep the pinned model's persistent input storage. Do not add a Tensor API or
change encoding/classification helpers outside this embedding decode boundary.
"""
from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_UPSTREAM_DECODE_SHA256 = '15c6e3f28152f483a0c6395f82bf07177e109b9f2d52b11584ae14bb2747a27d'
_MARKER = '_jittor_bert_token_type_decode'


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def patch_bert_token_decode(module):
    if getattr(module, _MARKER, False):
        return False
    torch = module.torch
    if hasattr(torch.Tensor, 'bitwise_and_'):
        return False
    original = module._decode_token_type_ids
    if (tuple(inspect.signature(original).parameters) != ('input_ids',)
            or module.TOKEN_TYPE_SHIFT != 30
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
            != _UPSTREAM_DECODE_SHA256):
        raise RuntimeError('vLLM Bert token-type decode source/signature changed')

    @wraps(original)
    def decode(input_ids):
        if not (_native_cuda() and isinstance(input_ids, jt.Var)
                and input_ids.is_cuda and len(input_ids.shape) == 1
                and input_ids.dtype in (torch.int32, torch.int64)):
            return original(input_ids)
        ids_mask = 1 << 30
        token_type_ids = (input_ids & ids_mask) >> 30
        # copy_ retains the original runner allocation and its aliases, and
        # the public write preserves readers of the old input (token types).
        input_ids.copy_(input_ids & ~ids_mask)
        return token_type_ids

    set_attr(module, '_decode_token_type_ids', decode)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.models.bert': patch_bert_token_decode}

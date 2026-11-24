"""Publish V2 encoder-decoder NumPy lengths through the original GPU storage.

The pinned vLLM method writes a NumPy view of a CPU Tensor. On this frontend
numpy() returns a snapshot, so those writes never reach its copy_ source.
Only this model-state metadata boundary builds an explicit host array; the
Framework's Tensor/NumPy semantics and the legacy V1 runner remain unchanged.
"""
from functools import wraps
import hashlib
import inspect
import operator

import jittor as jt
from jittor.compat.transaction import set_attr

_SOURCE = '1a37f049c385fad8408574fdb1d57e984cd7947549db9691df059644851d655d'
_MARKER = '_jittor_encoder_decoder_explicit_lengths'


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def _publish_lengths(self, req_ids, attn_groups, for_capture, num_reqs, cross_spec):
    import numpy as np
    import torch

    target = self.encoder_seq_lens_gpu
    if (not isinstance(target, jt.Var) or not target.is_cuda
            or target.ndim != 1 or target.dtype != torch.int32):
        raise ValueError('encoder length storage must be a CUDA int32 vector')
    if isinstance(num_reqs, bool):
        raise ValueError('encoder request count must be an integer')
    count = operator.index(num_reqs)
    if count < 0 or count > target.numel():
        raise ValueError('encoder request count exceeds length storage')
    # A real ndarray, never a writable snapshot mistakenly used as a view.
    def length(value):
        result = operator.index(value)
        if result < 0 or result > np.iinfo(np.int32).max:
            raise ValueError('encoder length must fit a nonnegative int32')
        return result

    host = np.zeros(count, dtype=np.int32)
    if not for_capture:
        for i, req_id in enumerate(req_ids):
            mm_features = self.encoder_cache.mm_features.get(req_id, [])
            host[i] = length(sum(feature.mm_position.get_num_embeds()
                                 for feature in mm_features))
    else:
        host[:] = length(self.max_encoder_len)

    # Preserve the caller's complete original allocation and its existing
    # aliases. Writing the full small metadata vector also zeroes the tail
    # without depending on a sliced destination's mutation semantics.
    complete = np.zeros(target.numel(), dtype=np.int32)
    complete[:count] = host
    source = torch.from_numpy(complete).to(device=target.device)
    target.copy_(source, non_blocking=True)
    gpu = target[:count]
    by_group = {}
    for group_id, groups in enumerate(attn_groups):
        if any(isinstance(group.kv_cache_spec, cross_spec) for group in groups):
            by_group[group_id] = (gpu, host)
    return by_group


def patch_encoder_lengths(module):
    cls = getattr(module, 'EncoderDecoderModelState', None)
    if cls is None or getattr(cls, _MARKER, False):
        return False
    original = cls._get_encoder_seq_lens
    if (tuple(inspect.signature(original).parameters)
            != ('self', 'req_ids', 'attn_groups', 'for_capture', 'num_reqs')
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
            != _SOURCE):
        raise RuntimeError('vLLM V2 encoder length metadata source/signature changed')

    @wraps(original)
    def lengths(self, req_ids, attn_groups, for_capture, num_reqs):
        if not _native_cuda():
            return original(self, req_ids, attn_groups, for_capture, num_reqs)
        return _publish_lengths(self, req_ids, attn_groups, for_capture, num_reqs,
                                module.CrossAttentionSpec)

    set_attr(cls, '_get_encoder_seq_lens', lengths)
    set_attr(cls, _MARKER, True)
    return True


PATCHES = {
    'vllm.v1.worker.gpu.model_states.encoder_decoder': patch_encoder_lengths,
}

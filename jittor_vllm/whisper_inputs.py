"""Use WhisperEncoder's existing batched-feature path on the CUDA frontend.

The pinned model already accepts each audio feature with or without a batch
axis. Presenting an unbatched (C,L) feature as (1,C,L) lets its unchanged Conv1d
calls use the public frontend's supported input shape. The original encoder
joins these singleton batches into the same (B,T,D) output as its stack path.
"""
from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr


_FORWARD_SOURCE_SHA256 = '4bb62dcd21f5685dbade12d1c1e1a3bff546637951d8acb41908f53065fcdd26'
_MARKER = '_jittor_whisper_singleton_audio_batch'


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def patch_encoder_inputs(module):
    encoder = getattr(module, 'WhisperEncoder', None)
    if encoder is None or getattr(encoder, _MARKER, False):
        return False
    original = encoder.forward
    if (tuple(inspect.signature(original).parameters) != ('self', 'input_features')
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
            != _FORWARD_SOURCE_SHA256):
        raise RuntimeError('vLLM WhisperEncoder forward source/signature changed')

    @wraps(original)
    def forward(self, input_features):
        if not _native_cuda():
            return original(self, input_features)
        if isinstance(input_features, jt.Var) and input_features.ndim == 3:
            features = list(input_features)
        elif isinstance(input_features, list):
            features = input_features
        else:
            return original(self, input_features)
        if features and all(isinstance(x, jt.Var) and x.is_cuda and x.ndim == 2
                            for x in features):
            # Views only: no value conversion, mutation or CPU snapshot. The
            # original forward handles batched features and concatenates them.
            return original(self, [x.unsqueeze(0) for x in features])
        return original(self, input_features)

    set_attr(encoder, 'forward', forward)
    set_attr(encoder, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.models.whisper': patch_encoder_inputs}

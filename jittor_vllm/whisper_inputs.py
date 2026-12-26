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
_CAUSAL_MODULE_SOURCE_SHA256 = '3328435924890dcead8e0fa4f64a19ef69e38d5b3c0cbe7c0488fe5c698816f4'
_CAUSAL_CONV_SOURCE_SHA256 = '8b91a1ae9bc278deeb15ea9ea13b80bb83f4313dea0fab81fff8255fcff7da03'
_CAUSAL_PAD_SOURCE_SHA256 = 'c3ea19e43a039e78488d23797ee7dfb1fe8b64056531e1d73b004e6bf682dffc'
_CAUSAL_ENCODER_SOURCE_SHA256 = 'ffaf5c13b146744b35e354c8a70af26663f53b590105b8c130877154973fe523'
_CAUSAL_MARKER = '_jittor_whisper_causal_singleton_conv_batch'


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


def patch_causal_conv_inputs(module):
    """Bridge the pinned model's unbatched CUDA FP32/FP16/BF16 input."""
    conv = getattr(module, 'WhisperCausalConv1d', None)
    if conv is None or getattr(conv, _CAUSAL_MARKER, False):
        return False
    try:
        original = conv.forward
        pad = module._pad1d
        encoder = module.WhisperCausalEncoder.forward_conv
        signatures = ((original, ('self', 'x')),
                      (pad, ('x', 'paddings', 'mode', 'value')),
                      (encoder, ('self', 'input_features')))
        sources = ((module, _CAUSAL_MODULE_SOURCE_SHA256),
                   (original, _CAUSAL_CONV_SOURCE_SHA256),
                   (pad, _CAUSAL_PAD_SOURCE_SHA256),
                   (encoder, _CAUSAL_ENCODER_SOURCE_SHA256))
        matches = (all(tuple(inspect.signature(fn).parameters) == expected
                       for fn, expected in signatures)
                   and all(hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
                           == expected for obj, expected in sources))
        dtypes = (module.torch.float32, module.torch.float16,
                  module.torch.bfloat16)
    except (AttributeError, OSError, TypeError) as error:
        raise RuntimeError('vLLM causal Whisper source/signature changed') from error
    if not matches:
        raise RuntimeError('vLLM causal Whisper source/signature changed')

    @wraps(original)
    def forward(self, x):
        if (_native_cuda() and isinstance(x, jt.Var) and x.is_cuda
                and x.ndim == 2 and x.dtype in dtypes and x.numel() > 0):
            # The model's padding acts only on the last axis. Keep its exact
            # padding/convolution, then restore the original unbatched rank.
            return original(self, x.unsqueeze(0)).squeeze(0)
        return original(self, x)

    set_attr(conv, 'forward', forward)
    set_attr(conv, _CAUSAL_MARKER, True)
    return True


PATCHES = {
    'vllm.model_executor.models.whisper': patch_encoder_inputs,
    'vllm.model_executor.models.whisper_causal': patch_causal_conv_inputs,
}

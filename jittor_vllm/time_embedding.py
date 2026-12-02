"""Match the pinned Native CUDA scalar rounding in Voxtral time frequencies.

This is a model-local initialization rule. Native CUDA true division by a CPU
scalar multiplies by a reciprocal rounded to FP32; generic Tensor division is
not changed. The original constructor, buffer registration and forward remain
in control outside the validated Voxtral configuration.
"""
from functools import wraps
import hashlib
import inspect
import math

import jittor as jt
from jittor.compat.transaction import set_attr

UPSTREAM_VERSION = '0.29.0'
UPSTREAM_COMMIT = '98dff2a81d747d1dba01a47f939f48c3526d4206'
MODULE_SOURCE_SHA256 = 'a08ec308870c2f96710dc41115373db73d0375f9b1a0de49d11540e6904175b4'
INIT_SOURCE_SHA256 = '9cf7a08f1286d88d86ada585693f50bf8e25520885646d78171f2456c7b359cf'
FORWARD_SOURCE_SHA256 = 'eb026636f90643b5eb6a2fc21c5ffc0fa1852b287afb2950cac1aec9b39d39c5'
_MARKER = '_jittor_native_cuda_time_frequency'


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def _frequency(torch, dim, theta, device):
    # BinaryDivTrueKernel.cu in Native cf30153c computes the reciprocal in
    # double then casts to opmath_t=float before its MulFunctor launch.
    # An explicit FP32 device scalar preserves that rounding sequence here.
    index = torch.arange(dim // 2, device=device).float()
    product = -math.log(theta) * index
    reciprocal = torch.tensor(1.0 / (dim // 2), dtype=torch.float32, device=device)
    return torch.exp(product * reciprocal)


def patch_time_embedding(module):
    layer = getattr(module, 'TimeEmbedding', None)
    if layer is None or getattr(layer, _MARKER, False):
        return False
    try:
        original = layer.__init__
        forward = layer.forward
        matches = (
            tuple(inspect.signature(original).parameters) == ('self', 'dim', 'theta')
            and inspect.signature(original).parameters['theta'].default == 10000.0
            and tuple(inspect.signature(forward).parameters) == ('self', 't')
            and all(hashlib.sha256(inspect.getsource(obj).encode()).hexdigest() == expected
                    for obj, expected in ((module, MODULE_SOURCE_SHA256),
                                          (original, INIT_SOURCE_SHA256),
                                          (forward, FORWARD_SOURCE_SHA256))))
        torch = module.torch
    except (AttributeError, OSError, TypeError, ValueError) as error:
        raise RuntimeError('vLLM TimeEmbedding source/signature changed') from error
    if not matches:
        raise RuntimeError('vLLM TimeEmbedding source/signature changed')

    @wraps(original)
    def init(self, dim, theta=10000.0):
        original(self, dim, theta)
        cache = self.inv_freq
        if (type(self) is layer and type(dim) is int and dim == 3072
                and type(theta) in (int, float) and theta == 10000.0
                and _native_cuda() and isinstance(cache, jt.Var)
                and cache.is_cuda and cache.dtype == torch.float32
                and tuple(cache.shape) == (1536,)):
            # Recompute only this constructor-owned, nonpersistent buffer from
            # its own metadata; no reference values, model weights or shared
            # Framework methods are copied or replaced.
            self.register_buffer('inv_freq',
                                 _frequency(torch, self.dim, self.theta, cache.device),
                                 persistent=False)

    set_attr(layer, '__init__', init)
    set_attr(layer, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.models.voxtral_realtime': patch_time_embedding}

"""Model-loader boundaries unavailable in eager Jittor execution."""

from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr



_STAGE_METHOD_SHA256 = {
    '__init__': '5b57e610c2cae81beb6f80d1bf9cae4cb7c1880d5638f07586107bed1dacfc41',
    '__getattr__': '6fae1ea96f0376ec37101798d03bf40bb26b931b2c4051137a1a69f2e51fba06',
    '__call__': '882d79a09b856fe39edf77800d65c10c0483386c741b50a5b663283351f3ef1a',
    'extra_repr': '0fee467c50467c8fb5842beef292b704cba040de3efce1eb76e58734f5482abf',
}
_STAGE_MARKER = '_jittor_stage_metadata_delegate'


class _StageMetadata:
    """Strongly own a skipped template without exposing a Module child."""

    __slots__ = ('module',)

    def __init__(self, module):
        self.module = module


def patch_stage_missing_layer(module):
    """Adapt only the pinned vLLM metadata placeholder, never Module traversal.

    Torch bypasses child registration by writing the delegate into __dict__.
    Jittor discovers children from __dict__ itself. Hide only that delegate in
    a plain owner while preserving its identity and strong lifetime. Replace
    the vLLM class binding, so rollback also leaves existing objects usable.
    """
    if getattr(module, _STAGE_MARKER, False):
        return False
    original = module.StageMissingLayer
    if not issubclass(original, jt.Module):
        return False
    if (original.__module__ != module.__name__
            or tuple(inspect.signature(original.__init__).parameters)
            != ('self', 'stage_name', 'module')
            or any(hashlib.sha256(inspect.getsource(getattr(original, name)).encode())
                   .hexdigest() != digest
                   for name, digest in _STAGE_METHOD_SHA256.items())):
        raise RuntimeError('vLLM StageMissingLayer source/signature changed')

    class StageMissingLayer(original):
        @wraps(original.__init__)
        def __init__(self, *args, **kwargs):
            original.__init__(self, *args, **kwargs)
            self.__dict__['_vllm_stage_metadata'] = _StageMetadata(
                self.__dict__.pop('module'))

        @property
        def module(self):
            return self.__dict__['_vllm_stage_metadata'].module

        def __getattr__(self, name):
            return getattr(self.__dict__['_vllm_stage_metadata'].module, name)

    StageMissingLayer.__module__ = original.__module__
    StageMissingLayer.__qualname__ = original.__qualname__
    set_attr(module, 'StageMissingLayer', StageMissingLayer)
    set_attr(module, _STAGE_MARKER, True)
    return True


def skip_layerwise_reload_metadata(module):
    """Skip meta-device reload bookkeeping; eager loading owns real tensors.

    vLLM's layerwise reloader captures every parameter through ``.to('meta')``.
    Jittor has no meta storage, and eager model loading never invokes the
    deferred reloader. Leaving the call as an explicit no-op avoids pretending
    that a meta tensor or zero-copy restoration exists.
    """

    if getattr(module, "_jittor_eager_reload_metadata", False):
        return False

    def record_metadata_for_reloading(model):
        del model
        return None

    set_attr(module, "record_metadata_for_reloading", record_metadata_for_reloading)
    set_attr(module, "_jittor_eager_reload_metadata", True)
    return True


PATCHES = {
    "vllm.model_executor.models.utils": patch_stage_missing_layer,
    "vllm.model_executor.model_loader.utils": skip_layerwise_reload_metadata,
}

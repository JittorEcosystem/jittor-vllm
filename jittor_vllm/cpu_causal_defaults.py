"""Source-bound CPU defaults before EngineArgs resolves optional settings."""
from functools import wraps
import inspect
import sys
from types import CodeType
from jittor.compat.transaction import owned_runtime_hook, set_attr
from . import cpu_generation as api

_TARGET = '_set_default_chunked_prefill_and_prefix_caching_args'
_MARKER = '_jittor_cpu_causal_defaults'
_SOURCE = '950cb3b650c081d6d36d43d73e3ecd669b44eabd4fe8395b92e399c7a89b8011'


@owned_runtime_hook('vllm.cpu_causal.defaults')
def install():
    api.frontend()
    from vllm.engine import arg_utils as module
    path = api.guard_module(module, _SOURCE)
    registered = getattr(module, _MARKER, None)
    if registered is not None:
        if getattr(module.EngineArgs, _TARGET) is not registered:
            raise RuntimeError('CPU causal argument-default owner changed')
        return False
    top = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    cls = next(x for x in top.co_consts if isinstance(x, CodeType) and x.co_name == 'EngineArgs')
    expected = next(x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == _TARGET)
    original = getattr(module.EngineArgs, _TARGET)
    if original.__code__ != expected or original.__globals__ is not vars(module):
        raise RuntimeError('Original EngineArgs defaults callable changed')

    @wraps(original)
    def defaults(self, model_config):
        if not api.selected():return original(self, model_config)
        api.frontend()
        from vllm.config import CompilationMode, CUDAGraphMode
        c = self.compilation_config
        if (c.mode not in (None, CompilationMode.NONE)
                or c.cudagraph_mode not in (None, CUDAGraphMode.NONE)
                or c.cudagraph_capture_sizes or self.cudagraph_capture_sizes
                or self.max_cudagraph_capture_size):
            raise ValueError('CPU causal profile does not support requested compilation or capture')
        for name in ('async_scheduling', 'enable_chunked_prefill', 'enable_prefix_caching'):
            value = getattr(self, name)
            if value not in (None, False):
                raise ValueError('CPU causal profile does not support requested ' + name)
            if value is None:setattr(self, name, False)
        # CPU eager execution is a backend default, not a fabricated GPU graph.
        # Explicit non-NONE compilation/capture requests have been rejected.
        self.enforce_eager = model_config.enforce_eager = True
        if self.max_num_seqs is None:self.max_num_seqs = 2
        if self.max_num_batched_tokens is None:
            self.max_num_batched_tokens = max(model_config.max_model_len, self.max_num_seqs)
        return original(self, model_config)

    set_attr(module.EngineArgs, _TARGET, defaults)
    set_attr(module, _MARKER, defaults)
    return True

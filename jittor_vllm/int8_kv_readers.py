"""Complete old readers before the pinned INT8 KV cache's external writes."""
from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_MODULE_SHA256 = '6cac51475b8c656992a21b2d150acd3a16a95a7ab7d49aab151a3ef13c24b80d'
_FUNCTION_SHA256 = '4c2fb4efc739e0184d3f6f6c4dde34440d9317490fe402bc309035528a345842'
_NAME = 'triton_reshape_and_cache_flash_per_token_head_quant'
_MARKER = '_jittor_int8_kv_old_readers'
_TENSORS = ('key', 'value', 'key_cache', 'value_cache',
            'k_scale_cache', 'v_scale_cache', 'slot_mapping')


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'



def _valid_empty_batch(arguments):
    """Native zero-grid no-op, only within the verified small-head INT8 domain."""
    key, value, kc, vc, ks, vs, slots = (arguments[name] for name in _TENSORS)
    shapes = [tuple(int(n) for n in getattr(t, 'shape', ()))
              for t in (key, value, kc, vc, ks, vs, slots)]
    k, v, ck, cv, sk, sv, si = shapes
    if (len(k) != 3 or k[0] != 0 or len(v) != 3 or v[:2] != k[:2]
            or not 1 <= k[1] <= 8 or not 1 <= k[2] <= 64 or not 1 <= v[2] <= 64
            or len(ck) != 4 or len(cv) != 4 or cv[:3] != ck[:3]
            or ck[0] < 1 or ck[1] < 1 or ck[2:] != k[1:]
            or cv[2:] != v[1:] or sk != ck[:3] or sv != cv[:3]
            or si != (0,)):
        return False
    dtype = lambda t: str(t.dtype).removeprefix('torch.')
    return (dtype(key) in ('float16', 'bfloat16', 'float32')
            and dtype(value) == dtype(key)
            and dtype(ks) == dtype(vs) == 'float32'
            and dtype(slots) == 'int64'
            and all(t.device == key.device for t in (value, kc, vc, ks, vs, slots)))


def patch_int8_kv_readers(module):
    original = getattr(module, _NAME)
    if getattr(original, _MARKER, None) is original:
        return False
    signature = inspect.signature(original)
    expected = inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          annotation=module.torch.Tensor)
        for name in _TENSORS
    ] + [inspect.Parameter('kv_quant_mode', inspect.Parameter.POSITIONAL_OR_KEYWORD,
                           annotation=module.KVQuantMode)])
    if (signature != expected
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
            != _FUNCTION_SHA256
            or hashlib.sha256(inspect.getsource(module).encode()).hexdigest()
            != _MODULE_SHA256):
        raise RuntimeError('vLLM per-token-head KV source/signature changed')

    @wraps(original)
    def cache(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        if (_native_cuda()
                and bound['kv_quant_mode'] == module.KVQuantMode.INT8_PER_TOKEN_HEAD
                and all(isinstance(bound[name], jt.Var) and bound[name].is_cuda
                        for name in _TENSORS)
                and bound['key_cache'].dtype == module.torch.int8
                and bound['value_cache'].dtype == module.torch.int8):
            # Original Triton stores are external to the lazy reader graph.
            # Finish old clones/consumers before the original four cache writes.
            jt.sync_all(True)
            # Native Triton's driver omits a launch for grid size zero. The
            # public Jittor bridge currently submits that invalid CUDA grid.
            # Preserve the same no-op only after validating the empty layout;
            # malformed shapes/dtypes still go to the original dispatcher.
            if _valid_empty_batch(bound):
                return None
        return original(*args, **kwargs)

    # The marker belongs to this exact wrapper, not the upstream module.
    setattr(cache, _MARKER, cache)
    set_attr(module, _NAME, cache)
    return True


PATCHES = {
    'vllm.v1.attention.ops.triton_reshape_and_cache_flash': patch_int8_kv_readers,
}

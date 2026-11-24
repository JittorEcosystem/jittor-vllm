"""Avoid the ROCm-only capability import in the pinned CUDA dispatcher.

The upstream dispatcher and kernels remain authoritative. The CUDA function
is derived from its verified AST by replacing only the ROCm import and probe;
non-CUDA calls retain the original function. Derived upstream code retains
vLLM's Apache-2.0 license (Copyright contributors to the vLLM project).
"""
import ast
from functools import wraps
import hashlib
import inspect
import types

import jittor as jt

from jittor.compat.transaction import TransactionConflict, set_attr

_MODULE_SHA256 = '973db848a790b2e8d99e728b2fc4f44b501bbe58c62747244ddff04cfcf11a85'
_FUNCTION_SHA256 = 'be2a29a56278cf6db1dcf07213574df9c7b4e0b93398ae5a894cfa0f36855345'
_NAME = 'chunked_prefill_paged_decode'
_MARKER = '_jittor_cuda_prefix_platform_dispatch'
_PARAMETERS = (
    'query', 'key', 'value', 'output', 'kv_cache_dtype', 'key_cache',
    'value_cache', 'block_table', 'query_start_loc', 'seq_lens',
    'max_seq_len', 'max_query_len', 'k_scale', 'v_scale', 'alibi_slopes',
    'sliding_window', 'sm_scale', 'output_scale', 'sinks',
    'is_block_table_ptr', 'causal',
)
_PROBE = '''from vllm.platforms.rocm import use_rocm_custom_paged_attention
use_custom = use_rocm_custom_paged_attention(
    query.dtype, head_size, block_size, num_queries_per_kv, max_seq_len,
    sliding_window, kv_cache_dtype, alibi_slopes, sinks,
)
'''


def _cuda_function(original, source):
    tree = ast.parse(source)
    function = tree.body[0]
    expected = [ast.dump(node) for node in ast.parse(_PROBE).body]
    matches = [i for i in range(len(function.body) - 1)
               if [ast.dump(node) for node in function.body[i:i + 2]] == expected]
    if len(tree.body) != 1 or len(matches) != 1 or function.decorator_list:
        raise RuntimeError('vLLM prefix platform probe structure changed')
    index = matches[0]
    replacement = ast.parse('use_custom = False').body[0]
    ast.copy_location(replacement, function.body[index])
    function.body[index:index + 2] = [replacement]
    ast.fix_missing_locations(tree)
    # Compile but do not execute a module body or evaluate defaults again.
    # An explicit derived filename avoids attributing modified code to upstream.
    module_code = compile(tree, '<jittor-vllm CUDA prefix dispatch>', 'exec')
    code, = [item for item in module_code.co_consts
             if isinstance(item, types.CodeType) and item.co_name == _NAME]
    result = types.FunctionType(code, original.__globals__, original.__name__,
                                original.__defaults__, original.__closure__)
    result.__kwdefaults__ = original.__kwdefaults__
    result.__annotations__ = original.__annotations__
    result.__doc__ = original.__doc__
    result.__module__ = original.__module__
    result.__qualname__ = original.__qualname__
    return result


def patch_prefix_platform(module):
    original = getattr(module, _NAME)
    installed = getattr(module, _MARKER, None)
    if installed is not None:
        if installed is not original:
            raise TransactionConflict('vLLM CUDA prefix dispatcher replaced externally')
        return False
    source = inspect.getsource(original)
    signature = inspect.signature(original)
    if (hashlib.sha256(inspect.getsource(module).encode()).hexdigest() != _MODULE_SHA256
            or hashlib.sha256(source.encode()).hexdigest() != _FUNCTION_SHA256
            or tuple(signature.parameters) != _PARAMETERS
            or any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                   for p in signature.parameters.values())
            or original.__defaults__ != (None, None, None, None, None, False, True)
            or original.__kwdefaults__ is not None or original.__closure__ is not None
            or original.__globals__ is not vars(module)):
        raise RuntimeError('vLLM prefix dispatcher source/signature changed')
    cuda = _cuda_function(original, source)

    @wraps(original)
    def dispatch(*args, **kwargs):
        if module.current_platform.is_cuda():
            signature.bind(*args, **kwargs)
            # The original Triton kernels write caller-owned storage externally.
            # Complete pending readers (including lazy clones) before that write.
            jt.sync_all(True)
            return cuda(*args, **kwargs)
        return original(*args, **kwargs)

    set_attr(module, _NAME, dispatch)
    set_attr(module, _MARKER, dispatch)
    return True


PATCHES = {
    'vllm.v1.attention.ops.chunked_prefill_paged_decode': patch_prefix_platform,
}

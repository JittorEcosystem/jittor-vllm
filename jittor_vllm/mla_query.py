"""CUDA binding for vLLM's private 512+64 MLA query concatenation."""
from importlib import import_module

import jittor as jt


from ._guards import dtype_name, native_cuda, require_native_cuda_tensors


def _native_cuda():
    return native_cuda(jt)


def concat_mla_q(ql_nope, q_pe, q_out):
    tensors = (ql_nope, q_pe, q_out)
    require_native_cuda_tensors(tensors, 'concat_mla_q requires native CUDA tensors',

        'concat_mla_q tensors must use the same CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt)
    dtype = dtype_name(ql_nope)
    if dtype not in ('float16', 'bfloat16') or any(
            dtype_name(t) != dtype for t in tensors):
        raise NotImplementedError('concat_mla_q requires matching FP16/BF16 tensors')
    if any(len(t.shape) != 3 for t in tensors):
        raise ValueError('concat_mla_q requires three-dimensional tensors')
    tokens, heads, dim = (int(n) for n in ql_nope.shape)
    # The pinned Native CUDA dispatch actually instantiates only 512+64,
    # despite accepting multiples of 512 in one of its shape checks.
    if dim != 512 or tuple(q_pe.shape) != (tokens, heads, 64):
        raise ValueError('concat_mla_q requires matching 512+64 input rows')
    if q_out.shape[0] != tokens or q_out.shape[1] < heads or q_out.shape[2] != 576:
        raise ValueError('concat_mla_q output must have matching tokens and at least the input heads')
    for t in tensors:
        n, h, d = (int(x) for x in t.shape)
        s0, s1, s2 = t.stride()
        packed_tokens = s1 >= d and s0 >= h * s1
        transposed_tokens = s0 >= d and s1 >= n * s0
        if s2 != 1 or not (packed_tokens or transposed_tokens):
            raise NotImplementedError('concat_mla_q requires non-overlapping contiguous inner rows')
    if tokens == 0 or heads == 0:
        return None
    # Input/output allocations must not overlap, as for the Native restrict
    # kernel. No concatenated temporary or output rebinding is introduced.
    import_module('jittor_vllm.cuda_concat_mla_q').launch(ql_nope, q_pe, q_out)
    return None

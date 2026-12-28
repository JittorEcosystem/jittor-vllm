"""The vLLM compiled merge-op ABI backed by its existing CUDA Triton kernel.

Ordinary rows use upstream math. Both-empty rows retain Native CUDA's prefix
selection rather than Triton's zero selection. Stores target the original output
allocation; no result-buffer replacement or full-output temporary is introduced.
"""
import inspect
from importlib import import_module

import jittor as jt

from ._guards import core_nn_op, dtype_name, native_cuda, require_native_cuda_tensors, spans_overlap


def _cuda_kernel_available():
    return native_cuda(jt)


def _tensor_span_if_addressable(tensor):
    data_ptr = getattr(tensor, 'data_ptr', None)
    elem_size = getattr(tensor, 'element_size', None)
    numel = getattr(tensor, 'numel', None)
    if not (callable(data_ptr) and callable(elem_size) and callable(numel)):
        return None
    if numel() == 0:
        return (0, 0)
    size = int(elem_size())
    start = int(data_ptr())
    span = 1
    for dim, count in enumerate(tensor.shape):
        if int(count) > 1:
            stride = int(tensor.stride(dim))
            if stride < 0:
                raise NotImplementedError('merge_attn_states does not support negative strides')
            span += (int(count) - 1) * stride
    return (start, start + span * size)


def merge_attn_states(output, output_lse, prefix_output, prefix_lse,
                      suffix_output, suffix_lse,
                      prefill_tokens_with_context=None, output_scale=None):
    if output_scale is not None:
        raise NotImplementedError('Jittor vLLM merge_attn_states does not support FP8 scaling')
    tensors = [output, prefix_output, prefix_lse, suffix_output, suffix_lse]
    if output_lse is not None:
        tensors.append(output_lse)
    require_native_cuda_tensors(tensors, 'Jittor vLLM merge_attn_states requires native CUDA tensors',

        'merge_attn_states tensors must use the same CUDA device', native_cuda_fn=_cuda_kernel_available, jittor_module=jt)
    if (dtype_name(output) not in ('float32', 'float16', 'bfloat16')
            or any(dtype_name(x) != dtype_name(output) for x in (prefix_output, suffix_output))):
        raise NotImplementedError('merge_attn_states requires matching unquantized output dtypes')
    if len(output.shape) != 3 or any(
            tuple(x.shape) != tuple(output.shape) for x in (prefix_output, suffix_output)):
        raise ValueError('merge_attn_states outputs must share [tokens, heads, head_size] shape')
    tokens, heads, _ = output.shape
    for lse in (prefix_lse, suffix_lse, output_lse):
        if lse is not None and (tuple(lse.shape) != (heads, tokens) or dtype_name(lse) != 'float32'):
            raise ValueError('merge_attn_states LSE must be FP32 [heads, tokens]')
    for x in (output, prefix_output, suffix_output):
        if (x.stride(2) != 1 or x.stride(1) < output.shape[2]
                or x.stride(0) != heads * x.stride(1)):
            raise NotImplementedError('merge_attn_states requires packed token/head rows')
    if prefix_output.stride(1) != suffix_output.stride(1):
        raise NotImplementedError('merge_attn_states prefix/suffix head strides must match')
    if prefill_tokens_with_context is not None and type(prefill_tokens_with_context) is not int:
        raise TypeError('prefill_tokens_with_context must be an int or None')
    core_fn = core_nn_op('merge_attn_states', jt)
    if core_fn is not None:
        if output_lse is not None:
            out_span = _tensor_span_if_addressable(output)
            lse_span = _tensor_span_if_addressable(output_lse)
            if out_span is not None and lse_span is not None and spans_overlap(out_span, lse_span):
                raise ValueError('merge_attn_states output and output_lse must not overlap')
            merged_out, merged_lse = core_fn(
                prefix_output, prefix_lse, suffix_output, suffix_lse,
                return_lse=True,
                prefill_tokens_with_context=prefill_tokens_with_context,
            )
            output.copy_(merged_out)
            output_lse.copy_(merged_lse)
        else:
            merged_out = core_fn(
                prefix_output, prefix_lse, suffix_output, suffix_lse,
                return_lse=False,
                prefill_tokens_with_context=prefill_tokens_with_context,
            )
            output.copy_(merged_out)
        return None
    upstream = import_module('jittor_vllm.cuda_merge_attn_states').merge_attn_states
    expected = ('output', 'prefix_output', 'prefix_lse', 'suffix_output',
                'suffix_lse', 'output_lse', 'prefill_tokens_with_context', 'output_scale')
    if tuple(inspect.signature(upstream).parameters) != expected:
        raise RuntimeError('vLLM Triton merge_attn_states signature changed')
    # The external Triton stores bypass Framework's lazy dependency graph.
    # Finish pending readers (including clones) before mutating either caller
    # output allocation; syncing only the kernel inputs does not protect them.
    jt.sync_all(True)
    return upstream(output, prefix_output, prefix_lse, suffix_output, suffix_lse,
                    output_lse=output_lse,
                    prefill_tokens_with_context=prefill_tokens_with_context,
                    output_scale=None)

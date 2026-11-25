"""The vLLM compiled merge-op ABI backed by its existing CUDA Triton kernel.

Ordinary rows use upstream math. Both-empty rows retain Native CUDA's prefix
selection rather than Triton's zero selection. Stores target the original output
allocation; no result-buffer replacement or full-output temporary is introduced.
"""
import inspect
from importlib import import_module

import jittor as jt

def _cuda_kernel_available():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def _dtype(value):
    return str(value.dtype).removeprefix('torch.')


def merge_attn_states(output, output_lse, prefix_output, prefix_lse,
                      suffix_output, suffix_lse,
                      prefill_tokens_with_context=None, output_scale=None):
    if output_scale is not None:
        raise NotImplementedError('Jittor vLLM merge_attn_states does not support FP8 scaling')
    tensors = [output, prefix_output, prefix_lse, suffix_output, suffix_lse]
    if output_lse is not None:
        tensors.append(output_lse)
    if not _cuda_kernel_available() or any(
            not isinstance(x, jt.Var) or not x.is_cuda for x in tensors):
        raise NotImplementedError('Jittor vLLM merge_attn_states requires native CUDA tensors')
    if any(x.device != output.device for x in tensors):
        raise ValueError('merge_attn_states tensors must use the same CUDA device')
    if (_dtype(output) not in ('float32', 'float16', 'bfloat16')
            or any(_dtype(x) != _dtype(output) for x in (prefix_output, suffix_output))):
        raise NotImplementedError('merge_attn_states requires matching unquantized output dtypes')
    if len(output.shape) != 3 or any(
            tuple(x.shape) != tuple(output.shape) for x in (prefix_output, suffix_output)):
        raise ValueError('merge_attn_states outputs must share [tokens, heads, head_size] shape')
    tokens, heads, _ = output.shape
    for lse in (prefix_lse, suffix_lse, output_lse):
        if lse is not None and (tuple(lse.shape) != (heads, tokens) or _dtype(lse) != 'float32'):
            raise ValueError('merge_attn_states LSE must be FP32 [heads, tokens]')
    for x in (output, prefix_output, suffix_output):
        if (x.stride(2) != 1 or x.stride(1) < output.shape[2]
                or x.stride(0) != heads * x.stride(1)):
            raise NotImplementedError('merge_attn_states requires packed token/head rows')
    if prefix_output.stride(1) != suffix_output.stride(1):
        raise NotImplementedError('merge_attn_states prefix/suffix head strides must match')
    if prefill_tokens_with_context is not None and type(prefill_tokens_with_context) is not int:
        raise TypeError('prefill_tokens_with_context must be an int or None')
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

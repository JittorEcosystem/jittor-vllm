"""Pinned vLLM sigmoid router ABI, without general Tensor API mutation."""
import math
from importlib import import_module

import jittor as jt

SCHEMA = ('topk_sigmoid(Tensor! topk_weights, Tensor! topk_indices, '
          'Tensor! token_expert_indices, Tensor gating_output, '
          'bool renormalize, Tensor? bias, float routed_scaling_factor, '
          'Tensor? is_padding) -> ()')


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def topk_sigmoid(topk_weights, topk_indices, token_expert_indices,
                 gating_output, renormalize, bias, routed_scaling_factor, is_padding):
    """Write caller-owned outputs using pinned Native sigmoid semantics."""
    if type(routed_scaling_factor) not in (int, float):
        raise TypeError('topk_sigmoid routed scaling factor must be numeric')
    if not math.isfinite(routed_scaling_factor) or abs(routed_scaling_factor) > 3.4028234663852886e38:
        raise NotImplementedError('topk_sigmoid requires finite FP32 routed scaling factor')
    outputs = (topk_weights, topk_indices, token_expert_indices)
    tensors = outputs + (gating_output,)
    if bias is not None:
        tensors += (bias,)
    if is_padding is not None:
        tensors += (is_padding,)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('topk_sigmoid requires native CUDA tensors')
    if any(t.device != gating_output.device for t in tensors):
        raise ValueError('topk_sigmoid tensors must share a CUDA device')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('topk_sigmoid requires contiguous tensors')
    dtype = lambda t: str(t.dtype).removeprefix('torch.')
    if dtype(gating_output) not in ('float32', 'float16', 'bfloat16'):
        raise NotImplementedError('topk_sigmoid logits require FP32/FP16/BF16')
    if dtype(topk_weights) != 'float32' or dtype(token_expert_indices) != 'int32':
        raise ValueError('topk_sigmoid weights/source rows require FP32/int32')
    if dtype(topk_indices) not in ('int32', 'int64'):
        raise NotImplementedError('topk_sigmoid expert IDs require int32/int64')
    if len(gating_output.shape) != 2 or len(topk_weights.shape) != 2:
        raise ValueError('topk_sigmoid logits and outputs must be matrices')
    rows, experts = (int(n) for n in gating_output.shape)
    k = int(topk_weights.shape[1])
    if not 1 <= experts <= 1024 or not 1 <= k <= min(experts, 32):
        raise NotImplementedError('topk_sigmoid supports 1..1024 experts and TopK up to 32')
    if (any(tuple(t.shape) != (rows, k) for t in outputs)
            or rows * max(k, experts) > 2147483647):
        raise ValueError('topk_sigmoid output shape or int32 capacity differs from Native ABI')
    if bias is not None and (dtype(bias) != 'float32' or tuple(bias.shape) != (experts,)):
        raise ValueError('topk_sigmoid bias must be an FP32 expert vector')
    if is_padding is not None and (dtype(is_padding) != 'bool' or tuple(is_padding.shape) != (rows,)):
        raise ValueError('topk_sigmoid padding must be a bool row vector')
    if type(renormalize) is not bool:
        raise TypeError('topk_sigmoid renormalize must be bool')
    regions = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors]
    for i in range(3):
        lo, hi = regions[i]
        if any(i != j and lo < hi and a < b and lo < b and a < hi
               for j, (a, b) in enumerate(regions)):
            raise ValueError('topk_sigmoid outputs must not overlap inputs or other outputs')
    if bias is not None:
        torch = import_module('torch')
        if not bool(torch.isfinite(bias).all().item()):
            raise NotImplementedError('topk_sigmoid requires finite correction bias')
    if rows:
        import_module('jittor_vllm.cuda_topk_sigmoid').launch(
            *outputs, gating_output, renormalize, bias, float(routed_scaling_factor), is_padding)
    return None

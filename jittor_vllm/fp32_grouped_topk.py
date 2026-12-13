"""CUDA binding for the pinned single-group and small grouped MoE routers."""
import math
from importlib import import_module

import jittor as jt

SCHEMA = ('grouped_topk(Tensor scores, int n_group, int topk_group, int topk, '
          'bool renormalize, float routed_scaling_factor, Tensor bias, '
          'int scoring_func) -> (Tensor, Tensor)')
_FLOAT_MAX = 3.4028234663852886e38


def _native_cuda():
    capability = jt.capability.accelerator('cuda')
    return capability.enabled and capability.evidence.get('build_backend') == 'cuda'


def grouped_topk(scores, n_group, topk_group, topk, renormalize,
                 routed_scaling_factor, bias, scoring_func):
    """Return fresh FP32 weights/int32 IDs; bias only changes selection.

    SF0 receives probabilities, not logits: the pinned Python caller already
    applies softmax in the input dtype. The finite bounded domain prevents
    overflow in the Native small-kernel selection and normalization arithmetic.
    Single-group routing promotes input and bias independently to FP32 in
    the kernel. Small multigroup routing requires both inputs in FP32.
    """
    if any(type(v) is not int for v in (n_group, topk_group, topk, scoring_func)):
        raise TypeError('grouped_topk group/topk/scoring metadata must be integers')
    if type(renormalize) is not bool:
        raise TypeError('grouped_topk renormalize must be bool')
    if type(routed_scaling_factor) not in (int, float):
        raise TypeError('grouped_topk scaling factor must be numeric')
    if not math.isfinite(routed_scaling_factor) or abs(routed_scaling_factor) > _FLOAT_MAX / 8:
        raise NotImplementedError('grouped_topk requires finite scaling with abs <= FP32max/8')
    if scoring_func not in (0, 1):
        raise ValueError('grouped_topk scoring_func must be 0 (probability) or 1 (sigmoid)')
    tensors = (scores, bias)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('grouped_topk requires native CUDA tensors')
    if scores.device != bias.device:
        raise ValueError('grouped_topk tensors must share a CUDA device')
    if any(getattr(t, 'requires_grad', False) for t in tensors):
        raise NotImplementedError('grouped_topk is inference only')
    single = n_group == 1 and topk_group == 1
    allowed = ('float32', 'float16', 'bfloat16') if single else ('float32',)
    if any(str(t.dtype).removeprefix('torch.') not in allowed for t in tensors):
        raise NotImplementedError(f'grouped_topk requires scores and bias in {allowed}')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('grouped_topk requires contiguous tensors')
    if len(scores.shape) != 2:
        raise ValueError('grouped_topk scores must be [tokens,experts]')
    rows, experts = (int(n) for n in scores.shape)
    if tuple(bias.shape) != (experts,):
        raise ValueError('grouped_topk bias must be an expert vector')
    if single:
        if not 1 <= experts <= 1024 or not 1 <= topk <= min(experts, 16):
            raise NotImplementedError('single-group routing requires 1..1024 experts and topk 1..min(16,experts)')
    elif (n_group, experts) not in ((8, 16), (4, 32), (8, 64)):
        raise NotImplementedError('grouped_topk supports (groups,experts)=(8,16), (4,32) or (8,64)')
    elif not 1 <= topk_group <= min(n_group, 4) or not 1 <= topk <= min(8, topk_group * (experts // n_group)):
        raise NotImplementedError('grouped_topk requires topk_group 1..4 and topk 1..min(8,selected capacity)')
    if rows * experts > 2147483647:
        raise ValueError('grouped_topk exceeds int32 indexing capacity')
    torch = import_module('torch')
    # Validate without allocating/writing result buffers. No activation or
    # conversion of the actual input is reused as a substitute routing input.
    if not bool(torch.isfinite(bias).all().item()) or not bool((bias.float().abs() <= _FLOAT_MAX / 4).all().item()):
        raise NotImplementedError('grouped_topk requires finite bias with abs <= FP32max/4')
    if rows:
        if not bool(torch.isfinite(scores).all().item()):
            raise NotImplementedError('grouped_topk requires finite scores')
        if scoring_func == 0 and not bool(((scores >= 0) & (scores <= 1)).all().item()):
            raise NotImplementedError('grouped_topk probability scores must be in [0,1]')
    weights = torch.empty((rows, topk), dtype=torch.float32, device=scores.device)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    if rows:
        import_module('jittor_vllm.cuda_fp32_grouped_topk').launch(
            scores, bias, weights, indices, n_group, topk_group, topk, renormalize,
            float(routed_scaling_factor), scoring_func)
    return weights, indices

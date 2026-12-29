"""Pinned vLLM sigmoid router ABI, without general Tensor API mutation."""
import math
from importlib import import_module

import jittor as jt

SCHEMA = ('topk_sigmoid(Tensor! topk_weights, Tensor! topk_indices, '
          'Tensor! token_expert_indices, Tensor gating_output, '
          'bool renormalize, Tensor? bias, float routed_scaling_factor, '
          'Tensor? is_padding) -> ()')


from ._guards import check_disjoint_outputs, dtype_name, native_cuda, require_native_cuda_tensors


def _native_cuda():
    return native_cuda(jt)


def validate_topk_router(
    op_name,
    topk_weights,
    topk_indices,
    token_expert_indices,
    gating_output,
    renormalize,
    bias,
    is_padding,
    *,
    native_cuda_fn,
    jittor_module,
    import_module_fn=import_module,
):
    """Validate shared vLLM MoE TopK router ABI and return ``rows``."""
    outputs = (topk_weights, topk_indices, token_expert_indices)
    tensors = outputs + (gating_output,)
    if bias is not None:
        tensors += (bias,)
    if is_padding is not None:
        tensors += (is_padding,)
    require_native_cuda_tensors(
        tensors,
        f'{op_name} requires native CUDA tensors',
        f'{op_name} tensors must share a CUDA device',
        native_cuda_fn=native_cuda_fn,
        jittor_module=jittor_module,
        reference=gating_output,
    )
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError(f'{op_name} requires contiguous tensors')
    if dtype_name(gating_output) not in ('float32', 'float16', 'bfloat16'):
        raise NotImplementedError(f'{op_name} logits require FP32/FP16/BF16')
    if dtype_name(topk_weights) != 'float32' or dtype_name(token_expert_indices) != 'int32':
        raise ValueError(f'{op_name} weights/source rows require FP32/int32')
    if dtype_name(topk_indices) not in ('int32', 'int64'):
        raise NotImplementedError(f'{op_name} expert IDs require int32/int64')
    if len(gating_output.shape) != 2 or len(topk_weights.shape) != 2:
        raise ValueError(f'{op_name} logits and outputs must be matrices')
    rows, experts = (int(n) for n in gating_output.shape)
    k = int(topk_weights.shape[1])
    if not 1 <= experts <= 1024 or not 1 <= k <= min(experts, 32):
        raise NotImplementedError(f'{op_name} supports 1..1024 experts and TopK up to 32')
    if (any(tuple(t.shape) != (rows, k) for t in outputs)
            or rows * max(k, experts) > 2147483647):
        raise ValueError(f'{op_name} output shape or int32 capacity differs from Native ABI')
    if bias is not None and (dtype_name(bias) != 'float32' or tuple(bias.shape) != (experts,)):
        raise ValueError(f'{op_name} bias must be an FP32 expert vector')
    if is_padding is not None and (dtype_name(is_padding) != 'bool' or tuple(is_padding.shape) != (rows,)):
        raise ValueError(f'{op_name} padding must be a bool row vector')
    if type(renormalize) is not bool:
        raise TypeError(f'{op_name} renormalize must be bool')
    check_disjoint_outputs(
        outputs,
        tensors[3:],
        f'{op_name} outputs must not overlap inputs or other outputs',
    )
    if bias is not None:
        torch = import_module_fn('torch')
        if not bool(torch.isfinite(bias).all().item()):
            raise NotImplementedError(f'{op_name} requires finite correction bias')
    return rows


def topk_sigmoid(topk_weights, topk_indices, token_expert_indices,
                 gating_output, renormalize, bias, routed_scaling_factor, is_padding):
    """Write caller-owned outputs using pinned Native sigmoid semantics."""
    if type(routed_scaling_factor) not in (int, float):
        raise TypeError('topk_sigmoid routed scaling factor must be numeric')
    if not math.isfinite(routed_scaling_factor) or abs(routed_scaling_factor) > 3.4028234663852886e38:
        raise NotImplementedError('topk_sigmoid requires finite FP32 routed scaling factor')
    rows = validate_topk_router(
        'topk_sigmoid',
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize,
        bias,
        is_padding,
        native_cuda_fn=_native_cuda,
        jittor_module=jt,
        import_module_fn=import_module,
    )
    if rows:
        import_module('jittor_vllm.cuda_topk_sigmoid').launch(
            topk_weights, topk_indices, token_expert_indices,
            gating_output, renormalize, bias, float(routed_scaling_factor), is_padding)
    return None

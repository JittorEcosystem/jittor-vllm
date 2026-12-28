"""Pinned MoE ReLU2 inference boundary, without a global square(out=) patch."""
from functools import wraps
from importlib import import_module
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

from ._guards import (
    dtype_name as _dtype,
    native_cuda,
    partially_overlaps,
    require_source_contract,
)

_SOURCE = 'f443c721b9b79cf61ab1e953ed76582339edbd3fde8ef8b2b4e53efc87347ade'
_MARKER = '_jittor_moe_relu2'


def _native_cuda():
    return native_cuda(jt)


def relu2(output, input):
    if any(not isinstance(t, jt.Var) or not t.is_cuda for t in (input, output)):
        raise NotImplementedError('MoE ReLU2 requires native CUDA tensors')
    if _dtype(input) not in ('float32', 'float16', 'bfloat16') or _dtype(output) != _dtype(input):
        raise NotImplementedError('MoE ReLU2 requires matching FP32/FP16/BF16 tensors')
    if input.device != output.device:
        raise ValueError('MoE ReLU2 tensors must share a CUDA device')
    if (len(input.shape) != 2 or tuple(input.shape) != tuple(output.shape)
            or not input.is_contiguous() or not output.is_contiguous()):
        raise ValueError('MoE ReLU2 requires matching contiguous matrices')
    if input.numel():
        if partially_overlaps(input, output):
            raise ValueError('MoE ReLU2 forbids partial input/output overlap')
        jt.sync_all(True)  # Preserve pending readers before both external writes.
        import_module('jittor_vllm.cuda_moe_relu2').launch(
            input, output, input.data_ptr() == output.data_ptr()
        )
    return output


def patch_activation(module):
    if getattr(module, _MARKER, False):
        return False
    original = module.apply_moe_activation
    require_source_contract(
        original,
        ('activation', 'output', 'input', 'activation_config', 'topk_ids', 'expert_map', 'valid_rows'),
        _SOURCE,
        'vLLM MoE activation',
    )

    @wraps(original)
    def apply(activation, output, input, *, activation_config=None, topk_ids=None,
              expert_map=None, valid_rows=None):
        if _native_cuda() and activation == module.MoEActivation.RELU2_NO_MUL:
            return relu2(output, input)
        return original(activation, output, input, activation_config=activation_config,
                        topk_ids=topk_ids, expert_map=expert_map, valid_rows=valid_rows)

    set_attr(module, 'apply_moe_activation', apply)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.layers.fused_moe.activation': patch_activation}

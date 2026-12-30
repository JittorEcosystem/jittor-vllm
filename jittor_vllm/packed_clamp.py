"""Bounded CUDA implementation of the pinned packed SwiGLU clamp ABI."""
from importlib import import_module
import math
import struct

import jittor as jt

from ._guards import check_disjoint_outputs, core_nn_op, dtype_name, require_native_cuda_tensors

SCHEMA = ('silu_and_mul_with_clamp(Tensor! result, Tensor input, float limit, '
          'float alpha=1.0, float beta=0.0) -> ()')


def silu_and_mul_with_clamp_meta(result, input, limit, alpha=1., beta=0.):
    """The output-buffer ABI preserves metadata and returns no tensors."""
    return None


def _fp32(value, name, positive=False):
    try:
        value = struct.unpack('f', struct.pack('f', float(value)))[0]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('packed clamp %s must be a finite FP32 scalar' % name) from error
    if not math.isfinite(value) or (positive and value <= 0.):
        raise ValueError('packed clamp %s must be finite%s' %
                         (name, ' and positive' if positive else ''))
    return value


def silu_and_mul_with_clamp(result, input, limit, alpha=1., beta=0.):
    require_native_cuda_tensors(
        (result, input),
        jittor_module=jt,
        cuda_message='packed clamp requires native CUDA tensors',
        device_message='packed clamp tensors must share a CUDA device',
    )
    dtype = dtype_name(input)
    if dtype not in ('float32', 'float16', 'bfloat16') or dtype_name(result) != dtype:
        raise NotImplementedError('packed clamp requires matching FP32/FP16/BF16')
    if (len(input.shape) < 1 or int(input.shape[-1]) <= 0
            or int(input.shape[-1]) % 2
            or tuple(result.shape) != tuple(input.shape[:-1]) + (int(input.shape[-1]) // 2,)):
        raise ValueError('packed clamp requires [..., 2*d] input and [..., d] result')
    if not input.is_contiguous() or not result.is_contiguous():
        raise NotImplementedError('packed clamp requires contiguous input/result')
    limit, alpha, beta = _fp32(limit, 'limit', True), _fp32(alpha, 'alpha', True), _fp32(beta, 'beta')
    # Native scalar and vector kernels differ in rounding the clamped up
    # operand. An exactly representable limit makes both paths agree, without
    # guessing the extension's compile-time CUDA version or vector width.
    if dtype == 'float16':
        try:
            exact = struct.unpack('e', struct.pack('e', limit))[0] == limit
        except OverflowError:
            exact = False
    else:
        exact = dtype == 'float32' or struct.unpack('I', struct.pack('f', limit))[0] & 0xffff == 0
    if not exact:
        raise NotImplementedError('packed clamp limit must be exactly representable in input dtype')
    if not result.numel():
        return None
    check_disjoint_outputs((result,), (input,), 'packed clamp input/result must not overlap')
    core_fn = core_nn_op('silu_and_mul_with_clamp', jt)
    if core_fn is not None:
        result.copy_(core_fn(input, limit, alpha=alpha, beta=beta))
        return None
    import_module('jittor_vllm.cuda_packed_clamp').launch(result, input, limit, alpha, beta)
    return None

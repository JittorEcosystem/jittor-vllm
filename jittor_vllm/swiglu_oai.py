"""The pinned interleaved SwiGLU-OAI output-buffer ABI."""
from importlib import import_module
import math

import jittor as jt

from ._guards import check_disjoint_outputs, core_nn_op, dtype_name, require_native_cuda_tensors

SCHEMA = ('swigluoai_and_mul(Tensor! out, Tensor input, '
          'float alpha=1.702, float limit=7.) -> ()')


def swigluoai_and_mul_meta(out, input, alpha=1.702, limit=7.):
    """The caller owns output storage; the ABI returns no new tensors."""
    return None


def swigluoai_and_mul(out, input, alpha=1.702, limit=7.):
    require_native_cuda_tensors(
        (out, input),
        jittor_module=jt,
        cuda_message='swigluoai_and_mul requires native CUDA tensors',
        device_message='swigluoai_and_mul tensors must share a CUDA device',
    )
    dtype = dtype_name(input)
    if dtype not in ('float32', 'float16', 'bfloat16') or dtype_name(out) != dtype:
        raise NotImplementedError('swigluoai_and_mul requires matching FP32/FP16/BF16')
    if (len(input.shape) < 1 or int(input.shape[-1]) <= 0
            or int(input.shape[-1]) % 2
            or tuple(out.shape) != tuple(input.shape[:-1]) + (int(input.shape[-1]) // 2,)):
        raise ValueError('swigluoai_and_mul requires [..., 2*d] input and [..., d] output')
    if not input.is_contiguous() or not out.is_contiguous():
        raise NotImplementedError('swigluoai_and_mul requires contiguous input/output')
    # The accepted scalar scope is finite positive FP32 alpha/limit. Keep
    # unvalidated negative/nonfinite settings out of the compute path.
    for name, value in (('alpha', alpha), ('limit', limit)):
        if not math.isfinite(value) or not 0. < value <= 3.4028234663852886e38:
            raise ValueError('swigluoai_and_mul %s must be finite and positive FP32' % name)
    if not out.numel():
        return None
    check_disjoint_outputs((out,), (input,), 'swigluoai_and_mul input/output must not overlap')
    core_fn = core_nn_op('swiglu_oai', jt)
    if core_fn is not None:
        out.copy_(core_fn(input, alpha=alpha, limit=limit))
        return None
    # External stores must not overtake pending readers of caller output.
    # Complete them after validation; keep the original backing and arithmetic.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_swiglu_oai').launch(out, input, alpha, limit)
    return None

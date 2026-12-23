"""The pinned interleaved SwiGLU-OAI output-buffer ABI."""
from importlib import import_module
import math

import jittor as jt

SCHEMA = ('swigluoai_and_mul(Tensor! out, Tensor input, '
          'float alpha=1.702, float limit=7.) -> ()')


def swigluoai_and_mul_meta(out, input, alpha=1.702, limit=7.):
    """The caller owns output storage; the ABI returns no new tensors."""
    return None


def swigluoai_and_mul(out, input, alpha=1.702, limit=7.):
    capability = jt.capability.accelerator('cuda')
    if (not capability.enabled or capability.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in (out, input))):
        raise NotImplementedError('swigluoai_and_mul requires native CUDA tensors')
    if out.device != input.device:
        raise ValueError('swigluoai_and_mul tensors must share a CUDA device')
    dtype = str(input.dtype).removeprefix('torch.')
    if (dtype not in ('float32', 'float16', 'bfloat16')
            or str(out.dtype).removeprefix('torch.') != dtype):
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
    lo, start = out.data_ptr(), input.data_ptr()
    hi = lo + out.numel() * out.element_size()
    end = start + input.numel() * input.element_size()
    if lo < end and start < hi:
        raise ValueError('swigluoai_and_mul input/output must not overlap')
    # External stores must not overtake pending readers of caller output.
    # Complete them after validation; keep the original backing and arithmetic.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_swiglu_oai').launch(out, input, alpha, limit)
    return None

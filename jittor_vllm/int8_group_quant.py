"""Fixed vLLM INT8 group-quantization ABI using its existing Triton kernel."""
from functools import lru_cache
from importlib import import_module
import hashlib
import inspect
import math

import jittor as jt

SCHEMA = ('per_token_group_quant_int8(Tensor input, Tensor! output_q, Tensor! '
          'output_s, int group_size, float eps, float int8_min, float int8_max) -> ()')
_SOURCE_SHA256 = 'a7335bc51a7736ad304a27df5eb8bdd133dec6c57fb512ab6997d9d73c95be85'


@lru_cache(maxsize=1)
def _upstream_kernel():
    kernel = import_module(
        'vllm.model_executor.layers.quantization.utils.int8_utils')._per_token_group_quant_int8
    if hashlib.sha256(inspect.getsource(kernel.fn).encode()).hexdigest() != _SOURCE_SHA256:
        raise RuntimeError('vLLM INT8 group quantization source changed')
    return kernel


def quantize(input, output_q, output_s, group_size, eps, int8_min, int8_max):
    capability = jt.capability.accelerator('cuda')
    tensors = (input, output_q, output_s)
    if (not capability.enabled or capability.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError('INT8 group quantization requires native CUDA tensors')
    if any(t.device != input.device for t in tensors):
        raise ValueError('INT8 group quantization tensors must share a CUDA device')
    dtype = lambda t: str(t.dtype).removeprefix('torch.')
    if (dtype(input) not in ('float32', 'float16', 'bfloat16')
            or dtype(output_q) != 'int8' or dtype(output_s) != 'float32'):
        raise NotImplementedError('INT8 group quantization requires FP32/FP16/BF16 input, INT8 output and FP32 scales')
    if type(group_size) is not int or group_size not in (64, 128):
        raise NotImplementedError('INT8 group quantization supports group sizes 64 and 128')
    if (len(input.shape) != 2 or any(int(n) <= 0 for n in input.shape)
            or int(input.shape[1]) % group_size
            or tuple(output_q.shape) != tuple(input.shape)
            or tuple(output_s.shape) != (int(input.shape[0]), int(input.shape[1]) // group_size)):
        raise ValueError('INT8 group quantization requires [tokens, hidden] and matching outputs')
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('INT8 group quantization requires row-major contiguous tensors')
    # Keep scale arithmetic finite/normal in FP32, including all-zero groups.
    if (not math.isfinite(eps) or not 127 * 1.1754943508222875e-38 <= eps <= 3.4028234663852886e38
            or int8_min != -128. or int8_max != 127.):
        raise ValueError('INT8 group quantization requires normal positive FP32 epsilon and signed INT8 bounds')
    if input.numel() > 2147483647:
        raise NotImplementedError('INT8 group quantization exceeds the supported indexing range')
    spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors]
    for i, (start, stop) in enumerate(spans):
        if any(start < other_stop and other_start < stop
               for other_start, other_stop in spans[i + 1:]):
            raise ValueError('INT8 group quantization input/outputs must not overlap')
    # Invoke the pinned Triton kernel directly, not the wrapper which selects
    # this ABI on CUDA. Stores target caller buffers; no CPU math or copies.
    groups = input.numel() // group_size
    _upstream_kernel()[(groups,)](
        input, output_q, output_s, group_size, group_size, eps,
        int8_min=-128., int8_max=127., BLOCK=group_size,
        num_warps=1, num_stages=1)
    return None

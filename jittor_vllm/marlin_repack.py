"""CUDA integer-only GPTQ-to-Marlin layout conversion for vLLM 0.29.

Layout reference: vLLM 98dff2a81d747d1dba01a47f939f48c3526d4206,
csrc/libtorch_stable/quantization/marlin/gptq_marlin_repack.cu,
blob cafa212bccb82b729e5513935b131d3daf7109ea (Apache-2.0).
This entry repacks bits; it does not dequantize or run a floating point GEMM.
"""
from importlib import import_module

import jittor as jt

SCHEMA = ('gptq_marlin_repack(Tensor b_q_weight, Tensor perm, SymInt size_k, '
          'SymInt size_n, int num_bits, bool is_a_8bit) -> Tensor')


def repack(b_q_weight, perm, size_k, size_n, num_bits, is_a_8bit=False):
    cap = jt.capability.accelerator('cuda')
    tensors = (b_q_weight, perm)
    if (not cap.enabled or cap.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError('GPTQ Marlin repack requires native CUDA tensors')
    if perm.device != b_q_weight.device:
        raise ValueError('GPTQ Marlin repack tensors must share a CUDA device')
    if any(str(t.dtype).removeprefix('torch.') != 'int32' for t in tensors):
        raise ValueError('GPTQ Marlin repack requires int32 packed weights and permutation')
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError('GPTQ Marlin repack requires contiguous inputs')
    if (any(type(v) is not int for v in (size_k, size_n, num_bits))
            or size_k < 0 or size_n < 0 or size_k % 16 or size_n % 64
            or num_bits not in (4, 8)):
        raise ValueError('GPTQ Marlin repack requires nonnegative K%16=N%64=0 and 4/8 bits')
    factor = 32 // num_bits
    if (len(b_q_weight.shape) != 2
            or tuple(b_q_weight.shape) != (size_k // factor, size_n)
            or len(perm.shape) != 1):
        raise ValueError('GPTQ Marlin repack input shapes do not match K/N/bit width')
    if type(is_a_8bit) is not bool:
        raise ValueError('GPTQ Marlin repack is_a_8bit must be bool')
    if is_a_8bit or int(perm.shape[0]) != 0:
        raise NotImplementedError('GPTQ Marlin repack currently supports non-8-bit activations without act order')
    if size_k > 2**31-1 or size_n > 2**31-1 or size_k * size_n > (2**63-1) // 4:
        raise ValueError('GPTQ Marlin repack dimensions exceed its addressable CUDA domain')
    import torch
    output = torch.empty((size_k // 16, size_n * 16 // factor),
                         dtype=b_q_weight.dtype, device=b_q_weight.device)
    if output.numel():
        import_module('jittor_vllm.cuda_marlin_repack').launch(
            b_q_weight, output, size_k, size_n, num_bits)
    return output

"""Bounded FP32 CUDA implementation of vLLM's Decode TopK private ABI."""
from importlib import import_module

import jittor as jt

SCHEMA = ('top_k_per_row_decode(Tensor logits, int next_n, Tensor seq_lens, '
          'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')
MAX_COLUMNS = 300000
MAX_TOPK = 4096


from ._guards import check_disjoint_outputs, dtype_name, native_cuda, require_native_cuda_tensors


def _native_cuda():
    return native_cuda(jt)


def decode(logits, next_n, seq_lens, indices, numRows, stride0, stride1, topK):
    tensors = (logits, seq_lens, indices)
    require_native_cuda_tensors(tensors, 'DSA decode TopK requires native CUDA tensors',

        'DSA decode TopK tensors must share a CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt)
    if tuple(dtype_name(t) for t in tensors) != ('float32', 'int32', 'int32'):
        raise NotImplementedError('DSA decode TopK requires FP32 logits and int32 metadata/output')
    if (any(type(n) is not int for n in (next_n,numRows,stride0,stride1,topK))
            or next_n <= 0 or numRows < 0 or numRows % next_n or topK <= 0):
        raise ValueError('invalid DSA decode TopK integer dimensions')
    if len(logits.shape) != 2 or logits.shape[0] != numRows:
        raise ValueError('logits must have [numRows,columns] shape')
    cols = int(logits.shape[1])
    if cols > MAX_COLUMNS or topK > MAX_TOPK:
        raise NotImplementedError('DSA decode TopK currently supports <=300000 columns and <=4096 selections')
    if (stride0 != logits.stride(0) or stride1 != logits.stride(1)
            or stride0 < 0 or stride1 <= 0):
        raise ValueError('DSA decode TopK explicit strides must match actual nonnegative tensor strides')
    batch = numRows // next_n
    if (tuple(seq_lens.shape) not in ((batch,), (batch,next_n))
            or not seq_lens.is_contiguous()):
        raise ValueError('lengths must be contiguous [batch] or [batch,next_n]')
    if tuple(indices.shape) != (numRows,topK) or not indices.is_contiguous():
        raise ValueError('indices must be contiguous [numRows,topK]')
    check_disjoint_outputs(
        (indices,), (logits, seq_lens),
        'DSA decode TopK output must not overlap inputs',
        strided=True,
    )
    if not numRows:
        return None
    import_module('jittor_vllm.cuda_dsa_decode_topk').launch(
        logits, seq_lens, indices, next_n, topK)
    return None

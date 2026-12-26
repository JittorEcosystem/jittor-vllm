"""Bounded FP32 CUDA implementation of vLLM's Prefill TopK private ABI."""
from importlib import import_module

import jittor as jt

SCHEMA = ('top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, '
          'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')
MAX_COLUMNS = 32768
MAX_TOPK = 4096


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def prefill(logits, rowStarts, rowEnds, indices, numRows, stride0, stride1, topK):
    tensors = (logits, rowStarts, rowEnds, indices)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('DSA prefill TopK requires native CUDA tensors')
    if any(t.device != logits.device for t in tensors):
        raise ValueError('DSA prefill TopK tensors must share a CUDA device')
    if tuple(str(t.dtype).removeprefix('torch.') for t in tensors) != ('float32','int32','int32','int32'):
        raise NotImplementedError('DSA prefill TopK requires FP32 logits and int32 metadata/output')
    if (any(type(n) is not int for n in (numRows,stride0,stride1,topK))
            or numRows < 0 or topK <= 0):
        raise ValueError('invalid DSA prefill TopK integer dimensions')
    if len(logits.shape) != 2 or logits.shape[0] != numRows:
        raise ValueError('logits must have [numRows,columns] shape')
    cols = int(logits.shape[1])
    if cols > MAX_COLUMNS or topK > MAX_TOPK:
        raise NotImplementedError('DSA prefill TopK currently supports <=32768 columns and <=4096 selections')
    if (stride0 != logits.stride(0) or stride1 != logits.stride(1)
            or stride0 < 0 or stride1 <= 0):
        raise ValueError('DSA prefill TopK explicit strides must match actual nonnegative tensor strides')
    if any(tuple(t.shape) != (numRows,) or not t.is_contiguous()
           for t in (rowStarts, rowEnds)):
        raise ValueError('row bounds must be contiguous [numRows] vectors')
    if tuple(indices.shape) != (numRows,topK) or not indices.is_contiguous():
        raise ValueError('indices must be contiguous [numRows,topK]')
    regions = []
    for t in tensors:
        lo=t.data_ptr()
        span=0 if not t.numel() else 1+sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))
        regions.append((lo,lo+span*t.element_size()))
    lo,hi=regions[3]
    if any(lo<hi and a<b and lo<b and a<hi for a,b in regions[:3]):
        raise ValueError('DSA prefill TopK output must not overlap inputs')
    if not numRows:
        return None
    import_module('jittor_vllm.cuda_dsa_prefill_topk').launch(
        logits, rowStarts, rowEnds, indices, topK)
    return None

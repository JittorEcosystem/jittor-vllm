"""Bounded FP32 CUDA implementation of vLLM's Decode TopK private ABI."""
from importlib import import_module

import jittor as jt

SCHEMA = ('top_k_per_row_decode(Tensor logits, int next_n, Tensor seq_lens, '
          'Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()')
MAX_COLUMNS = 300000
MAX_TOPK = 4096


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def decode(logits, next_n, seq_lens, indices, numRows, stride0, stride1, topK):
    tensors = (logits, seq_lens, indices)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('DSA decode TopK requires native CUDA tensors')
    if any(t.device != logits.device for t in tensors):
        raise ValueError('DSA decode TopK tensors must share a CUDA device')
    if tuple(str(t.dtype).removeprefix('torch.') for t in tensors) != ('float32','int32','int32'):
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
    regions = []
    for t in tensors:
        lo=t.data_ptr()
        span=0 if not t.numel() else 1+sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))
        regions.append((lo,lo+span*t.element_size()))
    lo,hi=regions[2]
    if any(lo<hi and a<b and lo<b and a<hi for a,b in regions[:2]):
        raise ValueError('DSA decode TopK output must not overlap inputs')
    if not numRows:
        return None
    import_module('jittor_vllm.cuda_dsa_decode_topk').launch(
        logits, seq_lens, indices, next_n, topK)
    return None

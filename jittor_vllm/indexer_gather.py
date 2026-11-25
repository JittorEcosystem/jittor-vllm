"""Opaque-byte portion of the pinned vLLM quantized indexer gather ABI."""
from importlib import import_module

import jittor as jt

NAME = 'cp_gather_indexer_k_quant_cache'
SCHEMA = ('cp_gather_indexer_k_quant_cache(Tensor kv_cache, Tensor! dst_k, '
          'Tensor! dst_scale, Tensor block_table, Tensor cu_seq_lens) -> ()')


def gather(kv_cache, dst_k, dst_scale, block_table, cu_seq_lens):
    tensors = (kv_cache, dst_k, dst_scale, block_table, cu_seq_lens)
    cap = jt.capability.accelerator('cuda')
    if (not cap.enabled or cap.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError('Indexer gather requires native CUDA tensors')
    if any(t.device != kv_cache.device for t in tensors):
        raise ValueError('Indexer gather tensors must share a CUDA device')
    dtype = lambda t: str(t.dtype).removeprefix('torch.')
    if any(dtype(t) != 'uint8' for t in tensors[:3]):
        raise NotImplementedError('Indexer gather requires opaque uint8 cache and outputs')
    if (len(kv_cache.shape) != 3 or any(int(n) <= 0 for n in kv_cache.shape)
            or int(kv_cache.shape[2]) != 132
            or len(dst_k.shape) != 2 or int(dst_k.shape[1]) != 128
            or tuple(dst_scale.shape) != (int(dst_k.shape[0]), 4)):
        raise ValueError('Indexer gather requires [blocks,page,132], [capacity,128] and [capacity,4]')
    if (len(block_table.shape) != 2
            or tuple(cu_seq_lens.shape) != (int(block_table.shape[0])+1,)):
        raise ValueError('Indexer gather requires a table and batch+1 cumulative boundaries')
    for t in tensors[3:]:
        if dtype(t) != 'int32' or not t.is_contiguous():
            raise NotImplementedError('Indexer gather metadata must be contiguous int32')
    blocks, page, _ = map(int, kv_cache.shape)
    s0, s1, s2 = map(int, kv_cache.stride())
    if (s2 != 1 or s1 != 132 or s0 < page*132 or s0 % 16
            or not dst_k.is_contiguous() or not dst_scale.is_contiguous()):
        raise NotImplementedError('Indexer gather needs aligned packed blocks and contiguous outputs')
    if kv_cache.data_ptr() % 16 or dst_k.data_ptr() % 16 or dst_scale.data_ptr() % 4:
        raise NotImplementedError('Indexer gather requires Native vector-copy alignment')
    capacity = int(dst_k.shape[0])
    if max(capacity, page, int(block_table.shape[0]), int(block_table.shape[1])) > 2147483647:
        raise ValueError('Indexer gather dimensions must fit the Native int32 ABI')
    def span(t):
        if not t.numel():
            return (0, 0)
        size = sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))+1
        lo = t.data_ptr()
        return lo, lo+size*t.element_size()
    def overlaps(a,b):
        lo,hi = span(a);other,end = span(b)
        return lo < end and other < hi
    if any(overlaps(out,t) for out in (dst_k,dst_scale) for t in (kv_cache,block_table,cu_seq_lens)):
        raise ValueError('Indexer gather outputs must not overlap read inputs')
    if overlaps(dst_k,dst_scale):
        raise ValueError('Indexer gather outputs must not overlap each other or metadata')
    # Native assumes valid prefix sums and referenced physical block IDs.
    # Validate small metadata on Host before any output store; unused table
    # cells may remain negative. No cache/output copy or FP8 Tensor is created.
    cu = [int(v) for v in cu_seq_lens.detach().cpu().numpy().tolist()]
    if cu[0] != 0 or any(b < a for a,b in zip(cu,cu[1:])) or cu[-1] > capacity:
        raise ValueError('Indexer gather cumulative lengths must start at zero, be ordered and fit output')
    table = block_table.detach().cpu().numpy()
    for row, (begin,end) in enumerate(zip(cu,cu[1:])):
        count = (end-begin+page-1)//page
        if count > int(block_table.shape[1]):
            raise ValueError('Indexer gather sequence exceeds its block table row')
        if any(not 0 <= int(v) < blocks for v in table[row,:count]):
            raise ValueError('Indexer gather referenced physical blocks must be in range')
    if cu[-1] == 0:
        return None
    # External stores must follow existing lazy readers of either destination.
    # Preserve original caller storage, aliases and upper-bound padding.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_indexer_gather').launch(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens, cu[-1])
    return None

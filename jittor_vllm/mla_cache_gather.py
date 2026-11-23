"""Unquantized portion of vLLM's paged MLA gather output-buffer ABI."""
from importlib import import_module

import jittor as jt

NAME = 'gather_and_maybe_dequant_cache'
SCHEMA = ('gather_and_maybe_dequant_cache(Tensor src_cache, Tensor! dst, '
          'Tensor block_table, Tensor cu_seq_lens, Tensor token_to_seq, '
          'int num_tokens, str kv_cache_dtype, Tensor scale, Tensor? seq_starts) -> ()')


def gather(src_cache, dst, block_table, cu_seq_lens, token_to_seq,
           num_tokens, kv_cache_dtype, scale, seq_starts):
    if kv_cache_dtype != 'auto':
        raise NotImplementedError('MLA gather supports only unquantized auto KV')
    tensors = (src_cache, dst, block_table, cu_seq_lens)
    if seq_starts is not None:
        tensors += (seq_starts,)
    capability = jt.capability.accelerator('cuda')
    if (not capability.enabled or capability.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError('MLA gather requires native CUDA tensors')
    if any(t.device != src_cache.device for t in tensors):
        raise ValueError('MLA gather tensors must share a CUDA device')
    dtype = lambda t: str(t.dtype).removeprefix('torch.')
    if (dtype(src_cache) not in ('float32', 'float16', 'bfloat16')
            or dtype(dst) != dtype(src_cache)):
        raise NotImplementedError('MLA gather requires matching FP32/FP16/BF16 cache and output')
    if (len(src_cache.shape) != 3 or len(dst.shape) != 2
            or any(int(n) <= 0 for n in src_cache.shape)
            or int(src_cache.shape[2]) not in (320, 576)
            or int(dst.shape[1]) != int(src_cache.shape[2])):
        raise ValueError('MLA gather requires [blocks, block_size, 320|576] and matching output rows')
    if type(num_tokens) is not int or not 0 <= num_tokens <= int(dst.shape[0]) or num_tokens > 2147483647:
        raise ValueError('MLA gather num_tokens must fit destination rows and int32')
    if (len(block_table.shape) != 2 or int(block_table.shape[1]) <= 0
            or len(cu_seq_lens.shape) != 1
            or int(cu_seq_lens.shape[0]) != int(block_table.shape[0]) + 1):
        raise ValueError('MLA gather requires a block table and one cumulative boundary per request plus terminal')
    if seq_starts is not None and (len(seq_starts.shape) != 1
            or int(seq_starts.shape[0]) != int(block_table.shape[0])):
        raise ValueError('MLA gather requires one source start per request')
    for t in tensors[2:]:
        if dtype(t) != 'int32' or not t.is_contiguous():
            raise NotImplementedError('MLA gather metadata must be contiguous int32')
    blocks, block_size, entries = (int(n) for n in src_cache.shape)
    s0, s1, s2 = src_cache.stride()
    if (s2 != 1 or s1 < entries or s0 < block_size*s1
            or dst.stride(1) != 1 or dst.stride(0) < entries):
        raise NotImplementedError('MLA gather requires non-overlapping packed inner rows')
    # These arguments are deliberately unused by the pinned Native auto path;
    # do not derive request mapping from token_to_seq or read scale values.
    if not isinstance(token_to_seq, jt.Var) or not isinstance(scale, jt.Var):
        raise TypeError('MLA gather token_to_seq and scale must be tensors')
    if num_tokens == 0:
        return None
    if block_table.shape[0] == 0:
        raise ValueError('MLA gather needs a request for nonempty output')
    start = dst.data_ptr()
    stop = start + ((num_tokens-1)*dst.stride(0)+entries)*dst.element_size()
    for t in (src_cache, *tensors[2:]):
        count = (sum((int(n)-1)*int(s) for n, s in zip(t.shape, t.stride()))+1
                 if t.numel() else 0)
        other = t.data_ptr()
        if start < other+count*t.element_size() and other < stop:
            raise ValueError('MLA gather destination must not overlap read inputs')
    # As in Native, cumulative lengths are ordered/nonnegative, source starts
    # are nonnegative and referenced physical blocks must be valid. Logical
    # columns outside the table leave the corresponding destination untouched.
    # External stores are not a Jittor graph node. Materialize prior readers
    # before overwriting caller storage; syncing operands alone misses a lazy
    # clone of dst. Public sync keeps their Native eager ordering intact.
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_mla_cache_gather').launch(
        src_cache, dst, block_table, cu_seq_lens, num_tokens, seq_starts)
    return None

"""Validated unquantized Kimi-K3 decode private ABI."""
from importlib import import_module
import jittor as jt


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def decode_concat_cache(ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache,
                        slot_mapping, cache_block_size, position_ids=None,
                        cos_sin_cache=None):
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('position_ids and cos_sin_cache must be provided together')
    tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('Kimi decode binding requires native CUDA tensors')
    if any(t.device != ql_nope.device for t in tensors):
        raise ValueError('Kimi decode tensors must share a CUDA device')
    dtype = str(ql_nope.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16') or any(str(t.dtype).removeprefix('torch.') != dtype for t in tensors[:6]):
        raise NotImplementedError('Kimi decode requires matching FP16/BF16 tensors')
    if len(ql_nope.shape) != 3 or ql_nope.shape[2] != 512:
        raise ValueError('ql_nope must have [tokens,heads,512] shape')
    tokens, heads = (int(n) for n in ql_nope.shape[:2])
    if (tuple(q_pe.shape) != (tokens, heads, 64)
            or tuple(kv_c_normed.shape) != (tokens, 512)
            or not kv_c_normed.is_contiguous()
            or tuple(k_pe.shape) != (tokens, 64)
            or tuple(mqa_q.shape) != (tokens, heads, 576)
            or not mqa_q.is_contiguous()):
        raise ValueError('Kimi decode query/latent/output shapes or packing differ from Native ABI')
    if (type(cache_block_size) is not int or cache_block_size <= 0
            or len(k_cache.shape) != 3 or k_cache.shape[0] < 1
            or tuple(k_cache.shape[1:]) != (cache_block_size, 576)):
        raise ValueError('Kimi cache must have [blocks,block_size,576] shape')
    if (tuple(slot_mapping.shape) != (tokens,)
            or str(slot_mapping.dtype).removeprefix('torch.') != 'int64'
            or not slot_mapping.is_contiguous()):
        raise ValueError('Kimi slots must be one contiguous int64 value per token')
    for t in (ql_nope, q_pe):
        b,h,d = (int(n) for n in t.shape);s0,s1,s2 = (int(s) for s in t.stride())
        if s2 != 1 or (b and h and not ((s1 >= d and s0 >= h*s1) or (s0 >= d and s1 >= b*s0))):
            raise NotImplementedError('Kimi query inputs require non-overlapping unit-stride inner rows')
    bs,ts,last = (int(s) for s in k_cache.stride())
    if (k_pe.stride(1) != 1 or k_pe.stride(0) < 64 or last != 1
            or ts < 576 or bs < cache_block_size*ts):
        raise NotImplementedError('Kimi cache/key positions require non-overlapping packed inner rows')
    # Native copies 8 half elements per uint4. Preserve that alignment scope.
    for t in tensors[:6]:
        if t.numel() and (t.data_ptr() % 16 or any(int(s) % 8 for s in t.stride()[:-1])):
            raise NotImplementedError('Kimi decode requires Native 16-byte row alignment')
    if position_ids is not None:
        _rope_metadata(ql_nope, position_ids, cos_sin_cache, tokens)
        tensors += (position_ids, cos_sin_cache)
    regions = []
    for t in tensors:
        lo=t.data_ptr();span=0 if not t.numel() else 1+sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))
        regions.append((lo,lo+span*t.element_size()))
    for i in (4,5):
        lo,hi=regions[i]
        for j,(a,b) in enumerate(regions):
            if i!=j and lo<hi and a<b and lo<b and a<hi:
                raise ValueError('Kimi decode outputs must not overlap inputs or each other')
    if not tokens:
        return None
    if position_ids is not None:
        # Compact metadata only; reject unsafe offsets/races before any store.
        positions = position_ids.detach().cpu().numpy().tolist()
        active = [int(v) for v in slot_mapping.detach().cpu().numpy().tolist() if int(v)>=0]
        if any(v<0 or v>=int(cos_sin_cache.shape[0]) for v in positions):
            raise ValueError('Kimi decode positions must index cosine/sine rows')
        if (any(v>=int(k_cache.shape[0])*cache_block_size for v in active)
                or len(set(active))!=len(active)):
            raise ValueError('Kimi decode active slots must be valid and distinct')
        import_module('jittor_vllm.cuda_kimi_decode').launch_rope(
            ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping,
            cache_block_size,position_ids,cos_sin_cache)
        return None
    # Negative slots skip cache writes; valid nonnegative slots must be distinct
    # and in range, as required by the Native caller contract.
    import_module('jittor_vllm.cuda_kimi_decode').launch(
        ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping,cache_block_size)
    return None


def _rope_metadata(query, positions, table, tokens):
    if any(not isinstance(t,jt.Var) or not t.is_cuda for t in (positions,table)):
        raise NotImplementedError('Kimi decode RoPE metadata requires native CUDA tensors')
    if any(t.device!=query.device for t in (positions,table)):
        raise ValueError('Kimi decode RoPE metadata must share the query device')
    if (tuple(positions.shape)!=(tokens,)
            or str(positions.dtype).removeprefix('torch.')!='int64'
            or not positions.is_contiguous()):
        raise ValueError('Kimi decode positions must be contiguous int64 [tokens]')
    # Native addresses this as table + position*64, ignoring a padded row stride.
    if (len(table.shape)!=2 or int(table.shape[1])!=64
            or str(table.dtype).removeprefix('torch.')!='float32'
            or not table.is_contiguous() or table.stride(0)!=64 or table.stride(1)!=1):
        raise ValueError('Kimi decode cosine/sine table must be packed FP32 [positions,64]')

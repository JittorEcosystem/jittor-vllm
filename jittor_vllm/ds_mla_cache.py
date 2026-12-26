"""Fixed vLLM DS-MLA BF16 -> opaque 656-byte cache ABI, no RoPE."""
from importlib import import_module
import jittor as jt

REFERENCE_NAME = 'concat_and_cache_mla'
REFERENCE_SCHEMA = ('concat_and_cache_mla(Tensor kv_c, Tensor k_pe, Tensor! kv_cache, '
                    'Tensor slot_mapping, str kv_cache_dtype, Tensor scale) -> ()')
FUSED_NAME = 'fused_kimi_k3_mla_key_concat_ds_mla_insert'
FUSED_SCHEMA = (FUSED_NAME + '(Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, '
                'Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, int cache_block_size, '
                'Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()')

DECODE_NAME = 'fused_kimi_k3_mla_decode_q_concat_ds_mla_insert'
DECODE_SCHEMA = (DECODE_NAME + '(Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, '
                 'Tensor k_pe, Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, '
                 'int cache_block_size, Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()')


def _dtype(t):
    return str(t.dtype).removeprefix('torch.')


def _cuda(tensors):
    cap = jt.capability.accelerator('cuda')
    if (not cap.enabled or cap.evidence.get('build_backend') != 'cuda'
            or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors)):
        raise NotImplementedError('DS-MLA requires native CUDA tensors')
    if any(t.device != tensors[0].device for t in tensors):
        raise ValueError('DS-MLA tensors must share a CUDA device')
    import torch
    if torch.cuda.get_device_capability(tensors[0].device) < (8, 9):
        raise NotImplementedError('DS-MLA E4M3 byte conversion requires SM89 or newer')


def _region(t):
    span = 0 if not t.numel() else 1 + sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))
    return t.data_ptr(), t.data_ptr() + span*t.element_size()


def _disjoint(outputs, inputs):
    for i,out in enumerate(outputs):
        a,b = _region(out)
        for t in (*inputs, *outputs[i+1:]):
            c,d = _region(t)
            if a < b and c < d and a < d and c < b:
                raise ValueError('DS-MLA writable buffers must not overlap other tensors')


def _metadata(latent, pe, cache, slots):
    if (len(slots.shape) != 1 or _dtype(slots) != 'int64' or not slots.is_contiguous()):
        raise ValueError('DS-MLA slots must be contiguous int64 [tokens]')
    tokens = int(slots.shape[0])
    if (_dtype(latent) != 'bfloat16' or len(latent.shape) != 2
            or int(latent.shape[0]) < tokens or int(latent.shape[1]) != 512
            or not latent.is_contiguous()):
        raise ValueError('DS-MLA latent must be contiguous BF16 [at least tokens,512]')
    if (_dtype(pe) != 'bfloat16' or len(pe.shape) != 2
            or int(pe.shape[0]) < tokens or int(pe.shape[1]) != 64
            or int(pe.stride(1)) != 1 or int(pe.stride(0)) < 64):
        raise ValueError('DS-MLA RoPE input must be BF16 [at least tokens,64] with unit inner stride')
    if (_dtype(cache) != 'uint8' or len(cache.shape) != 3
            or int(cache.shape[0]) < 1 or int(cache.shape[1]) < 1 or int(cache.shape[2]) != 656):
        raise ValueError('DS-MLA cache must be uint8 [blocks,page,656]')
    s0,s1,s2 = map(int,cache.stride())
    if s2 != 1 or s1 < 656 or s0 < int(cache.shape[1])*s1:
        raise NotImplementedError('DS-MLA cache rows and blocks must not overlap')
    for t in (latent,pe):
        if t.numel() and (t.data_ptr()%16 or int(t.stride(0))%8):
            raise NotImplementedError('DS-MLA inputs require Native 16-byte row alignment')
    if cache.data_ptr()%16 or s0%16 or s1%16:
        raise NotImplementedError('DS-MLA cache requires Native 16-byte row alignment')
    return tokens


def _values(latent, slots, cache, tokens):
    if not tokens:
        return
    # This small CPU copy validates metadata only; quantization/storage remain
    # native CUDA. Reject invalid/racing slots before either output is written.
    active = [int(v) for v in slots.detach().cpu().numpy().tolist() if int(v) >= 0]
    if any(v >= int(cache.shape[0])*int(cache.shape[1]) for v in active) or len(set(active)) != len(active):
        raise ValueError('DS-MLA active slots must be distinct and within the cache')
    if not bool(jt.isfinite(latent[:tokens]).all().item()):
        raise NotImplementedError('DS-MLA byte writer currently requires finite latent values')


def concat_and_cache(latent, pe, cache, slots, kv_cache_dtype, scale):
    if kv_cache_dtype != 'fp8_ds_mla':
        raise NotImplementedError('concat_and_cache_mla currently supports only fp8_ds_mla')
    _cuda((latent,pe,cache,slots,scale))
    tokens = _metadata(latent,pe,cache,slots)
    if _dtype(scale) != 'float32' or tuple(scale.shape) != (1,) or not scale.is_contiguous():
        raise ValueError('DS-MLA scale argument must be CUDA FP32 [1]')
    # Native derives four dynamic scales and does not read scale in DS mode.
    _disjoint((cache,),(latent,pe,slots,scale))
    _values(latent,slots,cache,tokens)
    if tokens:
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_ds_mla_cache').launch(latent,pe,cache,slots,tokens)
    return None


def fused_insert(q, nope, pe, latent, out, cache, slots, cache_block_size,
                 position_ids=None, cos_sin_cache=None):
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('DS-MLA position and cosine/sine inputs must be paired')
    if position_ids is not None:
        raise NotImplementedError('DS-MLA fused writer currently supports no-RoPE only')
    tensors = (q,nope,pe,latent,out,cache,slots)
    _cuda(tensors)
    tokens = _metadata(latent,pe,cache,slots)
    if (type(cache_block_size) is not int or cache_block_size != int(cache.shape[1])):
        raise ValueError('DS-MLA cache_block_size must match cache page size')
    if (len(nope.shape) != 3 or int(nope.shape[0]) != tokens or int(nope.shape[2]) != 128):
        raise ValueError('DS-MLA key input must have [tokens,heads,128] shape')
    heads = int(nope.shape[1])
    if (any(_dtype(t) != 'bfloat16' for t in (q,nope,out))
            or tuple(q.shape) != (tokens,heads,192) or tuple(out.shape) != (tokens,heads,192)
            or tuple(latent.shape) != (tokens,512) or tuple(pe.shape) != (tokens,64)
            or not out.is_contiguous() or int(nope.stride(2)) != 1
            or any(int(s)<0 for t in tensors for s in t.stride())):
        raise ValueError('DS-MLA fused writer requires matching BF16 query/key/output shapes and packed output')
    for t in (q,nope,out):
        if t.numel() and (t.data_ptr()%16 or any(int(s)%8 for s in t.stride()[:-1])):
            raise NotImplementedError('DS-MLA fused rows require Native 16-byte alignment')
    _disjoint((out,cache),(q,nope,pe,latent,slots))
    _values(latent,slots,cache,tokens)
    if tokens:
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_ds_mla_cache').launch(latent,pe,cache,slots,tokens,nope,out)
    return None


def decode_insert(ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache,
                  slot_mapping, cache_block_size, position_ids=None, cos_sin_cache=None):
    """Bounded no-RoPE BF16 query concat and original DS byte cache writer."""
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError('DS-MLA position and cosine/sine inputs must be paired')
    if position_ids is not None:
        raise NotImplementedError('DS-MLA decode currently supports no-RoPE only')
    tensors = (ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping)
    _cuda(tensors)
    tokens = _metadata(kv_c_normed,k_pe,k_cache,slot_mapping)
    if type(cache_block_size) is not int or cache_block_size != int(k_cache.shape[1]):
        raise ValueError('DS-MLA cache_block_size must match cache page size')
    if len(ql_nope.shape) != 3 or int(ql_nope.shape[0]) != tokens or int(ql_nope.shape[2]) != 512:
        raise ValueError('DS-MLA decode query must have [tokens,heads,512] shape')
    heads = int(ql_nope.shape[1])
    if (any(_dtype(t) != 'bfloat16' for t in (ql_nope,q_pe,mqa_q))
            or tuple(q_pe.shape) != (tokens,heads,64)
            or tuple(mqa_q.shape) != (tokens,heads,576)
            or tuple(kv_c_normed.shape) != (tokens,512) or tuple(k_pe.shape) != (tokens,64)
            or not mqa_q.is_contiguous()):
        raise ValueError('DS-MLA decode requires matching BF16 query/output and exact latent shapes')
    if tokens > (1 << 31)-1 or heads > 65535:
        raise NotImplementedError('DS-MLA decode query grid exceeds CUDA launch limits')
    for t in (ql_nope,q_pe):
        b,h,d = map(int,t.shape)
        s0,s1,s2 = map(int,t.stride())
        if s2 != 1 or (b and h and not ((s1 >= d and s0 >= h*s1) or (s0 >= d and s1 >= b*s0))):
            raise NotImplementedError('DS-MLA decode query rows must not overlap')
    if any(int(s)<0 for t in tensors for s in t.stride()):
        raise NotImplementedError('DS-MLA decode does not accept negative strides')
    for t in (ql_nope,q_pe,mqa_q):
        if t.numel() and (t.data_ptr()%16 or any(int(s)%8 for s in t.stride()[:-1])):
            raise NotImplementedError('DS-MLA decode query rows require Native 16-byte alignment')
    _disjoint((mqa_q,k_cache),(ql_nope,q_pe,kv_c_normed,k_pe,slot_mapping))
    _values(kv_c_normed,slot_mapping,k_cache,tokens)
    if tokens:
        # Finish pending snapshots/expressions before either external write.
        jt.sync_all(True)
        import_module('jittor_vllm.cuda_ds_mla_cache').launch_decode(
            ql_nope,q_pe,kv_c_normed,k_pe,mqa_q,k_cache,slot_mapping,tokens)
    return None

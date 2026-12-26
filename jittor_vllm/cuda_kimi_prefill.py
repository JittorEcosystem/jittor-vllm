"""Direct context Key + paged latent writes for Kimi prefill.

Reference: fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu at fixed upstream
98dff2a81d747d1dba01a47f939f48c3526d4206; SHA256
5d0e3ad57715aa7bbcdd0c3fc6433e92cf553f574e5f140f2135fc4cbc7e9862.
Independent Triton implementation; no quantization or cache copy.
"""
import jittor as jt
from vllm.triton_utils import tl, triton


def launch(nope, pe, latent, output, cache, slots, block_size):
    # Complete older lazy readers before an external write to their backing.
    jt.sync_all(True)
    _copy[(int(nope.shape[0]), int(nope.shape[1])+1)](
        nope, pe, latent, output, cache, slots, int(nope.shape[1]), block_size,
        int(nope.stride(0)), int(nope.stride(1)), int(pe.stride(0)),
        int(latent.stride(0)), int(output.stride(0)), int(output.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)))


@triton.jit
def _copy(NOPE, PE, LATENT, OUT, CACHE, SLOTS, heads, block_size,
          ns0, ns1, ps0, ls0, os0, os1, cs0, cs1):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    # Integer copies preserve all 16 bits, including NaN payloads/signed zero.
    n = NOPE.to(tl.pointer_type(tl.uint16))
    p = PE.to(tl.pointer_type(tl.uint16))
    latent = LATENT.to(tl.pointer_type(tl.uint16))
    out = OUT.to(tl.pointer_type(tl.uint16))
    cache = CACHE.to(tl.pointer_type(tl.uint16))
    rope = tl.arange(0, 64)
    if head < heads:
        x = tl.arange(0, 128)
        row = out + token*os0 + head*os1
        tl.store(row+x, tl.load(n+token*ns0+head*ns1+x))
        tl.store(row+128+rope, tl.load(p+token*ps0+rope))
    else:
        slot = tl.load(SLOTS+token).to(tl.int64)
        if slot >= 0:
            row = cache + (slot//block_size)*cs0 + (slot%block_size)*cs1
            x = tl.arange(0, 512)
            tl.store(row+x, tl.load(latent+token*ls0+x))
            tl.store(row+512+rope, tl.load(p+token*ps0+rope))


def _rope_grid(tokens, heads):
    # Python integers avoid overflowing the launch product before validation.
    total = tokens * (heads + 1)
    if tokens < 0 or heads < 0 or total > (1 << 63) - 1:
        raise OverflowError('Kimi RoPE work items exceed the int64 indexing domain')
    return (min(total, 65535),), total


def launch_rope(q, nope, pe, latent, output, cache, slots, block_size, positions, table):
    grid, total = _rope_grid(int(nope.shape[0]), int(nope.shape[1]))
    if not total:
        return
    # Includes older readers of Q, which the RoPE branch mutates in place.
    jt.sync_all(True)
    _copy_rope[grid](
        q, nope, pe, latent, output, cache, slots, positions, table,
        int(nope.shape[1]), total, block_size, int(q.stride(0)), int(q.stride(1)),
        int(nope.stride(0)), int(nope.stride(1)), int(pe.stride(0)),
        int(latent.stride(0)), int(output.stride(0)), int(output.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)))


@triton.jit
def _rotate(SOURCE, offset, c, s, pair):
    x = tl.load(SOURCE+offset+2*pair).to(tl.float32)
    y = tl.load(SOURCE+offset+2*pair+1).to(tl.float32)
    return x*c-y*s, x*s+y*c


@triton.jit
def _copy_rope(Q, NOPE, PE, LATENT, OUT, CACHE, SLOTS, POSITIONS, TABLE,
               heads, total, block_size, qs0, qs1, ns0, ns1, ps0, ls0, os0, os1, cs0, cs1):
    span = heads.to(tl.int64) + 1
    count = total.to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    # Round-based induction cannot overflow at the final task near INT64_MAX.
    rounds = (count - 1 - pid) // grid + 1
    for round_id in range(0, rounds):
        task = pid + round_id.to(tl.int64) * grid
        token = task // span
        head = task % span
        position = tl.load(POSITIONS+token).to(tl.int64)
        pair = tl.arange(0, 32)
        c = tl.load(TABLE+position*64+pair)
        s = tl.load(TABLE+position*64+pair+32)
        pe_even, pe_odd = _rotate(PE, token*ps0, c, s, pair)
        if head < heads:
            # Load both original Q pair members before either store. Do not touch
            # Q's NoPE prefix, including its original NaN payloads/signed zeros.
            qo = token*qs0+head*qs1+128
            q_even, q_odd = _rotate(Q, qo, c, s, pair)
            tl.store(Q+qo+2*pair, q_even)
            tl.store(Q+qo+2*pair+1, q_odd)
            x = tl.arange(0, 128)
            n = NOPE.to(tl.pointer_type(tl.uint16))
            out = OUT.to(tl.pointer_type(tl.uint16))
            off = token*os0+head*os1
            tl.store(out+off+x, tl.load(n+token*ns0+head*ns1+x))
            tl.store(OUT+off+128+2*pair, pe_even)
            tl.store(OUT+off+128+2*pair+1, pe_odd)
        else:
            slot = tl.load(SLOTS+token).to(tl.int64)
            if slot >= 0:
                off = (slot//block_size)*cs0+(slot%block_size)*cs1
                x = tl.arange(0, 512)
                latent = LATENT.to(tl.pointer_type(tl.uint16))
                cache = CACHE.to(tl.pointer_type(tl.uint16))
                tl.store(cache+off+x, tl.load(latent+token*ls0+x))
                tl.store(CACHE+off+512+2*pair, pe_even)
                tl.store(CACHE+off+512+2*pair+1, pe_odd)

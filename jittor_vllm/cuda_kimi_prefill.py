"""Direct context Key + paged latent writes for Kimi prefill without RoPE.

Reference: fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu at fixed upstream
98dff2a81d747d1dba01a47f939f48c3526d4206; SHA256
5d0e3ad57715aa7bbcdd0c3fc6433e92cf553f574e5f140f2135fc4cbc7e9862.
Independent Triton implementation; no quantization, query mutation or cache copy.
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

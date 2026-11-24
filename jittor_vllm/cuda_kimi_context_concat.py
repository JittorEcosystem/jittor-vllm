"""Direct 128+64 context Key copies for the pinned vLLM 0.29 private ABI.

Reference: fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
5d0e3ad57715aa7bbcdd0c3fc6433e92cf553f574e5f140f2135fc4cbc7e9862.
Independent Triton copy; no FP8, RoPE, full-cache copy or output rebinding.
"""
import jittor as jt
from vllm.triton_utils import tl, triton


def launch(nope, pe, output):
    # Drain older lazy readers before mutating caller-owned backing through
    # Triton. Operand materialization alone does not order an earlier clone.
    jt.sync_all(True)
    _copy[(int(nope.shape[0]), int(nope.shape[1]))](
        nope, pe, output, int(nope.stride(0)), int(nope.stride(1)), int(pe.stride(0)))


@triton.jit
def _copy(NOPE, PE, OUT, ns0, ns1, ps0):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    heads = tl.num_programs(1)
    # Preserve NaN payloads, signed zero and all other 16-bit patterns.
    nope = NOPE.to(tl.pointer_type(tl.uint16)) + token*ns0 + head*ns1
    pe = PE.to(tl.pointer_type(tl.uint16)) + token*ps0
    out = OUT.to(tl.pointer_type(tl.uint16)) + (token*heads + head)*192
    x = tl.arange(0, 128)
    y = tl.arange(0, 64)
    tl.store(out+x, tl.load(nope+x))
    tl.store(out+128+y, tl.load(pe+y))

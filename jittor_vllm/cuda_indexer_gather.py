"""Integer-only implementation of the pinned vLLM indexer gather layout.

Reference: vLLM98dff2a81d747d1dba01a47f939f48c3526d4206,
csrc/libtorch_stable/cache_kernels.cu SHA256
112754557072f09e4e0d5e56366a4217ae42cb2c50f6e7ea699af7633fcb9995.
Per block, all page*128 key bytes precede page*4 FP32 scale bytes.
This op neither constructs nor decodes Framework FP8 Tensor values.
"""
from vllm.triton_utils import triton, tl


def launch(cache, keys, scales, table, cumulative, tokens):
    _gather[(tokens,)](cache, keys, scales, table, cumulative,
                       int(cache.stride(0)), PAGE=int(cache.shape[1]),
                       ROWS=int(table.shape[0]), COLS=int(table.shape[1]),
                       num_warps=4)


@triton.jit
def _request_midpoint(lo, hi):
    # Valid request counts may approach INT32_MAX. Widen before arithmetic;
    # a nonnegative hi-lo and the half-open bounds keep the midpoint in range.
    lo = lo.to(tl.int64)
    hi = hi.to(tl.int64)
    return lo+(hi-lo)//2


@triton.jit
def _gather(CACHE, KEYS, SCALES, TABLE, CU, stride,
            PAGE: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    token = tl.program_id(0)
    lo = tl.full((), 0, tl.int64)
    hi = tl.full((), ROWS, tl.int64)
    # First cumulative end greater than token; empty requests are skipped.
    while lo < hi:
        mid = _request_midpoint(lo, hi)
        end = tl.load(CU+mid+1)
        after = token >= end
        lo = tl.where(after, mid+1, lo)
        hi = tl.where(after, hi, mid)
    begin = tl.load(CU+lo)
    local = token-begin
    block = tl.load(TABLE+lo*COLS+local//PAGE).to(tl.int64)
    offset = (local%PAGE).to(tl.int64)
    d = tl.arange(0,128)
    key = tl.load(CACHE+block*stride+offset*128+d)
    tl.store(KEYS+token.to(tl.int64)*128+d,key)
    s = tl.arange(0,4)
    scale = tl.load(CACHE+block*stride+PAGE*128+offset*4+s)
    tl.store(SCALES+token.to(tl.int64)*4+s,scale)

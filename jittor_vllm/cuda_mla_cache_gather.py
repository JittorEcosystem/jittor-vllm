"""Independent Triton implementation of unquantized vLLM MLA cache gather.

Reference ABI/semantics: vLLM commit98dff2a81d747d1dba01a47f939f48c3526d4206,
csrc/libtorch_stable/cache_kernels.cu SHA256
112754557072f09e4e0d5e56366a4217ae42cb2c50f6e7ea699af7633fcb9995.
No CUDA source is copied. Integer loads/stores preserve all cache bits.
"""
from vllm.triton_utils import tl, triton


def launch(src, dst, table, cumulative, num_tokens, starts):
    _gather_rows[(num_tokens,)](
        src, dst, table, cumulative, cumulative if starts is None else starts,
        src.stride(0), src.stride(1), dst.stride(0),
        REQUESTS=int(table.shape[0]), TABLE_WIDTH=int(table.shape[1]),
        PAGE_SIZE=int(src.shape[1]), WIDTH=int(src.shape[2]),
        HAS_STARTS=starts is not None, BITS=src.element_size()*8,
        BLOCK=triton.next_power_of_2(int(src.shape[2])), num_warps=4)


@triton.jit
def _gather_rows(SRC, DST, TABLE, CU, STARTS, src_s0, src_s1, dst_s0,
                 REQUESTS: tl.constexpr, TABLE_WIDTH: tl.constexpr,
                 PAGE_SIZE: tl.constexpr, WIDTH: tl.constexpr,
                 HAS_STARTS: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    # Find the first cumulative END after this token; skip empty requests.
    lo = 0
    hi = REQUESTS
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(CU + mid + 1)
        after = token >= end
        lo = tl.where(after, mid+1, lo)
        hi = tl.where(after, hi, mid)
    if lo < REQUESTS:
        begin = tl.load(CU + lo)
        if token >= begin:
            source_token = token - begin
            if HAS_STARTS:
                source_token += tl.load(STARTS + lo)
            logical = source_token // PAGE_SIZE
            if (logical >= 0) & (logical < TABLE_WIDTH):
                physical = tl.load(TABLE + lo*TABLE_WIDTH + logical).to(tl.int64)
                offset = source_token % PAGE_SIZE
                columns = tl.arange(0, BLOCK)
                if BITS == 16:
                    src = SRC.to(tl.pointer_type(tl.uint16))
                    dst = DST.to(tl.pointer_type(tl.uint16))
                else:
                    src = SRC.to(tl.pointer_type(tl.uint32))
                    dst = DST.to(tl.pointer_type(tl.uint32))
                values = tl.load(src + physical*src_s0 + offset.to(tl.int64)*src_s1 + columns,
                                 mask=columns < WIDTH, other=0)
                tl.store(dst + token.to(tl.int64)*dst_s0 + columns, values,
                         mask=columns < WIDTH)

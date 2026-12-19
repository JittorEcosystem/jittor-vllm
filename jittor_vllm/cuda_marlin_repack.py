"""Integer-only CUDA repack in the pinned Native Marlin warp/lane layout.

Derived from vLLM cafa212bccb82b729e5513935b131d3daf7109ea,
gptq_marlin_repack.cu at 98dff2a81d747d1dba01a47f939f48c3526d4206.
Apache-2.0, Copyright contributors to the vLLM project.
The original tile/warp/lane permutations are retained. Direct packed loads
replace shared-memory staging; no floating point conversion is performed.
"""
from vllm.triton_utils import tl, triton


def launch(weight, output, size_k, size_n, num_bits):
    tiles = (size_k // 16) * (size_n // 64)
    _repack[(min(65535, tiles),)](weight, output, size_n, tiles,
                                BITS=num_bits, BLOCK=128 if num_bits == 4 else 256)


@triton.jit
def _repack(WEIGHT, OUTPUT, size_n, tiles, BITS: tl.constexpr, BLOCK: tl.constexpr):
    word = tl.arange(0, BLOCK)
    if BITS == 4:
        lane = word // 4
        warp = word % 4
    else:
        lane = word // 8
        warp = word % 8 // 2
    row = lane % 4 * 2
    col = warp * 16 + lane // 4
    ntiles = size_n // 64
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0)):
        k0 = tile // ntiles * 16
        n0 = tile % ntiles * 64
        result = tl.full((BLOCK,), 0, tl.uint32)
        if BITS == 4:
            for i in tl.static_range(8):
                # Native int4 pack_idx = [0,2,4,6,1,3,5,7].
                j = (i % 4) * 2 + i // 4
                t = j % 4
                k = k0 + row + t % 2 + t // 2 * 8
                n = n0 + col + j // 4 * 8
                packed = tl.load(WEIGHT + k // 8 * size_n + n).to(tl.uint32)
                value = (packed >> ((k % 8).to(tl.uint32) * 4)) & 15
                result = result | (value << (i * 4))
        else:
            for i in tl.static_range(4):
                # Native byte pack_idx = [0,2,1,3].
                j = (i % 2) * 2 + i // 2
                k = k0 + row + j % 2 + j // 2 * 8
                n = n0 + col + word % 2 * 8
                packed = tl.load(WEIGHT + k // 4 * size_n + n).to(tl.uint32)
                value = (packed >> ((k % 4).to(tl.uint32) * 8)) & 255
                result = result | (value << (i * 8))
        tl.store(OUTPUT + tile * BLOCK + word, result)

"""Independent bit-copy kernel for vLLM vocabulary shards.

Native reference identity and license are recorded in vocab_embedding.py.
"""
from vllm.triton_utils import tl, triton


def launch(out, ids, weight, org_start, org_end, padding, added_start, added_end):
    width = int(weight.shape[1])
    tiles = triton.cdiv(width, 256)
    _copy[(tiles * int(out.shape[0]),)](
        out, ids, weight, width, org_start, org_end, added_start, added_end,
        org_end-org_start+padding, tiles, BITS=32 if weight.element_size() == 4 else 16,
        BLOCK=256)


@triton.jit
def _copy(OUT, IDS, WEIGHT, width, org_start: tl.int64, org_end: tl.int64,
          added_start: tl.int64, added_end: tl.int64, added_base: tl.int64, tiles,
          BITS: tl.constexpr, BLOCK: tl.constexpr):
    program = tl.program_id(0).to(tl.int64)
    token = program // tiles
    col = (program % tiles) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(IDS + token).to(tl.int64)
    in_org = (idx >= org_start) & (idx < org_end)
    in_added = (idx >= added_start) & (idx < added_end)
    valid = in_org | in_added
    # Org takes priority, including overlapping ranges. Normalize misses to
    # row zero before pointer arithmetic; extreme out-of-shard ids stay safe.
    row = tl.where(valid, tl.where(in_org, idx-org_start,
                                  (idx-added_start)+added_base), 0)
    if BITS == 32:
        src = WEIGHT.to(tl.pointer_type(tl.uint32))
        dst = OUT.to(tl.pointer_type(tl.uint32))
    else:
        src = WEIGHT.to(tl.pointer_type(tl.uint16))
        dst = OUT.to(tl.pointer_type(tl.uint16))
    bits = tl.load(src + row * width + col, mask=valid & (col < width), other=0)
    tl.store(dst + token * width + col, bits, mask=col < width)

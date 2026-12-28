"""Direct FP32-prefix TopK selection, not persistent/cooperative TopK.

Native reference: csrc/libtorch_stable/sampler.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206; SHA256
25e1b8e34019794383b6147cebe040a34da9fc41b285229c01887118fac6321c.
Independent Triton implementation. Native leaves selected-index order and tie
membership unspecified; this implementation sorts by score, then lower index.

Selection streams tiles through an exact TopK merge. Each merge sorts at most
8192 uint64 keys, independently of the row width (up to 300000). The retained
tile has at least K elements: discarding a key below its tile's TopK cannot
discard a global TopK key. No full-row sort or global selection scratch is used.
"""
import jittor as jt
from vllm.triton_utils import tl, triton


def _select_block_warps(cols, topk):
    block = triton.next_power_of_2(max(1, cols, topk))
    warps = 8 if block >= 2048 else 4
    return block, warps


def _select_tile_shape(block, topk):
    # tl.topk(..., 1) has an upstream scalar-reshape compilation defect.
    # Retain two lanes for K=1, then mask the second output lane.
    ranks = triton.next_power_of_2(max(2, topk))
    tile = max(2, min(block, max(1024, ranks)))
    return ranks, tile


def launch(logits, lengths, output, next_n, topk):
    rows, cols = (int(n) for n in logits.shape)
    block, warps = _select_block_warps(cols, topk)
    # Finish pending old readers before external writes. No output rebind.
    jt.sync_all(True)
    flags = lengths.new_empty((rows,))
    _validate[(rows,)](logits, lengths, flags, cols, logits.stride(0), logits.stride(1),
                       NEXT=next_n, TWO_D=len(lengths.shape) == 2, K=topk, BLOCK=1024, num_warps=4)
    # A small status read refuses unsupported numerical input before mutating
    # output; no host TopK computation or CPU fallback is performed.
    if int(flags.max().item()) != 0:
        raise ValueError('DSA decode TopK requires finite valid logits and effective lengths within columns')
    ranks, tile = _select_tile_shape(block, topk)
    _select[(rows,)](logits, lengths, lengths, output, cols, logits.stride(0), logits.stride(1),
                     NEXT=next_n, TWO_D=len(lengths.shape) == 2, IS_PREFILL=False,
                     K=topk, RANKS=ranks, TILE=tile, num_warps=warps)


@triton.jit
def _bound(LENGTHS,row,NEXT:tl.constexpr,TWO_D:tl.constexpr):
    if TWO_D:
        end=tl.load(LENGTHS+row).to(tl.int64)
    else:
        end=tl.load(LENGTHS+row//NEXT).to(tl.int64)-NEXT+row%NEXT+1
    return tl.maximum(end,0)


@triton.jit
def _validate(LOGITS,LENGTHS,FLAGS,cols,s0,s1,NEXT:tl.constexpr,TWO_D:tl.constexpr,K:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    end=_bound(LENGTHS,row,NEXT,TWO_D)
    offset=tl.arange(0,BLOCK)
    nonfinite=tl.full((),0,tl.int32)
    # Bound every load even when metadata is invalid; short rows never read
    # scores. A fixed lane count keeps validation independent of row width.
    if end>K:
        for start in range(0,tl.minimum(end,cols),BLOCK):
            col=start+offset
            valid=(col<end)&(col<cols)
            value=tl.load(LOGITS+row*s0+col*s1,mask=valid,other=0.)
            nonfinite=tl.maximum(nonfinite,tl.max(tl.where(valid & ~(tl.abs(value)<float('inf')),1,0),0))
    tl.store(FLAGS+row,tl.where((end>cols)|(nonfinite!=0),1,0))


@triton.jit
def _select(LOGITS, STARTS, ENDS, OUT, cols, s0, s1,
            NEXT: tl.constexpr, TWO_D: tl.constexpr, IS_PREFILL: tl.constexpr,
            K: tl.constexpr, RANKS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if IS_PREFILL:
        begin = tl.load(STARTS + row).to(tl.int64)
        length = tl.load(ENDS + row).to(tl.int64) - begin
    else:
        begin = tl.full((), 0, tl.int64)
        length = _bound(ENDS, row, NEXT, TWO_D)
    rank = tl.arange(0, RANKS)
    if length <= K:
        # Match Native's unsorted short-row shortcut exactly, including pad.
        tl.store(OUT + row * K + rank, tl.where(rank < length, rank, -1), mask=rank < K)
    else:
        offset = tl.arange(0, TILE)
        kept = tl.full((TILE,), 0, tl.uint64)
        for start in range(0, length, TILE):
            col = start + offset
            if IS_PREFILL:
                value = tl.load(LOGITS + row * s0 + (begin + col) * s1, mask=col < length, other=0.)
            else:
                value = tl.load(LOGITS + row * s0 + col * s1, mask=col < length, other=0.)
            bits = value.to(tl.uint32, bitcast=True)
            # Numeric zero ties share one key score, regardless of sign bit.
            bits = tl.where((bits & 0x7fffffff) == 0, 0, bits).to(tl.uint32)
            ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
            key = (ordered.to(tl.uint64) << 32) | (0xffffffff - col.to(tl.uint32)).to(tl.uint64)
            key = tl.where(col < length, key, 0)
            # Exact streaming selection; encoded indices make all valid keys
            # unique, so reordering the concatenation cannot change membership.
            kept = tl.topk(tl.cat(kept, key, can_reorder=True), TILE)
        chosen = tl.topk(kept, RANKS)
        index = (0xffffffff - (chosen & 0xffffffff).to(tl.uint32)).to(tl.int32)
        tl.store(OUT + row * K + rank, index, mask=rank < K)

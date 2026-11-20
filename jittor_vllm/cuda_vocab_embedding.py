"""Independent Triton implementation of vLLM's rank-local embedding copy.

Reference ABI/row mapping: vLLM 0.29.0 commit
98dff2a81d747d1dba01a47f939f48c3526d4206,
csrc/libtorch_stable/vocab_parallel_embedding_kernels.cu SHA256
c0fecb062b43fe33c024b01a88524a276ad2bae76f2a5a1fbc99e5d6e63dcd2b.
No floating-point arithmetic or temporary embedding/weight copies.
"""
from vllm.triton_utils import tl,triton


def launch(out,ids,weight,start,end,padding,added_start,added_end):
    hidden=int(weight.shape[1])
    _lookup[(int(ids.shape[0]),triton.cdiv(hidden,256))](
        out,ids,weight,start,end,added_start,added_end,
        end-start+padding-added_start,hidden,
        32 if str(weight.dtype).removeprefix('torch.')=='float32' else 16)


@triton.jit
def _lookup(OUT,IDS,WEIGHT,org_start,org_end,added_start,added_end,
            added_offset,H:tl.constexpr,BITS:tl.constexpr):
    token=tl.program_id(0).to(tl.int64)
    columns=tl.program_id(1)*256+tl.arange(0,256)
    id=tl.load(IDS+token).to(tl.int64)
    original=(id>=org_start)&(id<org_end)
    added=(id>=added_start)&(id<added_end)
    owned=original|added
    row=tl.where(owned,tl.where(original,id-org_start,id+added_offset),0)
    if BITS==32:
        source=WEIGHT.to(tl.pointer_type(tl.uint32))
        destination=OUT.to(tl.pointer_type(tl.uint32))
    else:
        source=WEIGHT.to(tl.pointer_type(tl.uint16))
        destination=OUT.to(tl.pointer_type(tl.uint16))
    bits=tl.load(source+row*H+columns,mask=owned&(columns<H),other=0)
    tl.store(destination+token*H+columns,bits,mask=columns<H)

"""Direct unquantized query/cache stores for the pinned Kimi decode ABI.

Native reference: fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
5d0e3ad57715aa7bbcdd0c3fc6433e92cf553f574e5f140f2135fc4cbc7e9862.
No cache temporary, pointer substitution or quantization.
"""
from vllm.triton_utils import tl, triton


def launch(qn,qp,kv,kp,out,cache,slots,block_size):
    _copy[(int(qn.shape[0]),int(qn.shape[1])+1)](
        qn,qp,kv,kp,out,cache,slots,int(qn.shape[1]),block_size,
        int(qn.stride(0)),int(qn.stride(1)),int(qp.stride(0)),int(qp.stride(1)),
        int(kv.stride(0)),int(kp.stride(0)),int(out.stride(0)),int(out.stride(1)),
        int(cache.stride(0)),int(cache.stride(1)),TILE=1024)


@triton.jit
def _copy(QN,QP,KV,KP,OUT,CACHE,SLOTS,heads,block_size,
           qn0,qn1,qp0,qp1,kv0,kp0,out0,out1,cache0,cache1,TILE:tl.constexpr):
    token=tl.program_id(0).to(tl.int64);head=tl.program_id(1).to(tl.int64)
    c=tl.arange(0,TILE)
    qn=QN.to(tl.pointer_type(tl.uint16));qp=QP.to(tl.pointer_type(tl.uint16))
    kv=KV.to(tl.pointer_type(tl.uint16));kp=KP.to(tl.pointer_type(tl.uint16))
    out=OUT.to(tl.pointer_type(tl.uint16));cache=CACHE.to(tl.pointer_type(tl.uint16))
    if head<heads:
        a=tl.load(qn+token*qn0+head*qn1+c,mask=c<512,other=0)
        b=tl.load(qp+token*qp0+head*qp1+c-512,mask=(c>=512)&(c<576),other=0)
        tl.store(out+token*out0+head*out1+c,tl.where(c<512,a,b),mask=c<576)
    else:
        slot=tl.load(SLOTS+token).to(tl.int64)
        if slot>=0:
            a=tl.load(kv+token*kv0+c,mask=c<512,other=0)
            b=tl.load(kp+token*kp0+c-512,mask=(c>=512)&(c<576),other=0)
            dest=(slot//block_size)*cache0+(slot%block_size)*cache1+c
            tl.store(cache+dest,tl.where(c<512,a,b),mask=c<576)


def _rope_grid(tokens, heads):
    # Python integers avoid overflowing the launch product before validation.
    total = tokens * (heads + 1)
    if tokens < 0 or heads < 0 or total > (1 << 63) - 1:
        raise OverflowError('Kimi RoPE work items exceed the int64 indexing domain')
    return (min(total, 65535),), total


def launch_rope(qn,qp,kv,kp,out,cache,slots,block_size,positions,table):
    import jittor as jt
    grid, total = _rope_grid(int(qn.shape[0]), int(qn.shape[1]))
    if not total:
        return
    jt.sync_all(True)
    _copy_rope[grid](
        qn,qp,kv,kp,out,cache,slots,positions,table,int(qn.shape[1]),total,block_size,
        int(qn.stride(0)),int(qn.stride(1)),int(qp.stride(0)),int(qp.stride(1)),
        int(kv.stride(0)),int(kp.stride(0)),int(out.stride(0)),int(out.stride(1)),
        int(cache.stride(0)),int(cache.stride(1)))


@triton.jit
def _rotate(SOURCE,offset,c,s,pair):
    x=tl.load(SOURCE+offset+2*pair).to(tl.float32)
    y=tl.load(SOURCE+offset+2*pair+1).to(tl.float32)
    return x*c-y*s,x*s+y*c


@triton.jit
def _copy_rope(QN,QP,KV,KP,OUT,CACHE,SLOTS,POSITIONS,TABLE,heads,total,block_size,
               qn0,qn1,qp0,qp1,kv0,kp0,out0,out1,cache0,cache1):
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
        position=tl.load(POSITIONS+token).to(tl.int64);pair=tl.arange(0,32)
        c=tl.load(TABLE+position*64+pair);s=tl.load(TABLE+position*64+pair+32)
        x=tl.arange(0,512)
        if head<heads:
            qn=QN.to(tl.pointer_type(tl.uint16));out=OUT.to(tl.pointer_type(tl.uint16))
            off=token*out0+head*out1
            tl.store(out+off+x,tl.load(qn+token*qn0+head*qn1+x))
            even,odd=_rotate(QP,token*qp0+head*qp1,c,s,pair)
            tl.store(OUT+off+512+2*pair,even);tl.store(OUT+off+512+2*pair+1,odd)
        else:
            slot=tl.load(SLOTS+token).to(tl.int64)
            if slot>=0:
                kv=KV.to(tl.pointer_type(tl.uint16));cache=CACHE.to(tl.pointer_type(tl.uint16))
                off=(slot//block_size)*cache0+(slot%block_size)*cache1
                tl.store(cache+off+x,tl.load(kv+token*kv0+x))
                even,odd=_rotate(KP,token*kp0,c,s,pair)
                tl.store(CACHE+off+512+2*pair,even);tl.store(CACHE+off+512+2*pair+1,odd)

"""Direct 16-bit query/cache copies for the pinned Kimi decode no-RoPE ABI.

Native reference: fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
5d0e3ad57715aa7bbcdd0c3fc6433e92cf553f574e5f140f2135fc4cbc7e9862.
No cache temporary, pointer substitution, cast, RoPE or quantization.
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

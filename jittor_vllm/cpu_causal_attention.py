"""Real CPU causal attention through the public vLLM backend interface.

Uses the public vLLM attention registry. It does not impersonate Triton or
advertise ACL, ATen ISA kernels, graph capture, CP, quantized caches or sinks.
The private profile uses [blocks, heads, tokens, K||V] storage consistently.
"""
from dataclasses import dataclass
import torch
from vllm.v1.attention.backend import AttentionMetadataBuilder,AttentionCGSupport,AttentionType
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend,CPUAttentionBackendImpl
from . import cpu_generation as api
from .version_contract import cpu_variant_selected

TARGET='vllm.v1.attention.backends.cpu_attn'
SOURCE_SHA256='76fb02a6bd725125565d84bf04f627cf16da5f7ff8f31f87c01ed6a1439398c7'
_PATH='jittor_vllm.cpu_causal_attention.CPUCausalAttentionBackend'


@dataclass
class Metadata:
    num_actual_tokens:int
    query_start_loc:torch.Tensor
    seq_lens:torch.Tensor
    block_table:torch.Tensor
    slot_mapping:torch.Tensor


class Builder(AttentionMetadataBuilder):
    _cudagraph_support=AttentionCGSupport.NEVER

    def __init__(self,kv_cache_spec,layer_names,vllm_config,device):
        super().__init__(kv_cache_spec,layer_names,vllm_config,device)
        p=vllm_config.parallel_config
        if (p.decode_context_parallel_size!=1 or p.prefill_context_parallel_size!=1
                or vllm_config.speculative_config is not None):
            raise NotImplementedError('CPU causal attention does not support CP or speculative model execution')

    def build(self,common_prefix_len,common_attn_metadata,fast_build=False):
        c=common_attn_metadata
        if common_prefix_len or not c.causal:
            raise NotImplementedError('CPU causal attention requires plain causal decoder metadata')
        return Metadata(c.num_actual_tokens,c.query_start_loc,c.seq_lens,c.block_table_tensor,c.slot_mapping)


class Implementation(CPUAttentionBackendImpl):
    supports_dcp=False
    supports_pcp=False

    def __init__(self,num_heads,head_size,scale,num_kv_heads=None,alibi_slopes=None,
                 sliding_window=None,kv_cache_dtype='auto',logits_soft_cap=None,
                 attn_type=AttentionType.DECODER,kv_sharing_target_layer_name=None,sinks=None):
        if (attn_type!=AttentionType.DECODER or alibi_slopes is not None or sliding_window is not None
                or kv_cache_dtype!='auto' or logits_soft_cap is not None or sinks is not None
                or kv_sharing_target_layer_name is not None):
            raise NotImplementedError('CPU causal attention supports unquantized causal self attention only')
        num_kv_heads=num_heads if num_kv_heads is None else num_kv_heads
        if min(num_heads,num_kv_heads,head_size)<=0 or num_heads%num_kv_heads:
            raise ValueError('CPU causal attention head geometry is invalid')
        import sys
        api.guard_module(sys.modules[TARGET], SOURCE_SHA256)
        super().__init__(num_heads,head_size,scale,num_kv_heads,alibi_slopes,sliding_window,
                         kv_cache_dtype,logits_soft_cap,attn_type,kv_sharing_target_layer_name,sinks)

    def _check(self,*tensors):
        if not cpu_variant_selected():raise RuntimeError('Trace attention is a real CPU provider only')
        jt,_=api.tensors(*tensors)
        if jt.flags.auto_graph_replay:
            raise RuntimeError('Causal forward-context KV metadata requires JT_AUTO_GRAPH_REPLAY=0')
        for x in tensors:x.sync()

    def do_kv_cache_update(self,layer,key,value,kv_cache,slot_mapping):
        self._check(key,value,kv_cache,slot_mapping)
        if (tuple(key.shape)!=tuple(value.shape) or key.ndim!=3
                or tuple(key.shape[1:])!=(self.num_kv_heads,self.head_size)
                or kv_cache.ndim!=4 or kv_cache.shape[1]!=self.num_kv_heads
                or kv_cache.shape[3]!=2*self.head_size
                or key.dtype!=value.dtype or key.dtype!=kv_cache.dtype
                or key.dtype not in (torch.float16,torch.bfloat16,torch.float32)
                or slot_mapping.ndim!=1 or slot_mapping.dtype not in (torch.int32,torch.int64)
                or slot_mapping.numel()<key.shape[0]):
            raise ValueError('CPU causal cache key/value shape or dtype changed')
        n=kv_cache.shape[2];slots=[int(x)for x in slot_mapping[:key.shape[0]]]
        if any(x < -1 or x>=kv_cache.shape[0]*n for x in slots):raise IndexError('CPU causal cache slot exceeds storage')
        if len({x for x in slots if x>=0})!=sum(x>=0 for x in slots):raise ValueError('CPU causal cache write slots alias')
        for i,slot in enumerate(slots):
            if slot>=0:
                block,pos=divmod(slot,n)
                kv_cache[block,:,pos,:self.head_size].copy_(key[i])
                kv_cache[block,:,pos,self.head_size:].copy_(value[i])
        kv_cache.sync()

    def forward(self,layer,query,key,value,kv_cache,attn_metadata,output,output_scale=None,output_block_scale=None):
        if output_scale is not None or output_block_scale is not None:raise NotImplementedError('CPU causal output quantization is unsupported')
        # Preserve the original memory-profiler-only metadata=None behavior.
        # Formal warmup and request execution require real metadata below.
        if attn_metadata is None:return output
        m=attn_metadata
        self._check(query,kv_cache,output,m.query_start_loc,m.seq_lens,m.block_table,m.slot_mapping)
        n=kv_cache.shape[2]
        starts=[int(x)for x in m.query_start_loc];lengths=[int(x)for x in m.seq_lens]
        if (query.ndim!=3 or tuple(query.shape[1:])!=(self.num_heads,self.head_size)
                or tuple(output.shape)!=tuple(query.shape) or kv_cache.ndim!=4
                or kv_cache.shape[1]!=self.num_kv_heads or kv_cache.shape[3]!=2*self.head_size
                or query.dtype!=kv_cache.dtype or query.dtype!=output.dtype
                or len(starts)!=len(lengths)+1 or starts[0]!=0
                or starts[-1]!=m.num_actual_tokens or starts[-1]>query.shape[0]
                or any(a>b for a,b in zip(starts,starts[1:])) or m.block_table.ndim!=2
                or m.query_start_loc.dtype not in (torch.int32,torch.int64)
                or m.seq_lens.dtype not in (torch.int32,torch.int64)
                or m.block_table.dtype not in (torch.int32,torch.int64)
                or m.block_table.shape[0]<len(lengths)):
            raise ValueError('CPU causal attention request geometry changed')
        plans=[]
        for batch,length in enumerate(lengths):
            begin,end=starts[batch:batch+2];count=end-begin
            if count==0:continue
            if length<count or length<=0 or (length+n-1)//n>m.block_table.shape[1]:raise IndexError('CPU causal attention sequence exceeds cache table')
            physical=[int(x)for x in m.block_table[batch,:(length+n-1)//n]]
            if any(x<0 or x>=kv_cache.shape[0]for x in physical):raise IndexError('CPU causal attention physical cache row invalid')
            # Keep an independent snapshot of referenced blocks. In the pinned
            # compat release cat([one_tensor]) returns that tensor unchanged;
            # retaining that alias would keep readers of mutable KV storage.
            # Never clone/contiguous the entire multi-layer cache allocation.
            blocks=[kv_cache[row]for row in physical]
            packed=(blocks[0].clone() if len(blocks)==1 else torch.cat(blocks,dim=1))[:,:length]
            k=packed[:,:,:self.head_size];v=packed[:,:,self.head_size:]
            if self.num_heads!=self.num_kv_heads:
                k=k.repeat_interleave(self.num_heads//self.num_kv_heads,dim=0)
                v=v.repeat_interleave(self.num_heads//self.num_kv_heads,dim=0)
            q=query[begin:end].transpose(0,1).to(torch.float32)
            scores=torch.matmul(q,k.transpose(1,2).to(torch.float32))*self.scale
            qpos=torch.arange(length-count,length,device=query.device,dtype=torch.int64)
            kpos=torch.arange(length,device=query.device,dtype=torch.int64)
            scores=scores.masked_fill(kpos[None,:]>qpos[:,None],float('-inf'))
            result=torch.matmul(scores.softmax(-1),v.to(torch.float32)).transpose(0,1).to(query.dtype)
            result.sync();plans.append((begin,end,result))
        for begin,end,result in plans:output[begin:end].copy_(result)
        output.sync();return output


class CPUCausalAttentionBackend(CPUAttentionBackend):
    supported_kv_cache_dtypes=['auto']
    @staticmethod
    def get_impl_cls():return Implementation
    @staticmethod
    def get_builder_cls():return Builder
    @classmethod
    def supports_non_causal(cls):return False
    @classmethod
    def supports_sliding_window(cls):return False
    @classmethod
    def supports_attn_type(cls,attn_type):return attn_type==AttentionType.DECODER



"""Source-bound V2 grammar bitmask application on actual backend tensors."""
from types import CodeType
import sys
from . import trace_replay as api
from .trace_input import _materialize,_boundaries

TARGET='vllm.v1.worker.gpu.structured_outputs'
_MARKER='_jittor_trace_grammar_mask'


def apply_mask(owner,logits,input_batch,grammar_req_ids,grammar_bitmask,build_mapping):
    if not grammar_req_ids:return
    import numpy as np
    torch=_materialize(logits,input_batch.cu_num_logits,owner.grammar_bitmask,owner.logits_indices)
    if (logits.ndim!=2 or logits.dtype not in(torch.float16,torch.bfloat16,torch.float32)
            or type(grammar_bitmask)is not np.ndarray or grammar_bitmask.dtype!=np.int32
            or grammar_bitmask.ndim!=2 or owner.mask_stride<1):
        raise ValueError('V2 grammar mask source/dtype changed')
    mapping=build_mapping(input_batch.req_ids,grammar_req_ids,input_batch.cu_num_logits_np,
        input_batch.num_draft_tokens_per_req,owner.num_bonus_tokens,owner.mask_stride)
    masks=grammar_bitmask.shape[0];vocab=logits.shape[1]
    if (len(mapping)!=masks or grammar_bitmask.shape[1]!=(vocab+31)//32
            or masks>owner.grammar_bitmask.shape[0] or masks>owner.logits_indices.numel()):
        raise ValueError('V2 grammar mask exceeds allocation')
    bounds=_boundaries(input_batch.cu_num_logits,len(input_batch.req_ids),logits.shape[0],torch)
    bitmask=torch.tensor(grammar_bitmask,dtype=torch.int32,device=logits.device)
    ids=torch.arange(vocab,dtype=torch.int64,device=logits.device);plans=[];seen=set()
    for i,offset in enumerate(mapping):
        request,position=divmod(offset,owner.mask_stride)
        if not 0<=request<len(bounds)-1:raise IndexError('V2 grammar request exceeds logits mapping')
        begin,end=bounds[request:request+2]
        if position>=end-begin:continue  # original adaptive-verification inactive row
        target=begin+position
        if target in seen:raise ValueError('V2 grammar mask aliases an active logit row')
        seen.add(target)
        from .trace_warmup import _prompt_membership
        allowed=_prompt_membership(bitmask[i],ids,torch)
        values=logits[target].masked_fill(~allowed,float('-inf'));values.sync()
        plans.append((target,values))
    owner.grammar_bitmask[:masks].copy_(bitmask)
    owner.logits_indices[:masks].copy_(torch.tensor(mapping,dtype=torch.int32,device=logits.device))
    for target,values in plans:logits[target]=values
    _materialize(logits,owner.grammar_bitmask,owner.logits_indices)


def patch(module):
    if not api.selected() or getattr(module,_MARKER,False):return False
    api._frontend();source,path=api._guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    helper=_verify_function(module,'_build_grammar_mapping',source,path)
    original=module.StructuredOutputsWorker.apply_grammar_bitmask
    compiled=compile(source,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
    cls=next(x for x in compiled.co_consts if isinstance(x,CodeType)and x.co_name=='StructuredOutputsWorker')
    code=next(x for x in cls.co_consts if isinstance(x,CodeType)and x.co_name=='apply_grammar_bitmask')
    if original.__code__!=code or original.__globals__ is not vars(module):raise RuntimeError('V2 grammar loaded method changed')
    def apply_grammar_bitmask(self,logits,input_batch,grammar_req_ids,grammar_bitmask):
        if type(input_batch)is not module.InputBatch:raise TypeError('V2 grammar requires original InputBatch')
        return apply_mask(self,logits,input_batch,grammar_req_ids,grammar_bitmask,helper)
    set_attr(module.StructuredOutputsWorker,'apply_grammar_bitmask',apply_grammar_bitmask)
    set_attr(module,_MARKER,True);return True

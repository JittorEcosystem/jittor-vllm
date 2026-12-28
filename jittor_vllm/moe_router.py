"""Fixed vLLM sqrt-softplus MoE routing on CUDA.

Native semantic reference: topk_softplus_sqrt_kernels.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
 e1c9ada378e923e45e3f19b0fca888865ee8ce329771e9348da2f8982c16ac67.
The original license is Apache-2.0; no Native source body is vendored here.
"""
from importlib import import_module
import math
import jittor as jt

_EXPERTS = frozenset((1,2,4,8,16,32,64,128,192,256,320,384,448,512,576))


from ._guards import check_disjoint_outputs, dtype_name, native_cuda, require_native_cuda_tensors


def _native_cuda():
    return native_cuda(jt)


def topk_softplus_sqrt(topk_weights, topk_indices, token_expert_indices,
                       gating_output, renormalize, routed_scaling_factor,
                       bias, input_ids, tid2eid, is_padding):
    # Admit Hash only with both operands; retain rejection of input-only calls.
    if (input_ids is None) != (tid2eid is None):
        raise NotImplementedError('MoE hash routing requires both input IDs and table')
    use_hash = tid2eid is not None
    tensors = (topk_weights, topk_indices, token_expert_indices, gating_output)
    if use_hash:tensors += (input_ids,tid2eid)
    if bias is not None:tensors += (bias,)
    if is_padding is not None:tensors += (is_padding,)
    require_native_cuda_tensors(tensors, 'MoE sqrt-softplus binding requires native CUDA tensors',

        'MoE router tensors must share a CUDA device', native_cuda_fn=_native_cuda, jittor_module=jt, reference=gating_output)
    if any(not t.is_contiguous() for t in tensors):
        raise NotImplementedError('MoE router requires contiguous tensors')
    if dtype_name(gating_output) not in ('float32','float16','bfloat16'):
        raise NotImplementedError('MoE logits require FP32/FP16/BF16')
    if dtype_name(topk_weights)!='float32' or dtype_name(token_expert_indices)!='int32':
        raise ValueError('MoE weights and source rows require FP32 and int32')
    if dtype_name(topk_indices) not in ('int32','int64'):
        raise NotImplementedError('MoE expert IDs require int32/int64')
    if len(gating_output.shape)!=2 or len(topk_weights.shape)!=2:
        raise ValueError('MoE logits/outputs must be matrices')
    rows,experts=(int(n) for n in gating_output.shape)
    if rows<1 or experts not in _EXPERTS:
        raise NotImplementedError('MoE requires nonempty rows and a Native supported expert count')
    k=int(topk_weights.shape[1]);shape=(rows,k)
    if (not 1<=k<=experts or tuple(topk_weights.shape)!=shape
            or tuple(topk_indices.shape)!=shape or tuple(token_expert_indices.shape)!=shape
            or rows*max(k,experts)>2147483647):
        raise ValueError('MoE output shape or int32 capacity differs from Native ABI')
    if use_hash:
        if dtype_name(input_ids) not in ('int32','int64') or dtype_name(tid2eid)!=dtype_name(input_ids):
            raise ValueError('MoE hash IDs and table must have matching int32/int64 dtype')
        if (tuple(input_ids.shape)!=(rows,) or len(tid2eid.shape)!=2
                or int(tid2eid.shape[0])<1 or int(tid2eid.shape[1])!=k):
            raise ValueError('MoE hash requires row IDs and a nonempty [vocab,topk] table')
    if bias is not None and (dtype_name(bias)!='float32' or tuple(bias.shape)!=(experts,)):
        raise ValueError('MoE correction bias must be an FP32 expert vector')
    if is_padding is not None and (dtype_name(is_padding)!='bool' or tuple(is_padding.shape)!=(rows,)):
        raise ValueError('MoE padding must be a bool row vector')
    if type(renormalize)is not bool or type(routed_scaling_factor)not in (float,int):
        raise TypeError('MoE renormalize/scale must be a bool and real scalar')
    if not math.isfinite(routed_scaling_factor) or abs(routed_scaling_factor)>3.4028234663852886e38:
        raise ValueError('MoE routed scale must be finite FP32')
    check_disjoint_outputs(tensors[:3], tensors[3:], 'MoE output storage must not overlap inputs or other outputs')
    if use_hash:
        _calculate_hash(topk_weights,topk_indices,gating_output,renormalize,
                        routed_scaling_factor,input_ids,tid2eid,is_padding)
    else:
        _calculate(topk_weights,topk_indices,token_expert_indices,gating_output,
                   renormalize,routed_scaling_factor,bias,is_padding)
    return None


def _calculate(weights_out, ids_out, source_out, logits, renorm, factor, bias, padding):
    torch = import_module('torch')
    if bias is not None and not bool(torch.isfinite(bias).all().item()):
        raise NotImplementedError('generic MoE router requires finite correction bias')
    rows, experts = logits.shape
    k = weights_out.shape[1]
    # Native explicitly uses CUDA __expf/__logf. Their FP32 tie levels differ
    # from a generic exp/log composite; preserve them before public selection.
    raw = torch.empty_like(logits, dtype=torch.float32)
    import_module('jittor_vllm.cuda_moe_router_scores').launch(logits, raw)
    choose = raw if bias is None else raw + bias.reshape(1,experts)
    if padding is not None:choose = torch.where(padding.reshape(rows,1),0.,choose)
    columns = torch.arange(experts,device=logits.device,dtype=torch.int64).reshape(1,experts)
    weights=[];indices=[];sources=[]
    total=torch.zeros(rows,device=logits.device,dtype=torch.float32)
    for rank in range(k):
        selected=torch.argmax(choose,dim=1)
        weight=torch.gather(choose,1,selected.reshape(rows,1)).reshape(rows)
        if bias is not None:
            correction=bias[selected]
            if padding is not None:correction=torch.where(padding,0.,correction)
            weight=weight-correction
        weights.append(weight);indices.append(selected if padding is None else torch.where(padding,-1,selected))
        sources.append(torch.arange(rows,device=logits.device,dtype=torch.int32)+rank*rows)
        total=total+weight
        choose=torch.where(columns==selected.reshape(rows,1),-10000.,choose)
    scale=torch.full((rows,),factor,device=logits.device,dtype=torch.float32)
    if renorm:scale=scale/torch.where(total>0.,total,1.)
    weights_out.copy_(torch.stack(weights,dim=1)*scale.reshape(rows,1))
    ids_out.copy_(torch.stack(indices,dim=1).to(ids_out.dtype))
    source_out.copy_(torch.stack(sources,dim=1))


def _calculate_hash(weights_out, ids_out, logits, renorm, factor, input_ids, table, padding):
    torch = import_module('torch')
    # Device checks precede every output write, including padded rows. Native
    # does not guard these ranges: rejection is Adapter admission, not parity.
    if bool(((input_ids < 0) | (input_ids >= table.shape[0])).any().item()):
        raise ValueError('MoE hash token ID is outside the table')
    if bool(((table < 0) | (table >= logits.shape[1])).any().item()):
        raise ValueError('MoE hash expert ID is outside logits')
    kernels = import_module('jittor_vllm.cuda_moe_router_scores')
    fast = (dtype_name(logits) == 'float32'
            and weights_out.shape[1] == 6 and renorm and logits.shape[1] in (256,384))
    scores = logits
    if not fast:
        scores = torch.empty_like(logits,dtype=torch.float32)
        kernels.launch(logits,scores)
    weights = torch.empty_like(weights_out)
    indices = torch.empty_like(ids_out)
    kernels.launch_hash(scores,weights,indices,input_ids,table,padding,
                        renorm,factor,logits.element_size(),fast)
    # Public copy_ owns storage versioning, aliases and pending readers. The
    # external kernel only writes newly allocated intermediates.
    weights_out.copy_(weights)
    ids_out.copy_(indices)
    # Source rows are deliberately neither passed to the kernel nor written.

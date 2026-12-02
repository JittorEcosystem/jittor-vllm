"""Real V2 sampler warmup operations using owned backend tensors."""
import math
from . import trace_replay as api
from .trace_input import _integer,_mapping,_materialize

PENALTIES='vllm.v1.worker.gpu.sample.penalties'
_MARKER='_jittor_trace_penalty_math'


def _histogram(ids, vocab, torch):
    # The generic compat bincount allocates through native jt.zeros/ones,
    # which has no input-device argument. This V2 provider owns the exact
    # unweighted integer histogram contract: allocate on the validated input
    # device before scatter-add, including an empty generated-token suffix.
    result = torch.zeros(vocab, dtype=torch.int64, device=ids.device)
    if ids.numel():
        result.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int64))
    return result


def _prompt_membership(words, ids, torch):
    # Signed int32 words retain their low32 bits after int64 conversion.
    # Mask the selected bit directly rather than shifting by a device tensor.
    word_index = ids // 32
    bit_index = ids - word_index * 32
    powers = torch.tensor(tuple(1 << bit for bit in range(32)),
                          dtype=torch.int64, device=ids.device)
    selected = words.gather(0, word_index).to(torch.int64)
    return (selected & powers.gather(0, bit_index)) != 0


def bincount(expanded_idx_mapping,all_token_ids,prompt_len,prefill_len,
             prompt_bin_mask,output_bin_counts,max_prefill_len):
    torch=_materialize(expanded_idx_mapping,all_token_ids,prompt_len,prefill_len,prompt_bin_mask,output_bin_counts)
    for value,ndim in ((all_token_ids,2),(prompt_len,1),(prefill_len,1),(prompt_bin_mask,2),(output_bin_counts,2)):
        _integer(value,torch,ndim)
    capacity,width=all_token_ids.shape;vocab=output_bin_counts.shape[1];words=(vocab+31)//32
    if (output_bin_counts.shape[0]!=capacity or prompt_bin_mask.shape!=(capacity,words)
            or prompt_len.shape!=(capacity,) or prefill_len.shape!=(capacity,)
            or type(max_prefill_len)is not int or not 0<=max_prefill_len<=width):
        raise ValueError('V2 prompt histogram allocation changed')
    rows=_mapping(expanded_idx_mapping,capacity,torch);plans=[]
    for row in rows:
        prompt,prefill=int(prompt_len[row]),int(prefill_len[row])
        if not 0<=prompt<=prefill<=max_prefill_len:raise IndexError('V2 prompt histogram length exceeds storage')
        ids=all_token_ids[row,:prefill].to(torch.int64)
        if bool(((ids<0)|(ids>=vocab)).any()):raise IndexError('V2 prompt histogram token exceeds vocabulary')
        seen=_histogram(ids[:prompt],vocab,torch)>0
        padded=torch.zeros(words*32,dtype=torch.int64,device=ids.device)
        padded[:vocab]=seen.to(torch.int64)
        # Exact request-independent bit weights, not a device LeftShift kernel.
        powers=torch.tensor(tuple(1 << bit for bit in range(32)),
                            dtype=torch.int64,device=ids.device)
        packed=(padded.reshape(words,32)*powers[None,:]).sum(1).to(prompt_bin_mask.dtype)
        counts=_histogram(ids[prompt:],vocab,torch).to(output_bin_counts.dtype)
        # Adopt native reduction results without relocation. Both histogram
        # allocations were explicitly placed before any arithmetic above.
        packed=torch.as_tensor(packed);counts=torch.as_tensor(counts)
        _materialize(packed,counts);plans.append((row,packed,counts))
    for row,packed,counts in plans:
        prompt_bin_mask[row]=packed;output_bin_counts[row]=counts
    _materialize(prompt_bin_mask,output_bin_counts)


def apply_penalties(logits,expanded_idx_mapping,token_ids,expanded_local_pos,
                    repetition_penalty,frequency_penalty,presence_penalty,
                    prompt_bin_mask,output_bin_counts):
    torch=_materialize(logits,expanded_idx_mapping,token_ids,expanded_local_pos,
        repetition_penalty,frequency_penalty,presence_penalty,prompt_bin_mask,output_bin_counts)
    if logits.ndim!=2 or logits.dtype not in(torch.float16,torch.bfloat16,torch.float32):
        raise ValueError('V2 penalties require floating logit rows')
    n,vocab=logits.shape;capacity=output_bin_counts.shape[0]
    for v,ndim in ((expanded_idx_mapping,1),(token_ids,1),(expanded_local_pos,1),(prompt_bin_mask,2),(output_bin_counts,2)):
        _integer(v,torch,ndim)
    if (expanded_idx_mapping.numel()!=n or token_ids.numel()!=n or expanded_local_pos.numel()!=n
            or output_bin_counts.shape!=(capacity,vocab) or prompt_bin_mask.shape!=(capacity,(vocab+31)//32)
            or any(x.shape!=(capacity,) or x.dtype!=torch.float32 for x in(repetition_penalty,frequency_penalty,presence_penalty))):
        raise ValueError('V2 penalty state dimensions disagree')
    vocab_ids=torch.arange(vocab,dtype=torch.int64,device=logits.device);plans=[]
    for i in range(n):
        row=int(expanded_idx_mapping[i]);pos=int(expanded_local_pos[i])
        if not 0<=row<capacity or not 0<=pos<=i:raise IndexError('V2 penalty request/local mapping invalid')
        if any(int(expanded_idx_mapping[j])!=row for j in range(i-pos,i+1)):
            raise ValueError('V2 draft penalties cross request boundaries')
        rep,freq,pres=[float(x[row])for x in(repetition_penalty,frequency_penalty,presence_penalty)]
        if rep<=0 or not all(math.isfinite(x)for x in(rep,freq,pres)):raise ValueError('Invalid V2 penalty value')
        if (rep,freq,pres)==(1.,0.,0.):continue
        counts=output_bin_counts[row].clone()
        for j in range(i-pos+1,i+1):
            token=int(token_ids[j])
            if not 0<=token<vocab:raise IndexError('V2 draft penalty token exceeds vocabulary')
            counts=counts+(vocab_ids==token).to(counts.dtype)
        used=counts>0
        prompt=_prompt_membership(prompt_bin_mask[row],vocab_ids,torch)
        values=logits[i].to(torch.float32)
        if rep!=1.:
            scale=torch.where(prompt|used,rep,1.)
            values=values*torch.where(values>0,1./scale,scale)
        values=values-freq*counts.to(torch.float32)-pres*used.to(torch.float32)
        values=values.to(logits.dtype);values.sync();plans.append((i,values))
    for i,values in plans:logits[i]=values
    logits.sync()


def patch_penalties(module):
    if not api.selected() or getattr(module,_MARKER,False):return False
    api._frontend();source,path=api._guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    for fn in(bincount,apply_penalties):_verify_function(module,fn.__name__,source,path)
    for fn in(bincount,apply_penalties):set_attr(module,fn.__name__,fn)
    # Adapted original classes keep an isolated globals snapshot. Publish
    # verified math providers before that snapshot is constructed.
    api.patch_sampling_backings(module)
    set_attr(module,_MARKER,True);return True

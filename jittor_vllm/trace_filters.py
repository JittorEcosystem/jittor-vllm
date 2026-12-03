"""Pinned V2 logit preprocessing; real Tensor math, no sampling substitute."""
from . import trace_replay as api
from .trace_input import _integer,_materialize

_MARKER='_jittor_trace_filter_math'


def _rows(logits,mapping,capacity,torch):
    _integer(mapping,torch,1)
    if logits.ndim!=2 or logits.dtype not in(torch.float16,torch.bfloat16,torch.float32)or mapping.numel()!=logits.shape[0]:
        raise ValueError('V2 filter logit geometry changed')
    rows=[int(x)for x in mapping]
    if any(x<0 or x>=capacity for x in rows):raise IndexError('V2 filter request mapping exceeds allocation')
    return rows


def apply_temperature(logits,expanded_idx_mapping,temperature):
    torch=_materialize(logits,expanded_idx_mapping,temperature)
    if temperature.ndim!=1 or temperature.dtype!=torch.float32:raise ValueError('V2 temperature storage changed')
    rows=_rows(logits,expanded_idx_mapping,temperature.numel(),torch);plans=[]
    for i,row in enumerate(rows):
        value=temperature[row]
        if not bool(torch.isfinite(value))or float(value)<0:raise ValueError('V2 temperature must be finite and nonnegative')
        if float(value)not in(0.,1.):
            result=(logits[i].to(torch.float32)/value).to(logits.dtype);result.sync();plans.append((i,result))
    for i,result in plans:logits[i]=result
    logits.sync()


def apply_min_p(logits,expanded_idx_mapping,min_p):
    torch=_materialize(logits,expanded_idx_mapping,min_p)
    if min_p.ndim!=1 or min_p.dtype!=torch.float32:raise ValueError('V2 min-p storage changed')
    rows=_rows(logits,expanded_idx_mapping,min_p.numel(),torch);plans=[]
    for i,row in enumerate(rows):
        value=min_p[row]
        if not bool(torch.isfinite(value))or not 0<=float(value)<=1:raise ValueError('V2 min-p must be in [0,1]')
        if float(value):
            threshold=logits[i].max().to(torch.float32)+torch.log(value)
            result=logits[i].masked_fill(logits[i]<threshold,float('-inf'));result.sync();plans.append((i,result))
    for i,result in plans:logits[i]=result
    logits.sync()


def apply_logit_bias(logits,expanded_idx_mapping,pos,num_allowed_token_ids,allowed_token_ids,
                     num_logit_bias,logit_bias_token_ids,logit_bias,min_lens,num_stop_token_ids,
                     restore_when_all_masked,stop_token_ids,check_all_masked_rows=False):
    torch=_materialize(logits,expanded_idx_mapping,pos,num_allowed_token_ids,allowed_token_ids,
        num_logit_bias,logit_bias_token_ids,logit_bias,min_lens,num_stop_token_ids,restore_when_all_masked,stop_token_ids)
    capacity=num_allowed_token_ids.numel();rows=_rows(logits,expanded_idx_mapping,capacity,torch)
    _integer(pos,torch,1)
    if pos.shape!=expanded_idx_mapping.shape or type(check_all_masked_rows)is not bool:raise ValueError('V2 bias position/flag changed')
    for v in(num_allowed_token_ids,num_logit_bias,min_lens,num_stop_token_ids,restore_when_all_masked):
        _integer(v,torch,1)
        if v.shape!=(capacity,):raise ValueError('V2 bias request capacity changed')
    for v in(allowed_token_ids,logit_bias_token_ids,stop_token_ids):
        _integer(v,torch,2)
        if v.shape[0]!=capacity:raise ValueError('V2 bias token capacity changed')
    if logit_bias.shape!=logit_bias_token_ids.shape or logit_bias.dtype!=torch.float32:raise ValueError('V2 bias value storage changed')
    vocab=logits.shape[1];ids=torch.arange(vocab,dtype=torch.int64,device=logits.device);plans=[]
    for i,row in enumerate(rows):
        values=logits[i].clone()
        allowed,biases,stops=[int(v[row])for v in(num_allowed_token_ids,num_logit_bias,num_stop_token_ids)]
        if (not 0<=allowed<=allowed_token_ids.shape[1] or not 0<=biases<=logit_bias_token_ids.shape[1]
                or not 0<=stops<=stop_token_ids.shape[1]or int(pos[i])<0):raise IndexError('V2 bias count/position invalid')
        for table,count in((allowed_token_ids,allowed),(logit_bias_token_ids,biases),(stop_token_ids,stops)):
            if bool(((table[row,:count]<0)|(table[row,:count]>=vocab)).any()):raise IndexError('V2 bias token outside vocabulary')
        if allowed:
            keep=torch.zeros(vocab,dtype=torch.bool,device=logits.device)
            keep[allowed_token_ids[row,:allowed].to(torch.int64)]=True
            values=values.masked_fill(~keep,float('-inf'))
        for j in range(biases):
            token=int(logit_bias_token_ids[row,j])
            values[token]=values[token]+logit_bias[row,j]
        if stops and int(pos[i])+1<int(min_lens[row]):
            stop=stop_token_ids[row,:stops].to(torch.int64)
            saved=values.gather(0,stop).clone();saved.sync()
            values[stop]=float('-inf')
            if check_all_masked_rows and int(restore_when_all_masked[row]) and bool((values==float('-inf')).all()):
                # Restore only finite stop logits, matching the original
                # structured-output/min-token deadlock recovery branch.
                for j in range(stops):
                    if bool(torch.isfinite(saved[j])):values[int(stop[j])]=saved[j]
        values=values.to(logits.dtype);values.sync();plans.append((i,values))
    for i,values in plans:logits[i]=values
    logits.sync()


def apply_bad_words(logits,expanded_idx_mapping,bad_word_token_ids,bad_word_offsets,num_bad_words,
                    all_token_ids,prompt_len,total_len,input_ids,expanded_local_pos,max_num_bad_words):
    torch=_materialize(logits,expanded_idx_mapping,bad_word_token_ids,bad_word_offsets,num_bad_words,
        all_token_ids,prompt_len,total_len,input_ids,expanded_local_pos)
    capacity=all_token_ids.shape[0];rows=_rows(logits,expanded_idx_mapping,capacity,torch)
    for v,ndim in((bad_word_token_ids,2),(bad_word_offsets,2),(num_bad_words,1),(all_token_ids,2),
                  (prompt_len,1),(total_len,1),(input_ids,1),(expanded_local_pos,1)):_integer(v,torch,ndim)
    if (any(v.shape[0]!=capacity for v in(bad_word_token_ids,bad_word_offsets,num_bad_words,prompt_len,total_len))
            or input_ids.shape!=expanded_idx_mapping.shape or expanded_local_pos.shape!=expanded_idx_mapping.shape
            or type(max_num_bad_words)is not int or max_num_bad_words<0):raise ValueError('V2 bad-word state dimensions changed')
    plans=[]
    for i,row in enumerate(rows):
        count=int(num_bad_words[row]);local=int(expanded_local_pos[i]);prompt=int(prompt_len[row]);total=int(total_len[row])
        if (not 0<=count<=min(max_num_bad_words,bad_word_offsets.shape[1]-1)
                or not 0<=prompt<=total<=all_token_ids.shape[1]or not 0<=local<=i):raise IndexError('V2 bad-word count/history invalid')
        if any(int(expanded_idx_mapping[j])!=row for j in range(i-local,i+1)):raise ValueError('V2 bad-word draft crosses request boundary')
        values=logits[i].clone();output_len=total-prompt;effective_len=output_len+local
        for j in range(count):
            start,end=int(bad_word_offsets[row,j]),int(bad_word_offsets[row,j+1])
            if not 0<=start<end<=bad_word_token_ids.shape[1]:raise IndexError('V2 bad-word offsets invalid')
            word=bad_word_token_ids[row,start:end]
            if bool(((word<0)|(word>=logits.shape[1])).any()):raise IndexError('V2 bad-word token outside vocabulary')
            prefix=end-start-1
            if prefix>effective_len:continue
            match=True
            for k in range(prefix):
                history_pos=effective_len-prefix+k
                actual=(input_ids[i-local+history_pos-output_len+1]if history_pos>=output_len
                        else all_token_ids[row,prompt+history_pos])
                # Comparison executes on the real backend, including draft
                # suffixes. Only the bounded control decision is synchronized.
                if not bool(actual==word[k]):match=False;break
            if match:values[int(word[-1])]=float('-inf')
        values.sync();plans.append((i,values))
    for i,values in plans:logits[i]=values
    logits.sync()


def patch(module,names,backing=False):
    if not api.selected()or getattr(module,_MARKER,False):return False
    api._frontend();source,path=api._guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    for name in names:_verify_function(module,name,source,path)
    for name in names:set_attr(module,name,globals()[name])
    if backing:api.patch_sampling_backings(module)
    set_attr(module,_MARKER,True);return True

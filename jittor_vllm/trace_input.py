"""Synchronous, source-qualified V2 input and request-state updates.

Only the original kernel submission functions are replaced. Metadata routing
uses bounded scalar reads; token/position/counter arithmetic uses the active
frontend and backend allocations. This is neither UVA nor graph capture.
"""
from . import trace_replay as api

TARGET = 'vllm.v1.worker.gpu.input_batch'
_MARKER = '_jittor_explicit_trace_inputs'


def _materialize(*values):
    values = tuple(v for v in values if v is not None)
    jt, torch = api._tensors(*values)
    for value in values:
        value.sync()
    return torch


def _integer(value, torch, ndim=None):
    if value.dtype not in (torch.int32, torch.int64) or (ndim is not None and value.ndim != ndim):
        raise ValueError('V2 input metadata requires integer shape/dtype')


def _mapping(mapping, capacity, torch, negative=False):
    _integer(mapping, torch, 1)
    rows = [int(x) for x in mapping]
    used = [x for x in rows if x >= 0]
    if (any(x >= capacity or (x < 0 and not negative) for x in rows)
            or len(set(used)) != len(used)):
        raise IndexError('V2 request mapping is out of bounds or aliases a request')
    return rows


def _boundaries(starts, n, capacity, torch):
    _integer(starts, torch, 1)
    result = [int(x) for x in starts]
    if (len(result) < n + 1 or result[0] != 0
            or any(a > b for a, b in zip(result, result[1:]))
            or result[n] > capacity or any(x != result[n] for x in result[n + 1:])):
        raise ValueError('V2 cumulative boundaries exceed their allocation')
    return result[:n + 1]


def prepare_prefill_inputs(input_ids, next_prefill_tokens, idx_mapping,
                           query_start_loc, all_token_ids, prefill_len,
                           num_computed_tokens):
    torch = _materialize(input_ids, next_prefill_tokens, idx_mapping,
                         query_start_loc, all_token_ids, prefill_len, num_computed_tokens)
    for value, ndim in ((input_ids, 1), (next_prefill_tokens, 2), (all_token_ids, 2),
                        (prefill_len, 1), (num_computed_tokens, 1)):
        _integer(value, torch, ndim)
    capacity, width = all_token_ids.shape
    if (prefill_len.shape != (capacity,) or num_computed_tokens.shape != (capacity,)
            or next_prefill_tokens.shape[1] != capacity):
        raise ValueError('V2 prefill state dimensions disagree')
    rows = _mapping(idx_mapping, capacity, torch)
    boundaries = _boundaries(query_start_loc, len(rows), input_ids.numel(), torch)
    plans = []
    for batch, row in enumerate(rows):
        done, length = int(num_computed_tokens[row]), int(prefill_len[row])
        if not 0 <= done <= width or not 0 <= length <= width:
            raise IndexError('V2 prefill length exceeds token storage')
        if done >= length:
            continue
        start, end = boundaries[batch:batch + 2]
        after = done + end - start
        if after > width:
            raise IndexError('V2 prefill query crosses its token allocation')
        values = all_token_ids[row, done:after].clone()
        lookahead = torch.zeros(next_prefill_tokens.shape[0], dtype=next_prefill_tokens.dtype,
                                device=next_prefill_tokens.device)
        count = min(lookahead.numel(), max(0, length - after))
        if count:
            lookahead[:count] = all_token_ids[row, after:after + count]
        _materialize(values, lookahead)
        plans.append((row, start, end, values, lookahead))
    for row, start, end, values, lookahead in plans:
        input_ids[start:end] = values
        next_prefill_tokens[:, row] = lookahead
    _materialize(input_ids, next_prefill_tokens)


def prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens):
    torch = _materialize(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)
    for v in (num_computed_tokens, pos, seq_lens):
        _integer(v, torch, 1)
    if pos.dtype != torch.int64 or idx_mapping.numel() > seq_lens.numel():
        raise ValueError('V2 position/sequence allocation changed')
    rows = _mapping(idx_mapping, num_computed_tokens.numel(), torch)
    boundaries = _boundaries(query_start_loc, len(rows), pos.numel(), torch)
    plans = []
    for batch, row in enumerate(rows):
        done = int(num_computed_tokens[row]); start, end = boundaries[batch:batch + 2]
        if done < 0 or done + end - start > 2**31 - 1:
            raise ValueError('V2 computed-token count is invalid')
        values = torch.arange(done, done + end - start, dtype=torch.int64, device=pos.device)
        plans.append((batch, start, end, done + end - start, values))
    for batch, start, end, length, values in plans:
        pos[start:end] = values
        seq_lens[batch] = length
    seq_lens[len(rows):].zero_()
    _materialize(pos, seq_lens)


def expand_idx_mapping(idx_mapping, total_num_logits, cu_num_logits, max_expand_len):
    torch = _materialize(idx_mapping, cu_num_logits)
    _integer(idx_mapping, torch, 1)
    if type(total_num_logits) is not int or total_num_logits < 0 or type(max_expand_len) is not int or max_expand_len < 1:
        raise ValueError('Invalid V2 expanded-logit allocation')
    boundaries = _boundaries(cu_num_logits, idx_mapping.numel(), total_num_logits, torch)
    if boundaries[-1] != total_num_logits or any(b - a > max_expand_len for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError('V2 expanded-logit boundaries disagree')
    mapping = torch.empty(total_num_logits, dtype=idx_mapping.dtype, device=idx_mapping.device)
    local = torch.empty(total_num_logits, dtype=torch.int32, device=idx_mapping.device)
    for batch, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        mapping[start:end] = idx_mapping[batch]
        local[start:end] = torch.arange(end - start, dtype=torch.int32, device=idx_mapping.device)
    _materialize(mapping, local)
    return mapping, local


def combine_sampled_and_draft_tokens(input_ids, idx_mapping, last_sampled_tokens,
                                     query_start_loc, seq_lens, prefill_len,
                                     draft_tokens, cu_num_logits, num_logits,
                                     num_new_sampled_tokens=1):
    torch = _materialize(input_ids, idx_mapping, last_sampled_tokens, query_start_loc,
                         seq_lens, prefill_len, draft_tokens, cu_num_logits)
    for v, ndim in ((input_ids, 1), (seq_lens, 1), (prefill_len, 1), (draft_tokens, 2)):
        _integer(v, torch, ndim)
    _integer(last_sampled_tokens, torch)
    capacity = prefill_len.numel()
    if (last_sampled_tokens.shape not in ((capacity,), (capacity, 1))
            or draft_tokens.shape[0] != capacity or seq_lens.numel() < idx_mapping.numel()
            or type(num_logits) is not int or num_logits < 0
            or type(num_new_sampled_tokens) is not int or num_new_sampled_tokens not in (0, 1)):
        raise ValueError('V2 sampled/draft state dimensions disagree')
    rows = _mapping(idx_mapping, capacity, torch)
    starts = _boundaries(query_start_loc, len(rows), input_ids.numel(), torch)
    logits = _boundaries(cu_num_logits, len(rows), num_logits, torch)
    if logits[-1] != num_logits:
        raise ValueError('V2 logit count disagrees with cumulative counts')
    indices = torch.empty(num_logits, dtype=torch.int64, device=input_ids.device)
    plans = []
    for batch, row in enumerate(rows):
        a, b = logits[batch:batch + 2]; count = b - a
        start, end = starts[batch:batch + 2]; first = end - count
        drafts = count - num_new_sampled_tokens
        if count < num_new_sampled_tokens or first < start or drafts > draft_tokens.shape[1]:
            raise ValueError('V2 sampled/draft logits exceed query allocation')
        length, prompt = int(seq_lens[batch]), int(prefill_len[row])
        last = last_sampled_tokens.reshape(capacity)[row].clone()
        values = draft_tokens[row, :drafts].clone()
        _materialize(last, values)
        plans.append((a, b, first, end, length, prompt, last, values))
    for a, b, first, end, length, prompt, last, values in plans:
        indices[a:b] = torch.arange(first, end, dtype=torch.int64, device=input_ids.device)
        if length <= prompt:
            continue
        # Preserve upstream prompt-tail slots when a query straddles the
        # prefill boundary; a sampled token belongs only in a generated slot.
        if num_new_sampled_tokens and length - (b - a) >= prompt:
            input_ids[first] = last
        if values.numel():
            input_ids[end - values.numel():end] = values
    _materialize(input_ids, indices)
    return indices


def post_update(idx_mapping, num_computed_tokens, last_sampled_tokens,
                output_bin_counts, sampled_tokens, num_sampled, num_rejected,
                query_start_loc, all_token_ids, total_len):
    torch = _materialize(idx_mapping, num_computed_tokens, last_sampled_tokens,
                         output_bin_counts, sampled_tokens, num_sampled, num_rejected,
                         query_start_loc, all_token_ids, total_len)
    for v, ndim in ((num_computed_tokens, 1), (sampled_tokens, 2), (num_sampled, 1),
                    (num_rejected, 1), (all_token_ids, 2), (total_len, 1)):
        _integer(v, torch, ndim)
    _integer(last_sampled_tokens, torch)
    capacity, width = all_token_ids.shape
    rows = _mapping(idx_mapping, capacity, torch, negative=True)
    n = len(rows)
    if (num_computed_tokens.shape != (capacity,) or total_len.shape != (capacity,)
            or last_sampled_tokens.shape not in ((capacity,), (capacity, 1))
            or sampled_tokens.shape[0] != n or num_sampled.shape != (n,) or num_rejected.shape != (n,)):
        raise ValueError('V2 post-update state dimensions disagree')
    if output_bin_counts is not None:
        _integer(output_bin_counts, torch, 2)
        if output_bin_counts.shape[0] != capacity:
            raise ValueError('V2 output-bin request capacity changed')
    starts = None if query_start_loc is None else _boundaries(query_start_loc, n, 2**31 - 1, torch)
    plans = []
    for batch, row in enumerate(rows):
        if row < 0:
            continue
        length, count, rejected = int(total_len[row]), int(num_sampled[batch]), int(num_rejected[batch])
        query = 0 if starts is None else starts[batch + 1] - starts[batch]
        done = int(num_computed_tokens[row])
        if (not 0 <= count <= sampled_tokens.shape[1] or not 0 <= length <= width - count
                or rejected < 0 or (starts is not None and rejected > query)
                or not 0 <= done + query - rejected <= width):
            raise IndexError('V2 post-update count exceeds request storage')
        values = sampled_tokens[batch, :count].clone()
        _materialize(values)
        if bool((values < 0).any()) or (output_bin_counts is not None and bool((values >= output_bin_counts.shape[1]).any())):
            raise IndexError('V2 sampled token exceeds the output-bin vocabulary')
        plans.append((row, length, count, done + query - rejected, values))
    for row, length, count, computed, values in plans:
        if count:
            if last_sampled_tokens.ndim == 2:
                last_sampled_tokens[row, 0] = values[-1]
            else:
                last_sampled_tokens[row] = values[-1]
            all_token_ids[row, length:length + count] = values
            total_len[row] = length + count
            if output_bin_counts is not None:
                # Repeated tokens are accumulated, not advanced-index assigned.
                for token in values:
                    column = int(token)
                    output_bin_counts[row, column] = output_bin_counts[row, column] + 1
        num_computed_tokens[row] = computed
    _materialize(num_computed_tokens, last_sampled_tokens, all_token_ids, total_len, output_bin_counts)


def post_update_num_computed_tokens(idx_mapping, num_computed_tokens, query_start_loc):
    torch = _materialize(idx_mapping, num_computed_tokens, query_start_loc)
    _integer(num_computed_tokens, torch, 1)
    rows = _mapping(idx_mapping, num_computed_tokens.numel(), torch)
    starts = _boundaries(query_start_loc, len(rows), 2**31 - 1, torch)
    plans = [(row, int(num_computed_tokens[row]) + starts[i + 1] - starts[i]) for i, row in enumerate(rows)]
    if any(value < 0 or value > 2**31 - 1 for _, value in plans):
        raise ValueError('V2 computed-token update overflow')
    for row, value in plans:
        num_computed_tokens[row] = value
    _materialize(num_computed_tokens)


def patch(module):
    if not api.selected() or getattr(module, _MARKER, False):
        return False
    api._frontend()
    source, path = api._guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    functions = (prepare_prefill_inputs, prepare_pos_seq_lens, expand_idx_mapping,
                 combine_sampled_and_draft_tokens, post_update, post_update_num_computed_tokens)
    # Verify every original callable before publishing any replacement.
    for fn in functions:
        _verify_function(module, fn.__name__, source, path)
    api.patch_sampled_counts(module)
    for fn in functions:
        set_attr(module, fn.__name__, fn)
    set_attr(module, _MARKER, True)
    return True


def get_prompt_logprobs_token_ids(num_tokens,query_start_loc,idx_mapping,num_computed_tokens,all_token_ids):
    torch=_materialize(query_start_loc,idx_mapping,num_computed_tokens,all_token_ids)
    _integer(num_computed_tokens,torch,1);_integer(all_token_ids,torch,2)
    capacity,width=all_token_ids.shape
    if type(num_tokens)is not int or num_tokens<0 or num_computed_tokens.shape!=(capacity,):
        raise ValueError('V2 prompt logprob allocation changed')
    rows=_mapping(idx_mapping,capacity,torch)
    bounds=_boundaries(query_start_loc,len(rows),num_tokens,torch)
    if bounds[-1]!=num_tokens:raise ValueError('V2 prompt logprob token count disagrees')
    result=torch.empty(num_tokens,dtype=torch.int64,device=idx_mapping.device);plans=[]
    for i,row in enumerate(rows):
        begin,end=bounds[i:i+2];done=int(num_computed_tokens[row]);start=done+1
        if not 0<=done<=width or (end>begin and start+end-begin>width):
            raise IndexError('V2 shifted prompt logprob target exceeds token storage')
        if end>begin:plans.append((begin,end,all_token_ids[row,start:start+end-begin].to(torch.int64)))
    for begin,end,values in plans:result[begin:end]=values
    _materialize(result);return result


def patch_prompt_logprobs(module):
    if not api.selected()or getattr(module,'_jittor_trace_prompt_ids',False):return False
    api._frontend();source,path=api._guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    _verify_function(module,'get_prompt_logprobs_token_ids',source,path)
    set_attr(module,'get_prompt_logprobs_token_ids',get_prompt_logprobs_token_ids)
    set_attr(module,'_jittor_trace_prompt_ids',True);return True

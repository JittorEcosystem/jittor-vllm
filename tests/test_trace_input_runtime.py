"""Original V2 RequestState/input functions with genuine CPU Tensor storage."""
import pytest
import torch
from vllm.v1.worker.gpu import input_batch as original
from vllm.v1.worker.gpu.states import RequestState
from jittor_vllm import trace_input as api

pytestmark = pytest.mark.runtime


def tensor(values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype, device='cpu')


def state():
    result = RequestState(3,16,16,2,32,torch.device('cpu'),num_prefill_lookahead=3)
    result.add_request('a',4,[1,2,3,4],0,8)
    result.add_request('b',2,[7,8],0,8)
    result.apply_staged_writes()
    return result


def prepare(s, rows, starts):
    mapping=tensor(rows,torch.int64);boundaries=tensor(starts)
    buffers=original.InputBuffers(3,16,torch.device('cpu'))
    buffers.input_ids.fill_(99);buffers.positions.fill_(88);buffers.seq_lens.fill_(77)
    original.prepare_prefill_inputs(buffers.input_ids,s.next_prefill_tokens,mapping,boundaries,
        s.all_token_ids.gpu,s.prefill_len.gpu,s.num_computed_tokens.gpu)
    original.prepare_pos_seq_lens(mapping,boundaries,s.num_computed_tokens.gpu,buffers.positions,buffers.seq_lens)
    return buffers,mapping,boundaries


def test_actual_chunked_prefill_lookahead_positions_and_padding():
    s=state();b,m,q=prepare(s,[2,1],[0,2,4,4])
    assert b.input_ids.tolist()==[1,2,7,8]+[99]*12
    assert b.positions.tolist()==[0,1,0,1]+[88]*12
    assert b.seq_lens.tolist()==[2,2,0]
    assert s.next_prefill_tokens.tolist()==[[0,0,3],[0,0,4],[0,0,0]]
    indices=original.combine_sampled_and_draft_tokens(b.input_ids,m,s.last_sampled_tokens,q,
        b.seq_lens,s.prefill_len.gpu,s.draft_tokens,tensor([0,1,2]),2)
    assert indices.tolist()==[1,3] and b.input_ids[:4].tolist()==[1,2,7,8]


def test_prefill_to_decode_postupdate_uses_same_original_state():
    s=state();b,m,q=prepare(s,[2,1],[0,4,6])
    samples=tensor([[9],[6]],torch.int64)
    nums,rejected=original.get_num_sampled_and_rejected(tensor([1,1]),b.seq_lens[:2],tensor([0,1,2]),m,s.prefill_len.gpu)
    bins=torch.zeros(3,32,dtype=torch.int32,device='cpu')
    original.post_update(m,s.num_computed_tokens.gpu,s.last_sampled_tokens,bins,samples,nums,rejected,q,s.all_token_ids.gpu,s.total_len.gpu)
    assert s.total_len.gpu.tolist()==[0,3,5]
    assert s.num_computed_tokens.gpu.tolist()==[0,2,4]
    assert s.last_sampled_tokens.tolist()==[[0],[6],[9]]
    assert s.all_token_ids.gpu[2,:5].tolist()==[1,2,3,4,9]
    assert int(bins[2,9])==1 and int(bins[1,6])==1
    b,m,q=prepare(s,[1,2],[0,1,2])
    idx=original.combine_sampled_and_draft_tokens(b.input_ids,m,s.last_sampled_tokens,q,
        b.seq_lens,s.prefill_len.gpu,s.draft_tokens,tensor([0,1,2]),2)
    assert b.input_ids[:2].tolist()==[6,9] and b.positions[:2].tolist()==[2,4]
    assert idx.tolist()==[0,1]
    # Removing and reusing a slot must clear the prior prompt/state through
    # the original RequestState add/apply path, not a separate fake owner.
    assert s.remove_request('a')==2
    s.add_request('c',1,[5],0,2);s.apply_staged_writes()
    assert int(s.total_len.gpu[2])==1 and int(s.num_computed_tokens.gpu[2])==0


def test_chunked_prefill_suppresses_premature_samples():
    s=state();b,m,q=prepare(s,[2],[0,2])
    nums,rejected=original.get_num_sampled_and_rejected(tensor([1]),b.seq_lens[:1],tensor([0,1]),m,s.prefill_len.gpu)
    assert nums.tolist()==[0] and rejected.tolist()==[0]
    original.post_update(m,s.num_computed_tokens.gpu,s.last_sampled_tokens,None,tensor([[9]],torch.int64),nums,rejected,q,s.all_token_ids.gpu,s.total_len.gpu)
    assert int(s.total_len.gpu[2])==4 and int(s.num_computed_tokens.gpu[2])==2
    b,m,q=prepare(s,[2],[0,2]);assert b.input_ids[:2].tolist()==[3,4]
    assert b.positions[:2].tolist()==[2,3]


def test_draft_expansion_prompt_tail_and_bonus_token():
    ids=tensor([1,2,3,4,99,99,99,99]);mapping=tensor([0,1],torch.int64)
    starts=tensor([0,4,8]);seq=tensor([4,8]);prefill=tensor([4,5])
    last=tensor([[7],[8]],torch.int64);draft=tensor([[9,10],[11,12]],torch.int64)
    idx=original.combine_sampled_and_draft_tokens(ids,mapping,last,starts,seq,prefill,draft,tensor([0,1,4]),4)
    assert idx.tolist()==[3,5,6,7] and ids.tolist()==[1,2,3,4,99,8,11,12]
    expanded,local=original.expand_idx_mapping(mapping,4,tensor([0,1,4]),3)
    assert expanded.tolist()==[0,1,1,1] and local.tolist()==[0,0,1,2]
    # A query that crosses the prompt boundary retains its real prompt tail.
    ids=tensor([4,99]);idx=original.combine_sampled_and_draft_tokens(ids,tensor([0],torch.int64),tensor([[8]],torch.int64),tensor([0,2]),tensor([5]),tensor([4]),tensor([[11]],torch.int64),tensor([0,2]),2)
    assert ids.tolist()==[4,11] and idx.tolist()==[0,1]


def test_post_update_rejection_negative_rows_and_repeated_bin_tokens():
    s=state();bins=torch.zeros(3,32,dtype=torch.int32,device='cpu')
    original.post_update(tensor([2,-1],torch.int64),s.num_computed_tokens.gpu,s.last_sampled_tokens,bins,
        tensor([[9,9,10],[99,99,99]],torch.int64),tensor([3,3]),tensor([1,999]),tensor([0,4,8]),s.all_token_ids.gpu,s.total_len.gpu)
    assert int(s.total_len.gpu[2])==7 and int(s.num_computed_tokens.gpu[2])==3
    assert s.all_token_ids.gpu[2,:7].tolist()==[1,2,3,4,9,9,10]
    assert int(bins[2,9])==2 and int(bins[2,10])==1 and int(s.last_sampled_tokens[2,0])==10
    original.post_update_num_computed_tokens(tensor([1,2],torch.int64),s.num_computed_tokens.gpu,tensor([0,2,3]))
    assert s.num_computed_tokens.gpu.tolist()==[0,2,4]


@pytest.mark.parametrize('fault',['duplicate','range','boundary','overflow','token','rejected'])
def test_post_update_invalid_input_never_changes_any_destination(fault):
    s=state();mapping=tensor([2,1],torch.int64);samples=tensor([[9],[6]],torch.int64)
    nums=tensor([1,1]);reject=tensor([0,0]);q=tensor([0,4,6])
    if fault=='duplicate':mapping=tensor([2,2],torch.int64)
    if fault=='range':mapping=tensor([2,3],torch.int64)
    if fault=='boundary':q=tensor([0,4,3])
    if fault=='overflow':nums=tensor([1,2])
    if fault=='token':samples=tensor([[9],[-1]],torch.int64)
    if fault=='rejected':reject=tensor([0,3])
    before=[x.tolist() for x in (s.num_computed_tokens.gpu,s.total_len.gpu,s.last_sampled_tokens,s.all_token_ids.gpu)]
    with pytest.raises((ValueError,IndexError)):original.post_update(mapping,s.num_computed_tokens.gpu,s.last_sampled_tokens,None,samples,nums,reject,q,s.all_token_ids.gpu,s.total_len.gpu)
    assert before==[x.tolist() for x in (s.num_computed_tokens.gpu,s.total_len.gpu,s.last_sampled_tokens,s.all_token_ids.gpu)]


def test_original_callable_or_source_drift_refused(monkeypatch):
    monkeypatch.setattr(original,api._MARKER,False)
    monkeypatch.setattr(original,'post_update',lambda *a:None)
    with pytest.raises(RuntimeError,match='loaded callable|function code|changed'):api.patch(original)


def test_unselected_cpu_or_acl_profile_never_patches(monkeypatch):
    monkeypatch.delenv('JITTOR_VLLM_TRACE_REPLAY_COMPONENT')
    assert api.patch(original) is False


def test_prefill_query_can_cross_prompt_tail_before_draft_replacement():
    s=state();s.num_computed_tokens.gpu[2]=3
    b,m,q=prepare(s,[2],[0,2])
    assert b.input_ids[:2].tolist()==[4,0]
    assert s.next_prefill_tokens[:,2].tolist()==[0,0,0]
    s.draft_tokens[2,0]=11
    original.combine_sampled_and_draft_tokens(b.input_ids,m,s.last_sampled_tokens,q,b.seq_lens,
        s.prefill_len.gpu,s.draft_tokens,tensor([0,2]),2)
    assert b.input_ids[:2].tolist()==[4,11]


def test_real_frontend_rejects_foreign_storage_before_reading_metadata():
    class Foreign:
        device='cpu'
        dtype=torch.int32
        def sync(self):raise AssertionError('foreign sync must not be executed')
    with pytest.raises(TypeError,match='genuine active frontend'):
        original.prepare_pos_seq_lens(Foreign(),tensor([0]),tensor([0]),tensor([],torch.int64),tensor([]))


def test_original_dummy_context_updates_real_buffers_and_block_rows():
    from vllm.v1.worker.gpu.block_table import BlockTables
    blocks=BlockTables([4],3,16,[4],torch.device('cpu'),[2])
    buffers=original.InputBuffers(3,16,torch.device('cpu'))
    batch=original.InputBatch.make_dummy(2,5,buffers,max_query_len=3)
    original.set_dummy_context(batch,blocks,3,8,16)
    assert batch.positions.tolist()==[3,4,3,4,5]
    assert batch.seq_lens.tolist()==[5,6]
    assert batch.seq_lens_cpu_upper_bound.tolist()==[5,6]
    assert batch.num_computed_tokens_np.tolist()==[3,3]
    assert blocks.input_block_tables[0][:2,:3].tolist()==[[0,1,2],[3,4,5]]


@pytest.mark.parametrize('remove_weight',[False,True])
def test_source_bound_cpu_gemm_retains_real_weights_and_functional_semantics(remove_weight):
    from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
    layer=torch.nn.Linear(3,2,bias=True)
    with torch.no_grad():
        layer.weight.copy_(tensor([[1.,2.,3.],[-1.,0.,2.]],torch.float32))
        layer.bias.copy_(tensor([0.5,-0.5],torch.float32))
    held=layer.weight;before=held.clone()
    dispatch_cpu_unquantized_gemm(layer,remove_weight)
    x=tensor([[2.,3.,4.]],torch.float32)
    assert layer.cpu_linear(x,layer.weight,layer.bias).tolist()==[[20.5,5.5]]
    assert layer.weight is held and layer.weight.tolist()==before.tolist()
    # A new weight argument must be consumed, not a stale packed snapshot.
    assert layer.cpu_linear(x,torch.zeros_like(held),layer.bias).tolist()==[[0.5,-0.5]]


def test_cpu_gemm_rejects_foreign_packed_or_quantized_weights():
    from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
    class Layer:
        weight=object()
    with pytest.raises(TypeError,match='genuine'):dispatch_cpu_unquantized_gemm(Layer(),False)
    layer=torch.nn.Linear(3,2)
    with pytest.raises(TypeError):dispatch_cpu_unquantized_gemm(layer,1)


def test_original_runner_block_keyword_calls_use_real_storage():
    from vllm.v1.worker.gpu.block_table import BlockTables
    blocks=BlockTables([4],2,8,[2],torch.device('cpu'),[2])
    blocks.append_block_ids(0,([1],),True);blocks.apply_staged_writes()
    mapping=tensor([0],torch.int64)
    result=blocks.gather_block_tables(idx_mapping=mapping,num_reqs_padded=2)
    assert result[0].tolist()==[[2,3,0,0],[0,0,0,0]]
    slots=blocks.compute_slot_mappings(idx_mapping=mapping,query_start_loc=tensor([0,1]),positions=tensor([0],torch.int64),num_tokens_padded=2)
    assert slots.tolist()==[[4,-1]]


def test_original_prompt_logprob_target_shift_and_storage_bounds():
    from vllm.v1.worker.gpu.sample.prompt_logprob import get_prompt_logprobs_token_ids
    source=tensor([[1,2,3,4,5],[7,8,9,10,11]])
    result=get_prompt_logprobs_token_ids(3,tensor([0,1,3]),tensor([1,0],torch.int64),tensor([1,0]),source)
    assert result.dtype==torch.int64 and result.tolist()==[8,3,4]
    with pytest.raises(IndexError):get_prompt_logprobs_token_ids(2,tensor([0,2]),tensor([0],torch.int64),tensor([4,0]),source)

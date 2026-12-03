"""Real V2 input/state/sampling/block/trace integration, separate from Engine."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
from vllm.v1.worker.gpu import input_batch as api
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.sample.sampler import Sampler

pytestmark=pytest.mark.runtime


def tensor(x,dtype=torch.int32):return torch.tensor(x,dtype=dtype,device='cpu')


def test_two_real_requests_record_to_disk_and_replay_after_real_post_updates(tmp_path):
    oracle=json.loads((Path(__file__).parent/'fixtures/trace_input_native.json').read_text())
    model_e=torch.nn.Embedding(16,8);model_l=torch.nn.Linear(8,16)
    with torch.no_grad():
        model_e.weight.copy_(tensor(oracle['embedding'],torch.float32))
        model_l.weight.copy_(tensor(oracle['weight'],torch.float32))
        model_l.bias.copy_(tensor(oracle['bias'],torch.float32))
    receipts=[]
    def run(traces=None):
        states=RequestState(2,16,16,0,16,torch.device('cpu'))
        for i,name in enumerate(('a','b')):states.add_request(name,len(oracle['prompts'][i]),oracle['prompts'][i],0,3)
        states.apply_staged_writes()
        sampler=Sampler(2,16,torch.device('cpu'),states,enable_trace_replay=True,use_fp64_gumbel=False)
        for name,row in states.req_id_to_index.items():
            sampler.add_request(row,int(states.prompt_len.np[row]),SamplingParams(temperature=0 if traces is None else 1,seed=41+row,
                trace_decode_token_ids=None if traces is None else traces[name],logprobs=3))
        sampler.apply_staged_writes()
        blocks=BlockTables([4],2,16,[4],torch.device('cpu'),[2])
        for row in range(2):blocks.append_block_ids(row,([1+4*row,2+4*row,3+4*row,4+4*row],),True)
        blocks.apply_staged_writes()
        buffers=api.InputBuffers(2,16,torch.device('cpu'))
        tokens={name:[]for name in states.req_id_to_index}
        try:
            for step in range(3):
                rows=[1,0]if step!=1 else[0,1]
                names=[states.index_to_req_id[row]for row in rows]
                done=np.array([int(states.num_computed_tokens.gpu[row])for row in rows],dtype=np.int32)
                prefills=states.prefill_len.np[rows].copy()
                counts=prefills.copy()if step==0 else np.ones(2,dtype=np.int32)
                starts=np.concatenate((np.zeros(1,dtype=np.int32),np.cumsum(counts,dtype=np.int32)))
                n=int(starts[-1]);mapping=tensor(rows,torch.int64);q=tensor(starts)
                if step==0:
                    api.prepare_prefill_inputs(buffers.input_ids,states.next_prefill_tokens,mapping,q,
                        states.all_token_ids.gpu,states.prefill_len.gpu,states.num_computed_tokens.gpu)
                api.prepare_pos_seq_lens(mapping,q,states.num_computed_tokens.gpu,buffers.positions,buffers.seq_lens)
                cu=tensor([0,1,2])
                indices=api.combine_sampled_and_draft_tokens(buffers.input_ids,mapping,states.last_sampled_tokens,q,
                    buffers.seq_lens,states.prefill_len.gpu,states.draft_tokens,cu,2)
                if step:
                    assert buffers.input_ids[:n].tolist()==[tokens[name][-1]for name in names]
                batch=api.InputBatch(req_ids=names,num_reqs=2,num_reqs_after_padding=2,
                    idx_mapping=mapping,idx_mapping_np=np.array(rows,dtype=np.intp),expanded_idx_mapping=mapping,
                    expanded_local_pos=torch.zeros(2,dtype=torch.int32,device='cpu'),num_scheduled_tokens=counts,
                    num_tokens=n,num_tokens_after_padding=n,num_draft_tokens=0,num_draft_tokens_per_req=None,
                    query_start_loc=q,query_start_loc_np=starts,seq_lens=buffers.seq_lens,
                    seq_lens_cpu_upper_bound=tensor(done+counts),dcp_local_seq_lens=None,num_computed_tokens_np=done,
                    prefill_len_np=prefills,num_computed_prefill_tokens_np=np.minimum(done,prefills),
                    is_prefilling_np=done<prefills,has_prefill=step==0,max_seq_len_np=None,
                    input_ids=buffers.input_ids[:n],positions=buffers.positions[:n],
                    is_padding=torch.zeros(n,dtype=torch.bool,device='cpu'),logits_indices=indices,cu_num_logits=cu,
                    cu_num_logits_np=np.array([0,1,2],dtype=np.int32),has_structured_output_reqs=False,prompt_lens=None)
                actual_tables=blocks.gather_block_tables(mapping,2)[0]
                slots=blocks.compute_slot_mappings(mapping,q,batch.positions,n)
                assert actual_tables.shape==(2,8) and bool((slots>=0).all())
                # A real small model consumes the actual stored request history.
                # This is component integration, not an OPT/attention substitute.
                logits=torch.stack([model_l(model_e(states.all_token_ids.gpu[row,:int(states.total_len.gpu[row])].to(torch.int64)).mean(0))for row in rows])
                output=sampler(logits,batch)
                assert output.num_sampled.tolist()==[1,1] and output.num_rejected.tolist()==[0,0]
                for i,name in enumerate(names):
                    ref=oracle['records'][('a','b').index(name)][step]
                    np.testing.assert_allclose(logits[i].numpy(),ref['logits'],rtol=2e-5,atol=2e-6)
                    chosen=int(output.sampled_token_ids[i,0]);assert chosen==ref['chosen']
                    np.testing.assert_allclose(float(output.logprobs_tensors.logprobs[i,0]),ref['logprob'],rtol=2e-5,atol=2e-6)
                    assert int(output.logprobs_tensors.selected_token_ranks[i])==ref['rank']
                    tokens[name].append(chosen)
                api.post_update(mapping,states.num_computed_tokens.gpu,states.last_sampled_tokens,None,
                    output.sampled_token_ids,output.num_sampled,output.num_rejected,q,states.all_token_ids.gpu,states.total_len.gpu)
                receipts.append(dict(replay=traces is not None,step=step,names=names,
                    actual_input_ids=batch.input_ids.tolist(),positions=batch.positions.tolist(),slots=slots.tolist(),
                    sampled=output.sampled_token_ids.tolist(),logprobs=output.logprobs_tensors.logprobs.tolist(),
                    total_len=states.total_len.gpu.tolist(),num_computed=states.num_computed_tokens.gpu.tolist()))
            for i,name in enumerate(('a','b')):
                row=states.req_id_to_index[name];length=int(states.total_len.gpu[row])
                assert states.all_token_ids.gpu[row,:length].tolist()==oracle['prompts'][i]+tokens[name]
                assert int(states.num_computed_tokens.gpu[row])==length-1
            return tokens
        finally:
            for name in list(states.req_id_to_index):states.remove_request(name)
            assert states.num_reqs==0
            sampler.trace_replay_state.close()
            for name in ('all_token_ids','prompt_len','prefill_len','total_len','num_computed_tokens'):
                getattr(states,name).close()
    normal=run();loaded={};files=[]
    for name,ids in normal.items():
        path=tmp_path/(name+'.msgpack')
        chunks=MsgpackEncoder().encode(SamplingParams(trace_decode_token_ids=ids,logprobs=3))
        assert len(chunks)==1;path.write_bytes(bytes(chunks[0]))
        loaded[name]=MsgpackDecoder(SamplingParams).decode(path.read_bytes()).trace_decode_token_ids
        files.append(dict(name=name,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    replayed=run(loaded);assert normal==replayed
    if os.environ.get('JITTOR_TRACE_INPUT_RECEIPT'):
        Path(os.environ['JITTOR_TRACE_INPUT_RECEIPT']).write_text(json.dumps(dict(status='REAL_CPU_COMPONENT_INTEGRATION_PASS',
            normal=normal,replayed=replayed,trace_files=files,steps=receipts,model_forwards=12,
            official_V2_Engine=False,formal_warmup=False,original_OPT=False),indent=2))

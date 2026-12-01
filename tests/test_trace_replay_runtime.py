"""Real frontend/CPU tensor tests; never run in the opaque Host contract suite."""
import math
import numpy as np
import pytest
import torch
from jittor_vllm import trace_replay as api
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.sample import trace_replay as original, logprob
from vllm.sampling_params import SamplingParams
from vllm.v1.serial_utils import MsgpackEncoder, MsgpackDecoder

pytestmark = pytest.mark.runtime


def tensor(values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype, device="cpu")


@pytest.mark.parametrize("step,expected", [
    (-1, [99, 98, 97]), (0, [7, 98, 4]), (1, [0, 98, 5]),
    (2, [9, 98, 6]), (3, [99, 98, 97]),
])
def test_original_trace_step_mapping_and_eos(step, expected):
    out = tensor([99,98,97], torch.int64)
    result = original.apply_trace_tokens(out, tensor([1,-1,0]),
        tensor([[4,5,6],[7,0,9]]), tensor([3,3]),
        tensor([2+step,5+step]), tensor([2,5]))
    assert result is None and out.tolist() == expected


@pytest.mark.parametrize("fault,error", [("mapping",IndexError), ("dtype",ValueError),
                                        ("length",ValueError), ("shape",ValueError)])
def test_wrong_operands_rejected_before_mutation(fault,error):
    out=tensor([91],torch.int64)
    mapping=tensor([0]);table=tensor([[2,3]]);length=tensor([2]);total=tensor([4]);prompt=tensor([4])
    if fault=="mapping":mapping=tensor([1])
    elif fault=="dtype":out=tensor([91])
    elif fault=="length":length=tensor([3])
    elif fault=="shape":prompt=tensor([1,2])
    with pytest.raises(error):original.apply_trace_tokens(out,mapping,table,length,total,prompt)
    assert out.tolist()==[91]


def test_real_shared_host_allocation_and_explicit_snapshot():
    value=api.PublishedMetadata((2,),torch.int32,torch.device("cpu"))
    held=value.np
    assert held.__array_interface__["data"][0]==value.cpu.data_ptr()
    previous=value.gpu
    held[0]=7
    assert value.cpu.tolist()==[7,0] and previous.tolist()==[0,0]
    value.publish()
    assert value.gpu.tolist()==[7,0]
    value.close()
    held[1]=9
    assert held.tolist()==[7,9]
    with pytest.raises(RuntimeError,match="closed"):value.publish()


def test_staged_writes_preserve_device_owned_rows_and_bounds():
    value=api.PublishedStagedTensor(3,torch.int32,torch.device("cpu"))
    value.gpu[0]=23
    value.stage_write_elem(1,7);value.apply_write()
    assert value.gpu.tolist()==[23,7,0]
    with pytest.raises(IndexError):value.stage_write_elem(4,9)
    assert value.gpu.tolist()==[23,7,0]
    value.close()
    with pytest.raises(RuntimeError):value.stage_write_elem(0,1)


def test_real_original_request_slot_reuse():
    req=RequestState(2,8,8,0,16,torch.device("cpu"))
    req.add_request("first",2,[1,2],0,3);index=req.req_id_to_index["first"]
    state=original.TraceReplayState(req)
    state.add_request(index,SamplingParams(trace_decode_token_ids=[3,0,5]))
    req.apply_staged_writes();state.apply_staged_writes()
    out=tensor([99],torch.int64);state.apply_trace(out,tensor([index]));assert out.tolist()==[3]
    assert req.remove_request("first")==index
    req.add_request("second",1,[4],0,3)
    state.add_request(index,SamplingParams())
    req.apply_staged_writes();state.apply_staged_writes()
    out=tensor([99],torch.int64);state.apply_trace(out,tensor([index]));assert out.tolist()==[99]
    state.close()
    with pytest.raises(RuntimeError):state.add_request(0,SamplingParams())


def test_trace_is_real_original_msgpack_record(tmp_path):
    source=SamplingParams(temperature=0,trace_decode_token_ids=[2,0,4],logprobs=2)
    parts=MsgpackEncoder().encode(source)
    assert len(parts)==1
    path=tmp_path/"trace.msgpack";path.write_bytes(bytes(parts[0]))
    restored=MsgpackDecoder(SamplingParams).decode(path.read_bytes())
    assert restored.trace_decode_token_ids==[2,0,4] and restored.logprobs==2
    with pytest.raises(ValueError):MsgpackDecoder(SamplingParams).decode(bytes([193]))


def test_original_topk_api_for_forced_non_greedy_token_and_tie_rank():
    logits=tensor([[1.,3.,3.,-2.]],torch.float32)
    before=logits.numpy().copy()
    chosen=tensor([0],torch.int64)
    result=logprob.compute_topk_scores(logits,2,chosen)
    expected=1.-math.log(sum(math.exp(x)for x in [1.,3.,3.,-2.]))
    assert math.isclose(float(result.logprobs[0,0]),expected,rel_tol=2e-6,abs_tol=2e-6)
    assert result.selected_token_ranks.tolist()==[3]
    assert result.logprob_token_ids[0,0].item()==0
    np.testing.assert_array_equal(logits.numpy(),before)
    with pytest.raises(IndexError):logprob.compute_token_logprobs(logits,tensor([[4]]))


def test_foreign_tensor_like_object_is_not_device_proof():
    class Foreign:
        device="cpu"
        placement_backend=0
    with pytest.raises(TypeError):api._tensors(Foreign())


def test_wrong_live_source_refused(monkeypatch):
    monkeypatch.setitem(api.SOURCES,original.__name__,"0"*64)
    with pytest.raises(RuntimeError,match="SHA"):api._guard_module(original)


def test_nan_metric_is_actual_backend_math():
    from vllm.v1.worker.gpu.metrics.logits import get_num_nans
    values=tensor([[float("nan"),1.,float("nan")],[0.,2.,3.]],torch.float32)
    result=get_num_nans(values)
    assert result.dtype==torch.int32 and result.tolist()==[2,0]


def test_actual_v2_sampler_greedy_and_real_stateless_random():
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    req=RequestState(2,8,8,0,4,torch.device("cpu"))
    req.add_request("one",1,[1],0,3);index=req.req_id_to_index["one"]
    sampler=Sampler(2,4,torch.device("cpu"),req,enable_trace_replay=True)
    sampler.add_request(index,1,SamplingParams(temperature=0,logprobs=2))
    req.apply_staged_writes();sampler.apply_staged_writes()
    logits=tensor([[1.,4.,2.,3.]],torch.float32);mapping=tensor([index]);idx=np.array([index],dtype=np.int32)
    sampled,processed=sampler.sample(logits,mapping,mapping,idx,tensor([0]),tensor([1]),tensor([0]),return_logprobs=True)
    assert sampled.tolist()==[1]
    np.testing.assert_array_equal(processed.numpy(),logits.numpy())
    sampler.add_request(index,1,SamplingParams(temperature=1,logprobs=2))
    sampler.apply_staged_writes()
    random,processed=sampler.sample(logits,mapping,mapping,idx,tensor([0]),tensor([1]),tensor([0]),return_logprobs=True)
    repeated,_=sampler.sample(logits,mapping,mapping,idx,tensor([0]),tensor([1]),tensor([0]),return_logprobs=True)
    assert random.tolist()==repeated.tolist() and 0<=random.item()<4


def test_trace_preserves_existing_sampled_view():
    out=tensor([99,98],torch.int64)
    alias=out.view(1,2)
    original.apply_trace_tokens(out,tensor([0,1]),tensor([[4],[5]]),tensor([1,1]),tensor([1,1]),tensor([1,1]))
    assert out.tolist()==[4,5] and alias.tolist()==[[4,5]]


def test_original_full_sampler_call_forced_trace_and_logprobs():
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    req=RequestState(1,8,8,0,4,torch.device("cpu"))
    req.add_request("full",1,[1],0,3)
    sampler=Sampler(1,4,torch.device("cpu"),req,enable_trace_replay=True)
    sampler.add_request(0,1,SamplingParams(temperature=0,trace_decode_token_ids=[0],logprobs=2))
    req.apply_staged_writes();sampler.apply_staged_writes()
    batch=InputBatch.make_dummy(1,1,InputBuffers(1,1,torch.device("cpu")))
    output=sampler(tensor([[1.,4.,2.,3.]],torch.float32),batch)
    assert output.sampled_token_ids.tolist()==[[0]]
    assert output.num_sampled.tolist()==[1] and output.num_rejected.tolist()==[0]
    assert output.logprobs_tensors.selected_token_ranks.tolist()==[4]
    expected=1.-math.log(sum(math.exp(x) for x in [1.,4.,2.,3.]))
    assert math.isclose(float(output.logprobs_tensors.logprobs[0,0]),expected,abs_tol=2e-6)


def test_chunked_prefill_counts_and_mapping_errors():
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    counts=tensor([1,2]);alias=counts.view(1,2)
    result,rejected=get_num_sampled_and_rejected(counts,tensor([2,8]),tensor([0,1,4]),tensor([1,0]),tensor([7,3]))
    assert result is counts and alias.tolist()==[[0,2]] and rejected.tolist()==[0,1]
    with pytest.raises(IndexError):
        get_num_sampled_and_rejected(tensor([1]),tensor([1]),tensor([0,1]),tensor([-1]),tensor([1]))
    with pytest.raises(ValueError):
        get_num_sampled_and_rejected(tensor([2]),tensor([1]),tensor([0,1]),tensor([0]),tensor([1]))

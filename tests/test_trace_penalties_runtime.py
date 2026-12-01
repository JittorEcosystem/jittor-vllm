"""Actual V2 prompt/output histograms and draft-aware penalties."""
import pytest
import torch
from vllm.v1.worker.gpu.sample.penalties import bincount,apply_penalties

pytestmark=pytest.mark.runtime


def t(x,dtype=torch.int32):return torch.tensor(x,dtype=dtype,device='cpu')


def test_real_prompt_bit31_and_resumed_output_counts_preserve_other_rows():
    ids=t([[0]*8,[1,1,31,32,63,8,8,0]])
    mask=torch.full((2,2),99,dtype=torch.int32,device='cpu')
    counts=torch.full((2,64),17,dtype=torch.int32,device='cpu')
    bincount(t([1]),ids,t([0,5]),t([0,7]),mask,counts,7)
    assert mask.tolist()==[[99,99],[-2147483646,-2147483647]]
    assert counts[0].tolist()==[17]*64
    assert counts[1].tolist()==[0]*8+[2]+[0]*55


def test_penalty_sign_frequency_presence_prompt_and_draft_are_real():
    logits=t([[4.,-2.,3.,-1.],[4.,-2.,3.,-1.],[1.,2.,3.,4.]],torch.float32)
    # Request1 prompt contains token0; output has token1 twice. The second
    # draft row additionally consumes token2, without mutating stored counts.
    bins=t([[0,0,0,0],[0,2,0,0]])
    apply_penalties(logits,t([1,1,0]),t([3,2,1]),t([0,1,0]),
        t([1.,2.],torch.float32),t([0.,.5],torch.float32),t([0.,.75],torch.float32),t([[0],[1]]),bins)
    assert logits.tolist()==[[2.,-5.75,3.,-1.],[2.,-5.75,.25,-1.],[1.,2.,3.,4.]]
    assert bins.tolist()==[[0,0,0,0],[0,2,0,0]]


def test_bad_histogram_token_refused_before_clearing_rows():
    mask=t([[37]]);counts=t([[11,12,13,14]])
    with pytest.raises(IndexError):bincount(t([0]),t([[0,5]]),t([1]),t([2]),mask,counts,2)
    assert mask.tolist()==[[37]]and counts.tolist()==[[11,12,13,14]]


def test_original_state_methods_bind_new_math_before_class_globals_snapshot():
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.gpu.sample import penalties as module
    from vllm.sampling_params import SamplingParams
    states=RequestState(1,8,8,0,64,torch.device('cpu'))
    states.add_request('real',3,[1,1,31,8,8],0,2);states.apply_staged_writes()
    owner=module.PenaltiesState(states)
    assert owner.apply_staged_writes.__func__.__globals__['bincount'] is module.bincount
    assert owner.apply_penalties.__func__.__globals__['apply_penalties'] is module.apply_penalties
    owner.add_request(0,SamplingParams(repetition_penalty=2.,frequency_penalty=.5,presence_penalty=.75))
    owner.apply_staged_writes()
    assert owner.prompt_bin_mask.tolist()==[[-2147483646,0]]
    assert int(owner.output_bin_counts[0,8])==2
    logits=torch.ones(1,64,dtype=torch.float32,device='cpu')
    import numpy as np
    owner.apply_penalties(logits,t([0]),np.array([0],dtype=np.intp),t([8]),t([0]))
    assert float(logits[0,1])==.5 and float(logits[0,8])==-1.25 and float(logits[0,2])==1.

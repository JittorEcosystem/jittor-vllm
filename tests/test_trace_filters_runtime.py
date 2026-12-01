"""Genuine V2 sampler state consumers, not isolated import substitutes."""
import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.sample.logit_bias import apply_logit_bias,LogitBiasState
from vllm.v1.worker.gpu.sample.bad_words import apply_bad_words
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.sampling_params import SamplingParams

pytestmark=pytest.mark.runtime


def t(x,dtype=torch.int32):return torch.tensor(x,dtype=dtype,device='cpu')


def test_original_sampling_state_temperature_and_min_p_bind_real_math():
    owner=SamplingStates(2,4)
    owner.add_request(0,SamplingParams(temperature=.5,min_p=.5))
    owner.add_request(1,SamplingParams(temperature=0,min_p=0))
    owner.apply_staged_writes()
    logits=t([[1.,2.,3.,4.],[4.,3.,2.,1.]],torch.float32)
    owner.apply_temperature(logits,t([0,1]),np.array([0,1],dtype=np.intp))
    assert logits.tolist()==[[2.,4.,6.,8.],[4.,3.,2.,1.]]
    owner.apply_min_p(logits,t([0,1]),np.array([0,1],dtype=np.intp))
    assert logits.tolist()==[[float('-inf')]*3+[8.],[4.,3.,2.,1.]]


def test_allowed_tokens_bias_min_tokens_and_finite_stop_restore():
    logits=t([[1.,2.,3.,4.],[1.,2.,3.,4.]],torch.float32)
    apply_logit_bias(logits,t([0,1]),t([0,0]),t([2,1]),t([[1,3],[3,0]]),
        t([2,0]),t([[1,3],[0,0]]),t([[1.,-1.],[0.,0.]],torch.float32),t([2,2]),t([1,1]),t([0,1]),t([[3],[3]]),True)
    assert logits.tolist()==[[float('-inf'),3.,float('-inf'),float('-inf')],[float('-inf')]*3+[4.]]


def test_original_logit_bias_owner_uses_the_published_function_snapshot():
    from vllm.v1.worker.gpu.sample import logit_bias as module
    owner=LogitBiasState(1,torch.device('cpu'))
    assert owner.apply_logit_bias.__func__.__globals__['apply_logit_bias'] is module.apply_logit_bias
    owner.add_request(0,2,SamplingParams(allowed_token_ids=[1,3],logit_bias={1:1.,3:-1.}))
    owner.apply_staged_writes()
    logits=t([[1.,2.,3.,4.]],torch.float32)
    owner.apply_logit_bias(logits,t([0]),np.array([0],dtype=np.intp),t([2]))
    assert logits.tolist()==[[float('-inf'),3.,float('-inf'),3.]]


def test_bad_word_committed_suffix_and_draft_suffix_use_real_history():
    logits=torch.ones(2,4,dtype=torch.float32,device='cpu')
    history=t([[9,9,1,0,0]])
    apply_bad_words(logits,t([0,0]),t([[0,1,2,2,3]]),t([[0,1,3,5]]),t([3]),history,t([2]),t([3]),t([1,2]),t([0,1]),3)
    assert logits.tolist()==[[float('-inf'),1.,float('-inf'),1.],[float('-inf'),1.,1.,float('-inf')]]
    assert history.tolist()==[[9,9,1,0,0]]


def test_bad_filter_mapping_refused_before_any_row_changes():
    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
    logits=torch.ones(2,4,dtype=torch.float32,device='cpu')
    with pytest.raises(IndexError):apply_temperature(logits,t([0,2]),t([.5,1.],torch.float32))
    assert logits.tolist()==[[1.]*4]*2

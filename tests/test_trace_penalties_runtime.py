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


@pytest.mark.parametrize('values,vocab', [([],8),([1],8),([1,1,3,0],8),([31,32,63,63],64),([],50272)])
def test_histogram_uses_actual_input_allocation_even_for_empty_suffix(values,vocab):
    from jittor_vllm.trace_warmup import _histogram
    import jittor as jt
    ids=t(values,torch.int64)
    result=_histogram(ids,vocab,torch)
    assert type(result) is torch.Tensor
    assert str(result.device)==str(ids.device)=='cpu'
    assert result.placement_backend==ids.placement_backend==0
    assert result.device_id==ids.device_id
    expected=[0]*vocab
    for value in values:expected[value]+=1
    assert result.tolist()==expected
    assert int(jt.core.backend_fallback_count())==0


@pytest.mark.parametrize('prompt', [0,3])
def test_formal_warmup_prompt_only_and_generated_suffix(prompt):
    ids=t([[1,1,3]])
    mask=t([[77]])
    counts=torch.full((1,8),55,dtype=torch.int32,device='cpu')
    bincount(t([0]),ids,t([prompt]),t([3]),mask,counts,3)
    assert mask.tolist()==[[0 if prompt==0 else 10]]
    assert counts.tolist()==[[0,2,0,1,0,0,0,0]if prompt==0 else [0]*8]


def test_prompt_mask_preserves_every_bit_and_partial_word():
    # Bit31 must be accumulated as int64 and then interpreted as signed int32.
    ids=t([list(range(33))])
    mask=t([[77,88]])
    counts=torch.full((1,33),55,dtype=torch.int32,device='cpu')
    bincount(t([0]),ids,t([33]),t([33]),mask,counts,33)
    assert mask.tolist()==[[-1,1]]
    assert counts.tolist()==[[0]*33]


def test_prompt_bit_weights_are_constants_not_backend_shift_operations():
    import ast, inspect
    from jittor_vllm import trace_warmup
    fn=ast.parse(inspect.getsource(trace_warmup.bincount))
    powers=next(n.value for n in ast.walk(fn) if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='powers' for t in n.targets))
    assert isinstance(powers,ast.Call) and ast.unparse(powers.func)=='torch.tensor'
    weights=eval(compile(ast.Expression(powers.args[0]),'<constant-weights>','eval'),{})
    assert weights==tuple(2**bit for bit in range(32))
    assert weights[-1]==2147483648
    assert {k.arg:ast.unparse(k.value) for k in powers.keywords}=={'dtype':'torch.int64','device':'ids.device'}


def test_prompt_membership_signed_words_and_partial_last_word():
    from jittor_vllm.trace_warmup import _prompt_membership
    words=t([-2147483647,-1,1]);ids=t(list(range(65)),torch.int64)
    got=_prompt_membership(words,ids,torch)
    assert got.tolist()==[i in ([0,31]+list(range(32,65))) for i in range(65)]
    assert str(got.device)=='cpu' and got.dtype==torch.bool

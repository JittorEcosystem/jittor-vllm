"""Real active-frontend math, including pinned V2 original function routing."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from jittor_vllm import trace_philox as api
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
pytestmark=pytest.mark.runtime
REFERENCE=json.loads((Path(__file__).parent/"fixtures/trace_philox_native.json").read_text())
def t(x,dtype=torch.int64):return torch.tensor(x,dtype=dtype,device="cpu")

def test_random123_published_known_answer_vectors():
    counters=[[0]*4,[0xffffffff]*4,[0x243f6a88,0x85a308d3,0x13198a2e,0x03707344]]
    keys=[[0]*2,[0xffffffff]*2,[0xa4093822,0x299f31d0]]
    values=[t([c[i]for c in counters])for i in range(4)]+[t([k[i]for k in keys])for i in range(2)]
    got=torch.stack(api.counter_words(*values),dim=1).tolist()
    assert got==[[0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8],
                 [0x408f276d,0x41c83b0e,0xa20bc7c6,0x6d5451fd],
                 [0xd16cfe09,0x94fdcceb,0x5001e420,0x24126ea1]]

def test_uniform_conversion_matches_native_fp32_exactly():
    out=api.uniform32(t([0,7,-1]),t([0,1,2])).tolist()
    assert out==REFERENCE["uniform"]

@pytest.mark.parametrize("case",REFERENCE["cases"])
def test_original_function_matches_independent_native_oracle_and_replays(case):
    args=[t(case["logits"],torch.float32),t(case["mapping"],torch.int32),
          t(case["temperature"],torch.float32),t(case["seed"]),t(case["pos"]),
          case["apply_temperature"],case["is_drafting"]]
    before=[a.numpy().copy()for a in args[:5]]
    out=gumbel_sample(*args)
    assert out.tolist()==case["expected"]
    assert gumbel_sample(*args).tolist()==case["expected"]
    for a,b in zip(args[:5],before):np.testing.assert_array_equal(a.numpy(),b)

def test_request_order_and_batch_partition_do_not_consume_shared_rng():
    case=REFERENCE["cases"][0]
    logits=t(case["logits"],torch.float32);mapping=t(case["mapping"],torch.int32)
    temp=t(case["temperature"],torch.float32);seed=t(case["seed"]);pos=t(case["pos"])
    expected=case["expected"]
    assert gumbel_sample(logits[:2],mapping[:2],temp,seed,pos[:2],False,False).tolist()==expected[:2]
    for i in (2,0,3,1):
        got=gumbel_sample(logits[i:i+1],mapping[i:i+1],temp,seed,pos[i:i+1],False,False)
        assert got.tolist()==[expected[i]]

@pytest.mark.parametrize("bad",[-1.,float("inf"),float("nan")])
def test_invalid_temperatures_rejected(bad):
    with pytest.raises(ValueError,match="finite and nonnegative"):
        gumbel_sample(t([[1.,2.]],torch.float32),t([0]),t([bad],torch.float32),t([0]),t([0]),True,False)

@pytest.mark.parametrize("fault",["mapping","position","seed_dtype","logits_dtype","flags"])
def test_bad_inputs_are_rejected(fault):
    args=[t([[1.,2.]],torch.float32),t([0]),t([1.],torch.float32),t([0]),t([0]),True,False]
    expected=ValueError
    if fault=="mapping":args[1]=t([1]);expected=IndexError
    elif fault=="position":args[4]=t([-1])
    elif fault=="seed_dtype":args[3]=t([0],torch.int32)
    elif fault=="logits_dtype":args[0]=t([[1,2]])
    else:args[5]=1;expected=TypeError
    with pytest.raises(expected):gumbel_sample(*args)

def test_unsupported_cache_and_fp64_preserve_explicit_errors():
    args=[t([[1.,2.]],torch.float32),t([0]),t([1.],torch.float32),t([0]),t([0]),True,False]
    with pytest.raises(NotImplementedError,match="logits-cache"):gumbel_sample(*args,logits_cache=args[0])
    with pytest.raises(NotImplementedError,match="FP64"):gumbel_sample(*args,use_fp64=True)
    args[2]=t([0.],torch.float32)
    assert gumbel_sample(*args,use_fp64=True).tolist()==[1]

@pytest.mark.parametrize("bad",[-1,2**32])
def test_out_of_word_counter_is_not_silently_wrapped(bad):
    z=t([0])
    with pytest.raises(ValueError,match="unsigned 32"):
        api.counter_words(t([bad]),z,z,z,z,z)

def test_original_int32_positions_have_the_same_valid_counter_semantics():
    case=REFERENCE["cases"][0]
    args=[t(case["logits"][:1],torch.float32),t(case["mapping"][:1],torch.int32),
          t(case["temperature"],torch.float32),t(case["seed"]),t(case["pos"][:1],torch.int32),False,False]
    assert gumbel_sample(*args).tolist()==case["expected"][:1]


def test_philox_fixed_shifts_use_exact_integer_operations():
    import ast,inspect
    for fn in (api._multiply_word,api.randint4x):
        tree=ast.parse(inspect.getsource(fn))
        assert not any(isinstance(n,(ast.LShift,ast.RShift,ast.Div,ast.Mod)) for n in ast.walk(tree))
    seed=t([-2**63,-1,0,2**63-1]);offset=t([0,1,2**32-1,2**63-1])
    zero=torch.zeros_like(seed)
    expected=api.counter_words(offset&0xffffffff,(offset>>32)&0xffffffff,zero,zero,seed&0xffffffff,(seed>>32)&0xffffffff)
    actual=api.randint4x(seed,offset)
    assert [x.tolist() for x in actual]==[x.tolist() for x in expected]

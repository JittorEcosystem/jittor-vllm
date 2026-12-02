"""Small frozen-input update checks using the unchanged pinned CUDA kernel."""
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.mamba.ops import causal_conv1d as module


def array(value):
    return value.float().cpu().numpy().copy()


def fixture(separate):
    rng = np.random.default_rng(771 + separate)
    xbase = torch.tensor(rng.uniform(-1, 1, (2*17 + 6,)).astype(np.float32), device='cuda', dtype=torch.bfloat16)
    x = xbase[3:-3].view(2, 17)
    statebase = torch.tensor(rng.uniform(-1, 1, (2*17*3 + 6,)).astype(np.float32), device='cuda', dtype=torch.bfloat16)
    state = statebase[3:-3].view(2, 17, 3)
    weight = torch.tensor(rng.uniform(-1, 1, (17, 4)).astype(np.float32), device='cuda', dtype=torch.bfloat16)
    bias = torch.tensor(rng.uniform(-.2, .2, (17,)).astype(np.float32), device='cuda', dtype=torch.bfloat16)
    outbase = torch.full((2*17 + 6,), -7., device='cuda', dtype=torch.bfloat16)
    out = outbase[3:-3].view(2, 17) if separate else x
    indices = torch.arange(2, dtype=torch.int32, device='cuda')
    return xbase, x, statebase, state, weight, bias, outbase, out, indices


@pytest.mark.parametrize('separate', [False, True])
def test_frozen_values_aliases_old_readers_and_repeat(separate):
    xbase, x, statebase, state, weight, bias, outbase, out, indices = fixture(separate)
    aliases = [x[:], state[:], out[:]]
    ptrs = [v.data_ptr() for v in [xbase, x, statebase, state, weight, bias, outbase, out, *aliases]]
    records = {}
    for step in range(2):
        xb, sb, ob = array(xbase), array(statebase), array(outbase)
        raw, old_state, w, b = [array(v) for v in [x, state, weight, bias]]
        old_output = array(out)
        # Materialize only after the external kernel write: these must observe
        # the old input/output and persistent state.
        readers = [x.clone(), state[indices].detach().clone(), out.clone()]
        result = module.causal_conv1d_update(x, state, weight, bias, activation='silu',
                                           validate_data=True, out=out if separate else None, conv_state_indices=indices, null_block_id=-1)
        expected = np.sum(np.concatenate([old_state, raw[..., None]], axis=-1)*w[None, ...], axis=-1)+b
        expected = expected/(1 + np.exp(-expected))
        expected_state = np.concatenate([old_state[..., 1:], raw[..., None]], axis=-1)
        actual, actual_state = array(result), array(state)
        np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-2)
        np.testing.assert_array_equal(actual_state, expected_state)
        for reader, reference in zip(readers, [raw, old_state, old_output]):
            np.testing.assert_array_equal(array(reader), reference)
        np.testing.assert_array_equal(array(aliases[1]), expected_state)
        np.testing.assert_array_equal(array(aliases[2]), actual)
        for previous, tensor in [(xb,xbase),(sb,statebase),(ob,outbase)]:
            now=array(tensor)
            np.testing.assert_array_equal(now[:3], previous[:3])
            np.testing.assert_array_equal(now[-3:], previous[-3:])
        if separate: np.testing.assert_array_equal(array(x), raw)
        assert result.data_ptr() == out.data_ptr()
        assert ptrs == [v.data_ptr() for v in [xbase,x,statebase,state,weight,bias,outbase,out,*aliases]]
        records.update({f'out{step}':actual, f'state{step}':actual_state})
    if os.environ.get('B1_OUT'):
        np.savez(Path(os.environ['B1_OUT'])/f'frozen_{int(separate)}.npz', **records)


@pytest.mark.parametrize('case', ['shape', 'activation'])
def test_invalid_input_preserves_storage(case):
    xbase,x,statebase,state,weight,bias,outbase,out,indices = fixture(True)
    tensors=[xbase,statebase,weight,bias,outbase]
    before=[array(v) for v in tensors]
    ptrs=[v.data_ptr() for v in tensors]
    kwargs = dict(out=out, validate_data=True)
    if case=='shape': kwargs['out']=out[:1]
    else: kwargs['activation']='invalid'
    with pytest.raises((ValueError,AssertionError)):
        module.causal_conv1d_update(x,state,weight,bias,conv_state_indices=indices, null_block_id=-1,**kwargs)
    for v,previous in zip(tensors,before): np.testing.assert_array_equal(array(v),previous)
    assert ptrs==[v.data_ptr() for v in tensors]


def test_jittor_indexed_reader_sync_control_and_overhead():
    if os.environ.get('B1_ROLE') != 'jittor':
        pytest.skip('Jittor lazy-reader control only')
    import jittor as jt
    from jittor_vllm import causal_conv1d_update_launch as op
    assert isinstance(module._causal_conv1d_update_kernel, op._KernelLaunch)
    original_finish=op._finish_readers
    # Start from frozen dyadic inputs without materializing any GPU operand
    # before the pending snapshots, matching the official call order.
    raw_x=(np.arange(2*17,dtype=np.float32).reshape(2,17,1)/32.-.5)
    raw_state=(np.arange(3*17*3,dtype=np.float32).reshape(3,17,3)/128.-1.)
    expected_state=np.concatenate([raw_state[1:,:,1:],raw_x],axis=-1)
    result={}
    snapshots={}
    for synced in [False,True]:
        x=torch.tensor(raw_x,device='cuda',dtype=torch.bfloat16)
        state=torch.tensor(raw_state,device='cuda',dtype=torch.bfloat16)
        weight=torch.full((17,4),.25,device='cuda',dtype=torch.bfloat16)
        bias=None
        indices=torch.arange(1,3,device='cuda',dtype=torch.int32)
        x_reader=x.clone()
        reader=state[indices].detach().clone()
        try:
            if not synced: op._finish_readers=lambda: None
            out=module.causal_conv1d_update(x,state,weight,conv_state_indices=indices)
            observed=array(reader)
            observed_x=array(x_reader)
            actual_state=array(state)[1:]
        finally:
            op._finish_readers=original_finish
        np.testing.assert_array_equal(actual_state,expected_state)
        label='with_sync' if synced else 'without_sync'
        result[label+'_indexed_old_reader_max_abs']=float(np.max(np.abs(observed-raw_state[1:])))
        result[label+'_input_clone_max_abs']=float(np.max(np.abs(observed_x-raw_x)))
        snapshots.update({label+'_indexed_reader':observed,label+'_input_clone':observed_x,
                          label+'_actual_new_state':actual_state})
        if synced:
            np.testing.assert_array_equal(observed,raw_state[1:])
            np.testing.assert_array_equal(observed_x,raw_x)
        else:
            assert max(result.values()) > 0
    if os.environ.get('B1_OUT'):
        np.savez(Path(os.environ['B1_OUT'])/'indexed_reader_control.npz', before=raw_state[1:],
                 expected_new_state=expected_state, before_x=raw_x, **snapshots)
    # Small warm call measurements; no model/performance equivalence claim.
    for synced in [False,True]:
        times=[]
        try:
            if not synced: op._finish_readers=lambda: None
            for _ in range(12):
                start=time.perf_counter()
                module.causal_conv1d_update(x,state,weight,bias,out=out,conv_state_indices=indices)
                jt.sync_all()
                times.append((time.perf_counter()-start)*1000.)
        finally:
            op._finish_readers=original_finish
        result['actual_sync' if synced else 'without_pre_sync']={'median_ms':float(np.median(times[2:])), 'samples_ms':times}
    if os.environ.get('B1_OUT'):
        (Path(os.environ['B1_OUT'])/'indexed_reader_sync_control.json').write_text(json.dumps(result,indent=2)+'\n')

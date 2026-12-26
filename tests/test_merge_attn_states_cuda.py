"""Frozen nonempty/empty/cutoff cases for the compiled merge-op ABI."""
import math
import numpy as np
import pytest
import torch
from vllm._custom_ops import merge_attn_states


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('cutoff', [None, 0, 4])
@pytest.mark.parametrize('write_lse', [False, True])
def test_merge_buffers_and_suffix_cutoff(dtype, cutoff, write_lse):
    shape = (6, 2, 32)
    p = (np.arange(math.prod(shape), dtype=np.float32) % 16).reshape(shape)
    s = p + 16
    pl = np.array([[0, -np.inf, 0, -np.inf, np.inf, 0]] * 2, dtype=np.float32)
    sl = np.array([[0, 0, -np.inf, -np.inf, 0, np.inf]] * 2, dtype=np.float32)
    expected = np.stack(((p[0]+s[0])/2, s[1], p[2], p[3], s[4], p[5]))
    lse_expected = np.array([[np.log(2), 0, 0, -np.inf, 0, 0]] * 2, dtype=np.float32)
    if cutoff is not None:
        expected[cutoff:] = s[cutoff:]
        lse_expected[:, cutoff:] = sl[:, cutoff:]
    prefix = torch.tensor(p, dtype=dtype, device='cuda')
    suffix = torch.tensor(s, dtype=dtype, device='cuda')
    prefix_lse = torch.tensor(pl, device='cuda')
    suffix_lse = torch.tensor(sl, device='cuda')
    out = torch.full_like(prefix, -9)
    lse = torch.full((2, 6), -9, dtype=torch.float32, device='cuda') if write_lse else None
    alias, pointer = out, out.data_ptr()
    lse_pointer = lse.data_ptr() if lse is not None else None
    for _ in range(2):
        assert merge_attn_states(out, prefix, prefix_lse, suffix, suffix_lse,
                                 output_lse=lse, prefill_tokens_with_context=cutoff) is None
        assert out.data_ptr() == pointer
        torch.testing.assert_close(alias, torch.tensor(expected, dtype=dtype, device='cuda'), rtol=0, atol=0)
        if lse is not None:
            assert lse.data_ptr() == lse_pointer
            torch.testing.assert_close(lse, torch.tensor(lse_expected, device='cuda'))
    assert out.device.type == 'cuda'


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('cutoff', [None, 0, 1])
@pytest.mark.parametrize('write_lse', [False, True])
def test_pending_readers_survive_external_stores(dtype, cutoff, write_lse):
    """Do not force old clones/expressions between their creation and merge."""
    import os
    from pathlib import Path
    shape = (2, 1, 32)
    prefix = torch.ones(shape, dtype=dtype, device='cuda')
    suffix = torch.ones_like(prefix)
    pl = torch.zeros((1, 2), dtype=torch.float32, device='cuda')
    sl = torch.zeros_like(pl)
    out = torch.full_like(prefix, -7)
    lse = torch.full_like(pl, 19) if write_lse else None
    alias = out.view(-1)
    pointer = out.data_ptr()
    lse_pointer = lse.data_ptr() if lse is not None else None
    expected_old = np.full(shape, -7, np.float32)
    expected_old_lse = np.full((1, 2), 19, np.float32)
    for rep, (p, s) in enumerate([(1., 3.), (5., 9.)]):
        prefix.fill_(p); suffix.fill_(s)
        # Materialize existing inputs/outputs before constructing pending readers.
        torch.cuda.synchronize()
        old_out = out.clone()
        old_consumer = out.float() + 5
        old_lse = lse.clone() if lse is not None else None
        assert merge_attn_states(out, prefix, pl, suffix, sl, output_lse=lse,
                                 prefill_tokens_with_context=cutoff) is None
        # Only now materialize both old and new arrays.
        def array(t): return t.detach().float().cpu().numpy().copy()
        arrays = {'old': array(old_out), 'consumer': array(old_consumer),
                  'out': array(out), 'alias': array(alias)}
        expected = np.full(shape, (p+s)/2, np.float32)
        expected_lse = np.full((1, 2), np.log(2), np.float32)
        if cutoff is not None:
            expected[cutoff:] = s
            expected_lse[:, cutoff:] = 0
        np.testing.assert_array_equal(arrays['old'], expected_old)
        np.testing.assert_array_equal(arrays['consumer'], expected_old + 5)
        np.testing.assert_array_equal(arrays['out'], expected)
        np.testing.assert_array_equal(arrays['alias'], expected.reshape(-1))
        assert out.data_ptr() == alias.data_ptr() == pointer
        if lse is not None:
            arrays['old_lse'] = array(old_lse); arrays['lse'] = array(lse)
            np.testing.assert_array_equal(arrays['old_lse'], expected_old_lse)
            np.testing.assert_allclose(arrays['lse'], expected_lse, atol=1e-6, rtol=0)
            assert lse.data_ptr() == lse_pointer
        if os.environ.get('B1_OUT'):
            for name, value in arrays.items():
                np.save(Path(os.environ['B1_OUT']) / f'{str(dtype).split(".")[-1]}_{cutoff}_{write_lse}_{rep}_{name}.npy', value)
        expected_old = expected
        expected_old_lse = expected_lse


@pytest.mark.skipif(__import__('os').environ.get('B1_ROLE') != 'jittor',
                    reason='Adapter-only refusal guards; Native invalid inputs not launched')
@pytest.mark.parametrize('case', ['scale', 'dtype', 'shape', 'cutoff_type'])
def test_invalid_merge_keeps_outputs(case):
    prefix = torch.ones((2, 1, 32), dtype=torch.float32, device='cuda')
    suffix = torch.ones_like(prefix)
    pl = torch.zeros((1, 2), device='cuda'); sl = torch.zeros_like(pl)
    out = torch.full_like(prefix, -7); lse = torch.full_like(pl, 19)
    ptrs = out.data_ptr(), lse.data_ptr()
    kwargs = {'output_lse': lse}
    if case == 'scale': kwargs['output_scale'] = torch.ones((), device='cuda')
    elif case == 'dtype': prefix = prefix.to(torch.float16)
    elif case == 'shape': prefix = prefix[:1]
    else: kwargs['prefill_tokens_with_context'] = 'invalid'
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        merge_attn_states(out, prefix, pl, suffix, sl, **kwargs)
    assert ptrs == (out.data_ptr(), lse.data_ptr())
    np.testing.assert_array_equal(out.cpu().numpy(), np.full((2, 1, 32), -7))
    np.testing.assert_array_equal(lse.cpu().numpy(), np.full((1, 2), 19))

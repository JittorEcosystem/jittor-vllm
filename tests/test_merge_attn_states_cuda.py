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

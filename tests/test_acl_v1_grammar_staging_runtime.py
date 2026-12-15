"""Real Torch-frontend tensor staging; not an ACL device acceptance claim."""
import numpy as np
import pytest
import torch
from jittor_vllm import acl_v1_grammar as api


def test_compact_alignment_publishes_snapshot_into_staging_tensor():
    packed = np.array([[1], [2], [4], [8], [16], [-2147483648]], dtype=np.int32)
    original = packed.copy()
    aligned, indices = api.align_mask(torch, packed, ['b', 'missing', 'a'],
        ['plain', 'a', 'b'], {'a': [11, 12], 'b': [7]}, 6, False)
    np.testing.assert_array_equal(aligned.numpy(), [[-1], [8], [16], [-2147483648], [1], [2]])
    assert indices == [4, 5, 1, 2, 3]
    np.testing.assert_array_equal(packed, original)
    assert aligned.dtype == torch.int32 and aligned.device.type == 'cpu'


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('width,indices', [(32, None), (70, [2, 0])])
def test_staged_signed_masks_drive_real_inplace_tensor_values(dtype, width, indices):
    raw = np.array([[-2147483648, -1, 1], [2147483647, 0, -2147483647],
                    [-1, -2147483648, -1431655766]], dtype=np.int32)
    rows = ['a', 'b', 'c']
    with torch.no_grad():
        words, _ = api.align_mask(torch, raw, rows, rows, {}, 3, False)
        logits = torch.arange(3 * 76, dtype=torch.float32).reshape(3, 76).to(dtype)
        alias, pointer = logits.view(-1), logits.data_ptr()
        expected = logits.float().numpy().copy()
        for row in range(3) if indices is None else indices:
            for token in range(width):
                if not ((int(raw[row, token // 32]) >> (token % 32)) & 1):
                    expected[row, token] = -np.inf
        assert api.mask_logits(torch, logits, words, width, indices) is None
        np.testing.assert_array_equal(logits.float().numpy(), expected)
        np.testing.assert_array_equal(alias.float().numpy(), expected.reshape(-1))
        assert logits.data_ptr() == pointer
        np.testing.assert_array_equal(words.numpy(), raw)


def test_empty_alignment_is_not_an_all_ones_nonempty_mask():
    aligned, indices = api.align_mask(torch, np.empty((0, 2), dtype=np.int32),
                                      [], [], {}, 0, False)
    assert tuple(aligned.shape) == (0, 2) and indices == []

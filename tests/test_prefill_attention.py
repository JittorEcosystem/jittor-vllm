"""The native prefill attention answers only plain causal paged prefills."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt

import jittor_vllm.triton_attn as ta


def _meta(**overrides):
    base = dict(
        num_actual_tokens=6,
        seq_lens=jt.zeros((3,), dtype="int32"),
        query_start_loc=jt.zeros((4,), dtype="int32"),
        block_table=jt.zeros((3, 4), dtype="int32"),
        use_cascade=False,
        common_prefix_len=0,
        rswa_window=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class PrefillShapeTests(unittest.TestCase):
    def setUp(self):
        self.query = jt.zeros((6, 16, 128))
        self.cache = jt.zeros((8, 8, 16, 256))

    def test_a_plain_prefill_is_answered(self):
        self.assertTrue(ta._prefill_shapes(_meta(), self.query, self.cache))

    def test_cascade_attention_keeps_the_original_path(self):
        self.assertFalse(ta._prefill_shapes(_meta(use_cascade=True),
                                            self.query, self.cache))

    def test_sliding_window_keeps_the_original_path(self):
        self.assertFalse(ta._prefill_shapes(_meta(rswa_window=128),
                                            self.query, self.cache))

    def test_a_shared_prefix_keeps_the_original_path(self):
        self.assertFalse(ta._prefill_shapes(_meta(common_prefix_len=8),
                                            self.query, self.cache))

    def test_a_mismatched_query_start_loc_keeps_the_original_path(self):
        meta = _meta(query_start_loc=jt.zeros((5,), dtype="int32"))
        self.assertFalse(ta._prefill_shapes(meta, self.query, self.cache))

    def test_padded_tokens_keep_the_original_path(self):
        meta = _meta(num_actual_tokens=5)
        self.assertFalse(ta._prefill_shapes(meta, self.query, self.cache))

    def test_long_prompt_uses_the_upstream_attention(self):
        meta = _meta(max_query_len=2048)
        self.assertFalse(ta._prefill_shapes(meta, self.query, self.cache))


    def test_cached_context_uses_the_upstream_attention(self):
        meta = _meta(max_query_len=6, max_seq_len=2048)
        self.assertFalse(ta._prefill_shapes(meta, self.query, self.cache))


def _round_to_bf16(values):
    bits = values.view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def _tiled_attention_reference(query, key, value, scale):
    scores = (query @ key.T) * scale
    positions = np.arange(len(query))
    scores[positions[:, None] < positions[None, :]] = -np.inf
    maximum = np.full(len(query), -np.inf, dtype=np.float32)
    denominator = np.zeros(len(query), dtype=np.float32)
    output = np.zeros_like(query)
    for start in range(0, len(query), 32):
        block = scores[:, start:start + 32]
        updated_maximum = np.maximum(maximum, block.max(axis=1))
        alpha = np.exp(maximum - updated_maximum)
        weights = np.exp(block - updated_maximum[:, None])
        output = output * alpha[:, None] + _round_to_bf16(weights) @ value[start:start + 32]
        denominator = denominator * alpha + weights.sum(axis=1)
        maximum = updated_maximum
    return _round_to_bf16(output / denominator[:, None])


@pytest.mark.cuda
def test_bf16_prefill_matches_tiled_probability_rounding():
    if not jt.flags.use_cuda:
        pytest.skip("CUDA required for the captured BF16 kernel")
    rng = np.random.default_rng(7)
    lengths = np.array([3, 37, 66], dtype=np.int32)
    starts = np.concatenate((np.array([0], dtype=np.int32), lengths.cumsum(dtype=np.int32)))
    blocks = np.array([[5, 0, 0, 0, 0], [6, 4, 2, 0, 0], [7, 3, 0, 8, 1]], dtype=np.int32)
    block_size, num_heads, head_dim = 16, 4, 128
    query = rng.integers(-16, 17, (starts[-1], num_heads, head_dim)).astype(np.float32) / 16
    cache = rng.integers(-16, 17, (9, 2, block_size, 2 * head_dim)).astype(np.float32) / 16
    scale = np.float32(head_dim ** -0.5)
    expected = np.empty_like(query)
    for request, length in enumerate(lengths):
        rows = slice(starts[request], starts[request + 1])
        positions = np.arange(length)
        physical_blocks = blocks[request, positions // block_size]
        for head in range(num_heads):
            kv_head = head // 2
            kv = cache[physical_blocks, kv_head, positions % block_size]
            expected[rows, head] = _tiled_attention_reference(
                query[rows, head], kv[:, :head_dim], kv[:, head_dim:], scale)

    with patch.dict("os.environ", {"JITTOR_VLLM_JITTOR_PREFILL_ATTENTION": "1"}), jt.no_grad():
        observed = ta._prefill_attention(
            jt.array(query).bfloat16(), jt.array(cache).bfloat16(), jt.array(blocks),
            jt.array(lengths), jt.array(starts), float(scale),
        )
        assert str(observed.device).startswith("cuda")
        observed.sync(True, False)
        assert observed.location() == "device"
        actual = observed.float32().numpy()
    error = actual - expected
    assert np.sqrt(np.mean(error ** 2)) < 3e-5
    assert jt.core.backend_fallback_count() == 0


if __name__ == '__main__':
    unittest.main()

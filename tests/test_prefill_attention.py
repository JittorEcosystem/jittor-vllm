"""The native prefill attention answers only plain causal paged prefills."""

import unittest
from types import SimpleNamespace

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


if __name__ == '__main__':
    unittest.main()

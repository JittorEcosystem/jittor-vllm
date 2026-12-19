"""The Jittor decode translation: cache scatter and padded attention.

These are host-side checks of the arithmetic. The CUDA path itself is verified
by the offline generation evidence in ``support/``.
"""

import os
import unittest
from unittest.mock import patch

import numpy as np
import jittor as jt

from jittor_vllm.triton_attn import (
    _ATTN_UPDATE_SRC,
    _decode_metadata_now,
    _install_decode_replay,
    _element_size,
    _is_float_dtype,
    _out_dtype,
    _FUSED_ATTN_COPY_SRC,
    _SPLITS,
    _copy_scatter,
    _decode_attention,
    _decode_attention_fused,
    _attn_update_inplace,
    _fused_attn_copy,
    _is_decode_step,
    _mirror_entry,
    _mirror_ready,
    _scatter_kv,
)



def float32_reference(query, key, value, cache, table, lengths, slots,
                      scale, block_size=4):
    """Attention and updated cache in float32, for the tolerance checks."""
    requests, heads, head_dim = query.shape
    expected_cache = cache.copy()
    for request, slot in enumerate(slots):
        block, offset = int(slot) // block_size, int(slot) % block_size
        expected_cache[block, :, offset, :head_dim] = key[request]
        expected_cache[block, :, offset, head_dim:] = value[request]
    kv_heads = key.shape[1]
    repeat = heads // kv_heads
    expected = np.empty_like(query)
    for request, length in enumerate(lengths):
        pages = np.stack([cache[table[request][p // block_size], :,
                               p % block_size]
                          for p in range(int(length) - 1)])
        keys = np.concatenate([pages[..., :head_dim], key[request][None]],
                              axis=0)
        values = np.concatenate([pages[..., head_dim:], value[request][None]],
                                axis=0)
        keys = np.repeat(keys, repeat, axis=1)
        values = np.repeat(values, repeat, axis=1)
        score = np.einsum('hd,phd->hp', query[request], keys) * scale
        score -= score.max(axis=-1, keepdims=True)
        weights = np.exp(score)
        weights /= weights.sum(axis=-1, keepdims=True)
        expected[request] = np.einsum('hp,phd->hd', weights, values)
    return expected

class TestDecodeAttention(unittest.TestCase):
    def test_matches_a_numpy_reference(self):
        rng = np.random.default_rng(0)
        requests, heads, kv_heads, block_size, head_dim, max_blocks = (
            2, 4, 2, 4, 8, 5)
        query = rng.standard_normal(
            (requests, heads, head_dim)).astype(np.float32)
        cache = rng.standard_normal(
            (3, kv_heads, block_size, 2 * head_dim)).astype(np.float32)
        table = np.array([[0, 1, 2, 0, 0], [1, 2, 0, 0, 0]], np.int32)
        lengths = np.array([9, 5], np.int32)
        scale = 0.25
        got = _decode_attention(
            jt.array(query), jt.array(cache), jt.array(lengths),
            jt.array(table), scale).numpy()
        repeat = heads // kv_heads
        expected = np.empty_like(query)
        for request in range(requests):
            positions = np.arange(max_blocks * block_size)
            blocks = table[request][positions // block_size]
            offsets = positions % block_size
            pages = cache[blocks, :, offsets, :]
            pages = np.repeat(pages, repeat, axis=1)
            keys, values = pages[..., :head_dim], pages[..., head_dim:]
            live = positions < lengths[request]
            score = np.einsum('hd,phd->hp', query[request], keys) * scale
            score = np.where(live[None, :], score, -1.0e30)
            score = score - score.max(axis=-1, keepdims=True)
            weights = np.exp(score)
            weights /= weights.sum(axis=-1, keepdims=True)
            expected[request] = np.einsum('hp,phd->hd', weights, values)
        np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)

    def test_masked_positions_do_not_contribute(self):
        query = jt.array(np.ones((1, 1, 2), np.float32))
        cache = np.zeros((1, 1, 2, 4), np.float32)
        cache[0, 0, 0, :2] = 1.0
        cache[0, 0, 0, 2:] = 3.0
        cache[0, 0, 1, :2] = -1.0e6
        cache[0, 0, 1, 2:] = -1.0e6
        got = _decode_attention(
            query, jt.array(cache), jt.array(np.array([1], np.int32)),
            jt.array(np.array([[0]], np.int32)), 1.0).numpy()
        np.testing.assert_allclose(got, np.full((1, 1, 2), 3.0), atol=1e-5)


class TestCacheScatter(unittest.TestCase):
    def test_writes_each_token_at_its_slot(self):
        cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
        key = jt.array(np.arange(12, dtype=np.float32).reshape(3, 2, 2))
        value = jt.array(
            (100 + np.arange(12)).astype(np.float32).reshape(3, 2, 2))
        slots = jt.array(np.array([1, 5, 2], np.int32))
        _scatter_kv(key, value, cache, slots)
        written = cache.numpy()
        for token, slot in enumerate((1, 5, 2)):
            block, offset = slot // 4, slot % 4
            np.testing.assert_array_equal(
                written[block, :, offset, :2], key.numpy()[token])
            np.testing.assert_array_equal(
                written[block, :, offset, 2:], value.numpy()[token])


class TestMirrorCache(unittest.TestCase):
    def test_mirror_is_a_separate_contiguous_copy(self):
        cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
        mirror = _mirror_ready(cache)
        np.testing.assert_array_equal(mirror.numpy(), cache.numpy())
        key = jt.array(np.ones((1, 2, 2), np.float32))
        value = jt.array(np.zeros((1, 2, 2), np.float32))
        _scatter_kv(key, value, cache, jt.array(np.array([5], np.int32)))
        # The paged cache changed; the mirror is its own buffer.
        self.assertNotEqual(float(np.abs(cache.numpy()).max()), 0.0)
        np.testing.assert_array_equal(mirror.numpy(), np.zeros((2, 2, 4, 4)))

    def test_mirror_refreshes_after_prompt_processing(self):
        cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
        _mirror_ready(cache)
        entry = _mirror_entry(cache)
        key = jt.array(np.ones((1, 2, 2), np.float32))
        value = jt.array(np.zeros((1, 2, 2), np.float32))
        _scatter_kv(key, value, cache, jt.array(np.array([5], np.int32)))
        entry[2] = True          # what a non-decode update marks
        refreshed = _mirror_ready(cache)
        np.testing.assert_array_equal(refreshed.numpy(), cache.numpy())

    def test_only_replacing_the_mirror_resets_decode_write_readiness(self):
        for inplace in (True, False):
            with self.subTest(inplace=inplace), patch.dict(
                    os.environ, {"JITTOR_VLLM_MIRROR_INPLACE": str(int(inplace))}):
                cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
                mirror = _mirror_ready(cache)
                entry = _mirror_entry(cache)
                cache.assign(jt.ones_like(cache))
                entry[2], entry[3] = True, True
                refreshed = _mirror_ready(cache)
                self.assertEqual(refreshed is mirror, inplace)
                self.assertEqual(entry[3], inplace)
                np.testing.assert_array_equal(refreshed.numpy(), cache.numpy())

    def test_decode_detection_without_a_forward_context(self):
        self.assertFalse(_is_decode_step())


class TestFusedAttention(unittest.TestCase):
    def test_declines_without_cuda(self):
        # Host tests run on the CPU build; the kernel is CUDA-only, so the
        # translation must fall back rather than compile CUDA source here.
        if jt.flags.use_cuda:
            self.skipTest("the CUDA build takes the fused path")
        query = jt.array(np.zeros((1, 2, 4), np.float32))
        cache = jt.array(np.zeros((1, 2, 8, 8), np.float32))
        lengths = jt.array(np.array([3], np.int32))
        table = jt.array(np.array([[0]], np.int32))
        self.assertIsNone(
            _decode_attention_fused(query, cache, lengths, table, 0.5))

    def test_declines_for_unsupported_head_dim(self):
        # Six is not a power of two: the shared-memory reduction cannot use
        # the halving tree, so the translation falls back on any device.
        query = jt.array(np.zeros((1, 2, 6), np.float32))
        cache = jt.array(np.zeros((1, 2, 8, 12), np.float32))
        lengths = jt.array(np.array([3], np.int32))
        table = jt.array(np.array([[0]], np.int32))
        self.assertIsNone(
            _decode_attention_fused(query, cache, lengths, table, 0.5))

    def test_environment_can_disable_it(self):
        query = jt.array(np.zeros((1, 2, 4), np.float32))
        cache = jt.array(np.zeros((1, 2, 8, 8), np.float32))
        lengths = jt.array(np.array([3], np.int32))
        table = jt.array(np.array([[0]], np.int32))
        os.environ["JITTOR_VLLM_FUSED_ATTN"] = "0"
        try:
            self.assertIsNone(
                _decode_attention_fused(query, cache, lengths, table, 0.5))
        finally:
            del os.environ["JITTOR_VLLM_FUSED_ATTN"]


class TestSlotSplitCache(unittest.TestCase):
    def setUp(self):
        _SPLITS.clear()

    def tearDown(self):
        _SPLITS.clear()

    def test_same_mapping_reuses_one_split(self):
        cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
        key = jt.array(np.ones((3, 2, 2), np.float32))
        value = jt.array(np.zeros((3, 2, 2), np.float32))
        slots = jt.array(np.array([1, 5, 2], np.int32))
        _scatter_kv(key, value, cache, slots)
        self.assertEqual(len(_SPLITS), 1)
        entry = next(iter(_SPLITS.values()))
        self.assertIs(entry[0], slots)
        _scatter_kv(key, value, cache, slots)
        self.assertEqual(len(_SPLITS), 1)
        self.assertIs(next(iter(_SPLITS.values())), entry)

    def test_a_new_mapping_adds_an_entry(self):
        cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
        key = jt.array(np.ones((1, 2, 2), np.float32))
        value = jt.array(np.zeros((1, 2, 2), np.float32))
        _scatter_kv(key, value, cache, jt.array(np.array([1], np.int32)))
        _scatter_kv(key, value, cache, jt.array(np.array([2], np.int32)))
        self.assertEqual(len(_SPLITS), 2)


class TestCopyScatter(unittest.TestCase):
    def _args(self):
        cache = jt.array(np.zeros((2, 2, 4, 4), np.float32))
        key = jt.array(np.ones((1, 2, 2), np.float32))
        value = jt.array(np.zeros((1, 2, 2), np.float32))
        slots = jt.array(np.array([1], np.int32))
        return key, value, cache, slots

    def test_declines_without_cuda(self):
        if jt.flags.use_cuda:
            self.skipTest("the CUDA build runs the copy-scatter kernel")
        self.assertIsNone(_copy_scatter(*self._args()))

    def test_environment_can_disable_it(self):
        os.environ["JITTOR_VLLM_COPY_SCATTER"] = "0"
        try:
            self.assertIsNone(_copy_scatter(*self._args()))
        finally:
            del os.environ["JITTOR_VLLM_COPY_SCATTER"]


if __name__ == "__main__":
    unittest.main()


class TestFusedAttentionCopy(unittest.TestCase):
    """One kernel updates the mirror and consumes it for the step."""

    @staticmethod
    def _inputs():
        rng = np.random.default_rng(3)
        requests, heads, kv_heads, block_size, head_dim = 2, 4, 2, 4, 8
        blocks, table_width = 3, 6
        query = rng.standard_normal(
            (requests, heads, head_dim)).astype(np.float32)
        key = rng.standard_normal(
            (requests, kv_heads, head_dim)).astype(np.float32)
        value = rng.standard_normal(
            (requests, kv_heads, head_dim)).astype(np.float32)
        cache = rng.standard_normal(
            (blocks, kv_heads, block_size, 2 * head_dim)).astype(np.float32)
        table = np.array([[0, 1, 2, 0, 0, 0], [1, 2, 0, 0, 0, 0]], np.int32)
        lengths = np.array([9, 5], np.int32)
        slots = np.array([2 * block_size + 1, 0 * block_size + 3], np.int64)
        return query, key, value, cache, table, lengths, slots

    def test_returns_the_attention_and_the_updated_cache(self):
        (query, key, value, cache, table, lengths,
         slots) = self._inputs()
        if not jt.flags.use_cuda:
            self.skipTest("the kernel is CUDA only")
        os.environ.pop("JITTOR_VLLM_FUSED_ATTN_COPY", None)
        scale = 0.25
        attended, updated = _fused_attn_copy(
            jt.array(query), jt.array(key), jt.array(value), jt.array(cache),
            jt.array(table), jt.array(lengths), jt.array(slots), scale)
        got = attended.numpy()
        got_cache = updated.numpy()

        expected_cache = cache.copy()
        for request, slot in enumerate(slots):
            block, offset = int(slot) // 4, int(slot) % 4
            head_dim = key.shape[-1]
            expected_cache[block, :, offset, :head_dim] = key[request]
            expected_cache[block, :, offset, head_dim:] = value[request]

        repeat = 4 // value.shape[1]
        expected = np.empty_like(query)
        for request, length in enumerate(lengths):
            pages = np.stack([cache[table[request][p // 4], :, p % 4]
                              for p in range(int(length) - 1)])
            head_dim = key.shape[-1]
            keys = np.concatenate([pages[..., :head_dim], key[request][None]],
                                  axis=0)
            values = np.concatenate([pages[..., head_dim:], value[request][None]],
                                    axis=0)
            keys = np.repeat(keys, repeat, axis=1)
            values = np.repeat(values, repeat, axis=1)
            score = np.einsum('hd,phd->hp', query[request], keys) * scale
            score -= score.max(axis=-1, keepdims=True)
            weights = np.exp(score)
            weights /= weights.sum(axis=-1, keepdims=True)
            expected[request] = np.einsum('hp,phd->hd', weights, values)

        np.testing.assert_allclose(got_cache, expected_cache, atol=0, rtol=0)
        np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)

    def test_declines_without_cuda(self):
        query = jt.array(np.zeros((1, 2, 8), np.float32))
        key = jt.array(np.zeros((1, 1, 8), np.float32))
        value = jt.array(np.zeros((1, 1, 8), np.float32))
        cache = jt.array(np.zeros((2, 1, 4, 16), np.float32))
        table = jt.array(np.array([[0]], np.int32))
        lengths = jt.array(np.array([1], np.int32))
        slots = jt.array(np.array([0], np.int64))
        if jt.flags.use_cuda:
            self.skipTest("only meaningful on a host build")
        self.assertIsNone(
            _fused_attn_copy(query, key, value, cache, table, lengths,
                             slots, 0.5))

    def test_environment_can_disable_it(self):
        query = jt.array(np.zeros((1, 2, 8), np.float32))
        key = jt.array(np.zeros((1, 1, 8), np.float32))
        value = jt.array(np.zeros((1, 1, 8), np.float32))
        cache = jt.array(np.zeros((2, 1, 4, 16), np.float32))
        table = jt.array(np.array([[0]], np.int32))
        lengths = jt.array(np.array([1], np.int32))
        slots = jt.array(np.array([0], np.int64))
        os.environ["JITTOR_VLLM_FUSED_ATTN_COPY"] = "0"
        try:
            self.assertIsNone(
                _fused_attn_copy(query, key, value, cache, table, lengths,
                                 slots, 0.5))
        finally:
            del os.environ["JITTOR_VLLM_FUSED_ATTN_COPY"]


class TestInPlaceCacheUpdate(unittest.TestCase):
    """The cache is an explicit kernel output, so no full copy is needed."""

    def _inputs(self):
        rng = np.random.default_rng(5)
        requests, heads, kv_heads, block_size, head_dim = 2, 4, 2, 4, 8
        blocks, table_width = 6, 6
        query = rng.standard_normal(
            (requests, heads, head_dim)).astype(np.float32)
        key = rng.standard_normal(
            (requests, kv_heads, head_dim)).astype(np.float32)
        value = rng.standard_normal(
            (requests, kv_heads, head_dim)).astype(np.float32)
        cache = rng.standard_normal(
            (blocks, kv_heads, block_size, 2 * head_dim)).astype(np.float32)
        table = np.array([[0, 1, 2, 0, 0, 0], [1, 2, 3, 0, 0, 0]], np.int32)
        lengths = np.array([9, 5], np.int32)
        slots = np.array([2 * block_size + 1, 3 * block_size + 3], np.int64)
        return query, key, value, cache, table, lengths, slots

    def test_writes_the_rows_in_place_and_accumulates(self):
        if not jt.flags.use_cuda:
            self.skipTest("the kernel is CUDA only")
        os.environ.pop("JITTOR_VLLM_INPLACE_UPDATE", None)
        (query, key, value, cache, table, lengths, slots) = self._inputs()
        mirror = jt.array(cache)
        scale = 0.25
        attended = _attn_update_inplace(
            jt.array(query), jt.array(key), jt.array(value), mirror,
            jt.array(table), jt.array(lengths), jt.array(slots), scale)
        self.assertIsNotNone(attended)

        expected = cache.copy()
        for request, slot in enumerate(slots):
            block, offset = int(slot) // 4, int(slot) % 4
            head_dim = key.shape[-1]
            expected[block, :, offset, :head_dim] = key[request]
            expected[block, :, offset, head_dim:] = value[request]
        np.testing.assert_allclose(
            mirror.numpy(), expected, atol=0, rtol=0)

        # A second step through the same mirror must build on the first.
        key2 = np.full_like(key, 2.0)
        value2 = np.full_like(value, 3.0)
        block_size = int(mirror.shape[2])
        slots2 = np.array([2 * block_size + 2, 3 * block_size + 0], np.int64)
        _attn_update_inplace(
            jt.array(query), jt.array(key2), jt.array(value2), mirror,
            jt.array(table), jt.array(lengths), jt.array(slots2), scale)
        for request, slot in enumerate(slots2):
            block, offset = int(slot) // 4, int(slot) % 4
            head_dim = key.shape[-1]
            expected[block, :, offset, :head_dim] = key2[request]
            expected[block, :, offset, head_dim:] = value2[request]
        np.testing.assert_allclose(
            mirror.numpy(), expected, atol=0, rtol=0)

    def test_environment_can_disable_it(self):
        query = jt.array(np.zeros((1, 2, 8), np.float32))
        key = jt.array(np.zeros((1, 1, 8), np.float32))
        value = jt.array(np.zeros((1, 1, 8), np.float32))
        cache = jt.array(np.zeros((2, 1, 4, 16), np.float32))
        table = jt.array(np.array([[0]], np.int32))
        lengths = jt.array(np.array([1], np.int32))
        slots = jt.array(np.array([0], np.int64))
        os.environ["JITTOR_VLLM_INPLACE_UPDATE"] = "0"
        try:
            self.assertIsNone(
                _attn_update_inplace(query, key, value, cache, table,
                                     lengths, slots, 0.5))
        finally:
            del os.environ["JITTOR_VLLM_INPLACE_UPDATE"]


class TestAttentionTailReduction(unittest.TestCase):
    def test_head_dims_below_a_warp_keep_the_tree_reduction(self):
        import types as _types
        from unittest.mock import patch

        import jittor_vllm.triton_attn as ta

        class Var:
            def __init__(self, shape, dtype="float32"):
                self.shape = shape
                self.dtype = dtype

        captured = {}

        def code(*args, cuda_src=None, **kwargs):
            captured["src"] = cuda_src

        fake = _types.ModuleType("jittor")
        fake.flags = _types.SimpleNamespace(use_cuda=1, use_acl=0)
        fake.compiler = _types.SimpleNamespace(has_cuda=1, has_acl=0)
        fake.Var = Var
        fake.float32 = "float32"
        fake.float16 = "float16"
        fake.bfloat16 = "bfloat16"
        fake.code = code
        fake.empty = lambda shape, dtype=None: Var(shape)

        def run(head_dim):
            query = Var((2, 4, head_dim))
            key = Var((2, 2, head_dim))
            value = Var((2, 2, head_dim))
            cache = Var((6, 2, 4, 2 * head_dim))
            table = Var((2, 6), "int32")
            lengths = Var((2,), "int32")
            slots = Var((2,), "int64")
            attended = ta._attn_update_inplace(
                query, key, value, cache, table, lengths, slots, 0.25)
            self.assertIsNotNone(attended)
            return captured["src"]

        with patch.object(ta, "jt", fake), patch.dict(
                os.environ, {"JITTOR_VLLM_ATTN_WARP_TAIL": "1"}):
            warp_src = run(128)
            tree_src = run(16)
        # One lane per dimension needs at least a warp; a narrower head keeps
        # the shared-memory tree so the kernel stays correct.
        self.assertIn("__shfl_down_sync", warp_src)
        self.assertNotIn("__shfl_down_sync", tree_src)
        self.assertIn("st >>= 1", tree_src)


class TestKernelShapesAreRuntime(unittest.TestCase):
    """Request counts must come from the inputs, not from the source text.

    The source is part of the JIT cache key, so a request count baked into it
    compiles a new kernel for every batch size the server happens to see.
    """

    def test_attention_kernels_read_the_request_count_from_the_input(self):
        for source in (_ATTN_UPDATE_SRC, _FUSED_ATTN_COPY_SRC):
            self.assertNotIn("__R__", source)
            self.assertIn("in0_shape0 *", source)


class TestBf16Kernels(unittest.TestCase):
    """The fused kernels cast in and out of the model dtype, accumulating in
    float32, so float16/bfloat16 inputs take the same path as float32."""

    def test_dtype_helpers_accept_half_precisions(self):
        for name in ("float32", "torch.float32", "float16", "torch.float16",
                     "bfloat16", "torch.bfloat16"):
            self.assertTrue(_is_float_dtype(name))
        self.assertFalse(_is_float_dtype("int32"))
        self.assertEqual(_out_dtype("bfloat16"), jt.bfloat16)
        self.assertEqual(_out_dtype("torch.float16"), jt.float16)
        self.assertEqual(_out_dtype("float32"), jt.float32)
        self.assertEqual(_element_size("bfloat16"), 2)
        self.assertEqual(_element_size("float32"), 4)

    def test_attention_and_cache_update_accept_bfloat16(self):
        if not jt.flags.use_cuda:
            self.skipTest("the kernel is CUDA only")
        (query, key, value, cache, table, lengths,
         slots) = TestFusedAttentionCopy._inputs()
        scale = 0.25
        def bf(array):
            return jt.array(array.astype(np.float32)).cast("bfloat16")
        attended, updated = _fused_attn_copy(
            bf(query), bf(key), bf(value), bf(cache), jt.array(table),
            jt.array(lengths), jt.array(slots), scale)
        self.assertEqual(str(attended.dtype), "bfloat16")
        self.assertEqual(str(updated.dtype), "bfloat16")
        # bf16 has eight explicit bits: compare against the float32 reference
        # with a tolerance of a few bf16 ulps.
        expected = float32_reference(query, key, value, cache, table, lengths,
                                     slots, scale)
        np.testing.assert_allclose(
            attended.numpy().astype(np.float32), expected, atol=0.06, rtol=0.06)


class TestDecodeReplay(unittest.TestCase):
    """Default-on device-graph replay of one decode step with opt-out."""

    def test_install_is_on_by_default_and_can_opt_out(self):
        import uuid
        from types import SimpleNamespace
        from unittest.mock import patch
        from jittor.compat import transaction as tx

        class Runner:
            def execute_model(self, *args, **kwargs):
                return "ok"

        module = SimpleNamespace(GPUModelRunner=Runner)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JITTOR_VLLM_DECODE_REPLAY", None)
            with tx.runtime_hook("decode-replay-default-" + uuid.uuid4().hex) as hook:
                with patch("importlib.import_module", return_value=module):
                    self.assertTrue(_install_decode_replay())
            hook.rollback()
            os.environ["JITTOR_VLLM_DECODE_REPLAY"] = "0"
            with patch("importlib.import_module", return_value=module):
                self.assertFalse(_install_decode_replay())

    def test_runner_no_auto_replay_scopes_flag_and_restores_on_error(self):
        import uuid
        from types import SimpleNamespace
        from unittest.mock import patch
        from jittor.compat import transaction as tx
        from jittor_vllm.buffers import patch_v2_model_runner_no_auto_replay

        for raises in (False, True):
            with self.subTest(raises=raises):
                seen = []

                class Runner:
                    def execute_model(self):
                        seen.append(int(jt.flags.auto_graph_replay))
                        if raises:
                            raise RuntimeError("boom")
                        return "ran"

                module = SimpleNamespace(GPUModelRunner=Runner)
                with tx.runtime_hook("no-auto-replay-" + uuid.uuid4().hex) as hook:
                    self.assertTrue(patch_v2_model_runner_no_auto_replay(module))
                    self.assertFalse(patch_v2_model_runner_no_auto_replay(module))
                    with jt.flag_scope(auto_graph_replay=1):
                        if raises:
                            with self.assertRaisesRegex(RuntimeError, "boom"):
                                Runner().execute_model()
                        else:
                            self.assertEqual(Runner().execute_model(), "ran")
                        self.assertEqual(jt.flags.auto_graph_replay, 1)
                hook.rollback()
                self.assertEqual(seen, [0])

    def test_attention_patch_delegates_on_cpu_acl_and_incomplete_stub(self):
        import types as _types
        import uuid
        from unittest.mock import patch
        from jittor.compat import transaction as tx
        import jittor_vllm.triton_attn as ta

        for label, fake_jt in (
            ("cpu", _types.SimpleNamespace(
                flags=_types.SimpleNamespace(use_cuda=0, use_acl=0, auto_graph_replay=0),
                compiler=_types.SimpleNamespace(has_cuda=0, has_acl=0))),
            ("acl", _types.SimpleNamespace(
                flags=_types.SimpleNamespace(use_cuda=1, use_acl=1, auto_graph_replay=0),
                compiler=_types.SimpleNamespace(has_cuda=0, has_acl=1))),
            ("incomplete_stub", _types.SimpleNamespace()),
        ):
            with self.subTest(backend=label):
                calls = []

                class TritonAttentionImpl:
                    attn_type = "decoder"

                    def forward(self, *args, **kwargs):
                        calls.append("forward")
                        return "upstream_fwd"

                    def do_kv_cache_update(self, *args, **kwargs):
                        calls.append("update")
                        return "upstream_upd"

                mod = _types.SimpleNamespace(TritonAttentionImpl=TritonAttentionImpl)
                with tx.runtime_hook("attn-guard-" + uuid.uuid4().hex) as hook:
                    with patch.object(ta, "jt", fake_jt),                             patch.object(ta, "_install_decode_replay", return_value=False):
                        self.assertTrue(ta.patch_triton_attention_impl(mod))
                        impl = TritonAttentionImpl()
                        meta = _types.SimpleNamespace(causal=True)
                        self.assertEqual(
                            impl.do_kv_cache_update(None, None, None, None, None),
                            "upstream_upd")
                        self.assertEqual(
                            impl.forward(None, None, None, None, None, meta, None),
                            "upstream_fwd")
                hook.rollback()
                self.assertEqual(calls, ["update", "forward"])

    def test_metadata_helper_needs_a_forward_context(self):
        # No vLLM engine in this process: the helper must answer None rather
        # than import the engine into a host test.
        self.assertIsNone(_decode_metadata_now())


class TestReplayStepScope(unittest.TestCase):
    def test_restores_public_flags_and_context_on_return_and_error(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from jittor_vllm.triton_attn import _ReplayModel

        for raises in (False, True):
            with self.subTest(raises=raises):
                original_meta = {"layer": SimpleNamespace()}
                original_slots = {"layer": object()}
                context = SimpleNamespace(attn_metadata=original_meta,
                                          slot_mapping=original_slots)
                ids, positions, lengths, table, slots, starts = [object() for _ in range(6)]

                def model(**kwargs):
                    self.assertEqual(jt.flags.auto_graph_replay, 0)
                    self.assertIs(kwargs["input_ids"], ids)
                    self.assertIs(kwargs["positions"], positions)
                    self.assertIsNone(kwargs["intermediate_tensors"])
                    self.assertIs(context.attn_metadata["layer"].seq_lens, lengths)
                    self.assertIs(context.attn_metadata["layer"].block_table, table)
                    self.assertIs(context.attn_metadata["layer"].slot_mapping, slots)
                    self.assertIs(context.attn_metadata["layer"].query_start_loc, starts)
                    self.assertIs(context.slot_mapping["layer"], slots)
                    if raises:
                        raise RuntimeError("model failure")
                    return ids

                wrapped = _ReplayModel(model)
                object.__setattr__(wrapped, "_template", original_meta)
                module = SimpleNamespace(get_forward_context=lambda: context)
                with patch.dict(sys.modules, {"vllm.forward_context": module}):
                    with jt.flag_scope(auto_graph_replay=1):
                        if raises:
                            with self.assertRaisesRegex(RuntimeError, "model failure"):
                                wrapped._step(ids, positions, lengths, table, slots, starts)
                        else:
                            self.assertIs(wrapped._step(ids, positions, lengths,
                                                        table, slots, starts), ids)
                        self.assertEqual(jt.flags.auto_graph_replay, 1)
                self.assertIs(context.attn_metadata, original_meta)
                self.assertIs(context.slot_mapping, original_slots)

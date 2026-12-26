"""vLLM's decoder-layer patches, against both conventions vLLM has used."""

import os
import types
import unittest
from unittest import mock

import numpy as np

import jittor as jt

from jittor_vllm import layers


def _rotary_module(returns_cache):
    """A stand-in for vLLM's rotary module, in either calling convention.

    ``_match_cos_sin_cache_dtype`` aligns the cache with the query. Older vLLM
    only mutates the attribute and returns nothing; newer versions hand the
    aligned cache back so the caller need not read it again.
    """

    module = types.ModuleType("vllm.model_executor.layers.rotary_embedding.base")

    class RotaryEmbedding:
        def __init__(self, head_size, rotary_dim, max_position, is_neox_style):
            self.head_size = head_size
            self.rotary_dim = rotary_dim
            self.is_neox_style = is_neox_style
            frequency = 1.0 / (10000 ** (
                np.arange(0, rotary_dim, 2, dtype="float32") / rotary_dim))
            angles = np.outer(
                np.arange(max_position, dtype="float32"), frequency)
            self.cos_sin_cache = jt.array(
                np.concatenate([np.cos(angles), np.sin(angles)], axis=-1))

        def _match_cos_sin_cache_dtype(self, query):
            return self.cos_sin_cache if returns_cache else None

        def forward_native(self, positions, query, key=None):
            raise AssertionError("the patch should not have deferred here")

    module.RotaryEmbedding = RotaryEmbedding
    return module


def _rotate(returns_cache):
    module = _rotary_module(returns_cache)
    assert layers.patch_rotary_embedding(module)
    layer = module.RotaryEmbedding(8, 8, 16, True)
    positions = jt.array(np.arange(3).astype("int64"))
    query = jt.array(np.random.RandomState(0).randn(3, 16).astype("float32"))
    key = jt.array(np.random.RandomState(1).randn(3, 8).astype("float32"))
    # vLLM's CustomOp.forward dispatches to one of these two; the patch
    # replaces both so the choice cannot change the answer.
    assert layer.forward_cuda.__func__ is layer.forward_native.__func__
    return layer.forward_cuda(positions, query, key)


class TestRotaryEmbeddingPatch(unittest.TestCase):
    def test_both_calling_conventions_rotate_the_same_way(self):
        old_query, old_key = _rotate(returns_cache=False)
        new_query, new_key = _rotate(returns_cache=True)
        self.assertLess(
            np.abs(old_query.numpy() - new_query.numpy()).max(), 1e-6)
        self.assertLess(np.abs(old_key.numpy() - new_key.numpy()).max(), 1e-6)

    def test_position_zero_is_left_unrotated(self):
        module = _rotary_module(returns_cache=False)
        layers.patch_rotary_embedding(module)
        layer = module.RotaryEmbedding(8, 8, 16, True)
        query = jt.array(np.random.RandomState(2).randn(1, 8).astype("float32"))
        key = jt.array(np.random.RandomState(3).randn(1, 8).astype("float32"))
        rotated_query, rotated_key = layer.forward_cuda(
            jt.array(np.zeros(1, dtype="int64")), query, key)
        self.assertLess(
            np.abs(rotated_query.numpy() - query.numpy()).max(), 1e-6)
        self.assertLess(np.abs(rotated_key.numpy() - key.numpy()).max(), 1e-6)

    @unittest.skipUnless(jt.compiler.build_config.backend == "cpu", "CPU profile")
    @mock.patch.dict(os.environ, {"JT_BACKEND": "cpu", "JITTOR_VLLM_PLATFORM": "cpu"})
    def _assert_separated_heads(self, neox, padded, packed=False):
        module = _rotary_module(returns_cache=True)
        layers.patch_rotary_embedding(module)
        layer = module.RotaryEmbedding(8, 4, 16, neox)
        positions_np = np.arange(6, dtype="int64").reshape(2, 3)
        query_backing = jt.array(np.arange(
            2 * 3 * 3 * (16 if padded else 8), dtype="float32").reshape(
                2, 3, 3, 16 if padded else 8) / 16)
        key_backing = jt.array(np.arange(
            2 * 3 * 2 * (16 if padded else 8), dtype="float32").reshape(
                2, 3, 2, 16 if padded else 8) / 32)
        query, key = query_backing[..., :8], key_backing[..., :8]
        if packed:
            query, key = query.reshape(2, 3, 24), key.reshape(2, 3, 16)
        before_query, before_key = query.numpy().copy(), key.numpy().copy()
        before_q_backing = query_backing.numpy().copy()
        before_k_backing = key_backing.numpy().copy()
        cache = layer.cos_sin_cache.numpy()[positions_np]

        def reference(value, heads):
            value = value.reshape(2, 3, heads, 8)
            span = value[..., :4]
            first, second = ((span[..., :2], span[..., 2:]) if neox
                             else (span[..., ::2], span[..., 1::2]))
            cos, sin = cache[..., None, :2], cache[..., None, 2:]
            left, right = first * cos - second * sin, second * cos + first * sin
            rotated = (np.concatenate((left, right), axis=-1) if neox
                       else np.stack((left, right), axis=-1).reshape(span.shape))
            return np.concatenate((rotated, value[..., 4:]), axis=-1)

        expected_q, expected_k = reference(before_query, 3), reference(before_key, 2)
        for method in (layer.forward_native, layer.forward_cuda):
            out_q, out_k = method(jt.array(positions_np), query, key)
            self.assertEqual(tuple(out_q.shape), tuple(query.shape))
            self.assertEqual(tuple(out_k.shape), tuple(key.shape))
            self.assertEqual(out_q.dtype, query.dtype)
            np.testing.assert_allclose(out_q.numpy(), expected_q.reshape(query.shape),
                                       atol=1e-5, rtol=1.3e-6)
            np.testing.assert_allclose(out_k.numpy(), expected_k.reshape(key.shape),
                                       atol=1e-5, rtol=1.3e-6)
            np.testing.assert_array_equal(out_q.numpy().reshape(2, 3, 3, 8)[..., 4:],
                                          before_query.reshape(2, 3, 3, 8)[..., 4:])
            np.testing.assert_array_equal(out_k.numpy().reshape(2, 3, 2, 8)[..., 4:],
                                          before_key.reshape(2, 3, 2, 8)[..., 4:])
            # Both patched entry points retain their existing functional
            # contract; a reshape must not write through the original slice.
            np.testing.assert_array_equal(query.numpy(), before_query)
            np.testing.assert_array_equal(key.numpy(), before_key)
            np.testing.assert_array_equal(query_backing.numpy(), before_q_backing)
            np.testing.assert_array_equal(key_backing.numpy(), before_k_backing)

    def test_separated_heads_gptj_partial_rotary(self):
        self._assert_separated_heads(neox=False, padded=False)

    def test_sliced_separated_heads_gptj_partial_rotary(self):
        self._assert_separated_heads(neox=False, padded=True)

    def test_sliced_separated_heads_neox_partial_rotary(self):
        self._assert_separated_heads(neox=True, padded=True)

    def test_existing_packed_gqa_layout(self):
        self._assert_separated_heads(neox=False, padded=False, packed=True)

    @unittest.skipUnless(jt.compiler.build_config.backend == "cpu", "CPU profile")
    def test_non_target_profiles_keep_original_helper_layout(self):
        module = _rotary_module(returns_cache=True)
        layers.patch_rotary_embedding(module)
        layer = module.RotaryEmbedding(8, 4, 16, False)
        positions = jt.zeros((2, 3), dtype="int64")
        query, key = jt.ones((2, 3, 3, 8)), jt.ones((2, 3, 2, 8))
        profiles = ({}, {"JITTOR_VLLM_PLATFORM": "cuda", "JT_BACKEND": "cuda"},
                    {"JITTOR_VLLM_PLATFORM": "rocm", "JT_BACKEND": "rocm"},
                    {"JITTOR_VLLM_PLATFORM": "cpu", "JT_BACKEND": "acl"},
                    {"JITTOR_VLLM_PLATFORM": "acl", "JT_BACKEND": "cpu"},
                    # Flags alone cannot label this actual CPU Core as ACL.
                    {"JITTOR_VLLM_PLATFORM": "acl", "JT_BACKEND": "acl"})
        for profile in profiles:
            with self.subTest(profile=profile), mock.patch.dict(os.environ):
                os.environ.pop("JITTOR_VLLM_PLATFORM", None)
                os.environ.pop("JT_BACKEND", None)
                os.environ.update(profile)
                with self.assertRaisesRegex(jt.JittorError, "Shape not match"):
                    layer.forward_native(positions, query, key)

    def test_no_key_keeps_original_forward(self):
        module = _rotary_module(returns_cache=True)
        calls = []

        def original(self, positions, query, key=None):
            calls.append((positions, query, key))
            return query, None

        module.RotaryEmbedding.forward_native = original
        layers.patch_rotary_embedding(module)
        layer = module.RotaryEmbedding(8, 4, 16, False)
        positions, query = jt.zeros((2, 3), dtype="int64"), jt.ones((2, 3, 2, 8))
        result, key = layer.forward_cuda(positions, query)
        self.assertIs(result, query)
        self.assertIsNone(key)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], positions)
        self.assertIs(calls[0][1], query)

    def test_patching_twice_changes_nothing(self):
        module = _rotary_module(returns_cache=True)
        self.assertTrue(layers.patch_rotary_embedding(module))
        self.assertFalse(layers.patch_rotary_embedding(module))


class TestQwen3AttentionPatch(unittest.TestCase):
    def test_non_acl_execution_keeps_original_forward(self):
        module = types.ModuleType("vllm.model_executor.models.qwen3")

        class Qwen3Attention:
            def __init__(self):
                self.q_norm = types.SimpleNamespace(weight=jt.ones(8))
                self.k_norm = types.SimpleNamespace(weight=jt.ones(8))

            def forward(self, positions, hidden_states):
                del positions
                return hidden_states + 1.0

        module.Qwen3Attention = Qwen3Attention
        self.assertTrue(layers.patch_qwen3_attention(module))
        self.assertFalse(layers.patch_qwen3_attention(module))
        hidden = jt.zeros((2, 8))
        output = module.Qwen3Attention().forward(jt.zeros((2,)), hidden)
        np.testing.assert_array_equal(output.numpy(), np.ones((2, 8)))


class TestGatedActivationPatch(unittest.TestCase):
    @staticmethod
    def _module():
        module = types.ModuleType("vllm.model_executor.layers.activation")

        class SiluAndMul:
            @staticmethod
            def forward_native(x):
                return x + 7.

        module.SiluAndMul = SiluAndMul
        return module

    def test_native_forward_and_its_gradients_remain_owned_by_upstream(self):
        module = self._module()
        original = module.SiluAndMul.forward_native
        self.assertTrue(layers.patch_activations(module))
        self.assertIs(module.SiluAndMul.forward_native, original)
        self.assertFalse(layers.patch_activations(module))
        x = jt.array([1., 2., 3.]).start_grad()
        output = module.SiluAndMul.forward_native(x)
        np.testing.assert_array_equal(output.numpy(), [8., 9., 10.])
        np.testing.assert_array_equal(jt.grad(output.sum(), x).numpy(), [1., 1., 1.])

    def test_private_cuda_forward_has_the_real_operators_no_autograd_contract(self):
        module = self._module()
        layers.patch_activations(module)
        raw = np.array([[.5, -1., 1.5, .3, 1.7, -.9]], dtype="float32")
        x = jt.array(raw).start_grad()
        output = module.SiluAndMul.forward_cuda(x)
        self.assertTrue(output.is_stop_grad())
        expected = raw[:, :3] / (1. + np.exp(-raw[:, :3])) * raw[:, 3:]
        np.testing.assert_allclose(output.numpy(), expected, rtol=1e-6, atol=1e-7)


class TestFusedQkNormRope(unittest.TestCase):
    def _call(self, head_dim=8, rotary_dim=8, is_neox=True, dtype=np.float32):
        positions = jt.array(np.array([0, 1], np.int32))
        query = jt.array(np.zeros((2, 2 * head_dim), dtype))
        key = jt.array(np.zeros((2, 1 * head_dim), dtype))
        weight = jt.array(np.ones(head_dim, dtype))
        cache = jt.array(np.zeros((4, rotary_dim), np.float32))
        return layers._qk_norm_rope(positions, query, key, weight, weight,
                                    cache, head_dim, rotary_dim, is_neox, 1e-6)

    def test_environment_can_disable_it(self):
        os.environ["JITTOR_VLLM_QK_FUSED"] = "0"
        try:
            self.assertIsNone(self._call())
        finally:
            del os.environ["JITTOR_VLLM_QK_FUSED"]

    def test_declines_for_unsupported_geometry(self):
        orig = os.environ.pop("JITTOR_VLLM_QK_FUSED", None)
        try:
            self.assertIsNone(self._call(is_neox=False))
            self.assertIsNone(self._call(head_dim=6, rotary_dim=6))
            self.assertIsNone(self._call(head_dim=8, rotary_dim=4))
            self.assertIsNone(self._call(dtype=np.int32))
        finally:
            if orig is not None:
                os.environ["JITTOR_VLLM_QK_FUSED"] = orig


class TestFusedQkvNormRope(unittest.TestCase):
    def _call(self, head_dim=8, q_heads=2, kv_heads=1, is_neox=True,
              dtype=np.float32, width=None):
        tokens = 2
        width = (q_heads + 2 * kv_heads) * head_dim if width is None else width
        packed = jt.array(np.zeros((tokens, width), np.float32))
        if dtype is not np.float32:
            packed = jt.array(np.zeros(packed.shape, dtype), dtype)
        weight = jt.array(np.ones(head_dim, np.float32))
        positions = jt.array(np.array([0, 1], np.int32))
        cache = jt.array(np.zeros((4, head_dim), np.float32))
        return layers._qkv_norm_rope(packed, weight, weight, positions, cache,
                                     head_dim, q_heads, kv_heads, head_dim,
                                     is_neox, 1e-6)

    def test_environment_can_disable_it(self):
        os.environ["JITTOR_VLLM_QKV_FUSED"] = "0"
        try:
            self.assertIsNone(self._call())
        finally:
            del os.environ["JITTOR_VLLM_QKV_FUSED"]

    def test_declines_for_unsupported_geometry(self):
        orig = os.environ.pop("JITTOR_VLLM_QKV_FUSED", None)
        try:
            self.assertIsNone(self._call(is_neox=False))
            self.assertIsNone(self._call(head_dim=6))
            self.assertIsNone(self._call(dtype=np.int32))
            self.assertIsNone(self._call(head_dim=8, width=40))
        finally:
            if orig is not None:
                os.environ["JITTOR_VLLM_QKV_FUSED"] = orig


if __name__ == "__main__":
    unittest.main()


class TestQkvSourceShapesAreRuntime(unittest.TestCase):
    """The packed-qkv kernel must not bake the token count into its source."""

    def test_token_count_comes_from_the_input(self):
        self.assertNotIn("__TOKENS__", layers._QKV_SRC)
        self.assertIn("in0_shape0 *", layers._QKV_SRC)


class TestHalfPrecisionQkv(unittest.TestCase):
    """The packed-qkv kernel casts in and out of the model dtype."""

    def test_packed_qkv_accepts_bfloat16(self):
        if not jt.flags.use_cuda:
            self.skipTest("the kernel is CUDA only")
        heads, kv_heads, head_dim = 4, 2, 8
        tokens = 2
        rng = np.random.default_rng(4)
        qkv = rng.standard_normal(
            (tokens, (heads + 2 * kv_heads) * head_dim)).astype(np.float32)
        qw = rng.standard_normal(head_dim).astype(np.float32)
        kw = rng.standard_normal(head_dim).astype(np.float32)
        cache = rng.standard_normal((32, head_dim)).astype(np.float32)

        def bf(array):
            return jt.array(array).cast("bfloat16")
        q1, k1, v1 = layers._qkv_norm_rope(
            bf(qkv), bf(qw), bf(kw), jt.array(np.arange(tokens, dtype="int64")),
            bf(cache), head_dim, heads, kv_heads, head_dim, True, 1e-6)
        self.assertEqual(str(q1.dtype), "bfloat16")
        packed = bf(qkv)
        q2, k2, v2 = packed.split(
            [heads * head_dim, kv_heads * head_dim, kv_heads * head_dim],
            dim=-1)
        q2, k2 = layers._qk_norm_rope(
            jt.array(np.arange(tokens, dtype="int64")), q2, k2, bf(qw), bf(kw),
            bf(cache), head_dim, head_dim, True, 1e-6)
        np.testing.assert_array_equal(v1.numpy(), v2.numpy())
        np.testing.assert_allclose(
            q1.numpy().astype(np.float32), q2.numpy().astype(np.float32),
            atol=0.08, rtol=0.08)
        np.testing.assert_allclose(
            k1.numpy().astype(np.float32), k2.numpy().astype(np.float32),
            atol=0.08, rtol=0.08)


class _FakeSampler:
    class _Temperature:
        def __init__(self, values):
            self.np = np.asarray(values, dtype=np.float32)

    def __init__(self, temperatures, processing):
        self.sampling_states = type(
            "States", (), {"temperature": self._Temperature(temperatures)})()
        self.needs_logits_processing = np.asarray(processing, dtype=bool)


class TestGreedySamplerFastPath(unittest.TestCase):
    """Plain greedy decode samples with one argmax, not the gumbel launch."""

    def test_all_greedy_and_unprocessed_is_plain(self):
        sampler = _FakeSampler([0.0, 0.0, 0.0], [False, False, False])
        self.assertTrue(layers._sampling_is_plain_greedy(
            sampler, np.array([0, 1]), False))

    def test_any_processing_declines(self):
        sampler = _FakeSampler([0.0, 0.0], [False, True])
        self.assertFalse(layers._sampling_is_plain_greedy(
            sampler, np.array([0, 1]), False))

    def test_random_temperature_declines(self):
        sampler = _FakeSampler([0.0, 0.7], [False, False])
        self.assertFalse(layers._sampling_is_plain_greedy(
            sampler, np.array([0, 1]), False))

    def test_logprobs_decline(self):
        sampler = _FakeSampler([0.0], [False])
        self.assertFalse(layers._sampling_is_plain_greedy(
            sampler, np.array([0]), True))

    def test_no_active_requests_declines(self):
        sampler = _FakeSampler([0.0], [False])
        self.assertFalse(layers._sampling_is_plain_greedy(
            sampler, np.array([], dtype=np.int64), False))

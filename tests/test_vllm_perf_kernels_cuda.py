"""Targeted CUDA tests for Qwen3/vLLM performance kernels and buffer paths."""
import gc
import os
import weakref
import types
import unittest
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
import torch

from jittor_vllm import buffers as jv_buffers
from jittor_vllm import cuda_rms_norm as jv_rms
from jittor_vllm import layers as jv_layers
from jittor_vllm import triton_attn as jv_attn


pytestmark = pytest.mark.cuda


@unittest.skipUnless(jt.has_cuda, "CUDA is required")
class TestVllmPerfKernelsCuda(unittest.TestCase):
    def setUp(self):
        self.rs = np.random.RandomState(2026)

    def test_bf16_rms_norm_vec_matches_reference_with_and_without_residual(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for rows, width in ((1, 2560), (4, 2560), (300, 2560), (16, 4096)):
                x_np = (self.rs.randn(rows, width) * 0.5).astype("float32")
                w_np = (1.0 + self.rs.randn(width) * 0.1).astype("float32")
                r_np = (self.rs.randn(rows, width) * 0.5).astype("float32")
                x = jt.array(x_np).cast("bfloat16")
                w = jt.array(w_np).cast("bfloat16")
                r = jt.array(r_np).cast("bfloat16")
                eps = 1e-6

                # Standalone RMSNorm
                y_vec = jv_rms.cuda_rms_norm(x, w, eps, residual=None)
                with patch.dict(os.environ, {"JITTOR_VLLM_VEC_RMS_NORM": "0"}):
                    y_ref = jv_rms.cuda_rms_norm(x, w, eps, residual=None)
                max_diff = float((y_vec.float32() - y_ref.float32()).abs().max().item())
                self.assertLessEqual(max_diff, 1e-2, f"RMSNorm mismatch ({rows}x{width}): {max_diff}")

                # Fused residual + RMSNorm
                y2_vec, res_vec = jv_rms.cuda_rms_norm(x, w, eps, residual=r)
                with patch.dict(os.environ, {"JITTOR_VLLM_VEC_RMS_NORM": "0"}):
                    y2_ref, res_ref = jv_rms.cuda_rms_norm(x, w, eps, residual=r)
                self.assertEqual(
                    float((res_vec.float32() - res_ref.float32()).abs().max().item()), 0.0
                )
                self.assertLessEqual(
                    float((y2_vec.float32() - y2_ref.float32()).abs().max().item()), 1e-2
                )

            # Misaligned 1-element offset slice must not crash and must match reference.
            buf = jt.array((self.rs.randn(4 * 2560 + 1) * 0.5).astype("float32")).cast("bfloat16")
            w = jt.array((1.0 + self.rs.randn(2560) * 0.1).astype("float32")).cast("bfloat16")
            x_off = buf[1:].reshape(4, 2560)
            y_off = jv_rms.cuda_rms_norm(x_off, w, 1e-6)
            with patch.dict(os.environ, {"JITTOR_VLLM_VEC_RMS_NORM": "0"}):
                y_ref = jv_rms.cuda_rms_norm(x_off.clone(), w, 1e-6)
            self.assertLessEqual(
                float((y_off.float32() - y_ref.float32()).abs().max().item()), 1e-2
            )

    def test_qkv_bf16_vec_norm_rope_neox_and_non_neox_fallback(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            tokens, q_heads, kv_heads, head_dim = 8, 32, 8, 128
            total_w = (q_heads + 2 * kv_heads) * head_dim
            qkv = jt.array((self.rs.randn(tokens, total_w) * 0.3).astype("float32")).cast("bfloat16")
            qw = jt.array((1.0 + self.rs.randn(head_dim) * 0.1).astype("float32")).cast("bfloat16")
            kw = jt.array((1.0 + self.rs.randn(head_dim) * 0.1).astype("float32")).cast("bfloat16")
            pos = jt.array(np.arange(tokens, dtype=np.int64))
            angles = self.rs.randn(64, head_dim // 2).astype("float32")
            cache = jt.array(np.concatenate([np.cos(angles), np.sin(angles)], axis=-1)).cast("bfloat16")

            q_vec, k_vec, v_vec = jv_layers._qkv_norm_rope(
                qkv, qw, kw, pos, cache, head_dim, q_heads, kv_heads, head_dim, True, 1e-6
            )
            with patch.dict(os.environ, {"JITTOR_VLLM_VEC_QKV": "0"}):
                q_ref, k_ref, v_ref = jv_layers._qkv_norm_rope(
                    qkv, qw, kw, pos, cache, head_dim, q_heads, kv_heads, head_dim, True, 1e-6
                )
            self.assertLessEqual(float((q_vec.float32() - q_ref.float32()).abs().max().item()), 1.5e-2)
            self.assertLessEqual(float((k_vec.float32() - k_ref.float32()).abs().max().item()), 1.5e-2)
            np.testing.assert_array_equal(v_vec.float32().numpy(), v_ref.float32().numpy())

            # Non-NeoX (GPT-J interleaved) must decline (return None) rather than running NeoX kernel.
            self.assertIsNone(jv_layers._qkv_norm_rope(
                qkv, qw, kw, pos, cache, head_dim, q_heads, kv_heads, head_dim, False, 1e-6
            ))

    def test_scatter_kv_direct_bshd_and_bhsd_with_negative_slots(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            blocks, block_size, kv_heads, head_dim = 4, 16, 4, 128
            for is_bshd in (True, False):
                shape = ((blocks, block_size, kv_heads, 2 * head_dim)
                         if is_bshd else (blocks, kv_heads, block_size, 2 * head_dim))
                phys = jt.zeros(shape, dtype="bfloat16")
                phys.sync()
                k = jt.array((self.rs.randn(3, kv_heads, head_dim) * 0.5).astype("float32")).cast("bfloat16")
                v = jt.array((self.rs.randn(3, kv_heads, head_dim) * 0.5).astype("float32")).cast("bfloat16")
                slots = jt.array(np.array([0, -1, 19], dtype=np.int64))
                ok = jv_attn._scatter_kv_direct(k, v, phys, slots, is_bshd, block_size, kv_heads)
                self.assertTrue(ok)
                arr = phys.float32().numpy()
                k_np = k.float32().numpy()
                v_np = v.float32().numpy()
                if is_bshd:
                    np.testing.assert_array_equal(arr[0, 0, :, :head_dim], k_np[0])
                    np.testing.assert_array_equal(arr[0, 0, :, head_dim:], v_np[0])
                    np.testing.assert_array_equal(arr[1, 3, :, :head_dim], k_np[2])
                    np.testing.assert_array_equal(arr[1, 3, :, head_dim:], v_np[2])
                else:
                    np.testing.assert_array_equal(arr[0, :, 0, :head_dim], k_np[0])
                    np.testing.assert_array_equal(arr[0, :, 0, head_dim:], v_np[0])
                    np.testing.assert_array_equal(arr[1, :, 3, :head_dim], k_np[2])
                    np.testing.assert_array_equal(arr[1, :, 3, head_dim:], v_np[2])

    def test_prefill_cudnn_sdpa_uniform_and_ragged_public_api(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 16, 4, 128
            scale = head_dim ** -0.5
            for lens in ([64, 64], [32, 64, 96]):
                total = sum(lens)
                cu = [0]
                for l in lens:
                    cu.append(cu[-1] + l)
                q = jt.array((self.rs.randn(total, heads, head_dim) * 0.2).astype("float32")).cast("bfloat16")
                k = jt.array((self.rs.randn(total, kv_heads, head_dim) * 0.2).astype("float32")).cast("bfloat16")
                v = jt.array((self.rs.randn(total, kv_heads, head_dim) * 0.2).astype("float32")).cast("bfloat16")
                meta = types.SimpleNamespace(
                    use_cascade=False,
                    rswa_window=None,
                    common_prefix_len=0,
                    causal=True,
                    max_query_len=max(lens),
                    max_seq_len=max(lens),
                    num_actual_tokens=total,
                    seq_lens=jt.array(np.array(lens, dtype=np.int32)),
                    query_start_loc=jt.array(np.array(cu, dtype=np.int32)),
                )
                out = jv_attn._prefill_cudnn_sdpa(q, k, v, meta, scale)
                self.assertIsNotNone(out)
                # Reference via dense per-sequence SDPA
                parts = []
                for idx, qlen in enumerate(lens):
                    s, e = cu[idx], cu[idx + 1]
                    qi = q[s:e].reshape((1, qlen, heads, head_dim)).transpose(0, 2, 1, 3)
                    ki = k[s:e].reshape((1, qlen, kv_heads, head_dim)).transpose(0, 2, 1, 3)
                    vi = v[s:e].reshape((1, qlen, kv_heads, head_dim)).transpose(0, 2, 1, 3)
                    oi = jt.nn.scaled_dot_product_attention(
                        qi, ki, vi, is_causal=True, scale=scale, enable_gqa=True
                    ).transpose(0, 2, 1, 3).reshape((qlen, heads, head_dim))
                    parts.append(oi)
                ref = jt.concat(parts, dim=0)
                max_diff = float((out.float32() - ref.float32()).abs().max().item())
                self.assertLessEqual(max_diff, 1e-2, f"prefill sdpa mismatch for lens={lens}: {max_diff}")

    def test_decode_gqa_vec_adaptive_segments_across_lengths_bshd_and_bhsd(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim, block_size = 16, 4, 128, 16
            scale = head_dim ** -0.5
            # Exercise all three adaptive segment buckets: <=128 (1 seg), <=512 (4 segs), >512 (8 segs).
            lengths = [64, 256, 600]
            reqs = len(lengths)
            max_blks = (max(lengths) + block_size - 1) // block_size
            total_blks = reqs * max_blks
            for is_bshd in (True, False):
                shape = ((total_blks, block_size, kv_heads, 2 * head_dim)
                         if is_bshd else (total_blks, kv_heads, block_size, 2 * head_dim))
                cache_np = (self.rs.randn(*shape) * 0.2).astype("float32")
                cache_bshd = jt.array(cache_np).cast("bfloat16")
                cache_bshd.sync()
                bt_np = np.arange(total_blks, dtype=np.int32).reshape(reqs, max_blks)
                slots_np = np.array([bt_np[i, (lengths[i] - 1) // block_size] * block_size + ((lengths[i] - 1) % block_size)
                                     for i in range(reqs)], dtype=np.int64)
                q = jt.array((self.rs.randn(reqs, heads, head_dim) * 0.2).astype("float32")).cast("bfloat16")
                k_new = jt.array((self.rs.randn(reqs, kv_heads, head_dim) * 0.2).astype("float32")).cast("bfloat16")
                v_new = jt.array((self.rs.randn(reqs, kv_heads, head_dim) * 0.2).astype("float32")).cast("bfloat16")
                bt = jt.array(bt_np)
                sl = jt.array(np.array(lengths, dtype=np.int32))
                sm = jt.array(slots_np)

                out = jv_attn._attn_update_inplace(
                    q, k_new, v_new, cache_bshd, bt, sl, sm, scale, is_bshd=is_bshd
                )
                self.assertIsNotNone(out)
                # Verify against exact numpy FP32 reference including newly appended token.
                out_np = out.float32().numpy()
                c_after = cache_bshd.float32().numpy()
                q_np = q.float32().numpy()
                group = heads // kv_heads
                for i, L in enumerate(lengths):
                    ks, vs = [], []
                    for pos in range(L):
                        blk = bt_np[i, pos // block_size]
                        off = pos % block_size
                        if is_bshd:
                            ks.append(c_after[blk, off, :, :head_dim])
                            vs.append(c_after[blk, off, :, head_dim:])
                        else:
                            ks.append(c_after[blk, :, off, :head_dim])
                            vs.append(c_after[blk, :, off, head_dim:])
                    K = np.repeat(np.stack(ks, axis=1), group, axis=0)  # [H, L, D]
                    V = np.repeat(np.stack(vs, axis=1), group, axis=0)
                    scores = np.einsum("hd,hld->hl", q_np[i], K) * scale
                    scores -= scores.max(axis=-1, keepdims=True)
                    probs = np.exp(scores)
                    probs /= probs.sum(axis=-1, keepdims=True)
                    ref_i = np.einsum("hl,hld->hd", probs, V)
                    max_diff = float(np.max(np.abs(out_np[i] - ref_i)))
                    self.assertLessEqual(max_diff, 2e-2, f"decode mismatch is_bshd={is_bshd} L={L}: {max_diff}")

    def test_staged_scatter_native_and_async_uva_snapshot_isolation(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # 1) Chained lazy staged_scatter_native writes onto a 2D CUDA buffer
            target = torch.zeros((8, 4), dtype=torch.int32, device="cuda")
            staged = types.SimpleNamespace(
                gpu=target,
                dtype=torch.int32,
                device=target.device,
                _staged_write_indices=[1, 5],
                _staged_write_starts=[1, 0],
                _staged_write_cu_lens=[2, 5],
                _staged_write_contents=[11, 22, 33, 44, 55],
                clear_staged_writes=lambda: None,
            )
            self.assertTrue(jv_buffers._apply_indexed_staged_write(staged))
            got = target.cpu().numpy()
            self.assertEqual(got[1, 1], 11)
            self.assertEqual(got[1, 2], 22)
            self.assertEqual(got[5, 0], 33)
            self.assertEqual(got[5, 1], 44)
            self.assertEqual(got[5, 2], 55)

            # 2) Async copy_to_uva snapshots source NumPy bytes so immediate mutation is safe
            class _FakePool:
                def __init__(self, size, dtype, max_concurrency=None):
                    self.size = size
                    self.dtype = dtype
                def copy_to_uva(self, x):
                    return x
            dummy_mod = types.SimpleNamespace(UvaBufferPool=_FakePool)
            jv_buffers.patch_buffer_pool(dummy_mod)
            pool = dummy_mod.UvaBufferPool(4, torch.int32)
            src = np.array([10, 20, 30, 40], dtype=np.int32)
            gpu_t = pool.copy_to_uva(src)
            src[:] = 999  # mutate source immediately after async copy_to_uva
            np.testing.assert_array_equal(gpu_t.cpu().numpy(), np.array([10, 20, 30, 40], dtype=np.int32))

            # 3) prepare_prefill_inputs_native copies prefill tokens and lookahead tokens accurately
            decode_mod = types.SimpleNamespace(
                _prepare_prefill_inputs_kernel=lambda *a, **k: None,
                prepare_prefill_inputs=lambda *a, **k: None,
                prepare_pos_seq_lens=lambda *a, **k: None,
                combine_sampled_and_draft_tokens=lambda *a, **k: None,
                post_update=lambda *a, **k: None,
                post_update_num_computed_tokens=lambda *a, **k: None,
                get_num_sampled_and_rejected=lambda *a, **k: None,
                prepare_dcp_local_seq_lens=lambda *a, **k: None,
                expand_idx_mapping=lambda *a, **k: None,
            )
            jv_buffers.patch_decode_metadata(decode_mod)
            input_ids = torch.zeros((10,), dtype=torch.int32, device="cuda")
            next_prefill = torch.full((2, 4), -1, dtype=torch.int32, device="cuda")
            idx_mapping = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
            q_start_loc = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
            all_tokens = torch.tensor([
                [100, 101, 102, 103, 104, 105],
                [200, 201, 202, 203, 204, 205],
                [300, 301, 302, 303, 304, 305],
                [400, 401, 402, 403, 404, 405],
            ], dtype=torch.int32, device="cuda")
            prefill_len = torch.tensor([5, 0, 5, 0], dtype=torch.int32, device="cuda")
            num_computed = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device="cuda")
            decode_mod.prepare_prefill_inputs(
                input_ids, next_prefill, idx_mapping, q_start_loc,
                all_tokens, prefill_len, num_computed,
            )
            ids_got = input_ids.cpu().numpy()
            np.testing.assert_array_equal(ids_got[:7], np.array([300, 301, 302, 101, 102, 103, 104], dtype=np.int32))
            nxt_got = next_prefill.cpu().numpy()
            self.assertEqual(nxt_got[0, 2], 303)
            self.assertEqual(nxt_got[1, 2], 304)
            self.assertEqual(nxt_got[0, 0], 0)


    def test_patched_forward_preserves_sliding_window_and_attention_semantics(self):
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {"JITTOR_VLLM_JITTOR_DECODE_ATTENTION": "1"}),                 jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            jv_attn.patch_triton_attention_impl(vta)
            self.assertTrue(getattr(vta.TritonAttentionImpl, "_jittor_decode_attention", False))
            heads, kv_heads, head_dim = 4, 2, 64
            impl_sw = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=2,
                kv_cache_dtype="auto",
            )
            self.assertFalse(jv_attn._plain_causal_decoder_eligible(impl_sw))
            for bad_impl in (
                types.SimpleNamespace(alibi_slopes=torch.ones((heads,), device="cuda")),
                types.SimpleNamespace(logits_soft_cap=30.0),
                types.SimpleNamespace(sinks=torch.zeros((heads,), device="cuda")),
                types.SimpleNamespace(kv_cache_dtype="fp8"),
                types.SimpleNamespace(attn_type="encoder"),
                types.SimpleNamespace(chunk_lookback=16),
                types.SimpleNamespace(kv_sharing_target_layer_name="layers.0.self_attn"),
            ):
                self.assertFalse(jv_attn._plain_causal_decoder_eligible(bad_impl))
            plain_impl = types.SimpleNamespace(
                alibi_slopes=None, logits_soft_cap=0, sinks=None,
                sliding_window=(-1, -1), kv_cache_dtype="auto", attn_type="decoder",
            )
            self.assertTrue(jv_attn._plain_causal_decoder_eligible(plain_impl))
            self.assertFalse(jv_attn._plain_causal_decoder_eligible(
                plain_impl, output_scale=torch.ones((1,), device="cuda")))
            self.assertFalse(jv_attn._plain_causal_decoder_eligible(
                plain_impl, types.SimpleNamespace(
                    mm_prefix_range_tensor=torch.zeros((1, 2), dtype=torch.int32, device="cuda"))))

            tokens = 64
            q = torch.zeros((tokens, heads, head_dim), dtype=torch.bfloat16, device="cuda")
            k = torch.zeros((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
            vals = torch.arange(tokens, dtype=torch.float32, device="cuda").to(torch.bfloat16)
            v = vals[:, None, None].expand(tokens, kv_heads, head_dim).clone()
            out = torch.zeros_like(q)
            kv_cache = torch.zeros((4, kv_heads, 16, 2 * head_dim), dtype=torch.bfloat16, device="cuda")
            slot_mapping = torch.arange(tokens, dtype=torch.int64, device="cuda")
            block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")
            seq_lens = torch.tensor([tokens], dtype=torch.int32, device="cuda")
            q_start = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
            meta = types.SimpleNamespace(
                num_actual_tokens=tokens, max_query_len=tokens, max_seq_len=tokens,
                seq_lens=seq_lens, query_start_loc=q_start, block_table=block_table,
                slot_mapping=slot_mapping, causal=True, use_cascade=False,
                rswa_window=None, rswa_prefix_lens=None, common_prefix_len=0,
                seq_threshold_3D=0, num_par_softmax_segments=0,
                softmax_segm_output=None, softmax_segm_max=None,
                softmax_segm_expsum=None, mm_prefix_range_tensor=None,
            )
            ones_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones_scale, _v_scale=ones_scale,
                _q_scale=ones_scale,
            )
            impl_sw.do_kv_cache_update(layer, k, v, kv_cache, slot_mapping)
            res = impl_sw.forward(layer, q, k, v, kv_cache, meta, out)
            last_mean = float(res[-1].float().mean().item())
            self.assertAlmostEqual(last_mean, 62.5, places=1)
            # Plain causal decoder uses the patched path and averages all 64 keys -> 31.5.
            impl_plain = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            out_plain = torch.zeros_like(q)
            res_plain = impl_plain.forward(layer, q, k, v, kv_cache, meta, out_plain)
            self.assertAlmostEqual(float(res_plain[-1].float().mean().item()), 31.5, places=1)

            # Multi-step sliding-window decode must NEVER read stale mirror KV values.
            kv_sw_bshd = torch.zeros((4, 16, kv_heads, 2 * head_dim), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
            with patch.object(jv_attn, "_is_decode_step", return_value=True):
                for step_i, val_i in enumerate((10.0, 20.0, 30.0)):
                    q_s = torch.zeros((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    k_s = torch.zeros((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    v_s = torch.full((1, kv_heads, head_dim), val_i, dtype=torch.bfloat16, device="cuda")
                    o_s = torch.zeros_like(q_s)
                    sm_s = torch.tensor([step_i], dtype=torch.int64, device="cuda")
                    m_s = types.SimpleNamespace(
                        num_actual_tokens=1, max_query_len=1, max_seq_len=step_i + 1,
                        seq_lens=torch.tensor([step_i + 1], dtype=torch.int32, device="cuda"),
                        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                        block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                        slot_mapping=sm_s, causal=True, use_cascade=False,
                        rswa_window=None, rswa_prefix_lens=None, common_prefix_len=0,
                        seq_threshold_3D=0, num_par_softmax_segments=0,
                        softmax_segm_output=None, softmax_segm_max=None,
                        softmax_segm_expsum=None, mm_prefix_range_tensor=None,
                    )
                    impl_sw.do_kv_cache_update(layer, k_s, v_s, kv_sw_bshd, sm_s)
                    r_s = impl_sw.forward(layer, q_s, k_s, v_s, kv_sw_bshd, m_s, o_s)
                    # sliding_window=2 -> averages latest min(step_i+1, 2) tokens: 10, 15, 25
                    expected_sw = [10.0, 15.0, 25.0][step_i]
                    self.assertAlmostEqual(float(r_s[0].float().mean().item()), expected_sw, places=1)

            # Per-sequence tensor causal mask (non-causal) must defer to upstream and
            # produce full bidirectional average (31.5 for token 0) rather than causal 0.0.
            meta_noncausal = types.SimpleNamespace(**vars(meta))
            meta_noncausal.causal = torch.tensor([False], dtype=torch.bool, device="cuda")
            self.assertFalse(jv_attn._plain_causal_decoder_eligible(impl_plain, meta_noncausal))
            self.assertIsNone(jv_attn._prefill_cudnn_sdpa(q, k, v, meta_noncausal, impl_plain.scale))
            out_nc = torch.zeros_like(q)
            res_nc = impl_plain.forward(layer, q, k, v, kv_cache, meta_noncausal, out_nc)
            self.assertAlmostEqual(float(res_nc[0].float().mean().item()), 31.5, places=1)

    def test_padded_decode_fallback_flushes_deferred_kv_write(self):
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {"JITTOR_VLLM_JITTOR_DECODE_ATTENTION": "1"}),                 jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            jv_attn.patch_triton_attention_impl(vta)
            self.assertTrue(getattr(vta.TritonAttentionImpl, "_jittor_decode_attention", False))
            heads, kv_heads, head_dim, block_size = 8, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            q = torch.ones((2, heads, head_dim), dtype=torch.bfloat16, device="cuda")
            k = torch.full((2, kv_heads, head_dim), 5.0, dtype=torch.bfloat16, device="cuda")
            v = torch.full((2, kv_heads, head_dim), 7.0, dtype=torch.bfloat16, device="cuda")
            out = torch.zeros_like(q)
            base_bshd = torch.zeros((2, block_size, kv_heads, 2 * head_dim), dtype=torch.bfloat16, device="cuda")
            kv_cache = base_bshd.transpose(1, 2)
            slot_mapping = torch.tensor([0, -1], dtype=torch.int64, device="cuda")
            meta = types.SimpleNamespace(
                num_actual_tokens=1, max_query_len=1, max_seq_len=1,
                seq_lens=torch.tensor([1], dtype=torch.int32, device="cuda"),
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                slot_mapping=slot_mapping, causal=True, use_cascade=False,
                rswa_window=None, rswa_prefix_lens=None, common_prefix_len=0,
                seq_threshold_3D=0, num_par_softmax_segments=0,
                softmax_segm_output=None, softmax_segm_max=None,
                softmax_segm_expsum=None, mm_prefix_range_tensor=None,
            )
            ones_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones_scale, _v_scale=ones_scale,
                _q_scale=ones_scale,
            )
            observed = {}
            orig_ua = vta.unified_attention

            def spy_ua(*args, **kwargs):
                observed["slot0_k"] = float(kv_cache[0, 0, 0, 0].float().item())
                observed["slot0_v"] = float(kv_cache[0, 0, 0, head_dim].float().item())
                observed["slot1_k"] = float(kv_cache[0, 0, 1, 0].float().item())
                return None

            vta.unified_attention = spy_ua
            try:
                with patch.object(jv_attn, "_is_decode_step", return_value=True):
                    impl.do_kv_cache_update(layer, k, v, kv_cache, slot_mapping)
                    self.assertIsNotNone(jv_attn._PENDING[0])
                    impl.forward(layer, q, k, v, kv_cache, meta, out)
            finally:
                jv_attn._PENDING[0] = None
                vta.unified_attention = orig_ua

            self.assertEqual(observed.get("slot0_k"), 5.0)
            self.assertEqual(observed.get("slot0_v"), 7.0)
            self.assertEqual(observed.get("slot1_k"), 0.0)

    def test_vectorized_decode_and_scatter_track_lazy_cache_readers(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim, block_size = 8, 2, 128, 16
            scale = head_dim ** -0.5
            for is_bshd in (False, True):
                if is_bshd:
                    base = torch.zeros((2, block_size, kv_heads, 2 * head_dim), dtype=torch.bfloat16, device="cuda")
                    kv_logical = base.transpose(1, 2)
                    phys, got_bshd = jv_attn._kv_cache_physical(kv_logical)
                    self.assertTrue(got_bshd)
                else:
                    kv_logical = torch.zeros((2, kv_heads, block_size, 2 * head_dim), dtype=torch.bfloat16, device="cuda")
                    phys, got_bshd = jv_attn._kv_cache_physical(kv_logical)
                    self.assertFalse(got_bshd)
                q = torch.ones((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                k = torch.ones((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                v = torch.full((1, kv_heads, head_dim), 2.0, dtype=torch.bfloat16, device="cuda")
                bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
                sl = torch.tensor([1], dtype=torch.int32, device="cuda")
                sm = torch.tensor([0], dtype=torch.int64, device="cuda")
                jt.sync([q, k, v, bt, sl, sm, phys])

                # Queue a lazy clone BEFORE the write: it must observe the old 0.0 value.
                prior_snap = kv_logical.clone()
                attn_out = jv_attn._attn_update_inplace(
                    q, k, v, phys, bt, sl, sm, scale, is_bshd=is_bshd)
                self.assertIsNotNone(attn_out)
                reader = kv_logical[0, 0, 0, 0] + 0
                jt.sync([prior_snap, reader], True, False)
                self.assertAlmostEqual(float(prior_snap[0, 0, 0, 0].float().item()), 0.0, places=3)
                self.assertAlmostEqual(float(reader.float().item()), 1.0, places=3)
                reader_v = kv_logical[0, 0, 0, head_dim] + 0
                jt.sync([reader_v], True, False)
                self.assertAlmostEqual(float(reader_v.float().item()), 2.0, places=3)
                jt.sync([attn_out])

                k2 = torch.full((1, kv_heads, head_dim), 3.0, dtype=torch.bfloat16, device="cuda")
                v2 = torch.full((1, kv_heads, head_dim), 4.0, dtype=torch.bfloat16, device="cuda")
                sm2 = torch.tensor([1], dtype=torch.int64, device="cuda")
                jt.sync([k2, v2, sm2])
                prior_snap2 = kv_logical.clone()
                ok = jv_attn._scatter_kv_direct(k2, v2, phys, sm2, is_bshd, block_size, kv_heads)
                self.assertTrue(ok)
                r2 = kv_logical[0, 0, 1, 0] + 0
                jt.sync([prior_snap2, r2], True, False)
                self.assertAlmostEqual(float(prior_snap2[0, 0, 1, 0].float().item()), 0.0, places=3)
                self.assertAlmostEqual(float(r2.float().item()), 3.0, places=3)

    def test_kv_cache_physical_does_not_retain_gpu_allocations(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for is_bshd in (False, True):
                if is_bshd:
                    base = torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16, device="cuda")
                    kv = base.transpose(1, 2)
                    wr_base = weakref.ref(base)
                    wr_kv = weakref.ref(kv)
                    phys, flag = jv_attn._kv_cache_physical(kv)
                    self.assertTrue(flag)
                    del phys, kv, base
                    gc.collect()
                    self.assertIsNone(wr_kv())
                    self.assertIsNone(wr_base())
                    self.assertEqual(len(jv_attn._PHYS_CACHES), 0)
                else:
                    kv = torch.zeros((2, 2, 16, 256), dtype=torch.bfloat16, device="cuda")
                    wr_kv = weakref.ref(kv)
                    phys, flag = jv_attn._kv_cache_physical(kv)
                    self.assertFalse(flag)
                    del phys, kv
                    gc.collect()
                    self.assertIsNone(wr_kv())


    def test_bshd_kv_cache_step_capture_replays_cuda_graph(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim, block_size = 8, 2, 128, 16
            # Use a multi-layer 5D pool slice like real vLLM (pool[L].transpose(1, 2))
            # to guarantee no write_through_view full-pool index allocation/OOM.
            base = torch.zeros((36, 16, block_size, kv_heads, 2 * head_dim), dtype=torch.bfloat16, device="cuda")
            kv_logical = base[0].transpose(1, 2)
            jt.sync([base, kv_logical])

            def prefill_step(q, k, v, slot):
                phys, is_bshd = jv_attn._kv_cache_physical(kv_logical)
                self.assertTrue(is_bshd)
                prev = jv_attn._CAPTURED_SIDE_EFFECTS
                effects = []
                jv_attn._CAPTURED_SIDE_EFFECTS = effects
                try:
                    ok = jv_attn._scatter_kv_direct(k, v, phys, slot, is_bshd, block_size, kv_heads)
                    self.assertTrue(ok)
                finally:
                    jv_attn._CAPTURED_SIDE_EFFECTS = prev
                return (q + 1.0, *effects) if effects else q + 1.0

            cap_pre = jt.capture_step(prefill_step)
            for step in range(5):
                q = torch.full((4, heads, head_dim), float(step), dtype=torch.bfloat16, device="cuda")
                k = torch.full((4, kv_heads, head_dim), float(10 + step), dtype=torch.bfloat16, device="cuda")
                v = torch.full((4, kv_heads, head_dim), float(20 + step), dtype=torch.bfloat16, device="cuda")
                slot = torch.arange((step % 4) * 4, ((step % 4) + 1) * 4, dtype=torch.int64, device="cuda")
                y = cap_pre(q, k, v, slot)
                jt.sync(list(y) if isinstance(y, tuple) else [y])
                self.assertAlmostEqual(float(kv_logical[0, 0, (step % 4) * 4, 0].float().item()), float(10 + step), places=2)
            self.assertIsNone(cap_pre.refused)
            self.assertGreaterEqual(cap_pre.stats["graph"], 1)

            # Outside _ReplayModel (_CAPTURED_SIDE_EFFECTS is None), view writes
            # decline during keep_graph==2 so an arbitrary capture cannot read stale KV.
            with jt.flag_scope(keep_graph=2):
                phys_chk, bshd_chk = jv_attn._kv_cache_physical(kv_logical)
                self.assertTrue(bshd_chk)
                q_chk = torch.ones((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                k_chk = torch.ones((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                v_chk = torch.ones((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                bt_chk = torch.tensor([[0]], dtype=torch.int32, device="cuda")
                sl_chk = torch.tensor([1], dtype=torch.int32, device="cuda")
                sm_chk = torch.tensor([0], dtype=torch.int64, device="cuda")
                self.assertFalse(jv_attn._scatter_kv_direct(
                    k_chk, v_chk, phys_chk, sm_chk, bshd_chk, block_size, kv_heads))
                self.assertIsNone(jv_attn._attn_update_inplace(
                    q_chk, k_chk, v_chk, phys_chk, bt_chk, sl_chk, sm_chk,
                    head_dim ** -0.5, is_bshd=bshd_chk))
            with patch.dict(os.environ, {"JITTOR_VLLM_GQA_DECODE_VEC": "0"}):
                bhsd_view = base[1]  # contiguous 4D view of 5D pool (_base is not None)
                self.assertIsNone(jv_attn._attn_update_inplace(
                    q_chk, k_chk, v_chk, bhsd_view, bt_chk, sl_chk, sm_chk,
                    head_dim ** -0.5, is_bshd=False))
                del bhsd_view
            del phys_chk

            def decode_step(q, k, v, bt, sl, slot):
                phys, is_bshd = jv_attn._kv_cache_physical(kv_logical)
                self.assertTrue(is_bshd)
                prev = jv_attn._CAPTURED_SIDE_EFFECTS
                jv_attn._CAPTURED_SIDE_EFFECTS = []
                try:
                    return jv_attn._attn_update_inplace(
                        q, k, v, phys, bt, sl, slot, head_dim ** -0.5, is_bshd=is_bshd)
                finally:
                    jv_attn._CAPTURED_SIDE_EFFECTS = prev

            cap_dec = jt.capture_step(decode_step)
            for step in range(5):
                q = torch.ones((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                k = torch.full((1, kv_heads, head_dim), float(step + 1), dtype=torch.bfloat16, device="cuda")
                v = torch.full((1, kv_heads, head_dim), float(step + 2), dtype=torch.bfloat16, device="cuda")
                bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
                sl = torch.tensor([step + 1], dtype=torch.int32, device="cuda")
                slot = torch.tensor([step], dtype=torch.int64, device="cuda")
                y = cap_dec(q, k, v, bt, sl, slot)
                jt.sync([y])
                self.assertAlmostEqual(float(kv_logical[0, 0, step, 0].float().item()), float(step + 1), places=2)
            self.assertIsNone(cap_dec.refused)
            self.assertGreaterEqual(cap_dec.stats["graph"], 1)

            wr_base, wr_kv = weakref.ref(base), weakref.ref(kv_logical)
            del cap_pre, cap_dec, prefill_step, decode_step, kv_logical, base
            gc.collect()
            self.assertIsNone(wr_kv())
            self.assertIsNone(wr_base())
            self.assertEqual(len(jv_attn._PHYS_CACHES), 0)

    def test_mirror_deferred_kv_flushed_and_synced_on_tensor_causal_fallback(self):
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {"JITTOR_VLLM_JITTOR_DECODE_ATTENTION": "1"}), \
                jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            jv_attn.patch_triton_attention_impl(vta)
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            # Reproduces Astra P1-1: BF16 D=64 & FP32 D=128 mirror-deferred decode
            # with tensor causal mask + multi-step eligible -> ineligible coherence.
            for dtype, head_dim in ((torch.bfloat16, 64), (torch.float32, 128)):
                heads, kv_heads, block_size = 4, 2, 16
                impl = vta.TritonAttentionImpl(
                    num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                    num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                    kv_cache_dtype="auto",
                )
                kv_cache = torch.zeros(
                    (2, block_size, kv_heads, 2 * head_dim), dtype=dtype, device="cuda"
                ).transpose(1, 2)
                with patch.object(jv_attn, "_is_decode_step", return_value=True):
                    # Step 1: eligible scalar causal=True (writes to mirror)
                    q1 = torch.zeros((1, heads, head_dim), dtype=dtype, device="cuda")
                    k1 = torch.zeros((1, kv_heads, head_dim), dtype=dtype, device="cuda")
                    v1 = torch.full((1, kv_heads, head_dim), 3.0, dtype=dtype, device="cuda")
                    o1 = torch.zeros_like(q1)
                    sm1 = torch.tensor([0], dtype=torch.int64, device="cuda")
                    m1 = types.SimpleNamespace(
                        num_actual_tokens=1, max_query_len=1, max_seq_len=1,
                        seq_lens=torch.tensor([1], dtype=torch.int32, device="cuda"),
                        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                        block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                        slot_mapping=sm1, causal=True, use_cascade=False,
                        rswa_window=None, rswa_prefix_lens=None, common_prefix_len=0,
                        seq_threshold_3D=0, num_par_softmax_segments=0,
                        softmax_segm_output=None, softmax_segm_max=None,
                        softmax_segm_expsum=None, mm_prefix_range_tensor=None,
                    )
                    impl.do_kv_cache_update(layer, k1, v1, kv_cache, sm1)
                    r1 = impl.forward(layer, q1, k1, v1, kv_cache, m1, o1)
                    self.assertAlmostEqual(float(r1[0].float().mean().item()), 3.0, places=2)

                    # Step 2: tensor causal=[True] makes forward ineligible; must flush
                    # deferred write AND preserve step 1's mirrored write -> avg(3, 7) = 5.0.
                    q2 = torch.zeros((1, heads, head_dim), dtype=dtype, device="cuda")
                    k2 = torch.zeros((1, kv_heads, head_dim), dtype=dtype, device="cuda")
                    v2 = torch.full((1, kv_heads, head_dim), 7.0, dtype=dtype, device="cuda")
                    o2 = torch.zeros_like(q2)
                    sm2 = torch.tensor([1], dtype=torch.int64, device="cuda")
                    m2 = types.SimpleNamespace(**vars(m1))
                    m2.max_seq_len = 2
                    m2.seq_lens = torch.tensor([2], dtype=torch.int32, device="cuda")
                    m2.slot_mapping = sm2
                    m2.causal = torch.tensor([True], dtype=torch.bool, device="cuda")
                    impl.do_kv_cache_update(layer, k2, v2, kv_cache, sm2)
                    r2 = impl.forward(layer, q2, k2, v2, kv_cache, m2, o2)
                    self.assertIsNone(jv_attn._PENDING[0])
                    self.assertAlmostEqual(float(r2[0].float().mean().item()), 5.0, places=2)
                jv_attn._MIRRORS.pop(id(kv_cache), None)
                jv_attn._LAST_MIRROR[0] = None

    def test_prefill_and_decode_replay_decline_noncausal_tensor_metadata(self):
        import sys
        with patch.dict(os.environ, {
            "JITTOR_VLLM_PREFILL_REPLAY": "1",
            "JITTOR_VLLM_JITTOR_PREFILL_ATTENTION": "1",
        }), jt.flag_scope(use_cuda=1), jt.no_grad():
            cache = torch.zeros((4, 2, 16, 256), dtype=torch.bfloat16, device="cuda")
            meta_nc = types.SimpleNamespace(
                max_query_len=64, max_seq_len=64, num_actual_tokens=64,
                seq_lens=torch.tensor([64], dtype=torch.int32, device="cuda"),
                block_table=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda"),
                slot_mapping=torch.arange(64, dtype=torch.int64, device="cuda"),
                query_start_loc=torch.tensor([0, 64], dtype=torch.int32, device="cuda"),
                causal=torch.tensor([False], dtype=torch.bool, device="cuda"),
            )
            ctx = types.SimpleNamespace(
                attn_metadata={"layer0": meta_nc},
                no_compile_layers={"layer0": types.SimpleNamespace(kv_cache=cache, impl=None)},
            )
            fake_fc = types.ModuleType("vllm.forward_context")
            fake_fc.get_forward_context = lambda: ctx
            model = jv_attn._ReplayModel(object(), prefill_scope=True)
            model._prefill_new_requests = True
            ids = torch.zeros((64,), dtype=torch.int64, device="cuda")
            pos = torch.arange(64, dtype=torch.int64, device="cuda")
            with patch.dict(sys.modules, {"vllm.forward_context": fake_fc}):
                self.assertIsNone(model._prefill_call((), {"input_ids": ids, "positions": pos}))
                # Decode metadata check must also decline tensor causal mask.
                meta_dec_nc = types.SimpleNamespace(**vars(meta_nc))
                meta_dec_nc.max_query_len = 1
                ctx.attn_metadata = {"layer0": meta_dec_nc}
                self.assertIsNone(jv_attn._decode_metadata_now())

    def test_fp32_generic_scatter_kv_ignores_negative_padding_slots(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim, block_size = 4, 2, 64, 16
            for is_bshd in (False, True):
                if is_bshd:
                    kv_cache = torch.zeros((2, block_size, kv_heads, 2 * head_dim), dtype=torch.float32, device="cuda").transpose(1, 2)
                else:
                    kv_cache = torch.zeros((2, kv_heads, block_size, 2 * head_dim), dtype=torch.float32, device="cuda")
                k = torch.full((3, kv_heads, head_dim), 5.0, dtype=torch.float32, device="cuda")
                v = torch.full((3, kv_heads, head_dim), 7.0, dtype=torch.float32, device="cuda")
                sm = torch.tensor([0, 1, -1], dtype=torch.int64, device="cuda")
                jv_attn._scatter_kv(k, v, kv_cache, sm)
                self.assertAlmostEqual(float(kv_cache[0, 0, 0, 0].item()), 5.0, places=3)
                self.assertAlmostEqual(float(kv_cache[0, 0, 1, head_dim].item()), 7.0, places=3)
                # Last slot (block 1, offset 15 = slot 31) must remain 0.0.
                self.assertAlmostEqual(float(kv_cache[1, 0, 15, 0].item()), 0.0, places=3)
                self.assertAlmostEqual(float(kv_cache[1, 0, 15, head_dim].item()), 0.0, places=3)

    def test_mixed_prefill_decode_preserves_mirrored_kv_writes(self):
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {"JITTOR_VLLM_JITTOR_DECODE_ATTENTION": "1"}), \
                jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            jv_attn.patch_triton_attention_impl(vta)
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            # Reproduces Astra extended P1-1: prefill [1, 3] -> decode [5] (mirror)
            # -> mixed batch (continuing decode [7] + new prompt [10, 20]) -> next decode [9].
            for dtype, head_dim in ((torch.float32, 128), (torch.bfloat16, 64)):
                heads, kv_heads, block_size = 4, 2, 16
                impl = vta.TritonAttentionImpl(
                    num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                    num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                    kv_cache_dtype="auto",
                )
                kv_cache = torch.zeros(
                    (4, block_size, kv_heads, 2 * head_dim), dtype=dtype, device="cuda"
                ).transpose(1, 2)

                def _make_meta(tokens, max_q, max_s, sl, qsl, bt, sm):
                    return types.SimpleNamespace(
                        num_actual_tokens=tokens, max_query_len=max_q, max_seq_len=max_s,
                        seq_lens=torch.tensor(sl, dtype=torch.int32, device="cuda"),
                        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device="cuda"),
                        block_table=torch.tensor(bt, dtype=torch.int32, device="cuda"),
                        slot_mapping=sm, causal=True, use_cascade=False,
                        rswa_window=None, rswa_prefix_lens=None, common_prefix_len=0,
                        seq_threshold_3D=0, num_par_softmax_segments=0,
                        softmax_segm_output=None, softmax_segm_max=None,
                        softmax_segm_expsum=None, mm_prefix_range_tensor=None,
                    )

                # Step 1: Prefill seq0 with values [1, 3] at slots [0, 1]
                q = torch.zeros((2, heads, head_dim), dtype=dtype, device="cuda")
                k = torch.zeros((2, kv_heads, head_dim), dtype=dtype, device="cuda")
                v = torch.tensor([1.0, 3.0], dtype=dtype, device="cuda")[:, None, None].expand(2, kv_heads, head_dim).clone()
                sm = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
                with patch.object(jv_attn, "_is_decode_step", return_value=False):
                    impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
                    impl.forward(layer, q, k, v, kv_cache, _make_meta(2, 2, 2, [2], [0, 2], [[0]], sm), torch.zeros_like(q))

                # Step 2: Decode seq0 with value [5] at slot [2] (populates mirror)
                q = torch.zeros((1, heads, head_dim), dtype=dtype, device="cuda")
                k = torch.zeros((1, kv_heads, head_dim), dtype=dtype, device="cuda")
                v = torch.full((1, kv_heads, head_dim), 5.0, dtype=dtype, device="cuda")
                sm = torch.tensor([2], dtype=torch.int64, device="cuda")
                with patch.object(jv_attn, "_is_decode_step", return_value=True):
                    impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
                    r_d1 = impl.forward(layer, q, k, v, kv_cache, _make_meta(1, 1, 3, [3], [0, 1], [[0]], sm), torch.zeros_like(q))
                self.assertAlmostEqual(float(r_d1[0].float().mean().item()), 3.0, places=2)

                # Step 3: Mixed batch (seq0 decode [7] at slot 3 + seq1 prefill [10, 20] at slots 16, 17)
                q = torch.zeros((3, heads, head_dim), dtype=dtype, device="cuda")
                k = torch.zeros((3, kv_heads, head_dim), dtype=dtype, device="cuda")
                v = torch.tensor([7.0, 10.0, 20.0], dtype=dtype, device="cuda")[:, None, None].expand(3, kv_heads, head_dim).clone()
                sm = torch.tensor([3, 16, 17], dtype=torch.int64, device="cuda")
                with patch.object(jv_attn, "_is_decode_step", return_value=False):
                    impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
                    r_mix = impl.forward(layer, q, k, v, kv_cache, _make_meta(3, 2, 4, [4, 2], [0, 1, 3], [[0], [1]], sm), torch.zeros_like(q))
                # seq0 avg([1, 3, 5, 7]) = 4.0; seq1 token 1 avg([10, 20]) = 15.0
                self.assertAlmostEqual(float(r_mix[0].float().mean().item()), 4.0, places=2)
                self.assertAlmostEqual(float(r_mix[2].float().mean().item()), 15.0, places=2)

                # Step 4: Next decode seq0 with value [9] at slot [4] -> avg([1, 3, 5, 7, 9]) = 5.0
                q = torch.zeros((1, heads, head_dim), dtype=dtype, device="cuda")
                k = torch.zeros((1, kv_heads, head_dim), dtype=dtype, device="cuda")
                v = torch.full((1, kv_heads, head_dim), 9.0, dtype=dtype, device="cuda")
                sm = torch.tensor([4], dtype=torch.int64, device="cuda")
                with patch.object(jv_attn, "_is_decode_step", return_value=True):
                    impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
                    r_d2 = impl.forward(layer, q, k, v, kv_cache, _make_meta(1, 1, 5, [5], [0, 1], [[0]], sm), torch.zeros_like(q))
                self.assertAlmostEqual(float(r_d2[0].float().mean().item()), 5.0, places=2)
                jv_attn._MIRRORS.pop(id(kv_cache), None)
                jv_attn._LAST_MIRROR[0] = None

    def test_captured_fp32_bshd_padding_scatter_with_existing_mirror(self):
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {"JITTOR_VLLM_JITTOR_DECODE_ATTENTION": "1"}), \
                jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            jv_attn.patch_triton_attention_impl(vta)
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            base = torch.zeros((2, block_size, kv_heads, 2 * head_dim), dtype=torch.float32, device="cuda")
            kv_cache = base.transpose(1, 2)
            jt.sync([base, kv_cache])
            # Create an existing decode mirror on kv_cache first.
            jv_attn._mirror_ready(kv_cache)

            def captured_update(k, v, sm):
                prev = jv_attn._CAPTURED_SIDE_EFFECTS
                effects = []
                jv_attn._CAPTURED_SIDE_EFFECTS = effects
                try:
                    with patch.object(jv_attn, "_is_decode_step", return_value=False):
                        impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
                finally:
                    jv_attn._CAPTURED_SIDE_EFFECTS = prev
                return (k + 0.0, *effects) if effects else k + 0.0

            cap = jt.capture_step(captured_update)
            sm = torch.tensor([0, 1, -1], dtype=torch.int64, device="cuda")
            for step_i in range(5):
                val = float(8 + step_i)
                k = torch.full((3, kv_heads, head_dim), val, dtype=torch.float32, device="cuda")
                v = torch.full((3, kv_heads, head_dim), val + 1.0, dtype=torch.float32, device="cuda")
                out = cap(k, v, sm)
                jt.sync(list(out) if isinstance(out, tuple) else [out])
                self.assertAlmostEqual(float(kv_cache[0, 0, 0, 0].item()), val, places=2)
                self.assertAlmostEqual(float(kv_cache[0, 0, 1, head_dim].item()), val + 1.0, places=2)
                # Final slot (slot 31 = block 1, offset 15) must remain 0.0 across eager, capture, and replays!
                self.assertAlmostEqual(float(kv_cache[1, 0, 15, 0].item()), 0.0, places=3)
                self.assertAlmostEqual(float(kv_cache[1, 0, 15, head_dim].item()), 0.0, places=3)
            self.assertIsNone(cap.refused)
            self.assertGreaterEqual(cap.stats["graph"], 1)
            jv_attn._MIRRORS.pop(id(kv_cache), None)
            jv_attn._LAST_MIRROR[0] = None

    def test_captured_bshd_view_prefill_scatter_orders_before_attention_replay(self):
        """Regression for FP32/BF16 BSHD view scatter + _prefill_attention inside
        a captured CUDA Graph: repeated replays with different K/V values must
        always observe the current step's scattered K/V rather than stale cache.
        """
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {}, clear=False),                 jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            for key in ("JITTOR_VLLM_JITTOR_DECODE_ATTENTION",
                        "JITTOR_VLLM_JITTOR_PREFILL_ATTENTION"):
                os.environ.pop(key, None)
            jv_attn.patch_triton_attention_impl(vta)
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            for dt_name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
                with self.subTest(dtype=dt_name):
                    # 5D multi-layer KV pool -> sliced BSHD view (phys_cache._base is not None)
                    pool = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                                       dtype=dt, device="cuda")
                    kv_cache = pool[1].transpose(1, 2)
                    jt.sync([pool, kv_cache])
                    jv_attn._kv_cache_physical(kv_cache, allow_mirrored=True)

                    def step(q, k, v, sm, bt, sl, qsl):
                        prev_eff = jv_attn._CAPTURED_SIDE_EFFECTS
                        prev_tok = jv_attn._CAPTURED_SCATTER_TOKENS
                        eff, toks = [], {}
                        jv_attn._CAPTURED_SIDE_EFFECTS = eff
                        jv_attn._CAPTURED_SCATTER_TOKENS = toks
                        try:
                            with patch.object(jv_attn, "_is_decode_step", return_value=False):
                                impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
                                out = jv_attn._prefill_attention(
                                    q, kv_cache, bt, sl, qsl, head_dim ** -0.5)
                        finally:
                            jv_attn._CAPTURED_SIDE_EFFECTS = prev_eff
                            jv_attn._CAPTURED_SCATTER_TOKENS = prev_tok
                        return (out, *eff) if eff else out

                    cap = jt.capture_step(step)
                    sm = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
                    bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
                    sl = torch.tensor([4], dtype=torch.int32, device="cuda")
                    qsl = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
                    q = torch.ones((4, heads, head_dim), dtype=dt, device="cuda")
                    for step_i in range(6):
                        val = float(2 + step_i)
                        k = torch.ones((4, kv_heads, head_dim), dtype=dt, device="cuda")
                        v = torch.full((4, kv_heads, head_dim), val, dtype=dt, device="cuda")
                        res = cap(q, k, v, sm, bt, sl, qsl)
                        out = res[0] if isinstance(res, tuple) else res
                        jt.sync([out])
                        # With uniform K=1 and V=val, causal softmax output must equal val at every token!
                        observed = float(out.float().mean().item())
                        self.assertAlmostEqual(observed, val, places=2)
                    self.assertIsNone(cap.refused)
                    self.assertGreaterEqual(cap.stats["graph"], 2)

    def test_decode_replay_unwraps_scatter_effects_and_preserves_tuples_and_extra_args(self):
        """Regressions for P1.1 (decode replay exposing auxiliary scatter tokens
        as tuple on FP16/BF16 BHSD views, plus preserving legitimate tuple model
        outputs) and P1.2 (non-null intermediate_tensors / extra kwargs bypassing
        replay instead of being silently dropped)."""
        import sys
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {"JITTOR_VLLM_REPLAY_SKIP": "2"}, clear=False),                 jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            for key in ("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", "JITTOR_VLLM_DECODE_REPLAY",
                        "JITTOR_VLLM_REPLAY_MULTI", "JITTOR_VLLM_REPLAY_SMALLER_SHAPES"):
                os.environ.pop(key, None)
            jv_attn.patch_triton_attention_impl(vta)
            heads, kv_heads, head_dim, block_size = 4, 2, 64, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            pool = torch.zeros((2, 4, kv_heads, block_size, 2 * head_dim),
                               dtype=torch.bfloat16, device="cuda")
            kv_cache = pool[1]
            jt.sync([pool, kv_cache])
            jv_attn._kv_cache_physical(kv_cache, allow_mirrored=True)

            sm = torch.tensor([0], dtype=torch.int64, device="cuda")
            bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
            sl = torch.tensor([1], dtype=torch.int32, device="cuda")
            qsl = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
            meta = types.SimpleNamespace(
                max_query_len=1, max_seq_len=1, num_actual_tokens=1,
                seq_lens=sl, block_table=bt, slot_mapping=sm, query_start_loc=qsl,
                causal=True, use_cascade=False, rswa_window=None, common_prefix_len=0,
            )
            ctx = types.SimpleNamespace(
                attn_metadata={"layer": meta},
                slot_mapping={"layer": sm},
                no_compile_layers={"layer": types.SimpleNamespace(impl=impl, kv_cache=kv_cache)},
            )
            fc_mod = types.ModuleType("vllm.forward_context")
            fc_mod.get_forward_context = lambda: ctx

            for return_tuple in (False, True):
                with self.subTest(return_tuple=return_tuple):
                    def decoder(input_ids, positions, intermediate_tensors=None, extra_bias=None):
                        val = input_ids.float().reshape((1, 1, 1)).cast(jt.bfloat16)
                        q = jt.ones((1, heads, head_dim), dtype=jt.bfloat16)
                        k = jt.ones((1, kv_heads, head_dim), dtype=jt.bfloat16)
                        v = jt.ones((1, kv_heads, head_dim), dtype=jt.bfloat16) * val
                        out = jt.zeros((1, heads, head_dim), dtype=jt.bfloat16)
                        cur_sm = ctx.attn_metadata["layer"].slot_mapping
                        impl.do_kv_cache_update(layer, k, v, kv_cache, cur_sm)
                        impl.forward(layer, q, k, v, kv_cache, ctx.attn_metadata["layer"], out)
                        if intermediate_tensors is not None:
                            out = out + intermediate_tensors
                        if extra_bias is not None:
                            out = out + extra_bias
                        return (out, out + 1.0) if return_tuple else out

                    wrapped = jv_attn._ReplayModel(decoder)
                    with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}):
                        for step_i in range(7):
                            ids = jt.array([3 + step_i], dtype=jt.int64)
                            pos = jt.array([0], dtype=jt.int64)
                            res = wrapped(input_ids=ids, positions=pos)
                            expected = float(3 + step_i)
                            if return_tuple:
                                self.assertIsInstance(res, tuple)
                                self.assertEqual(len(res), 2)
                                self.assertAlmostEqual(float(res[0].float().mean().item()), expected, places=1)
                                self.assertAlmostEqual(float(res[1].float().mean().item()), expected + 1.0, places=1)
                            else:
                                self.assertIsInstance(res, jt.Var)
                                self.assertNotIsInstance(res, tuple)
                                self.assertAlmostEqual(float(res.float().mean().item()), expected, places=1)
                        replays = object.__getattribute__(wrapped, "_replays")
                        key1 = ((1,), (1,), ((1,), (1, 1), (1,), (2,)))
                        self.assertIn(key1, replays)
                        self.assertGreaterEqual(replays[key1].stats["graph"], 2)

                        if not return_tuple:
                            ids = jt.array([5], dtype=jt.int64)
                            pos = jt.array([0], dtype=jt.int64)
                            inter = jt.full((1, heads, head_dim), 100.0, dtype=jt.bfloat16)
                            r_inter = wrapped(input_ids=ids, positions=pos, intermediate_tensors=inter)
                            self.assertIsInstance(r_inter, jt.Var)
                            self.assertAlmostEqual(float(r_inter.float().mean().item()), 105.0, places=1)
                            bias = jt.full((1, heads, head_dim), 50.0, dtype=jt.bfloat16)
                            r_extra = wrapped(input_ids=ids, positions=pos, extra_bias=bias)
                            self.assertIsInstance(r_extra, jt.Var)
                            self.assertAlmostEqual(float(r_extra.float().mean().item()), 55.0, places=1)

    def test_captured_overlapping_view_scatters_chain_and_declined_prefill_keeps_token(self):
        """Regression for P2.2: overlapping captured view scatters chain through
        predecessor tokens, and a declined _prefill_attention call preserves the
        pending scatter token for the actual consumer."""
        import vllm.v1.attention.backends.triton_attn as vta
        with patch.dict(os.environ, {}, clear=False),                 jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
            for key in ("JITTOR_VLLM_JITTOR_DECODE_ATTENTION",
                        "JITTOR_VLLM_JITTOR_PREFILL_ATTENTION"):
                os.environ.pop(key, None)
            jv_attn.patch_triton_attention_impl(vta)
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            pool = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                               dtype=torch.float32, device="cuda")
            kv_cache = pool[1].transpose(1, 2)
            jt.sync([pool, kv_cache])
            phys, _ = jv_attn._kv_cache_physical(kv_cache, allow_mirrored=True)

            def step(q, k, v1, v2, sm, bt, sl, qsl):
                prev_eff = jv_attn._CAPTURED_SIDE_EFFECTS
                prev_tok = jv_attn._CAPTURED_SCATTER_TOKENS
                eff, toks = [], {}
                jv_attn._CAPTURED_SIDE_EFFECTS = eff
                jv_attn._CAPTURED_SCATTER_TOKENS = toks
                try:
                    with patch.object(jv_attn, "_is_decode_step", return_value=False):
                        impl.do_kv_cache_update(layer, k, v1, kv_cache, sm)
                        impl.do_kv_cache_update(layer, k, v2, kv_cache, sm)
                        bad_q = jt.ones((4, heads, 96), dtype=jt.float32)
                        self.assertIsNone(jv_attn._prefill_attention(
                            bad_q, kv_cache, bt, sl, qsl, 96 ** -0.5))
                        if jt.flags.keep_graph == 2:
                            self.assertIn(id(phys), toks)
                        out = jv_attn._prefill_attention(
                            q, kv_cache, bt, sl, qsl, head_dim ** -0.5)
                        if jt.flags.keep_graph == 2:
                            self.assertNotIn(id(phys), toks)
                finally:
                    jv_attn._CAPTURED_SIDE_EFFECTS = prev_eff
                    jv_attn._CAPTURED_SCATTER_TOKENS = prev_tok
                return (out, *eff) if eff else out

            cap = jt.capture_step(step)
            sm = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
            bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
            sl = torch.tensor([4], dtype=torch.int32, device="cuda")
            qsl = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
            q = torch.ones((4, heads, head_dim), dtype=torch.float32, device="cuda")
            for step_i in range(6):
                k = torch.ones((4, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                v1 = torch.full((4, kv_heads, head_dim), 1.0, dtype=torch.float32, device="cuda")
                v2 = torch.full((4, kv_heads, head_dim), float(10 + step_i), dtype=torch.float32, device="cuda")
                res = cap(q, k, v1, v2, sm, bt, sl, qsl)
                out = res[0] if isinstance(res, tuple) else res
                jt.sync([out])
                self.assertAlmostEqual(float(out.float().mean().item()), float(10 + step_i), places=2)
            self.assertIsNone(cap.refused)
            self.assertGreaterEqual(cap.stats["graph"], 2)

    def test_decode_replay_guards_padded_inputs_and_batch_changes(self):
        """Real CUDA _ReplayModel must never leak stale num_actual_tokens on
        padded decode inputs, multi=0 batch changes, or block_table width changes."""
        import sys
        import types
        from unittest.mock import patch
        from vllm.v1.attention.backends import triton_attn as vta
        import jittor_vllm.triton_attn as jv_attn

        with jt.flag_scope(auto_graph_replay=0):
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            layer = types.SimpleNamespace(
                impl=impl,
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            kv_cache = torch.zeros((4, kv_heads, block_size, 2 * head_dim),
                                   dtype=torch.bfloat16, device="cuda")
            # Fill each slot i in block 0 with K=1, V=(i+1) so attended output for
            # seq_len=1 at slot i equals (i+1) exactly.
            for slot in range(6):
                kv_cache[0, :, slot, :head_dim] = 1.0
                kv_cache[0, :, slot, head_dim:] = float(slot + 1)
            jt.sync([kv_cache])

            fc_mod = types.ModuleType("vllm.forward_context")
            ctx = types.SimpleNamespace(attn_metadata=None, no_compile_layers={"layer0": layer})
            fc_mod.get_forward_context = lambda: ctx

            seen = []

            def make_meta(actual, n_seqs, max_blocks=4):
                bt = torch.zeros((n_seqs, max_blocks), dtype=torch.int32, device="cuda")
                sl = torch.ones((n_seqs,), dtype=torch.int32, device="cuda")
                sm = torch.arange(n_seqs, dtype=torch.int64, device="cuda")
                qsl = torch.arange(n_seqs + 1, dtype=torch.int32, device="cuda")
                return types.SimpleNamespace(
                    max_query_len=1,
                    max_seq_len=1,
                    num_actual_tokens=actual,
                    seq_lens=sl,
                    block_table=bt,
                    slot_mapping=sm,
                    query_start_loc=qsl,
                    use_cascade=False,
                    common_prefix_len=0,
                    causal=True,
                )

            class Decoder:
                def __call__(self, input_ids=None, positions=None, intermediate_tensors=None):
                    meta = ctx.attn_metadata["layer0"]
                    seen.append((int(input_ids.numel()), int(meta.seq_lens.numel()), int(meta.num_actual_tokens)))
                    n = int(input_ids.numel())
                    q = torch.ones((n, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    k = torch.ones((n, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    v = torch.ones((n, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    out = torch.zeros((n, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    # Use Jittor decode path when unpadded; verify exact metadata when padded.
                    if jv_attn._decode_shapes(meta, q, kv_cache):
                        return impl.forward(layer, q, k, v, kv_cache, meta, out)
                    # Simulate upstream slicing by meta.num_actual_tokens on padded batches.
                    actual = int(meta.num_actual_tokens)
                    out[:actual] = float(actual)
                    return out

            with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}), \
                 patch.dict(os.environ, {"JITTOR_VLLM_REPLAY_SKIP": "1"}, clear=False):
                for k_env in ("JITTOR_VLLM_DECODE_REPLAY", "JITTOR_VLLM_REPLAY_MULTI",
                              "JITTOR_VLLM_REPLAY_SMALLER_SHAPES",
                              "JITTOR_VLLM_JITTOR_DECODE_ATTENTION"):
                    os.environ.pop(k_env, None)

                # 1. Default multi=1: unpadded b=4 captured & replayed, then padded inputs
                #    (both seq_lens=2 and seq_lens=4) bypass replay with exact actual=2.
                rm = jv_attn._ReplayModel(Decoder())
                ids4 = torch.tensor([10, 11, 12, 13], dtype=torch.int32, device="cuda")
                pos4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
                for _ in range(4):
                    ctx.attn_metadata = {"layer0": make_meta(4, 4)}
                    out = rm(input_ids=ids4, positions=pos4)
                    jt.sync([out])
                    self.assertAlmostEqual(float(out.float().mean().item()), 1.0, places=2)
                key4 = ((4,), (4,), ((4,), (4, 4), (4,), (5,)))
                self.assertIn(key4, rm._replays)
                self.assertGreaterEqual(rm._replays[key4].stats["replayed"], 2)

                seen.clear()
                ctx.attn_metadata = {"layer0": make_meta(2, 2)}
                out_pad_a = rm(input_ids=ids4, positions=pos4)
                jt.sync([out_pad_a])
                ctx.attn_metadata = {"layer0": make_meta(2, 4)}
                out_pad_b = rm(input_ids=ids4, positions=pos4)
                jt.sync([out_pad_b])
                self.assertEqual(seen, [(4, 2, 2), (4, 4, 2)])
                self.assertAlmostEqual(float(out_pad_a[:2].float().mean().item()), 2.0, places=2)
                self.assertAlmostEqual(float(out_pad_a[2:].float().mean().item()), 0.0, places=2)
                self.assertAlmostEqual(float(out_pad_b[:2].float().mean().item()), 2.0, places=2)
                self.assertAlmostEqual(float(out_pad_b[2:].float().mean().item()), 0.0, places=2)

                # 2. Default multi=1: starting with all-padded (actual=2, seq_lens=4) must NOT
                #    capture and later replay when actual grows to 4.
                seen.clear()
                rm_pad = jv_attn._ReplayModel(Decoder())
                for actual in (2, 2, 2):
                    ctx.attn_metadata = {"layer0": make_meta(actual, 4)}
                    o = rm_pad(input_ids=ids4, positions=pos4)
                    jt.sync([o])
                self.assertEqual(rm_pad._replays, {})
                self.assertEqual(seen, [(4, 4, 2), (4, 4, 2), (4, 4, 2)])
                ctx.attn_metadata = {"layer0": make_meta(4, 4)}
                o4 = rm_pad(input_ids=ids4, positions=pos4)
                jt.sync([o4])
                self.assertIn(key4, rm_pad._replays)
                self.assertAlmostEqual(float(o4.float().mean().item()), 1.0, places=2)

                # 3. Default multi=1: block_table width change (4,4) -> (4,8) gets its own capture.
                ctx.attn_metadata = {"layer0": make_meta(4, 4, max_blocks=8)}
                o_w8 = rm(input_ids=ids4, positions=pos4)
                jt.sync([o_w8])
                key4_w8 = ((4,), (4,), ((4,), (4, 8), (4,), (5,)))
                self.assertIn(key4_w8, rm._replays)

                # 4. multi=0 with default REPLAY_SMALLER_SHAPES=1: batch 4 -> 2 -> 6 never leaks actual=4.
                with patch.dict(os.environ, {"JITTOR_VLLM_REPLAY_MULTI": "0"}):
                    seen.clear()
                    rm0 = jv_attn._ReplayModel(Decoder())
                    for _ in range(3):
                        ctx.attn_metadata = {"layer0": make_meta(4, 4)}
                        o = rm0(input_ids=ids4, positions=pos4)
                        jt.sync([o])
                    seen.clear()
                    ids2 = torch.tensor([10, 11], dtype=torch.int32, device="cuda")
                    pos2 = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
                    ctx.attn_metadata = {"layer0": make_meta(2, 2)}
                    o2 = rm0(input_ids=ids2, positions=pos2)
                    jt.sync([o2])
                    ids6 = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32, device="cuda")
                    pos6 = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device="cuda")
                    ctx.attn_metadata = {"layer0": make_meta(6, 6)}
                    o6 = rm0(input_ids=ids6, positions=pos6)
                    jt.sync([o6])
                    self.assertEqual(seen, [(2, 2, 2), (6, 6, 6)])
                    self.assertAlmostEqual(float(o2.float().mean().item()), 1.0, places=2)
                    self.assertAlmostEqual(float(o6.float().mean().item()), 1.0, places=2)

    def test_decode_replay_recaptures_on_same_shape_kv_cache_replacement(self):
        """P1.1 + P2.1: replacing layer.kv_cache with an identically shaped KV pool
        must invalidate and recapture in both multi-shape and single-shape modes,
        and _template must be restored after initial capture."""
        import gc
        import sys
        import types
        from unittest.mock import patch
        from vllm.v1.attention.backends import triton_attn as vta
        import jittor_vllm.triton_attn as jv_attn

        with jt.flag_scope(auto_graph_replay=0):
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")

            for multi_val in ("1", "0"):
                with self.subTest(multi=multi_val):
                    pool_a = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                                         dtype=torch.bfloat16, device="cuda")
                    pool_a[0, 0, 0, :, :head_dim] = 1.0
                    pool_a[0, 0, 0, :, head_dim:] = 2.0
                    cache_a = pool_a[0].transpose(1, 2)
                    jt.sync([pool_a, cache_a])

                    layer = types.SimpleNamespace(
                        impl=impl, kv_cache=cache_a,
                        _k_scale_float=1.0, _v_scale_float=1.0,
                        _k_scale=ones, _v_scale=ones, _q_scale=ones,
                    )
                    fc_mod = types.ModuleType("vllm.forward_context")
                    ctx = types.SimpleNamespace(attn_metadata=None, no_compile_layers={"layer0": layer})
                    fc_mod.get_forward_context = lambda: ctx

                    class Decoder:
                        def __call__(self, input_ids=None, positions=None, intermediate_tensors=None):
                            meta = ctx.attn_metadata["layer0"]
                            val = input_ids.float().to(torch.bfloat16).reshape(1, 1, 1)
                            q = torch.zeros((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                            k = torch.zeros((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                            v = torch.ones((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * val
                            out = torch.zeros((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                            impl.do_kv_cache_update(layer, k, v, layer.kv_cache, meta.slot_mapping)
                            return impl.forward(layer, q, k, v, layer.kv_cache, meta, out)

                    def make_meta():
                        return types.SimpleNamespace(
                            max_query_len=1, max_seq_len=2, num_actual_tokens=1,
                            seq_lens=torch.tensor([2], dtype=torch.int32, device="cuda"),
                            block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                            slot_mapping=torch.tensor([1], dtype=torch.int64, device="cuda"),
                            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                            use_cascade=False, common_prefix_len=0, causal=True,
                        )

                    with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}), \
                         patch.dict(os.environ, {"JITTOR_VLLM_REPLAY_SKIP": "1",
                                                 "JITTOR_VLLM_REPLAY_MULTI": multi_val}, clear=False):
                        os.environ.pop("JITTOR_VLLM_DECODE_REPLAY", None)
                        os.environ.pop("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", None)
                        rm = jv_attn._ReplayModel(Decoder())
                        pos = torch.tensor([1], dtype=torch.int32, device="cuda")
                        # Warm up and capture on pool_a (prefix=2.0).
                        for tok in (4, 6, 8, 10):
                            ctx.attn_metadata = {"layer0": make_meta()}
                            out = rm(input_ids=torch.tensor([tok], dtype=torch.int32, device="cuda"),
                                     positions=pos)
                            jt.sync([out])
                            self.assertAlmostEqual(float(out.float().mean().item()), (2.0 + tok) / 2.0, places=1)
                            # P2.1: _template must be restored to None after every call including capture.
                            self.assertIsNone(object.__getattribute__(rm, "_template"))

                        # Replace with identically shaped pool_b (prefix=20.0).
                        pool_b = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                                             dtype=torch.bfloat16, device="cuda")
                        pool_b[0, 0, 0, :, :head_dim] = 1.0
                        pool_b[0, 0, 0, :, head_dim:] = 20.0
                        cache_b = pool_b[0].transpose(1, 2)
                        jt.sync([pool_b, cache_b])
                        layer.kv_cache = cache_b
                        del cache_a, pool_a
                        gc.collect()

                        for tok, expected in ((6, 13.0), (7, 13.5), (8, 14.0), (9, 14.5)):
                            ctx.attn_metadata = {"layer0": make_meta()}
                            out = rm(input_ids=torch.tensor([tok], dtype=torch.int32, device="cuda"),
                                     positions=pos)
                            jt.sync([out])
                            self.assertAlmostEqual(float(out.float().mean().item()), expected, places=1)
                            self.assertAlmostEqual(float(pool_b[0, 0, 1, 0, head_dim].float().item()),
                                                   float(tok), places=1)
                        rm._drop_all()

    def test_fp32_mirror_coherent_with_upstream_prefix_cache_block_copy(self):
        """P1.2: upstream copy_kv_cache_blocks_inplace must see authoritative FP32
        decode mirror writes and subsequent cached-prefix prefill must not clobber
        copied blocks."""
        import sys
        import types
        from unittest.mock import patch
        from vllm.v1.attention.backends import triton_attn as vta
        from vllm.v1.worker import utils as worker_utils
        import jittor_vllm.triton_attn as jv_attn

        with jt.flag_scope(auto_graph_replay=0):
            jv_attn.patch_worker_kv_utils(worker_utils)
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            pool = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                               dtype=torch.float32, device="cuda")
            kv_cache = pool[1].transpose(1, 2)
            jt.sync([pool, kv_cache])
            layer = types.SimpleNamespace(
                impl=impl, kv_cache=kv_cache,
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            fc_mod = types.ModuleType("vllm.forward_context")
            ctx = types.SimpleNamespace(attn_metadata=None, no_compile_layers={"layer0": layer})
            fc_mod.get_forward_context = lambda: ctx

            fb0 = jt.core.backend_fallback_count()
            try:
                with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}):
                    # 1. Prefill block 0 with values [1, 3].
                    meta_p0 = types.SimpleNamespace(
                        max_query_len=2, max_seq_len=2, num_actual_tokens=2,
                        seq_lens=torch.tensor([2], dtype=torch.int32, device="cuda"),
                        block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                        slot_mapping=torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
                        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
                        use_cascade=False, common_prefix_len=0, causal=True,
                    )
                    ctx.attn_metadata = {"layer0": meta_p0}
                    k0 = torch.zeros((2, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                    v0 = torch.empty((2, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                    v0[0].fill_(1.0)
                    v0[1].fill_(3.0)
                    q0 = torch.zeros((2, heads, head_dim), dtype=torch.float32, device="cuda")
                    o0 = torch.zeros((2, heads, head_dim), dtype=torch.float32, device="cuda")
                    impl.do_kv_cache_update(layer, k0, v0, kv_cache, meta_p0.slot_mapping)
                    impl.forward(layer, q0, k0, v0, kv_cache, meta_p0, o0)
                    jt.sync([o0])

                    # 2. Decode value 5 into slot 2 (establishes authoritative FP32 mirror).
                    meta_d0 = types.SimpleNamespace(
                        max_query_len=1, max_seq_len=3, num_actual_tokens=1,
                        seq_lens=torch.tensor([3], dtype=torch.int32, device="cuda"),
                        block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                        slot_mapping=torch.tensor([2], dtype=torch.int64, device="cuda"),
                        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                        use_cascade=False, common_prefix_len=0, causal=True,
                    )
                    ctx.attn_metadata = {"layer0": meta_d0}
                    kd = torch.zeros((1, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                    vd = torch.full((1, kv_heads, head_dim), 5.0, dtype=torch.float32, device="cuda")
                    qd = torch.zeros((1, heads, head_dim), dtype=torch.float32, device="cuda")
                    od = torch.zeros((1, heads, head_dim), dtype=torch.float32, device="cuda")
                    impl.do_kv_cache_update(layer, kd, vd, kv_cache, meta_d0.slot_mapping)
                    impl.forward(layer, qd, kd, vd, kv_cache, meta_d0, od)
                    jt.sync([od])
                    self.assertAlmostEqual(float(od.mean().item()), 3.0, places=3)

                    # 3. Upstream copy-on-write block copy: block 0 -> block 1.
                    worker_utils.copy_kv_cache_blocks_inplace([kv_cache], 4, [(0, 1)])
                    jt.sync([pool, kv_cache])
                    copied_vals = [float(kv_cache[1, 0, s, head_dim].item()) for s in range(3)]
                    self.assertEqual(copied_vals, [1.0, 3.0, 5.0])

                    # 4. Cached-prefix prefill appends [8, 12] to slots 2, 3 of block 1.
                    meta_p1 = types.SimpleNamespace(
                        max_query_len=2, max_seq_len=4, num_actual_tokens=2,
                        seq_lens=torch.tensor([4], dtype=torch.int32, device="cuda"),
                        block_table=torch.tensor([[1]], dtype=torch.int32, device="cuda"),
                        slot_mapping=torch.tensor([block_size + 2, block_size + 3],
                                                  dtype=torch.int64, device="cuda"),
                        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
                        use_cascade=False, common_prefix_len=0, causal=True,
                    )
                    ctx.attn_metadata = {"layer0": meta_p1}
                    k1 = torch.zeros((2, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                    v1 = torch.empty((2, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                    v1[0].fill_(8.0)
                    v1[1].fill_(12.0)
                    q1 = torch.zeros((2, heads, head_dim), dtype=torch.float32, device="cuda")
                    o1 = torch.zeros((2, heads, head_dim), dtype=torch.float32, device="cuda")
                    impl.do_kv_cache_update(layer, k1, v1, kv_cache, meta_p1.slot_mapping)
                    impl.forward(layer, q1, k1, v1, kv_cache, meta_p1, o1)
                    jt.sync([o1, kv_cache])
                    final_vals = [float(kv_cache[1, 0, s, head_dim].item()) for s in range(4)]
                    self.assertEqual(final_vals, [1.0, 3.0, 8.0, 12.0])
                    # With zero Q/K, causal averages over [1, 3, 8] -> 4.0 and [1, 3, 8, 12] -> 6.0.
                    self.assertAlmostEqual(float(o1[0].mean().item()), 4.0, places=3)
                    self.assertAlmostEqual(float(o1[1].mean().item()), 6.0, places=3)
                    self.assertEqual(jt.core.backend_fallback_count(), fb0)
            finally:
                jv_attn.release_runtime_caches(kv_caches=[kv_cache])

    def test_fp32_mirror_does_not_retain_released_kv_allocations(self):
        """P1.3: removing references to a mirrored FP32 KV cache must allow GC
        reclamation and evict _MIRRORS / _LAST_MIRROR cleanly."""
        import gc
        import weakref
        import jittor_vllm.triton_attn as jv_attn

        with jt.flag_scope(auto_graph_replay=0):
            pool = torch.zeros((2, 4, 16, 2, 256), dtype=torch.float32, device="cuda")
            kv_cache = pool[0].transpose(1, 2)
            jt.sync([pool, kv_cache])
            cache_id = id(kv_cache)
            ref = weakref.ref(kv_cache)

            mirror = jv_attn._mirror_ready(kv_cache)
            self.assertIn(cache_id, jv_attn._MIRRORS)
            self.assertIsNotNone(jv_attn._LAST_MIRROR[0])
            del mirror, kv_cache, pool
            gc.collect()
            self.assertIsNone(ref())
            self.assertNotIn(cache_id, jv_attn._MIRRORS)
            self.assertIsNone(jv_attn._LAST_MIRROR[0])

    def test_same_object_kv_cache_swap_invalidates_phys_mirror_and_replay(self):
        """Same-object KV storage replacement via swap() must invalidate cached
        physical views, FP32 mirrors, and both decode and prefill captures."""
        import sys
        import types
        from unittest.mock import patch
        from vllm.v1.attention.backends import triton_attn as vta
        import jittor_vllm.triton_attn as jv_attn

        with jt.flag_scope(auto_graph_replay=0):
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")

            for mode in ("multi1", "multi0", "eager"):
                with self.subTest(mode=mode):
                    pool_a = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                                         dtype=torch.bfloat16, device="cuda")
                    pool_a[0, 0, 0, :, :head_dim] = 1.0
                    pool_a[0, 0, 0, :, head_dim:] = 2.0
                    kv_cache = pool_a[0].transpose(1, 2)
                    jt.sync([pool_a, kv_cache])
                    orig_id = id(kv_cache)

                    layer = types.SimpleNamespace(
                        impl=impl, kv_cache=kv_cache,
                        _k_scale_float=1.0, _v_scale_float=1.0,
                        _k_scale=ones, _v_scale=ones, _q_scale=ones,
                    )
                    fc_mod = types.ModuleType("vllm.forward_context")
                    ctx = types.SimpleNamespace(attn_metadata=None, no_compile_layers={"layer0": layer})
                    fc_mod.get_forward_context = lambda: ctx

                    class Decoder:
                        def __call__(self, input_ids=None, positions=None, intermediate_tensors=None):
                            meta = ctx.attn_metadata["layer0"]
                            val = input_ids.float().to(torch.bfloat16).reshape(1, 1, 1)
                            q = torch.zeros((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                            k = torch.zeros((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
                            v = torch.ones((1, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * val
                            out = torch.zeros((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                            impl.do_kv_cache_update(layer, k, v, layer.kv_cache, meta.slot_mapping)
                            return impl.forward(layer, q, k, v, layer.kv_cache, meta, out)

                    def make_meta():
                        return types.SimpleNamespace(
                            max_query_len=1, max_seq_len=2, num_actual_tokens=1,
                            seq_lens=torch.tensor([2], dtype=torch.int32, device="cuda"),
                            block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                            slot_mapping=torch.tensor([1], dtype=torch.int64, device="cuda"),
                            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                            use_cascade=False, common_prefix_len=0, causal=True,
                        )

                    env_over = {
                        "JITTOR_VLLM_REPLAY_SKIP": "1",
                        "JITTOR_VLLM_DECODE_REPLAY": "0" if mode == "eager" else "1",
                        "JITTOR_VLLM_REPLAY_MULTI": "0" if mode == "multi0" else "1",
                    }
                    with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}), \
                         patch.dict(os.environ, env_over, clear=False):
                        os.environ.pop("JITTOR_VLLM_JITTOR_DECODE_ATTENTION", None)
                        rm = jv_attn._ReplayModel(Decoder())
                        pos = torch.tensor([1], dtype=torch.int32, device="cuda")
                        for tok in (4, 6, 8, 10):
                            ctx.attn_metadata = {"layer0": make_meta()}
                            out = rm(input_ids=torch.tensor([tok], dtype=torch.int32, device="cuda"),
                                     positions=pos)
                            jt.sync([out])
                            self.assertAlmostEqual(float(out.float().mean().item()), (2.0 + tok) / 2.0, places=1)

                        # Rebind the EXACT same Python kv_cache object in place via swap().
                        pool_b = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                                             dtype=torch.bfloat16, device="cuda")
                        pool_b[0, 0, 0, :, :head_dim] = 1.0
                        pool_b[0, 0, 0, :, head_dim:] = 20.0
                        new_view = pool_b[0].transpose(1, 2)
                        jt.sync([pool_b, new_view])
                        kv_cache.swap(new_view)
                        self.assertEqual(id(layer.kv_cache), orig_id)

                        for tok, expected in ((6, 13.0), (7, 13.5), (8, 14.0), (9, 14.5)):
                            ctx.attn_metadata = {"layer0": make_meta()}
                            out = rm(input_ids=torch.tensor([tok], dtype=torch.int32, device="cuda"),
                                     positions=pos)
                            jt.sync([out])
                            self.assertAlmostEqual(float(out.float().mean().item()), expected, places=1)
                            self.assertAlmostEqual(float(pool_b[0, 0, 1, 0, head_dim].float().item()),
                                                   float(tok), places=1)
                        rm._drop_all()
                        jv_attn.release_runtime_caches(kv_caches=[kv_cache])

            # Also verify FP32 mirror invalidation when the mirrored cache is swapped in place.
            fp_a = torch.full((2, 4, block_size, kv_heads, 2 * head_dim), 2.0,
                              dtype=torch.float32, device="cuda")
            fp_b = torch.full((2, 4, block_size, kv_heads, 2 * head_dim), 20.0,
                              dtype=torch.float32, device="cuda")
            fp_cache = fp_a[0].transpose(1, 2)
            fp_new = fp_b[0].transpose(1, 2)
            jt.sync([fp_a, fp_b, fp_cache, fp_new])
            m_before = jv_attn._mirror_ready(fp_cache)
            self.assertAlmostEqual(float(m_before.mean().item()), 2.0, places=3)
            fp_cache.swap(fp_new)
            m_after = jv_attn._mirror_ready(fp_cache)
            self.assertAlmostEqual(float(m_after.mean().item()), 20.0, places=3)
            jv_attn.release_runtime_caches(kv_caches=[fp_cache])

    def test_interrupted_mirrored_decode_releases_pending_tensors_on_teardown(self):
        """An interrupted mirrored decode (do_kv_cache_update without forward) must
        release _PENDING[0], the mirror, and deferred K/V tensors on clear_layer_kv_caches
        and runner shutdown."""
        import gc
        import sys
        import types
        import weakref
        from unittest.mock import patch
        from vllm.v1.attention.backends import triton_attn as vta
        from vllm.v1.worker import utils as worker_utils
        import jittor_vllm.triton_attn as jv_attn

        with jt.flag_scope(auto_graph_replay=0):
            jv_attn.patch_worker_kv_utils(worker_utils)
            heads, kv_heads, head_dim, block_size = 4, 2, 128, 16
            impl = vta.TritonAttentionImpl(
                num_heads=heads, head_size=head_dim, scale=head_dim ** -0.5,
                num_kv_heads=kv_heads, alibi_slopes=None, sliding_window=None,
                kv_cache_dtype="auto",
            )
            ones = torch.tensor(1.0, dtype=torch.float32, device="cuda")
            pool = torch.zeros((2, 4, block_size, kv_heads, 2 * head_dim),
                               dtype=torch.float32, device="cuda")
            kv_cache = pool[1].transpose(1, 2)
            jt.sync([pool, kv_cache])
            layer = types.SimpleNamespace(
                impl=impl, kv_cache=kv_cache,
                _k_scale_float=1.0, _v_scale_float=1.0,
                _k_scale=ones, _v_scale=ones, _q_scale=ones,
            )
            meta = types.SimpleNamespace(
                max_query_len=1, max_seq_len=2, num_actual_tokens=1,
                seq_lens=torch.tensor([2], dtype=torch.int32, device="cuda"),
                block_table=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
                slot_mapping=torch.tensor([1], dtype=torch.int64, device="cuda"),
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                use_cascade=False, common_prefix_len=0, causal=True,
            )
            fc_mod = types.ModuleType("vllm.forward_context")
            ctx = types.SimpleNamespace(attn_metadata={"layer0": meta}, no_compile_layers={"layer0": layer})
            fc_mod.get_forward_context = lambda: ctx

            with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}):
                k = torch.ones((1, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                v = torch.ones((1, kv_heads, head_dim), dtype=torch.float32, device="cuda")
                jt.sync([k, v])
                k_ref = weakref.ref(k)
                impl.do_kv_cache_update(layer, k, v, kv_cache, meta.slot_mapping)
                self.assertIsNotNone(jv_attn._PENDING[0])
                mirror_ref = weakref.ref(jv_attn._MIRRORS[id(kv_cache)][1])
                cache_id = id(kv_cache)

                # Interrupt before forward(): tear down via upstream clear_layer_kv_caches.
                worker_utils.clear_layer_kv_caches([layer])
                self.assertNotIn(cache_id, jv_attn._MIRRORS)
                self.assertIsNone(jv_attn._PENDING[0])
                del k, v, kv_cache, pool, meta, ctx
                gc.collect()
                self.assertIsNone(mirror_ref())
                self.assertIsNone(k_ref())

if __name__ == "__main__":
    unittest.main()

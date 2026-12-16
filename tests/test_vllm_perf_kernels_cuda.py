"""Targeted CUDA tests for Qwen3/vLLM performance kernels and buffer paths."""
import os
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


if __name__ == "__main__":
    unittest.main()

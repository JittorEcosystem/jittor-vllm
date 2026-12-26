"""The private compiled RMS contract multiplies in FP32 before the final cast."""
import os
import unittest
from types import SimpleNamespace

import numpy as np
import jittor as jt
import torch

from jittor_vllm.custom_ops import _rms_norm


class TestPrivateRMSNormPrecision(unittest.TestCase):
    def _check(self, dtype):
        device = os.environ.get('JITTOR_TEST_DEVICE', 'cpu')
        with jt.runtime.scope(use_cuda=int(device == 'cuda'), backend_fallback='error'):
            before = jt.core.backend_fallback_count()
            rng = np.random.RandomState(3)
            value = torch.tensor(rng.normal(0, 1, (7, 32)).astype('float32'),
                                 dtype=getattr(torch, dtype), device=device, requires_grad=True)
            weight = torch.tensor(rng.uniform(.6, 1.4, (32,)).astype('float32'),
                                  dtype=getattr(torch, dtype), device=device, requires_grad=True)
            x = value.detach().float().cpu().numpy().copy()
            w = weight.detach().float().cpu().numpy().copy()
            expected = (x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6))) * w
            # Only conversion to the declared output format uses the backend;
            # the normalization and affine arithmetic above are NumPy's.
            expected = torch.tensor(expected, device=device, dtype=getattr(torch, dtype)).float().cpu().numpy()
            output = torch.zeros_like(value)
            alias = output.view(-1)
            pointer = output.data_ptr()
            identity = id(output)
            self.assertIsNone(_rms_norm(output, value, weight, 1e-6))
            self.assertEqual(id(output), identity)
            self.assertEqual(output.data_ptr(), pointer)
            self.assertFalse(output.requires_grad)
            self.assertIsNone(output.grad_fn)
            output.sync()
            self.assertEqual(output.location(), 'device' if device == 'cuda' else 'cpu')
            observed = output.float().cpu().numpy().copy()
            np.testing.assert_array_equal(alias.float().cpu().numpy(), observed.reshape(-1))
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(value.detach().float().cpu().numpy(), x)
            np.testing.assert_array_equal(weight.detach().float().cpu().numpy(), w)
            self.assertEqual(jt.core.backend_fallback_count(), before)

    def test_float32(self):
        self._check('float32')

    def test_float16(self):
        self._check('float16')

    def test_bfloat16(self):
        self._check('bfloat16')


@unittest.skipUnless(os.environ.get('JITTOR_TEST_DEVICE') == 'cuda', 'CUDA decoder path')
class TestDecoderRMSNormRounding(unittest.TestCase):
    def test_bfloat16_normalized_weight_and_carried_residual(self):
        from jittor_vllm.layers import patch_rms_norm
        from jittor_vllm.cuda_rms_norm import HAS_KERNEL_FRONTEND
        if not HAS_KERNEL_FRONTEND:
            self.skipTest('requires the native Jittor kernel frontend')

        class RMSNorm:
            variance_size_override = None
            variance_epsilon = 1e-6

            def forward_native(self, *args):
                raise AssertionError('expected the patched decoder path')

        patch_rms_norm(SimpleNamespace(RMSNorm=RMSNorm))
        rng = np.random.RandomState(19)

        def bf16(values):
            # Round to nearest even independently of Jittor.
            bits = np.asarray(values, dtype=np.float32).view(np.uint32)
            high = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
            return high.view(np.float32)

        x = bf16(rng.normal(size=(4, 128)))
        r = bf16(rng.normal(size=x.shape))
        w = bf16(rng.uniform(.6, 1.4, size=128))
        with jt.runtime.scope(use_cuda=1, backend_fallback='error'), jt.no_grad():
            def tensor(v):
                return torch.tensor(v, dtype=torch.bfloat16, device='cuda')

            layer = RMSNorm()
            layer.weight = tensor(w)
            for residual in (None, r):
                v = x if residual is None else bf16(x + residual)
                norm = v * (1 / np.sqrt(np.mean(v*v, axis=-1, keepdims=True) + 1e-6))
                expected = bf16(norm * w)
                self.assertTrue(np.any(expected != bf16(bf16(norm) * w)))
                if residual is None:
                    out = layer.forward_cuda(tensor(x))
                else:
                    out, carried = layer.forward_cuda(tensor(x), tensor(r))
                    np.testing.assert_array_equal(carried.float().cpu().numpy(), v)
                np.testing.assert_array_equal(out.float().cpu().numpy(), expected)

    def test_float32_matches_native_cuda_reduction(self):
        from jittor_vllm.cuda_rms_norm import HAS_KERNEL_FRONTEND, cuda_rms_norm
        if not HAS_KERNEL_FRONTEND:
            self.skipTest('requires the native Jittor kernel frontend')
        # Independently captured from vLLM 0.29's CUDA rms_norm and
        # fused_add_rms_norm on these same FP32 inputs (one entry per row).
        reference = ([1068119815, 1017727424, 3208193346, 1035074802],
                     [1066244590, 3168774394, 3197302993, 1024623423])
        rng = np.random.RandomState(21)
        with jt.runtime.scope(use_cuda=1, cuda_kernel_math='strict',
                              backend_fallback='error'), jt.no_grad():
            x, w, residual = [torch.tensor(rng.normal(size=s).astype('float32'),
                                           device='cuda') for s in ((4, 128), 128, (4, 128))]
            plain = cuda_rms_norm(x, w, 1e-6)
            added, _ = cuda_rms_norm(x, w, 1e-6, residual)
            for out, expected in zip((plain, added), reference):
                values = out.cpu().numpy()[np.arange(4), [4, 17, 56, 4]]
                np.testing.assert_array_equal(values.view(np.uint32), expected)

    def test_default_rope_inverse_frequency_uses_fp32_power(self):
        from jittor_vllm.cuda_rms_norm import HAS_KERNEL_FRONTEND
        from jittor_vllm.layers import patch_rotary_embedding
        if not HAS_KERNEL_FRONTEND:
            self.skipTest('requires the native Jittor kernel frontend')

        class RotaryEmbedding:
            dtype = torch.bfloat16
            rotary_dim = 128

            def _compute_inv_freq(self, base):
                return None

            def forward_native(self, *args):
                return None

        patch_rotary_embedding(SimpleNamespace(RotaryEmbedding=RotaryEmbedding))
        with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
            inv = RotaryEmbedding()._compute_inv_freq(1_000_000.0)
            # Independent native vLLM CUDA results for two frequencies whose
            # one-ulp difference survives the final BF16 cache conversion.
            observed = inv.cpu().numpy()[[18, 37]]
            np.testing.assert_array_equal(observed, np.array(
                [0.02053525, 0.00033982084], dtype=np.float32))


if __name__ == '__main__':
    unittest.main()

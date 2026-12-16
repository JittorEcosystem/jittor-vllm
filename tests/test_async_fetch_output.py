"""Opt-in vLLM decode readback must use the callback-owned host snapshot."""

import os
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np

from jittor.compat import transaction as tx
from jittor_vllm import buffers
from jittor_vllm.buffers import patch_async_copy_to_np


class AsyncFetchOutputTests(unittest.TestCase):
    def test_h2d_batch_owns_mutable_numpy_source_until_flush(self):
        copied = []
        syncs = []
        fake_jittor = ModuleType('jittor')
        fake_jittor.flags = SimpleNamespace(use_acl=0)
        fake_jittor.compiler = SimpleNamespace(has_acl=0)
        fake_torch = ModuleType('torch')
        fake_torch.Tensor = type('Tensor', (), {})
        fake_torch.tensor = lambda source, **kwargs: copied.append(source) or object()
        fake_torch.cuda = SimpleNamespace(synchronize=lambda: syncs.append(True))

        class UvaBufferPool:
            def __init__(self, size, dtype, max_concurrency=None):
                self.dtype = dtype

            def copy_to_uva(self, x):
                raise AssertionError('the patch should replace this method')

        module = SimpleNamespace(UvaBufferPool=UvaBufferPool)
        with patch.dict(sys.modules, {'jittor': fake_jittor, 'torch': fake_torch}):
            with tx.runtime_hook('batch-h2d-source-' + uuid.uuid4().hex) as hook:
                self.assertTrue(buffers.patch_buffer_pool(module))
                pool = UvaBufferPool(1, 'int32')
                source = np.array([3], dtype=np.int32)
                buffers._H2D_SYNC_BATCH.sources = []
                try:
                    pool.copy_to_uva(source)
                    source[0] = 99
                    self.assertEqual(copied[0].tolist(), [3])
                    self.assertIs(copied[0], buffers._H2D_SYNC_BATCH.sources[0])
                    self.assertEqual(syncs, [])
                finally:
                    buffers._H2D_SYNC_BATCH.sources = None
                pool.copy_to_uva(source)
                self.assertEqual(syncs, [True])
            hook.rollback()

    def test_h2d_batch_syncs_once_at_input_boundary_and_cleans_up(self):
        syncs = []
        fake_jittor = ModuleType('jittor')
        fake_jittor.flags = SimpleNamespace(use_cuda=1, use_acl=0)
        fake_jittor.compiler = SimpleNamespace(has_cuda=1, has_acl=0)
        fake_jittor.sync_all = lambda device_sync=False: syncs.append(device_sync)

        class GPUModelRunner:
            def execute_model(self, scheduler_output, *args, **kwargs):
                pending = getattr(buffers._H2D_SYNC_BATCH, 'sources', None)
                if pending is not None:
                    pending.append(object())
                return self.prepare_inputs(scheduler_output, None)

            def prepare_inputs(self, scheduler_output, batch_desc):
                return 17

        module = SimpleNamespace(GPUModelRunner=GPUModelRunner)
        stable = SimpleNamespace(num_scheduled_tokens={'req': 1},
                                 scheduled_new_reqs=[], finished_req_ids=[])
        changed = SimpleNamespace(num_scheduled_tokens={'req': 1},
                                  scheduled_new_reqs=['req'], finished_req_ids=[])
        with patch.dict(os.environ, {
            'JITTOR_VLLM_EXPERIMENTAL_BATCH_H2D_SYNC': '1',
            'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1',
        }), patch.dict(sys.modules, {'jittor': fake_jittor}):
            with tx.runtime_hook('batch-h2d-' + uuid.uuid4().hex) as hook:
                self.assertTrue(buffers.patch_model_runner_h2d_batch(module))
                runner = GPUModelRunner()
                self.assertEqual(runner.execute_model(stable), 17)
                self.assertEqual(syncs, [True])
                self.assertIsNone(getattr(buffers._H2D_SYNC_BATCH,
                                          'sources', None))
                self.assertEqual(runner.execute_model(changed), 17)
                self.assertEqual(syncs, [True])
                self.assertEqual(runner.execute_model(stable, dummy_run=True), 17)
                self.assertEqual(syncs, [True])
            hook.rollback()

    def test_async_fetch_rejects_unsynchronized_h2d_source(self):
        class AsyncOutput:
            pass

        original_init = AsyncOutput.__init__
        module = SimpleNamespace(AsyncOutput=AsyncOutput,
                                 async_copy_to_np=lambda value: value.numpy())
        with patch.dict(os.environ, {
            'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1',
            'JITTOR_VLLM_UVA_COPY_SYNC': '0',
        }):
            with self.assertRaisesRegex(RuntimeError, 'requires synchronized'):
                patch_async_copy_to_np(module)
        self.assertIs(AsyncOutput.__init__, original_init)

    def test_disabled_path_uses_synchronous_numpy(self):
        fake_jittor = ModuleType('jittor')
        fake_jittor.fetch = lambda *args: self.fail('fetch must stay disabled')

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream):
                raise AssertionError('static-count decode should use its fast path')

        class Tensor:
            def numpy(self):
                return np.array([[23]], dtype=np.int64)

        module = SimpleNamespace(
            AsyncOutput=AsyncOutput,
            async_copy_to_np=lambda value: value.numpy(),
        )
        counts = SimpleNamespace(_jittor_static_numpy=np.ones(1, dtype=np.int32))
        sampler = SimpleNamespace(sampled_token_ids=Tensor(),
                                  logprobs_tensors=None, num_nans=None)
        model = SimpleNamespace(prompt_logprobs_dict={})
        with patch.dict(os.environ, {
            'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '0',
        }), patch.dict(sys.modules, {'jittor': fake_jittor}):
            with tx.runtime_hook('async-fetch-disabled-' + uuid.uuid4().hex) as hook:
                self.assertTrue(patch_async_copy_to_np(module))
                output = module.AsyncOutput(model, sampler, counts, None, None)
                self.assertEqual(output.sampled_token_ids.tolist(), [[23]])
            hook.rollback()

    def test_positional_operand_keeps_the_reviewed_call_contract(self):
        # The engine calls this with one positional operand on every decode
        # step; the fast path must accept that and still reject, with the
        # original signature's errors, the spellings vLLM never uses.
        fake_jittor = ModuleType('jittor')
        fake_jittor.fetch = lambda *args: self.fail('fetch must stay disabled')

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream):
                pass

        class Tensor:
            def numpy(self):
                return np.array([[7]], dtype=np.int64)

        module = SimpleNamespace(
            AsyncOutput=AsyncOutput,
            async_copy_to_np=lambda value: value.numpy(),
        )
        with patch.dict(os.environ, {
            'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '0',
        }), patch.dict(sys.modules, {'jittor': fake_jittor}):
            with tx.runtime_hook('async-copy-contract-' + uuid.uuid4().hex) as hook:
                self.assertTrue(patch_async_copy_to_np(module))
                self.assertEqual(module.async_copy_to_np(Tensor()).tolist(), [[7]])
                self.assertEqual(
                    module.async_copy_to_np(value=Tensor()).tolist(), [[7]])
                with self.assertRaises(TypeError):
                    module.async_copy_to_np()
                with self.assertRaises(TypeError):
                    module.async_copy_to_np(Tensor(), Tensor())
                with self.assertRaises(TypeError):
                    module.async_copy_to_np(Tensor(), value=Tensor())
            hook.rollback()

    def test_prompt_logprobs_keep_synchronous_readback(self):
        fake_jittor = ModuleType('jittor')
        fake_jittor.fetch = lambda *args: self.fail('fetch must not run')

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream):
                raise AssertionError('static-count decode should use its fast path')

        class Tensor:
            def numpy(self):
                return np.array([[31]], dtype=np.int64)

        module = SimpleNamespace(AsyncOutput=AsyncOutput,
                                 async_copy_to_np=lambda value: value.numpy())
        counts = SimpleNamespace(_jittor_static_numpy=np.ones(1, dtype=np.int32))
        sampler = SimpleNamespace(sampled_token_ids=Tensor(),
                                  logprobs_tensors=None, num_nans=None)
        model = SimpleNamespace(prompt_logprobs_dict={'req': None})
        with patch.dict(os.environ, {
            'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1',
        }), patch.dict(sys.modules, {'jittor': fake_jittor}):
            with tx.runtime_hook('async-fetch-logprob-' + uuid.uuid4().hex) as hook:
                self.assertTrue(patch_async_copy_to_np(module))
                output = module.AsyncOutput(model, sampler, counts, None, None)
                self.assertEqual(output.sampled_token_ids.tolist(), [[31]])
            hook.rollback()

    def test_callback_copies_bytes_before_fetch_storage_is_released(self):
        pending = []
        submitted = []
        fake_jittor = ModuleType('jittor')
        fake_jittor.fetch = lambda value, callback: pending.append((value, callback))
        fake_jittor.sync_all = lambda device_sync=False: submitted.append(device_sync)

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream):
                raise AssertionError('the ordinary readback should not run')

        original_init = AsyncOutput.__init__

        module = SimpleNamespace(
            AsyncOutput=AsyncOutput,
            async_copy_to_np=lambda value: value.numpy(),
        )
        token = SimpleNamespace()
        counts = SimpleNamespace(_jittor_static_numpy=np.ones(1, dtype=np.int32))
        sampler = SimpleNamespace(sampled_token_ids=token,
                                  logprobs_tensors=None, num_nans=None)
        model = SimpleNamespace(prompt_logprobs_dict={})

        with patch.dict(os.environ, {
            'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1',
        }), patch.dict(sys.modules, {'jittor': fake_jittor}):
            with tx.runtime_hook('async-fetch-output-' + uuid.uuid4().hex) as hook:
                self.assertTrue(patch_async_copy_to_np(module))
                output = module.AsyncOutput(model, sampler, counts, None, None)
                self.assertEqual(submitted, [False])
                self.assertEqual(len(pending), 1)
                self.assertIs(pending[0][0], token)
                staged = np.array([[17]], dtype=np.int64)
                pending[0][1](staged)
                staged[0, 0] = 99
                output.copy_event.synchronize()
                self.assertEqual(output.sampled_token_ids.tolist(), [[17]])
                self.assertEqual(output.num_sampled_tokens_np.tolist(), [1])

                class BadArray:
                    def __array__(self, *args, **kwargs):
                        raise ValueError('host snapshot failed')

                failed = module.AsyncOutput(model, sampler, counts, None, None)
                pending[1][1](BadArray())
                with self.assertRaisesRegex(RuntimeError, 'token fetch failed'):
                    failed.sampled_token_ids.tolist()
            hook.rollback()

        self.assertIs(module.AsyncOutput.__init__, original_init)

    def test_modern_constructor_retains_ep_routed_experts_and_sampling_masks(self):
        copies = []

        class Payload:
            def __init__(self, name):
                self.name = name

            def to_cpu_nonblocking(self):
                copies.append(self.name)
                return ('cpu', self.name)

        fault = object()

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream,
                         check_ep_fault=False, routed_experts=None):
                self.received = (model_runner_output, sampler_output, num_sampled_tokens,
                                 main_stream, copy_stream, check_ep_fault, routed_experts)
                self.sampled_token_ids = module.async_copy_to_np(x=sampler_output.sampled_token_ids)
                self.sampling_mask_tensors = (
                    sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
                    if sampler_output.sampling_mask_tensors is not None else None)
                self.routed_experts_cpu = (
                    routed_experts.to_cpu_nonblocking() if routed_experts is not None else None)
                self._has_fault = fault if check_ep_fault else None

        original_init = AsyncOutput.__init__

        def async_copy_to_np(x):
            return x.numpy()

        original_copy = async_copy_to_np
        module = SimpleNamespace(AsyncOutput=AsyncOutput, async_copy_to_np=async_copy_to_np)
        sampler = SimpleNamespace(sampled_token_ids=SimpleNamespace(numpy=lambda: np.array([[7]])),
                                  logprobs_tensors=None, num_nans=None,
                                  sampling_mask_tensors=Payload('mask'))
        # Even static counts must not opt a modern constructor into a legacy
        # path that omits its additional fields and stream/fault protocol.
        counts = SimpleNamespace(_jittor_static_numpy=np.ones(1, dtype=np.int32))
        model, main_stream, copy_stream = object(), object(), object()
        routed = Payload('experts')
        with patch.dict(os.environ, {'JITTOR_VLLM_DIRECT_D2H': '1',
                                     'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '0'}):
            with tx.runtime_hook('modern-async-' + uuid.uuid4().hex) as hook:
                self.assertTrue(patch_async_copy_to_np(module))
                self.assertIs(AsyncOutput.__init__, original_init)
                output = AsyncOutput(model, sampler, counts, main_stream, copy_stream,
                                     check_ep_fault=True, routed_experts=routed)
                self.assertEqual(output.received, (model, sampler, counts, main_stream,
                                                  copy_stream, True, routed))
                self.assertEqual(output.sampling_mask_tensors, ('cpu', 'mask'))
                self.assertEqual(output.routed_experts_cpu, ('cpu', 'experts'))
                self.assertIs(output._has_fault, fault)
                self.assertEqual(output.sampled_token_ids.tolist(), [[7]])
                self.assertEqual(copies, ['mask', 'experts'])
                sampler.sampling_mask_tensors = None
                default = AsyncOutput(model, sampler, counts, main_stream, copy_stream)
                self.assertIsNone(default.sampling_mask_tensors)
                self.assertIsNone(default.routed_experts_cpu)
                self.assertIsNone(default._has_fault)
            hook.rollback()
        self.assertIs(AsyncOutput.__init__, original_init)
        self.assertIs(module.async_copy_to_np, original_copy)

    def test_unknown_constructor_preserves_arguments_and_original_failure(self):
        failure = RuntimeError('upstream constructor failure')
        received = []

        class AsyncOutput:
            def __init__(self, *args, **kwargs):
                received.append((args, kwargs))
                raise failure

        original_init = AsyncOutput.__init__
        module = SimpleNamespace(AsyncOutput=AsyncOutput, async_copy_to_np=lambda x: x.numpy())
        with tx.runtime_hook('unknown-async-' + uuid.uuid4().hex) as hook:
            self.assertTrue(patch_async_copy_to_np(module))
            self.assertIs(AsyncOutput.__init__, original_init)
            with self.assertRaises(RuntimeError) as raised:
                AsyncOutput('model', future_option='kept', check_ep_fault=True)
            self.assertIs(raised.exception, failure)
            self.assertEqual(received, [(('model',), {'future_option': 'kept', 'check_ep_fault': True})])
        hook.rollback()

    def test_unrecognized_copy_signature_does_not_patch_anything(self):
        class AsyncOutput:
            pass

        def async_copy_to_np(x, *, blocking=False):
            return x, blocking

        module = SimpleNamespace(AsyncOutput=AsyncOutput, async_copy_to_np=async_copy_to_np)
        original_init = AsyncOutput.__init__
        with tx.runtime_hook('unknown-copy-' + uuid.uuid4().hex) as hook:
            self.assertFalse(patch_async_copy_to_np(module))
            self.assertIs(module.async_copy_to_np, async_copy_to_np)
            self.assertIs(AsyncOutput.__init__, original_init)
            self.assertFalse(getattr(module, '_jittor_static_numpy_copy', False))
        hook.rollback()

    def test_legacy_constructor_fallback_preserves_all_arguments(self):
        received = []

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream):
                received.append((model_runner_output, sampler_output, num_sampled_tokens,
                                 main_stream, copy_stream))

        module = SimpleNamespace(AsyncOutput=AsyncOutput, async_copy_to_np=lambda x: x.numpy())
        model, counts, main, copy = object(), object(), object(), object()
        sampler = SimpleNamespace(logprobs_tensors=None, num_nans=None)
        with tx.runtime_hook('legacy-async-fallback-' + uuid.uuid4().hex) as hook:
            self.assertTrue(patch_async_copy_to_np(module))
            AsyncOutput(model, sampler, counts, main_stream=main, copy_stream=copy)
            self.assertEqual(received, [(model, sampler, counts, main, copy)])
        hook.rollback()


if __name__ == '__main__':
    unittest.main()

"""The shim's AsyncOutput: one inline copy, or none until get_output."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from jittor.compat import transaction as tx
from jittor_vllm import async_output


class AsyncOutputTests(unittest.TestCase):
    def _module(self):
        events = []

        class AsyncOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream,
                         check_ep_fault=False, routed_experts=None):
                events.append('original_init')

            def get_output(self):
                events.append(('get_output', self.sampled_token_ids))
                return self.sampled_token_ids

        sampler_output = SimpleNamespace(
            sampled_token_ids=object(), logprobs_tensors=None,
            num_nans=None, sampling_mask_tensors=None)
        module = SimpleNamespace(AsyncOutput=AsyncOutput,
                                 async_copy_to_np=lambda v: events.append(
                                     ('copy', v)) or 'ids')
        return module, events, sampler_output

    def _make(self, module, sampler_output):
        return module.AsyncOutput(SimpleNamespace(prompt_logprobs_dict={}),
                                  sampler_output, 'count', None, None)

    def test_the_copy_waits_for_get_output(self):
        module, events, sampler_output = self._module()
        with tx.runtime_hook('async-out-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, {'JITTOR_VLLM_DEFER_OUTPUT': '1', 'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '0'}):
                async_output.patch(module)
                out = self._make(module, sampler_output)
            self.assertEqual(events, [])
            self.assertEqual(out.get_output(), 'ids')
            self.assertEqual(events, [('copy', sampler_output.sampled_token_ids),
                                      ('copy', 'count'),
                                      ('get_output', 'ids')])
        hook.rollback()

    def test_the_opt_out_copies_in_the_constructor(self):
        module, events, sampler_output = self._module()
        with tx.runtime_hook('async-out-inline-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, {'JITTOR_VLLM_DEFER_OUTPUT': '0', 'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '0'}):
                async_output.patch(module)
                out = self._make(module, sampler_output)
            self.assertEqual(events, [('copy', sampler_output.sampled_token_ids),
                                      ('copy', 'count')])
            self.assertEqual(out.sampled_token_ids, 'ids')
        hook.rollback()

    def test_async_copies_start_in_constructor_and_own_callback_bytes(self):
        import numpy as np

        module, events, sampler_output = self._module()
        pending = []
        polls = []
        arrays = (np.array([[31], [47]], dtype=np.int64),
                  np.array([1, 1], dtype=np.int32))
        def fetch(*values):
            pending.append(values)
        def sync_all(device_sync):
            self.assertFalse(device_sync)
            polls.append(False)
            if len(polls) == 2:
                pending[0][-1](*arrays)
        native = SimpleNamespace(fetch=fetch, sync_all=sync_all)
        with patch.dict(os.environ, {'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1'}), \
                patch.dict(sys.modules, {'jittor': native}), \
                patch('jittor_vllm.buffers._native_cuda_active', return_value=True):
            with tx.runtime_hook('async-out-queued-' + uuid.uuid4().hex) as hook:
                self.assertTrue(async_output.patch(module))
                out = self._make(module, sampler_output)
                self.assertEqual(len(pending), 1)
                self.assertIs(pending[0][0], sampler_output.sampled_token_ids)
                self.assertEqual(pending[0][1], 'count')
                self.assertFalse(out.copy_event.query())
                self.assertEqual(events, [])
                out.copy_event.synchronize()
                self.assertTrue(out.copy_event.query())
                arrays[0][:] = -5
                arrays[1][:] = 0
                self.assertEqual(out.sampled_token_ids.tolist(), [[31], [47]])
                self.assertEqual(out.num_sampled_tokens_np.tolist(), [1, 1])
                self.assertEqual(polls, [False, False])
            hook.rollback()

    def test_async_fetch_is_on_by_default_on_cuda_and_respects_opt_out(self):
        import numpy as np

        module, events, sampler_output = self._module()
        pending = []
        arrays = (np.array([[19]], dtype=np.int64), np.array([1], dtype=np.int32))
        native = SimpleNamespace(
            fetch=lambda *values: pending.append(values),
            sync_all=lambda device_sync: pending[-1][-1](*arrays) if pending else None,
        )
        with patch.dict(os.environ, {}, clear=False),                 patch.dict(sys.modules, {'jittor': native}),                 patch('jittor_vllm.buffers._native_cuda_active', return_value=True):
            os.environ.pop('JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH', None)
            with tx.runtime_hook('async-out-default-' + uuid.uuid4().hex) as hook:
                self.assertTrue(async_output.patch(module))
                out = self._make(module, sampler_output)
                self.assertEqual(len(pending), 1)
                out.copy_event.synchronize()
                self.assertEqual(out.sampled_token_ids.tolist(), [[19]])
            hook.rollback()

            os.environ['JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH'] = '0'
            with tx.runtime_hook('async-out-optout-' + uuid.uuid4().hex) as hook:
                self.assertTrue(async_output.patch(module))
                out = self._make(module, sampler_output)
                self.assertEqual(len(pending), 1)
                self.assertIsNotNone(out._pending)
            hook.rollback()

            # Explicit =0 also overrides active Qwen3.5 without tripping UVA_COPY_SYNC=0.
            os.environ['JITTOR_VLLM_UVA_COPY_SYNC'] = '0'
            with patch('jittor_vllm.qwen35.active', return_value=True):
                with tx.runtime_hook('async-out-q35-optout-' + uuid.uuid4().hex) as hook:
                    self.assertTrue(async_output.patch(module))
                    out = self._make(module, sampler_output)
                    self.assertEqual(len(pending), 1)
                    self.assertIsNotNone(out._pending)
                hook.rollback()

    def test_async_fetch_keeps_extended_output_fields_on_existing_path(self):
        for field in ('logprobs_tensors', 'num_nans', 'sampling_mask_tensors'):
            module, events, sampler_output = self._module()
            setattr(sampler_output, field, object())
            with patch.dict(os.environ, {'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1'}):
                with tx.runtime_hook('async-out-fields-' + uuid.uuid4().hex) as hook:
                    self.assertTrue(async_output.patch(module))
                    out = self._make(module, sampler_output)
                    self.assertIsNotNone(out._pending)
                    self.assertEqual(events, [])
                hook.rollback()

    def test_async_fetch_error_is_propagated_without_synchronous_retry(self):
        import numpy as np

        pending = []
        native = SimpleNamespace(fetch=lambda *args: pending.append(args),
                                 sync_all=lambda wait: pending[0][-1](object()))
        with patch.dict(sys.modules, {'jittor': native}):
            copies = async_output._QueuedHostCopies(object())
            cause = MemoryError('snapshot allocation failed')
            with patch.object(np, 'array', side_effect=cause):
                with self.assertRaisesRegex(RuntimeError, 'fetch failed') as caught:
                    copies.synchronize()
            self.assertIs(caught.exception.__cause__, cause)
            self.assertEqual(len(pending), 1)

    def test_async_fetch_timeout_is_bounded(self):
        native = SimpleNamespace(fetch=lambda *args: None, sync_all=lambda wait: None)
        with patch.dict(sys.modules, {'jittor': native}):
            copies = async_output._QueuedHostCopies(object(), timeout=0.0)
            with self.assertRaisesRegex(TimeoutError, 'did not finish'):
                copies.synchronize()

    def test_async_fetch_preserves_prompt_logprobs_experts_and_fault_checks(self):
        for option in ('prompt_logprobs', 'routed_experts', 'check_ep_fault'):
            module, events, sampler_output = self._module()
            output = SimpleNamespace(prompt_logprobs_dict={})
            kwargs = {}
            if option == 'prompt_logprobs':
                output.prompt_logprobs_dict['request'] = object()
            else:
                kwargs[option] = True if option == 'check_ep_fault' else object()
            with patch.dict(os.environ, {'JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH': '1'}):
                with tx.runtime_hook('async-out-extended-' + uuid.uuid4().hex) as hook:
                    self.assertTrue(async_output.patch(module))
                    out = module.AsyncOutput(output, sampler_output, 'count', None, None, **kwargs)
                    self.assertIsNotNone(out._pending)
                    self.assertEqual(events, [])
                hook.rollback()

    def test_unknown_constructor_is_not_replaced(self):
        class ChangedOutput:
            def __init__(self, model_runner_output, sampler_output,
                         num_sampled_tokens, main_stream, copy_stream,
                         check_ep_fault=False, routed_experts=None, future_field=None):
                pass
        original = ChangedOutput.__init__
        self.assertFalse(async_output.patch(SimpleNamespace(AsyncOutput=ChangedOutput)))
        self.assertIs(ChangedOutput.__init__, original)


if __name__ == '__main__':
    unittest.main()

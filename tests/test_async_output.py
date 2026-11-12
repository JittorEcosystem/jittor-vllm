"""The shim's AsyncOutput: one inline copy, or none until get_output."""

import os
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
            with patch.dict(os.environ, {'JITTOR_VLLM_DEFER_OUTPUT': '1'}):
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
            with patch.dict(os.environ, {'JITTOR_VLLM_DEFER_OUTPUT': '0'}):
                async_output.patch(module)
                out = self._make(module, sampler_output)
            self.assertEqual(events, [('copy', sampler_output.sampled_token_ids),
                                      ('copy', 'count')])
            self.assertEqual(out.sampled_token_ids, 'ids')
        hook.rollback()


if __name__ == '__main__':
    unittest.main()

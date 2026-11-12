"""An idle decode step must not re-copy the sampler's staged states."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from jittor.compat import transaction as tx
from jittor_vllm import step_trim


class StepTrimTests(unittest.TestCase):
    def _module(self):
        calls = []

        class Sampler:
            def add_request(self, req_idx, sampling_params):
                calls.append(('add', req_idx))

            def apply_staged_writes(self):
                calls.append('apply')

        return SimpleNamespace(Sampler=Sampler), calls

    def test_an_idle_step_skips_the_copy_until_a_request_is_added(self):
        module, calls = self._module()
        with tx.runtime_hook('step-trim-' + uuid.uuid4().hex) as hook:
            self.assertTrue(step_trim.patch(module))
            self.assertFalse(step_trim.patch(module))
            sampler = module.Sampler()
            # The first call applies: construction staged top_k/top_p.
            sampler.apply_staged_writes()
            sampler.apply_staged_writes()
            self.assertEqual(calls, ['apply'])
            sampler.add_request(0, None)
            sampler.apply_staged_writes()
            sampler.apply_staged_writes()
            self.assertEqual(calls, ['apply', ('add', 0), 'apply'])
        hook.rollback()

    def test_the_opt_out_restores_the_unconditional_copy(self):
        module, calls = self._module()
        with tx.runtime_hook('step-trim-off-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ,
                            {'JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES': '0'}):
                step_trim.patch(module)
                sampler = module.Sampler()
                sampler.apply_staged_writes()
                sampler.apply_staged_writes()
            self.assertEqual(calls, ['apply', 'apply'])
        hook.rollback()


if __name__ == '__main__':
    unittest.main()

"""An idle decode step must not re-copy the sampler's staged states."""

import os
import numpy as np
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


class IdleDummyTests(unittest.TestCase):
    def _worker(self, dp):
        calls = []

        class Worker:
            vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=dp))

            def execute_dummy_batch(self):
                calls.append('dummy')

        return SimpleNamespace(Worker=Worker), calls

    def test_a_single_engine_skips_the_idle_forward(self):
        module, calls = self._worker(1)
        with tx.runtime_hook('idle-dummy-' + uuid.uuid4().hex) as hook:
            self.assertTrue(step_trim.patch_worker(module))
            self.assertFalse(step_trim.patch_worker(module))
            module.Worker().execute_dummy_batch()
            self.assertEqual(calls, [])
        hook.rollback()

    def test_multiple_engines_keep_the_sync_pass(self):
        module, calls = self._worker(2)
        with tx.runtime_hook('idle-dummy-dp-' + uuid.uuid4().hex) as hook:
            step_trim.patch_worker(module)
            module.Worker().execute_dummy_batch()
            self.assertEqual(calls, ['dummy'])
        hook.rollback()


class UploadSkipTests(unittest.TestCase):
    def _module(self):
        uploads = []

        class Array:
            def __init__(self, payload):
                self.payload = payload

            def tobytes(self):
                return self.payload

        def async_copy_to_gpu(x, out=None, device=None):
            uploads.append(x.payload)
            return out if out is not None else ('fresh', x.payload)

        return SimpleNamespace(async_copy_to_gpu=async_copy_to_gpu), uploads, Array

    def test_an_unchanged_array_is_not_uploaded_again(self):
        module, uploads, Array = self._module()
        with tx.runtime_hook('upload-skip-' + uuid.uuid4().hex) as hook:
            self.assertTrue(step_trim.patch_model_runner(module))
            buffer = object()
            first = module.async_copy_to_gpu(Array(b'ab'), out=buffer)
            second = module.async_copy_to_gpu(Array(b'ab'), out=buffer)
            module.async_copy_to_gpu(Array(b'cd'), out=buffer)
            self.assertIs(first, buffer)
            self.assertIs(second, buffer)
            self.assertEqual(uploads, [b'ab', b'cd'])
        hook.rollback()

    def test_the_opt_out_always_uploads(self):
        module, uploads, Array = self._module()
        with tx.runtime_hook('upload-off-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ,
                            {'JITTOR_VLLM_SKIP_IDLE_UPLOAD': '0'}):
                step_trim.patch_model_runner(module)
                buffer = object()
                module.async_copy_to_gpu(Array(b'ab'), out=buffer)
                module.async_copy_to_gpu(Array(b'ab'), out=buffer)
            self.assertEqual(uploads, [b'ab', b'ab'])
        hook.rollback()


class BlockTableGatherTests(unittest.TestCase):
    def _module(self):
        calls = []

        class BlockTables:
            def append_block_ids(self, req_index, new_block_ids, overwrite):
                calls.append(('append', req_index))

            def apply_staged_writes(self):
                calls.append('apply')

            def gather_block_tables(self, idx_mapping, num_reqs_padded,
                                    out=None, out_ptrs=None):
                calls.append(('gather', num_reqs_padded))
                return ('tables', num_reqs_padded, tuple(idx_mapping.values))

            def get_dummy_block_tables(self, num_reqs):
                calls.append(('dummy', num_reqs))
                return ('zeroed', num_reqs)

        class Runner:
            pcp_manager = None

            def __init__(self, tables):
                self.block_tables = tables

            def prepare_attn(self, batch):
                if getattr(batch, 'raise_error', False):
                    raise RuntimeError('prepare failed')
                return self.block_tables.gather_block_tables(
                    batch.idx_mapping, batch.num_reqs_after_padding)

        return SimpleNamespace(BlockTables=BlockTables, GPUModelRunner=Runner), calls

    def _idx(self, n, values=None):
        def no_readback():
            raise AssertionError('cache must not read the GPU mapping to CPU')
        return SimpleNamespace(shape=(n,), values=list(range(n)) if values is None else list(values), cpu=no_readback)

    def _batch(self, values, padded=None):
        return SimpleNamespace(idx_mapping=self._idx(len(values), values),
                               idx_mapping_np=np.asarray(values, dtype=np.intp),
                               num_reqs_after_padding=len(values) if padded is None else padded)

    def test_a_step_without_new_blocks_reuses_the_rows(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-cache-' + uuid.uuid4().hex) as hook:
            self.assertTrue(step_trim.patch_block_tables(module))
            self.assertTrue(step_trim.patch_model_runner(module))
            self.assertFalse(step_trim.patch_model_runner(module))
            tables = module.BlockTables()
            runner = module.GPUModelRunner(tables)
            first = runner.prepare_attn(self._batch(range(8)))
            second = runner.prepare_attn(self._batch(range(8)))
            self.assertIs(first, second)
            self.assertEqual(calls, [('gather', 8)])
            tables.append_block_ids(3, [], False)
            third = runner.prepare_attn(self._batch(range(8)))
            self.assertIsNot(third, first)
            self.assertEqual(calls, [('gather', 8), ('append', 3), ('gather', 8)])
            runner.prepare_attn(self._batch(range(7)))
            self.assertEqual(calls[-1], ('gather', 7))
        hook.rollback()

    def test_external_pointers_bypass_cache_and_failure_invalidates_rows(self):
        module, calls = self._module()
        original = module.BlockTables.gather_block_tables
        failure = TypeError('gather failed after writing')

        def gather(self, mapping, padded, out=None, out_ptrs=None):
            if out_ptrs is not None:
                calls.append(('external', out_ptrs))
                raise failure
            return original(self, mapping, padded, out, out_ptrs)

        module.BlockTables.gather_block_tables = gather
        pointers = object()
        with tx.runtime_hook('gather-failed-write-' + uuid.uuid4().hex):
            step_trim.patch_block_tables(module)
            step_trim.patch_model_runner(module)
            tables = module.BlockTables()
            runner = module.GPUModelRunner(tables)
            first = runner.prepare_attn(self._batch([0, 1]))
            batch = self._batch([0, 1])
            with self.assertRaises(TypeError) as raised:
                tables.gather_block_tables(batch.idx_mapping, 2, out_ptrs=pointers)
            self.assertIs(raised.exception, failure)
            self.assertIsNot(runner.prepare_attn(batch), first)
            self.assertEqual(calls, [('gather', 2), ('external', pointers), ('gather', 2)])

    def test_standalone_same_length_reorder_is_not_a_cache_hit(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-direct-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            tables = module.BlockTables()
            tables.gather_block_tables(self._idx(4, [0, 2, 3, 1]), 4)
            result = tables.gather_block_tables(self._idx(4, [0, 1, 2, 3]), 4)
            self.assertEqual(result[2], (0, 1, 2, 3))
            self.assertEqual(calls, [('gather', 4), ('gather', 4)])
        hook.rollback()

    def test_runner_key_owns_ordered_mapping_bytes(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-reorder-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            step_trim.patch_model_runner(module)
            tables = module.BlockTables()
            runner = module.GPUModelRunner(tables)
            batch = self._batch([0, 2, 3, 1])
            runner.prepare_attn(batch)
            # Both host array and the GPU test double are reused and changed.
            batch.idx_mapping_np[:] = [0, 1, 2, 3]
            batch.idx_mapping.values[:] = [0, 1, 2, 3]
            result = runner.prepare_attn(batch)
            self.assertEqual(result[2], (0, 1, 2, 3))
            self.assertIs(runner.prepare_attn(batch), result)
            self.assertEqual(calls, [('gather', 4), ('gather', 4)])
        hook.rollback()

    def test_unknown_mapping_and_dummy_reset_invalidate_a_scoped_cache(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-reset-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            step_trim.patch_model_runner(module)
            tables = module.BlockTables()
            runner = module.GPUModelRunner(tables)
            batch = self._batch([0, 1, 2, 3])
            runner.prepare_attn(batch)
            tables.gather_block_tables(self._idx(4, [0, 2, 3, 1]), 4)
            runner.prepare_attn(batch)
            tables.get_dummy_block_tables(4)
            runner.prepare_attn(batch)
            self.assertEqual(calls, [('gather', 4), ('gather', 4), ('gather', 4), ('dummy', 4), ('gather', 4)])
        hook.rollback()

    def test_context_is_restored_after_exception_and_missing_mapping_is_uncached(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-scope-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            step_trim.patch_model_runner(module)
            tables = module.BlockTables()
            runner = module.GPUModelRunner(tables)
            batch = self._batch([0, 1, 2, 3])
            batch.raise_error = True
            with self.assertRaisesRegex(RuntimeError, 'prepare failed'):
                runner.prepare_attn(batch)
            self.assertIsNone(step_trim._GATHER_CONTEXT.current)
            batch.raise_error = False
            batch.idx_mapping_np = None
            runner.prepare_attn(batch)
            runner.prepare_attn(batch)
            self.assertEqual(calls, [('gather', 4), ('gather', 4)])
        hook.rollback()

    def test_staged_writes_are_applied_only_after_an_append(self):
        module, calls = self._module()
        with tx.runtime_hook('apply-cache-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            tables = module.BlockTables()
            tables.apply_staged_writes()
            tables.apply_staged_writes()
            self.assertEqual(calls, ['apply'])
            tables.append_block_ids(1, [], False)
            tables.apply_staged_writes()
            tables.apply_staged_writes()
            self.assertEqual(calls, ['apply', ('append', 1), 'apply'])
        hook.rollback()

    def test_the_opt_out_always_gathers(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-off-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ,
                            {'JITTOR_VLLM_SKIP_IDLE_GATHER': '0'}):
                step_trim.patch_block_tables(module)
                tables = module.BlockTables()
                tables.gather_block_tables(self._idx(8), 8)
                tables.gather_block_tables(self._idx(8), 8)
            self.assertEqual(calls, [('gather', 8), ('gather', 8)])
        hook.rollback()


if __name__ == '__main__':
    unittest.main()

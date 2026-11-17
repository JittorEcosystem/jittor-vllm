"""An idle decode step must not re-copy the sampler's staged states."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import uuid
import numpy as np
from functools import wraps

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
                return tuple(idx_mapping.rows)

        return SimpleNamespace(BlockTables=BlockTables), calls

    def _idx(self, n):
        return SimpleNamespace(shape=(n,), rows=np.arange(n, dtype=np.int32))

    def _runner(self, tables):
        class Runner:
            pcp_manager = None
            block_tables = tables

            def prepare_attn(self, input_batch):
                return self.block_tables.gather_block_tables(
                    input_batch.idx_mapping, len(input_batch.idx_mapping_np))

        step_trim.patch_model_runner(SimpleNamespace(GPUModelRunner=Runner))
        return Runner()

    def _batch(self, rows):
        return SimpleNamespace(idx_mapping=SimpleNamespace(shape=rows.shape, rows=rows),
                               idx_mapping_np=rows)

    def test_same_size_request_reorder_does_not_reuse_old_rows(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-reorder-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            tables = module.BlockTables()
            idx = self._idx(4)
            first = tables.gather_block_tables(idx, 4)
            idx.rows[:] = [3, 1, 0, 2]
            reordered = tables.gather_block_tables(idx, 4)
            self.assertEqual(first, (0, 1, 2, 3))
            self.assertEqual(reordered, (3, 1, 0, 2))
        hook.rollback()

    def test_a_step_without_new_blocks_reuses_the_rows(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-cache-' + uuid.uuid4().hex) as hook:
            self.assertTrue(step_trim.patch_block_tables(module))
            tables = module.BlockTables()
            runner = self._runner(tables)
            first = runner.prepare_attn(self._batch(np.arange(8, dtype=np.int32)))
            second = runner.prepare_attn(self._batch(np.arange(8, dtype=np.int32)))
            self.assertIs(first, second)
            self.assertEqual(calls, [('gather', 8)])
            tables.append_block_ids(3, [], False)
            third = runner.prepare_attn(self._batch(np.arange(8, dtype=np.int32)))
            self.assertIsNot(third, first)
            self.assertEqual(calls, [('gather', 8), ('append', 3),
                                     ('gather', 8)])
            tables.gather_block_tables(self._idx(7), 7)
            self.assertEqual(calls[-1], ('gather', 7))
        hook.rollback()

    def test_runner_reorders_rows_when_request_count_is_unchanged(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-scoped-reorder-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            runner = self._runner(module.BlockTables())
            batch = self._batch(np.array([2, 0, 3, 1], dtype=np.int32))
            first = runner.prepare_attn(batch)
            batch.idx_mapping_np[:] = [0, 1, 2, 3]
            reordered = runner.prepare_attn(batch)
            repeated = runner.prepare_attn(batch)
            self.assertEqual(first, (2, 0, 3, 1))
            self.assertEqual(reordered, (0, 1, 2, 3))
            self.assertIs(reordered, repeated)
            self.assertEqual(calls, [('gather', 4), ('gather', 4)])
        hook.rollback()

    def test_unscoped_calls_never_assume_device_values_are_unchanged(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-no-order-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            tables = module.BlockTables()
            idx = self._idx(4)
            idx.numpy = lambda: self.fail('gather caching must not read the GPU')
            tables.gather_block_tables(idx, 4)
            tables.gather_block_tables(idx, 4)
            self.assertEqual(calls, [('gather', 4), ('gather', 4)])
        hook.rollback()

    def test_a_missing_host_mapping_disables_reuse(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-no-host-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            tables = module.BlockTables()
            runner = self._runner(tables)
            batch = self._batch(np.arange(4, dtype=np.int32))
            # Wrong dtype is not evidence of the GPU request mapping.
            batch.idx_mapping_np = batch.idx_mapping_np.astype(np.float32)
            runner.prepare_attn(batch)
            runner.prepare_attn(batch)
            self.assertEqual(calls, [('gather', 4), ('gather', 4)])
        hook.rollback()

    def test_an_external_output_does_not_reuse_the_default_result(self):
        module, calls = self._module()
        with tx.runtime_hook('gather-external-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(module)
            tables = module.BlockTables()
            runner = self._runner(tables)
            batch = self._batch(np.arange(4, dtype=np.int32))
            runner.prepare_attn(batch)
            tables.gather_block_tables(batch.idx_mapping, 4, out_ptrs=object())
            runner.prepare_attn(batch)
            self.assertEqual(calls, [('gather', 4)] * 3)
        hook.rollback()

    def test_native_type_errors_propagate_after_one_call(self):
        calls = []

        class BlockTables:
            append_block_ids = lambda *args: None
            apply_staged_writes = lambda *args: None

            def gather_block_tables(self, idx_mapping, num_reqs_padded,
                                    out=None, out_ptrs=None):
                calls.append('gather')
                raise TypeError('kernel descriptor is invalid')

        with tx.runtime_hook('gather-error-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(SimpleNamespace(BlockTables=BlockTables))
            tables = BlockTables()
            runner = self._runner(tables)
            with self.assertRaisesRegex(TypeError, 'kernel descriptor is invalid'):
                runner.prepare_attn(self._batch(np.arange(4, dtype=np.int32)))
            self.assertEqual(calls, ['gather'])
            self.assertIsNone(getattr(step_trim._GATHER_SCOPE, 'order', None))
        hook.rollback()

    def test_legacy_three_argument_gather_keeps_its_protocol(self):
        calls = []

        class BlockTables:
            append_block_ids = lambda *args: None
            apply_staged_writes = lambda *args: None

            def gather_block_tables(self, idx_mapping, num_reqs_padded):
                calls.append('gather')
                return tuple(idx_mapping.rows)

        with tx.runtime_hook('gather-legacy-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(SimpleNamespace(BlockTables=BlockTables))
            tables = BlockTables()
            runner = self._runner(tables)
            batch = self._batch(np.arange(4, dtype=np.int32))
            self.assertEqual(runner.prepare_attn(batch), (0, 1, 2, 3))
            self.assertEqual(runner.prepare_attn(batch), (0, 1, 2, 3))
            self.assertEqual(calls, ['gather'])
        hook.rollback()

    def test_wrapped_three_argument_gather_uses_its_actual_signature(self):
        calls = []

        def upstream(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
            return None

        class BlockTables:
            append_block_ids = lambda *args: None
            apply_staged_writes = lambda *args: None

            @wraps(upstream)
            def gather_block_tables(self, idx_mapping, num_reqs_padded):
                calls.append('gather')
                return tuple(idx_mapping.rows)

        with tx.runtime_hook('gather-wrapper-' + uuid.uuid4().hex) as hook:
            step_trim.patch_block_tables(SimpleNamespace(BlockTables=BlockTables))
            runner = self._runner(BlockTables())
            result = runner.prepare_attn(self._batch(np.arange(4, dtype=np.int32)))
            self.assertEqual(result, (0, 1, 2, 3))
            self.assertEqual(calls, ['gather'])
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

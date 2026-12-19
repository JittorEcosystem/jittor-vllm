"""The fused vLLM block metadata path is limited to tested decode buckets."""

import sys
import types
import unittest
import uuid
from unittest.mock import patch

from jittor.compat import transaction as tx
from jittor_vllm.buffers import (
    _native_cuda_active, _native_metadata_batch_eligible,
    patch_block_table_metadata, patch_v2_model_runner_block_metadata_scope)


class NativeMetadataPolicyTests(unittest.TestCase):
    def test_every_positive_batch_size_is_enabled_by_default(self):
        from os import environ
        with patch.dict("os.environ", {}, clear=False):
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_BATCH4", None)
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_ANY", None)
            for num_reqs in (1, 2, 4, 8, 16):
                self.assertTrue(_native_metadata_batch_eligible(num_reqs))
            # An empty batch is never eligible: the kernel indexes request 0.
            self.assertFalse(_native_metadata_batch_eligible(0))

    def test_opt_out_restores_narrow_batch_policy(self):
        from os import environ
        with patch.dict("os.environ", {}, clear=False):
            environ["JITTOR_VLLM_NATIVE_METADATA_ANY"] = "0"
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_BATCH4", None)
            self.assertTrue(_native_metadata_batch_eligible(1))
            self.assertFalse(_native_metadata_batch_eligible(2))
            self.assertFalse(_native_metadata_batch_eligible(4))
            self.assertFalse(_native_metadata_batch_eligible(8))
            environ["JITTOR_VLLM_NATIVE_METADATA_BATCH4"] = "1"
            self.assertTrue(_native_metadata_batch_eligible(1))
            self.assertTrue(_native_metadata_batch_eligible(4))
            self.assertFalse(_native_metadata_batch_eligible(2))
            self.assertFalse(_native_metadata_batch_eligible(8))


def test_native_cuda_guard_rejects_acl_alias():
    fake = types.SimpleNamespace(
        flags=types.SimpleNamespace(use_cuda=1, use_acl=1),
        compiler=types.SimpleNamespace(has_cuda=0, has_acl=1),
    )
    assert not _native_cuda_active(fake)
    fake.compiler.has_cuda = 1
    assert not _native_cuda_active(fake)
    # Rebuild the namespace rather than writing `fake.flags.use_acl`: the
    # repository contract cannot tell a fake flags object from jt.flags and
    # would read the write as an unrestored global flag change.
    fake.flags = types.SimpleNamespace(use_cuda=1, use_acl=0)
    assert _native_cuda_active(fake)
    fake.compiler = None
    assert not _native_cuda_active(fake)


def test_direct_gather_is_eager_but_runner_pair_fuses(monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_FUSED_BLOCK_METADATA", "1")
    calls = types.SimpleNamespace(code=0, sync=0, gather=0, slots=0)

    class Var:
        def __init__(self, shape):
            self.shape = shape

        def __getitem__(self, _key):
            return self

    jt = types.ModuleType("jittor")
    jt.Var = Var
    jt.flags = types.SimpleNamespace(use_cuda=1)
    jt.compiler = types.SimpleNamespace(has_cuda=1, has_acl=0)

    reused_rows = []
    kernel_sources = []
    explicit_outputs = []

    def code(*, inputs, outputs, cuda_src, data):
        assert len(inputs) >= 5
        assert len(outputs) == 2
        assert "fused_block_metadata_native" in cuda_src
        calls.code += 1
        reused_rows.append(data["reuse_rows"])
        kernel_sources.append(cuda_src)

    def sync(outputs, blocking):
        assert len(outputs) == 2
        assert blocking is False
        calls.sync += 1

    jt.code = code
    jt.sync = sync
    real_jittor = sys.modules["jittor"]
    monkeypatch.setitem(sys.modules, "jittor", jt)

    class BlockTables:
        num_kv_cache_groups = 1
        cp_size = 1
        max_num_batched_tokens = 16
        kernel_block_sizes = (16,)

        def __init__(self):
            self.block_tables = [types.SimpleNamespace(gpu=Var((4, 32)))]
            self.num_blocks = types.SimpleNamespace(gpu=Var((4,)))
            self.input_block_tables = [Var((4, 32))]
            self.slot_mappings = Var((1, 16))

        def append_block_ids(self, *args, **kwargs):
            return None

        def apply_staged_writes(self):
            return None

        def gather_block_tables(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
            calls.gather += 1
            if out is not None:
                explicit_outputs.append((out, out_ptrs))
                return out
            return tuple(self.input_block_tables)

        def compute_slot_mappings(self, idx_mapping, query_start_loc,
                                  positions, num_tokens_padded, out=None):
            calls.slots += 1
            if out is not None:
                explicit_outputs.append(out)
                return out
            return self.slot_mappings

    module = types.SimpleNamespace(BlockTables=BlockTables, PAD_SLOT_ID=-1)

    class Runner:
        pcp_manager = None

        def __init__(self, table):
            self.block_tables = table

        def prepare_attn(self, idx, query, pos, num_reqs):
            gathered = self.block_tables.gather_block_tables(idx, num_reqs)
            slots = self.block_tables.compute_slot_mappings(
                idx, query, pos, num_reqs)
            return gathered, slots

    with tx.runtime_hook("fused-block-metadata-" + uuid.uuid4().hex) as hook:
        assert patch_block_table_metadata(module)
        assert patch_v2_model_runner_block_metadata_scope(
            types.SimpleNamespace(GPUModelRunner=Runner))
        table = BlockTables()
        idx4 = Var((4,))
        query = Var((5,))
        positions = Var((4,))

        # A standalone gather is observable before any slot call.
        table.gather_block_tables(idx4, 4)
        assert (calls.code, calls.gather) == (0, 1)
        table.compute_slot_mappings(idx4, query, positions, 4)
        assert (calls.code, calls.sync, calls.gather, calls.slots) == (0, 0, 1, 1)

        Runner(table).prepare_attn(idx4, query, positions, 4)
        assert (calls.code, calls.sync, calls.gather, calls.slots) == (1, 1, 1, 1)

        table.gather_block_tables(idx4, 8)
        table.compute_slot_mappings(idx4, query, positions, 4)
        assert (calls.code, calls.gather, calls.slots) == (1, 2, 2)

        idx2 = Var((2,))
        table.gather_block_tables(idx2, 2)
        table.compute_slot_mappings(idx2, query, positions, 2)
        assert (calls.code, calls.gather, calls.slots) == (1, 3, 3)

        # Eligibility must also reject padded mismatch layouts inside the runner
        # scope; with NATIVE_METADATA_ANY=0 the narrow policy also rejects n=2,
        # while default-on admits n=2 cleanly.
        Runner(table).prepare_attn(idx4, query, positions, 8)
        assert (calls.code, calls.gather, calls.slots) == (1, 4, 4)
        monkeypatch.setenv("JITTOR_VLLM_NATIVE_METADATA_ANY", "0")
        Runner(table).prepare_attn(idx2, query, positions, 2)
        assert (calls.code, calls.gather, calls.slots) == (1, 5, 5)
        monkeypatch.delenv("JITTOR_VLLM_NATIVE_METADATA_ANY", raising=False)
        Runner(table).prepare_attn(idx2, query, positions, 2)
        assert (calls.code, calls.gather, calls.slots) == (2, 5, 5)

        # Reusing the published rows must still arrange for slot-mapping
        # publication through the fused kernel on the next decode step.
        from jittor_vllm import step_trim
        import numpy as np

        class CachedRunner(Runner):
            def prepare_attn(self, input_batch):
                return super().prepare_attn(input_batch.idx_mapping, query, positions, 4)

        assert step_trim.patch_block_tables(module)
        assert step_trim.patch_model_runner_gather_context(
            types.SimpleNamespace(GPUModelRunner=CachedRunner))
        cached_runner = CachedRunner(BlockTables())
        batch = types.SimpleNamespace(idx_mapping=idx4, idx_mapping_np=np.arange(4))
        start = (calls.code, calls.gather, calls.slots)
        cached_runner.prepare_attn(batch)
        cached_runner.prepare_attn(batch)
        assert (calls.code - start[0], calls.gather - start[1], calls.slots - start[2]) == (2, 0, 0)
        assert reused_rows[-2:] == [False, True]

        monkeypatch.setenv("JITTOR_VLLM_NATIVE_METADATA_ANY", "1")
        Runner(table).prepare_attn(Var((8,)), Var((9,)), Var((8,)), 8)
        assert len(kernel_sources) == 5
        assert len(set(kernel_sources)) == 1

        external_tables = (Var((4, 32)),)
        external_ptrs = Var((1,))
        external_slots = Var((1, 16))
        assert table.gather_block_tables(idx4, 4, external_tables, external_ptrs) is external_tables
        assert table.compute_slot_mappings(idx4, query, positions, 4, external_slots) is external_slots
        assert explicit_outputs == [(external_tables, external_ptrs), external_slots]
        assert len(kernel_sources) == 5

        jt.kernels = types.SimpleNamespace()
        table.num_kv_cache_groups = 2
        start = (calls.code, calls.gather, calls.slots)
        Runner(table).prepare_attn(idx4, query, positions, 4)
        assert (calls.code - start[0], calls.gather - start[1], calls.slots - start[2]) == (0, 1, 1)

    # Rollback clears Framework resolution caches and needs the real module.
    monkeypatch.setitem(sys.modules, "jittor", real_jittor)
    hook.rollback()


def test_zero_kv_slots_delegate_without_reading_single_group_operands(monkeypatch):
    """Pooling has no table zero, both in warmup and the runner pair."""
    from jittor_vllm import buffers
    monkeypatch.setenv('JITTOR_VLLM_FUSED_BLOCK_METADATA', '1')
    calls = []
    class Var:
        shape = (2,)
    jt = types.ModuleType('jittor')
    jt.Var = Var
    real_jittor = sys.modules['jittor']
    monkeypatch.setitem(sys.modules, 'jittor', jt)
    monkeypatch.setattr(buffers, '_native_cuda_active', lambda _: True)
    monkeypatch.setattr(buffers, '_acl_active', lambda _: False)
    monkeypatch.setattr(buffers, '_flush_pending_combine', lambda idx: calls.append(('flush', idx)))
    result = object()
    class BlockTables:
        num_kv_cache_groups = 0
        cp_size = 1
        input_block_tables = []
        @property
        def block_tables(self):
            raise AssertionError('No single-group operands exist for pooling')
        def gather_block_tables(self, idx, padded):
            calls.append(('gather', idx, padded)); return ()
        def compute_slot_mappings(self, idx, starts, positions, padded):
            calls.append(('slots', idx, starts, positions, padded)); return result
    class Runner:
        pcp_manager = None
        def __init__(self, table): self.block_tables = table
        def prepare_attn(self, idx, starts, positions, padded):
            gathered = self.block_tables.gather_block_tables(idx, 2)
            slots = self.block_tables.compute_slot_mappings(idx, starts, positions, padded)
            return gathered, slots
    original_slots = BlockTables.compute_slot_mappings
    module = types.SimpleNamespace(BlockTables=BlockTables)
    with tx.runtime_hook('pooling-empty-kv-' + uuid.uuid4().hex) as hook:
        assert patch_block_table_metadata(module)
        assert patch_v2_model_runner_block_metadata_scope(types.SimpleNamespace(GPUModelRunner=Runner))
        table = BlockTables(); idx = Var(); starts = object(); positions = object()
        for padded in (0, 3, 8):
            assert table.compute_slot_mappings(idx, starts, positions, padded) is result
            assert calls[-2:] == [('flush', idx), ('slots', idx, starts, positions, padded)]
            assert Runner(table).prepare_attn(idx, starts, positions, padded) == ((), result)
            assert calls[-3:] == [('gather', idx, 2), ('flush', idx), ('slots', idx, starts, positions, padded)]
    monkeypatch.setitem(sys.modules, 'jittor', real_jittor)
    hook.rollback()
    assert BlockTables.compute_slot_mappings is original_slots

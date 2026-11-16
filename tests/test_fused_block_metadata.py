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
    def test_batch_four_is_opt_in(self):
        with patch.dict("os.environ", {}, clear=False):
            from os import environ
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_BATCH4", None)
            self.assertTrue(_native_metadata_batch_eligible(1))
            self.assertFalse(_native_metadata_batch_eligible(4))
            environ["JITTOR_VLLM_NATIVE_METADATA_BATCH4"] = "1"
            self.assertTrue(_native_metadata_batch_eligible(1))
            self.assertTrue(_native_metadata_batch_eligible(4))
            self.assertFalse(_native_metadata_batch_eligible(2))
            self.assertFalse(_native_metadata_batch_eligible(8))

    def test_every_batch_size_is_opt_in_through_one_switch(self):
        from os import environ
        with patch.dict("os.environ", {}, clear=False):
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_BATCH4", None)
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_ANY", None)
            self.assertFalse(_native_metadata_batch_eligible(8))
            environ["JITTOR_VLLM_NATIVE_METADATA_ANY"] = "1"
            for num_reqs in (1, 2, 4, 8, 16):
                self.assertTrue(_native_metadata_batch_eligible(num_reqs))
            # An empty batch is never eligible: the kernel indexes request 0.
            self.assertFalse(_native_metadata_batch_eligible(0))
            environ.pop("JITTOR_VLLM_NATIVE_METADATA_ANY")
            self.assertTrue(_native_metadata_batch_eligible(1))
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

    def code(*, inputs, outputs, cuda_src):
        assert len(inputs) >= 5
        assert len(outputs) == 2
        assert "fused_block_metadata_native" in cuda_src
        calls.code += 1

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

        def gather_block_tables(self, idx_mapping, num_reqs_padded):
            calls.gather += 1
            return tuple(self.input_block_tables)

        def compute_slot_mappings(self, idx_mapping, query_start_loc,
                                  positions, num_tokens_padded):
            calls.slots += 1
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

        # Eligibility must also reject these layouts inside the runner scope;
        # direct calls above alone cannot exercise the scoped fusion guard.
        Runner(table).prepare_attn(idx4, query, positions, 8)
        assert (calls.code, calls.gather, calls.slots) == (1, 4, 4)
        Runner(table).prepare_attn(idx2, query, positions, 2)
        assert (calls.code, calls.gather, calls.slots) == (1, 5, 5)
    # Rollback clears Framework resolution caches and needs the real module.
    monkeypatch.setitem(sys.modules, "jittor", real_jittor)
    hook.rollback()

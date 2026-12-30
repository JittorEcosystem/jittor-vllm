"""Paired multi-group metadata on real CUDA allocations."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("groups,index_dtype", [(2, "int32"), (4, "int64")])
def test_grouped_block_metadata_matches_the_upstream_pair(monkeypatch, groups, index_dtype):
    jt = pytest.importorskip("jittor")
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    if not hasattr(torch, "_torch_compat_install_context") or not torch.cuda.is_available():
        pytest.skip("requires Jittor Torch compatibility and CUDA")

    from jittor.compat.transaction import runtime_hook
    from jittor_vllm import buffers, step_trim
    from vllm.v1.worker.gpu import block_table, buffer_utils

    monkeypatch.setenv("JITTOR_VLLM_FUSED_BLOCK_METADATA", "1")
    monkeypatch.setenv("JITTOR_VLLM_NATIVE_METADATA_ANY", "1")
    cls = block_table.BlockTables
    upstream_gather, upstream_slots = cls.gather_block_tables, cls.compute_slot_mappings

    class Runner:
        pcp_manager = None

        def prepare_attn(self, batch):
            self.block_tables.gather_block_tables(batch.idx_mapping, 4)
            self.block_tables.compute_slot_mappings(batch.idx_mapping, batch.starts,
                                                    batch.positions, 8)

    with torch.no_grad(), jt.runtime.scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"), \
            runtime_hook("test-grouped-block-metadata") as hook:
        buffers.patch_buffer_pool(buffer_utils)
        sizes = [16, 32, 8, 64][:groups]
        table = cls(sizes, 8, 64, [4, 5, 6, 7][:groups], torch.device("cuda"), sizes,
                    slot_mapping_enabled=[i % 2 == 0 for i in range(groups)])
        for request in range(8):
            blocks = tuple([100 * group + request * 8 + i for i in range(3)]
                           for group in range(groups))
            table.append_block_ids(request, blocks, overwrite=True)
        table.apply_staged_writes()

        indices = np.array([6, 2, 5, 1], dtype=index_dtype)
        batch = SimpleNamespace(
            idx_mapping_np=indices, idx_mapping=torch.tensor(indices, device="cuda"),
            starts=torch.arange(0, 9, 2, dtype=torch.int32, device="cuda"),
        )

        def snapshot():
            destinations = (*table.input_block_tables, table.slot_mappings)
            return [value.cpu().numpy().copy() for value in destinations]

        def reset():
            for value in (*table.input_block_tables, table.slot_mappings):
                value.fill_(-30)
            jt.sync_all(True)

        def positions(step):
            return torch.arange(10 + step, 18 + step, dtype=torch.int64, device="cuda")

        reset()
        expected = []
        for iteration in range(2):
            upstream_gather(table, batch.idx_mapping, 4)
            upstream_slots(table, batch.idx_mapping, batch.starts, positions(iteration), 8)
            expected.append(snapshot())

        reset()
        buffers.patch_block_table_metadata(block_table)
        assert cls._jittor_fused_decode_metadata
        assert buffers.patch_v2_model_runner_block_metadata_scope(SimpleNamespace(GPUModelRunner=Runner))
        step_trim.patch_block_tables(block_table)
        assert cls._jittor_gather_cache
        assert step_trim.patch_model_runner_gather_context(SimpleNamespace(GPUModelRunner=Runner))
        runner = Runner()
        runner.block_tables = table
        reuse_rows = []
        original_code = jt.code

        def record(*args, **kwargs):
            src = kwargs.get("cuda_src", "")
            if "prepare_block_metadata" in src or "paged_block_metadata_kernel" in src:
                reuse_rows.append(kwargs["data"]["reuse_rows"])
            return original_code(*args, **kwargs)

        with monkeypatch.context() as spy:
            spy.setattr(jt, "code", record)
            before = jt.core.backend_fallback_count()
            graphs = jt.core.graph_launch_count()
            for iteration, expected_result in enumerate(expected):
                batch.positions = positions(iteration)
                runner.prepare_attn(batch)
                for observed, reference in zip(snapshot(), expected_result, strict=True):
                    np.testing.assert_array_equal(observed, reference)
            spy.setattr(torch.compiler, "is_compiling", lambda: True)
            runner.prepare_attn(batch)
            for observed, reference in zip(snapshot(), expected[-1], strict=True):
                np.testing.assert_array_equal(observed, reference)
            assert jt.core.backend_fallback_count() == before
            assert jt.core.graph_launch_count() == graphs
        assert reuse_rows == [0, 1]
        hook.rollback()

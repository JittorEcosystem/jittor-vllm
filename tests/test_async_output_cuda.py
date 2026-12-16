"""Real CUDA fetches retain independent, owned output snapshots."""
import gc

import jittor as jt
import numpy as np
import pytest

from jittor_vllm.async_output import _QueuedHostCopies, _HostArray


@pytest.mark.parametrize('batch', [1, 8, 32])
@pytest.mark.parametrize('dtype', ['int32', 'int64'])
def test_queued_output_snapshots_survive_staging_reuse(batch, dtype):
    if not jt.has_cuda:
        pytest.skip('real CUDA device required')
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        expected = np.arange(batch * 3, dtype=dtype).reshape(batch, 3)
        counts_expected = np.arange(batch, dtype='int32') % 3 + 1
        ids = jt.array(expected)
        counts = jt.array(counts_expected)
        jt.sync([ids, counts], True)
        assert ids.location() == counts.location() == 'device'
        copies = _QueuedHostCopies(ids, counts)
        ids_host, counts_host = _HostArray(copies, 0), _HostArray(copies, 1)
        jt.sync_all(False)
        copies.synchronize()
        del ids, counts
        gc.collect()
        for value in range(8):
            jt.full([batch, 3], value, dtype=dtype).sync(True)
        assert copies.query()
        assert ids_host.tolist() == expected.tolist()
        assert counts_host.tolist() == counts_expected.tolist()

"""CUDA Graph executables must be released before TP communicator teardown."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from jittor.compat import transaction as tx
from jittor_vllm.buffers import patch_v2_model_runner_graph_teardown


class GraphTeardownTests(unittest.TestCase):
    def test_release_before_original_shutdown_and_only_once_per_graph(self):
        events = []

        class Graph:
            def reset(self):
                events.append('reset')

        class Runner:
            def __init__(self):
                graph = Graph()
                self.cudagraph_manager = SimpleNamespace(
                    graphs={1: graph, 4: graph},
                    _jittor_capture_keepalive={1: object()})

            def shutdown(self):
                events.append('original')

        fake_jt = ModuleType('jittor')
        fake_jt.sync_all = lambda wait: events.append(('sync', wait))
        with tx.runtime_hook('graph-teardown-' + uuid.uuid4().hex) as hook:
            self.assertTrue(patch_v2_model_runner_graph_teardown(
                SimpleNamespace(GPUModelRunner=Runner)))
            self.assertFalse(patch_v2_model_runner_graph_teardown(
                SimpleNamespace(GPUModelRunner=Runner)))
            runner = Runner()
            with patch.dict(sys.modules, {'jittor': fake_jt}):
                runner.shutdown()
                runner.shutdown()
            self.assertEqual(events,
                             [('sync', True), 'reset', 'original', 'original'])
            self.assertEqual(runner.cudagraph_manager.graphs, {})
            self.assertEqual(runner.cudagraph_manager._jittor_capture_keepalive,
                             {})
        hook.rollback()

    def test_each_distinct_shape_graph_is_reset_before_shutdown(self):
        events = []

        class Graph:
            def __init__(self, shape):
                self.shape = shape

            def reset(self):
                events.append(('reset', self.shape))

        class Runner:
            def __init__(self):
                self.cudagraph_manager = SimpleNamespace(
                    graphs={1: Graph(1), 4: Graph(4)},
                    _jittor_capture_keepalive={1: object(), 4: object()})

            def shutdown(self):
                events.append('original')

        fake_jt = ModuleType('jittor')
        fake_jt.sync_all = lambda wait: events.append(('sync', wait))
        with tx.runtime_hook('graph-teardown-' + uuid.uuid4().hex) as hook:
            self.assertTrue(patch_v2_model_runner_graph_teardown(
                SimpleNamespace(GPUModelRunner=Runner)))
            runner = Runner()
            with patch.dict(sys.modules, {'jittor': fake_jt}):
                runner.shutdown()
            self.assertEqual(events, [('sync', True), ('reset', 1),
                                      ('reset', 4), 'original'])
            self.assertEqual(runner.cudagraph_manager.graphs, {})
            self.assertEqual(runner.cudagraph_manager._jittor_capture_keepalive,
                             {})
        hook.rollback()


    def test_shutdown_releases_replay_captures_and_mirrors(self):
        import jittor_vllm.triton_attn as ta

        events = []

        class FakeCapture:
            def __init__(self, tag):
                self.tag = tag

            def invalidate(self):
                events.append(('invalidate', self.tag))

        class FakeCache(ta.jt.Var):
            def __init__(self):
                pass

        cache = FakeCache()
        mirror = object()
        entry = [cache, mirror, False, False]
        ta._MIRRORS[id(cache)] = entry
        ta._LAST_MIRROR[0] = (mirror, entry)
        # Mirror deferred updates store the mirror in _PENDING[0][0], not the raw cache.
        ta._PENDING[0] = [mirror, object(), object(), object(), mirror]

        replay_model = ta._ReplayModel(object(), prefill_scope=True)
        dec_cap = FakeCapture('decode')
        pre_cap = FakeCapture('prefill')
        object.__setattr__(replay_model, '_replays', {'k': dec_cap})
        object.__setattr__(replay_model, '_prefill_steps', {'p': pre_cap})
        object.__setattr__(replay_model, '_prefill_cache_owners', {'p': (cache,)})
        object.__setattr__(replay_model, '_captured_arities', {id(dec_cap): -1, id(pre_cap): -1})

        class Runner:
            def __init__(self):
                self.model = replay_model
                self.kv_caches = [cache]

            def shutdown(self):
                events.append('original')

        try:
            with tx.runtime_hook('graph-teardown-replay-' + uuid.uuid4().hex) as hook:
                self.assertTrue(patch_v2_model_runner_graph_teardown(
                    SimpleNamespace(GPUModelRunner=Runner)))
                runner = Runner()
                with patch.object(ta.jt, 'sync_all',
                                  side_effect=lambda wait: events.append(('sync', wait)),
                                  create=True):
                    runner.shutdown()
            hook.rollback()
            self.assertEqual(
                events,
                [('sync', True), ('invalidate', 'decode'), ('invalidate', 'prefill'), 'original'],
            )
            self.assertEqual(replay_model._replays, {})
            self.assertEqual(replay_model._prefill_steps, {})
            self.assertEqual(replay_model._prefill_cache_owners, {})
            self.assertEqual(replay_model._captured_arities, {})
            self.assertNotIn(id(cache), ta._MIRRORS)
            self.assertIsNone(ta._LAST_MIRROR[0])
            self.assertIsNone(ta._PENDING[0])
        finally:
            ta._MIRRORS.pop(id(cache), None)
            if ta._LAST_MIRROR[0] is not None and ta._LAST_MIRROR[0][1] is entry:
                ta._LAST_MIRROR[0] = None
            if ta._PENDING[0] is not None and ta._PENDING[0][0] is cache:
                ta._PENDING[0] = None

if __name__ == '__main__':
    unittest.main()

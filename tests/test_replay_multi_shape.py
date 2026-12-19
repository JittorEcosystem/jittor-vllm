"""A decode replay is captured per batch size and reused afterwards."""

import os
import unittest
from unittest.mock import patch
import uuid

import jittor as jt

from jittor.compat import transaction as tx
import jittor_vllm.triton_attn as ta


class _Replay:
    def __init__(self, captures):
        self.captures = captures
        self.stats = {'captured': 1, 'replayed': 0}
        self._graph_refused = None
        self.shapes = []

    def __call__(self, ids, positions, *values):
        self.shapes.append(int(ids.numel()))
        self.stats['replayed'] += 1
        return jt.zeros((int(ids.numel()), 4))

    def invalidate(self):
        self.invalidated = True


class ReplayMultiShapeTests(unittest.TestCase):
    def _run(self, shapes):
        captures = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        class Metadata:
            pass

        metadata = Metadata()
        values = tuple(jt.zeros((8,)) for _ in range(4))

        class Model:
            def __call__(self, *args, **kwargs):
                raise AssertionError('the eager model must not run')

        model = ta._ReplayModel(Model())
        results = []
        env = {'JITTOR_VLLM_DECODE_REPLAY': '1',
               'JITTOR_VLLM_REPLAY_SKIP': '1',
               'JITTOR_VLLM_REPLAY_MULTI': '1',
               # This case is about the per-size cache itself; the smaller
               # batch is on the eager path by default (see the gate tests).
               'JITTOR_VLLM_REPLAY_SMALLER_SHAPES': '1'}
        with tx.runtime_hook('replay-multi-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env), \
                    patch.object(ta, '_decode_metadata_now',
                                 return_value=metadata), \
                    patch.object(ta, '_metadata_tensors',
                                 return_value=values), \
                    patch.object(ta, 'jt') as fake_jt:
                fake_jt.capture_step = fake_capture_step
                fake_jt.zeros = jt.zeros
                for shape in shapes:
                    results.append(model(
                        input_ids=jt.array([2] * shape),
                        positions=jt.array(list(range(shape))),
                        inputs_embeds=None))
            self.assertEqual(len(captures), 2)
            self.assertEqual(captures[0].shapes, [8, 8])
            self.assertEqual(captures[1].shapes, [7])
        hook.rollback()
        return results

    def test_one_capture_per_batch_size_and_reuse(self):
        self._run([8, 8, 7])


class StatefulCaptureApiTests(unittest.TestCase):
    def test_kv_writes_use_the_public_step_capture_api(self):
        model = ta._ReplayModel(object())
        metadata = object()
        with patch.object(ta.jt, 'capture_step') as capture, \
                patch.object(ta.jt, 'graph_replay') as stateless, \
                patch.dict(os.environ, {'JITTOR_VLLM_REPLAY_NO_DEVICE_GRAPH': '0'}):
            result = model._capture(metadata)
        self.assertIs(result, capture.return_value)
        capture.assert_called_once_with(model._step, record=True)
        stateless.assert_not_called()
        self.assertIsNone(model._template)

    def test_no_device_graph_uses_the_public_record_option(self):
        model = ta._ReplayModel(object())
        with patch.object(ta.jt, 'capture_step') as capture, \
                patch.dict(os.environ, {'JITTOR_VLLM_REPLAY_NO_DEVICE_GRAPH': '1'}):
            model._capture(object())
        capture.assert_called_once_with(model._step, record=False)

    def test_a_capture_error_is_not_retried_as_a_stateless_graph(self):
        model = ta._ReplayModel(object())
        with patch.object(ta.jt, 'capture_step', side_effect=TypeError('native capture error')) as capture, \
                patch.object(ta.jt, 'graph_replay') as stateless:
            with self.assertRaisesRegex(TypeError, 'native capture error'):
                model._capture(object())
        self.assertEqual(capture.call_count, 1)
        stateless.assert_not_called()


class InitialShapeGateTests(unittest.TestCase):
    def _run(self, shapes):
        captures = []
        eager = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        class Metadata:
            pass

        metadata = Metadata()
        values = tuple(jt.zeros((8,)) for _ in range(4))

        class Model:
            def __call__(self, *args, **kwargs):
                eager.append(int(kwargs["input_ids"].numel()))
                return jt.zeros((int(kwargs["input_ids"].numel()), 4))

        model = ta._ReplayModel(Model())
        env = {'JITTOR_VLLM_REPLAY_SKIP': '1',
               'JITTOR_VLLM_REPLAY_SMALLER_SHAPES': '0'}
        with tx.runtime_hook('replay-gate-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env), \
                    patch.object(ta, '_decode_metadata_now',
                                 return_value=metadata), \
                    patch.object(ta, '_metadata_tensors',
                                 return_value=values), \
                    patch.object(ta, 'jt') as fake_jt:
                fake_jt.capture_step = fake_capture_step
                for shape in shapes:
                    model(input_ids=jt.array([2] * shape),
                          positions=jt.array(list(range(shape))),
                          inputs_embeds=None)
            self.assertEqual(len(captures), 1)
            self.assertEqual(captures[0].shapes, [8, 8])
        hook.rollback()
        return eager

    def test_smaller_batch_opt_out_keeps_the_eager_path(self):
        eager = self._run([8, 8, 7])
        self.assertEqual(eager, [7])

    def test_default_replays_smaller_batches_without_env_vars(self):
        captures = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        class Metadata:
            pass
        metadata = Metadata()
        values = tuple(jt.zeros((8,)) for _ in range(4))

        class Model:
            def __call__(self, *args, **kwargs):
                return jt.zeros((int(kwargs["input_ids"].numel()), 4))

        model = ta._ReplayModel(Model())
        env = {'JITTOR_VLLM_REPLAY_SKIP': '1'}
        with tx.runtime_hook('replay-gate-default-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env, clear=False), \
                    patch.object(ta, '_decode_metadata_now',
                                 return_value=metadata), \
                    patch.object(ta, '_metadata_tensors',
                                 return_value=values), \
                    patch.object(ta, 'jt') as fake_jt:
                for key in ('JITTOR_VLLM_DECODE_REPLAY', 'JITTOR_VLLM_REPLAY_MULTI',
                            'JITTOR_VLLM_REPLAY_SMALLER_SHAPES'):
                    os.environ.pop(key, None)
                fake_jt.capture_step = fake_capture_step
                for shape in (8, 7):
                    model(input_ids=jt.array([2] * shape),
                          positions=jt.array(list(range(shape))),
                          inputs_embeds=None)
            self.assertEqual(len(captures), 2)
        hook.rollback()


class MirrorRefreshTests(unittest.TestCase):
    def test_refresh_keeps_the_mirror_var_when_it_can(self):
        cache = jt.zeros((2, 4))
        mirror = jt.ones((2, 4))
        entry = [cache, mirror, True, False]
        ta._MIRRORS[id(cache)] = entry
        try:
            with patch.dict(os.environ,
                            {'JITTOR_VLLM_MIRROR_INPLACE': '1'}):
                ready = ta._mirror_ready(cache)
            self.assertIs(ready, mirror)
            self.assertIs(entry[1], mirror)
            self.assertFalse(entry[2])
            self.assertTrue(bool((ready == cache + 0).all()))
        finally:
            ta._MIRRORS.pop(id(cache), None)

    def test_the_opt_out_still_rebuilds_the_mirror(self):
        cache = jt.zeros((2, 4))
        mirror = jt.ones((2, 4))
        entry = [cache, mirror, True, False]
        ta._MIRRORS[id(cache)] = entry
        try:
            with patch.dict(os.environ,
                            {'JITTOR_VLLM_MIRROR_INPLACE': '0'}):
                ready = ta._mirror_ready(cache)
            self.assertIsNot(ready, mirror)
            self.assertTrue(bool((ready == cache + 0).all()))
        finally:
            ta._MIRRORS.pop(id(cache), None)



class DecodeMetadataShapeGuardTests(unittest.TestCase):
    @staticmethod
    def _make_meta(num_actual_tokens, num_seqs, max_blocks=4):
        import types
        return types.SimpleNamespace(
            max_query_len=1,
            max_seq_len=8,
            num_actual_tokens=num_actual_tokens,
            seq_lens=jt.zeros((num_seqs,), dtype='int32'),
            block_table=jt.zeros((num_seqs, max_blocks), dtype='int32'),
            slot_mapping=jt.zeros((num_seqs,), dtype='int32'),
            query_start_loc=jt.zeros((num_seqs + 1,), dtype='int32'),
            use_cascade=False,
            common_prefix_len=0,
            causal=True,
        )

    def test_padded_decode_metadata_bypasses_replay(self):
        captures = []
        eager_seen = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        meta_holder = [None]

        class Model:
            def __call__(self, *args, **kwargs):
                m = meta_holder[0]['layer0']
                eager_seen.append((int(kwargs['input_ids'].numel()), int(m.num_actual_tokens)))
                return jt.zeros((int(kwargs['input_ids'].numel()), 4))

        model = ta._ReplayModel(Model())
        env = {'JITTOR_VLLM_REPLAY_SKIP': '1'}
        with tx.runtime_hook('replay-padded-guard-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env, clear=False),                     patch.object(ta, '_decode_metadata_now',
                                 side_effect=lambda: meta_holder[0]),                     patch.object(ta, 'jt') as fake_jt:
                for key in ('JITTOR_VLLM_DECODE_REPLAY', 'JITTOR_VLLM_REPLAY_MULTI',
                            'JITTOR_VLLM_REPLAY_SMALLER_SHAPES',
                            'JITTOR_VLLM_JITTOR_DECODE_ATTENTION'):
                    os.environ.pop(key, None)
                fake_jt.capture_step = fake_capture_step
                fake_jt.Var = jt.Var
                # Unpadded batch=4 enters replay.
                meta_holder[0] = {'layer0': self._make_meta(4, 4)}
                model(input_ids=jt.array([2, 3, 4, 5]),
                      positions=jt.array([0, 1, 2, 3]), inputs_embeds=None)
                self.assertEqual(len(captures), 1)
                self.assertEqual(eager_seen, [])
                # Padded ids=4 with num_actual_tokens=2 (both seq_lens=2 and seq_lens=4) bypasses replay.
                meta_holder[0] = {'layer0': self._make_meta(2, 2)}
                model(input_ids=jt.array([2, 3, 0, 0]),
                      positions=jt.array([0, 1, 0, 0]), inputs_embeds=None)
                meta_holder[0] = {'layer0': self._make_meta(2, 4)}
                model(input_ids=jt.array([2, 3, 0, 0]),
                      positions=jt.array([0, 1, 0, 0]), inputs_embeds=None)
                self.assertEqual(len(captures), 1)
                self.assertEqual(eager_seen, [(4, 2), (4, 2)])
        hook.rollback()

    def test_single_shape_mode_batch_change_uses_eager_live_metadata(self):
        captures = []
        eager_seen = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        meta_holder = [None]

        class Model:
            def __call__(self, *args, **kwargs):
                m = meta_holder[0]['layer0']
                eager_seen.append((int(kwargs['input_ids'].numel()), int(m.num_actual_tokens)))
                return jt.zeros((int(kwargs['input_ids'].numel()), 4))

        model = ta._ReplayModel(Model())
        env = {'JITTOR_VLLM_REPLAY_SKIP': '1', 'JITTOR_VLLM_REPLAY_MULTI': '0'}
        with tx.runtime_hook('replay-single-change-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env, clear=False),                     patch.object(ta, '_decode_metadata_now',
                                 side_effect=lambda: meta_holder[0]),                     patch.object(ta, 'jt') as fake_jt:
                os.environ.pop('JITTOR_VLLM_REPLAY_SMALLER_SHAPES', None)
                fake_jt.capture_step = fake_capture_step
                fake_jt.Var = jt.Var
                for batch in (4, 4, 2, 6):
                    meta_holder[0] = {'layer0': self._make_meta(batch, batch)}
                    model(input_ids=jt.array([2 + i for i in range(batch)]),
                          positions=jt.array(list(range(batch))), inputs_embeds=None)
                self.assertEqual(len(captures), 1)
                self.assertEqual(captures[0].shapes, [4, 4])
                self.assertEqual(eager_seen, [(2, 2), (6, 6)])
        hook.rollback()

    def test_decode_attention_opt_out_declines_decode_replay(self):
        captures = []
        eager_seen = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        meta = {'layer0': self._make_meta(4, 4)}

        class Model:
            def __call__(self, *args, **kwargs):
                eager_seen.append(int(kwargs['input_ids'].numel()))
                return jt.zeros((int(kwargs['input_ids'].numel()), 4))

        model = ta._ReplayModel(Model())
        env = {'JITTOR_VLLM_REPLAY_SKIP': '1', 'JITTOR_VLLM_JITTOR_DECODE_ATTENTION': '0'}
        with tx.runtime_hook('replay-attn-optout-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env, clear=False),                     patch.object(ta, '_decode_metadata_now', return_value=meta),                     patch.object(ta, 'jt') as fake_jt:
                fake_jt.capture_step = fake_capture_step
                fake_jt.Var = jt.Var
                model(input_ids=jt.array([2, 3, 4, 5]),
                      positions=jt.array([0, 1, 2, 3]), inputs_embeds=None)
                self.assertEqual(captures, [])
                self.assertEqual(eager_seen, [4])
        hook.rollback()

    def test_decode_capture_restores_template_on_success_and_error(self):
        captures = []

        def fake_capture_step(fn, **kwargs):
            replay = _Replay(captures)
            captures.append(replay)
            return replay

        sentinel = object()
        meta = {'layer0': self._make_meta(4, 4)}
        model = ta._ReplayModel(lambda *a, **k: jt.zeros((4, 4)))
        model._template = sentinel
        env = {'JITTOR_VLLM_REPLAY_SKIP': '1'}
        with tx.runtime_hook('replay-tpl-restore-' + uuid.uuid4().hex) as hook:
            with patch.dict(os.environ, env, clear=False), \
                    patch.object(ta, '_decode_metadata_now', return_value=meta), \
                    patch.object(ta, 'jt') as fake_jt:
                fake_jt.capture_step = fake_capture_step
                fake_jt.Var = jt.Var
                model(input_ids=jt.array([2, 3, 4, 5]),
                      positions=jt.array([0, 1, 2, 3]), inputs_embeds=None)
                self.assertIs(model._template, sentinel)

                def boom(*args, **kwargs):
                    raise RuntimeError('capture boom')

                with patch.object(_Replay, '__call__', side_effect=boom):
                    with self.assertRaisesRegex(RuntimeError, 'capture boom'):
                        model(input_ids=jt.array([2, 3, 4, 5]),
                              positions=jt.array([0, 1, 2, 3]), inputs_embeds=None)
                self.assertIs(model._template, sentinel)
        hook.rollback()

if __name__ == '__main__':
    unittest.main()

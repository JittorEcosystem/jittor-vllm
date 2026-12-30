"""Host-only prefill routing and ownership; tensor math is tested on CUDA."""
from types import SimpleNamespace
from types import ModuleType
from unittest.mock import patch
import os
import uuid
import sys

import pytest
import jittor as jt
from jittor.compat import transaction as tx
import jittor_vllm.triton_attn as ta


class Tensor(jt.Var):
    def __init__(self, shape, dtype='float32', device='cuda'):
        self.shape, self.dtype = shape, dtype
        self.ndim = len(shape)
        self.device = SimpleNamespace(type=device)

    def numel(self):
        result = 1
        for size in self.shape:
            result *= size
        return result


class Replay:
    def __init__(self):
        self.calls = []
        self.invalidated = False

    def __call__(self, *values):
        self.calls.append(values)
        return self

    def invalidate(self):
        self.invalidated = True


@pytest.fixture
def setup_prefill():
    cache = Tensor((73, 8, 16, 256))
    meta = SimpleNamespace(max_query_len=5, max_seq_len=5, num_actual_tokens=40,
        seq_lens=Tensor((8,)), block_table=Tensor((8, 16)),
        slot_mapping=Tensor((40,)), query_start_loc=Tensor((9,)))
    context = SimpleNamespace(attn_metadata={'layer': meta},
        no_compile_layers={'layer': SimpleNamespace(kv_cache=cache)})
    model = ta._ReplayModel(object(), prefill_scope=True)
    model._prefill_new_requests = True
    captures = []
    def capture(*args, **kwargs):
        replay = Replay()
        captures.append(replay)
        return replay
    package = ModuleType('vllm')
    package.__path__ = []
    forward = ModuleType('vllm.forward_context')
    forward.get_forward_context = lambda: context
    package.forward_context = forward
    with patch.dict(os.environ, {'JITTOR_VLLM_PREFILL_REPLAY': '1',
                                 'JITTOR_VLLM_JITTOR_PREFILL_ATTENTION': '1'}), \
         patch.dict(sys.modules, {'vllm': package, 'vllm.forward_context': forward}), \
         patch.object(ta.jt, 'capture_step', side_effect=capture, create=True):
        yield model, context, meta, cache, captures


def call(model):
    return model._prefill_call((), {'input_ids': Tensor((40,)), 'positions': Tensor((40,))})


def test_prefill_reuses_capture_with_live_metadata_and_restores_decode_template(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    previous = object()
    model._template = previous
    first = call(model)
    meta.slot_mapping = Tensor((40,))
    second = call(model)
    assert first is second and len(captures) == 1
    assert captures[0].calls[-1][4] is meta.slot_mapping
    assert model._template is previous


def test_prefill_marks_only_its_own_kv_mirror_dirty(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    unrelated = Tensor(cache.shape)
    owned, other = [cache, object(), False, False], [unrelated, object(), False, False]
    with patch.dict(ta._MIRRORS, {id(cache): owned, id(unrelated): other}, clear=True):
        call(model)
    assert owned[2] and not other[2]


def test_replacing_cache_storage_creates_a_new_capture_and_cache_is_bounded(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    for _ in range(10):
        context.no_compile_layers['layer'].kv_cache = Tensor(cache.shape)
        call(model)
    assert len(captures) == 10 and len(model._prefill_steps) == 8
    assert captures[0].invalidated and captures[1].invalidated


@pytest.mark.parametrize('condition', ['cached_requests', 'unsupported_scope', 'fp16',
                                       'cpu', 'prefix', 'long_query'])
def test_unvalidated_prefill_shapes_use_the_existing_model_path(setup_prefill, condition):
    model, context, meta, cache, captures = setup_prefill
    if condition == 'cached_requests': model._prefill_new_requests = False
    if condition == 'unsupported_scope': model._prefill_scope = False
    if condition == 'fp16': cache.dtype = 'float16'
    if condition == 'cpu': cache.device.type = 'cpu'
    if condition == 'prefix': meta.max_seq_len = 7
    if condition == 'long_query': meta.max_query_len = meta.max_seq_len = 4096
    assert call(model) is None and not captures


def test_bfloat16_prefill_accepts_capture(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    cache.dtype = "torch.bfloat16"
    assert call(model) is captures[0]


def test_scheduler_gate_rejects_mixed_new_and_existing_requests():
    class Runner:
        model = ta._ReplayModel(object(), prefill_scope=True)
        def execute_model(self, scheduled):
            return self.model._prefill_new_requests
    module = SimpleNamespace(GPUModelRunner=Runner)
    with tx.runtime_hook('prefill-policy-' + uuid.uuid4().hex) as hook:
        with patch.dict(os.environ, {'JITTOR_VLLM_DECODE_REPLAY': '1'}), \
             patch('importlib.import_module', return_value=module):
            assert ta._install_decode_replay()
        runner = Runner()
        new = [SimpleNamespace(req_id='new')]
        assert runner.execute_model(SimpleNamespace(scheduled_new_reqs=new, num_scheduled_tokens={'new': 5}))
        assert not runner.execute_model(SimpleNamespace(scheduled_new_reqs=new, num_scheduled_tokens={'new': 5, 'old': 1}))
        assert not runner.execute_model(SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={'old': 1}))
    hook.rollback()


def test_prefill_replay_is_on_by_default_and_respects_opt_out(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('JITTOR_VLLM_PREFILL_REPLAY', None)
        os.environ.pop('JITTOR_VLLM_JITTOR_PREFILL_ATTENTION', None)
        assert call(model) is captures[0]
    with patch.dict(os.environ, {'JITTOR_VLLM_PREFILL_REPLAY': '0'}):
        assert call(model) is None
    with patch.dict(os.environ, {'JITTOR_VLLM_JITTOR_PREFILL_ATTENTION': '0'}):
        assert call(model) is None


def test_prefill_call_restores_state_if_mirror_flush_raises(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    previous = object()
    model._template = previous
    with patch.object(ta, '_flush_mirror_to_raw', side_effect=RuntimeError('flush failed')):
        with pytest.raises(RuntimeError, match='flush failed'):
            call(model)
    assert model._template is previous
    assert not ta._PURE_NEW_PREFILL_STEP


@pytest.mark.parametrize("transition", ["new", "mixed", "resume", "continuation"])
def test_keep_replay_does_not_transfer_context_between_requests(transition):
    class Runner:
        model = ta._ReplayModel(object())
        def execute_model(self, scheduled):
            return len(self.model._replays)

    module = SimpleNamespace(GPUModelRunner=Runner)
    runner = Runner()
    old = SimpleNamespace(invalidate=lambda: invalidations.append(True))
    invalidations = []
    runner.model._replays[(1,)] = old
    runner.model._captured_arities[id(old)] = 1
    new = [SimpleNamespace(req_id='new')] if transition in ('new', 'mixed') else []
    scheduled = SimpleNamespace(
        scheduled_new_reqs=new,
        scheduled_cached_reqs=SimpleNamespace(
            resumed_req_ids={'prior'} if transition == 'resume' else set()),
        num_scheduled_tokens={'new': 3, 'prior': 1} if transition == 'mixed'
        else {'new': 3} if new else {'prior': 1})
    with tx.runtime_hook('decode-switch-' + uuid.uuid4().hex) as hook:
        with patch.dict(os.environ, {'JITTOR_VLLM_DECODE_REPLAY': '1',
                                     'JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH': '1'}), \
                patch('importlib.import_module', return_value=module):
            assert ta._install_decode_replay()
            size = runner.execute_model(scheduled)
            keep = transition == 'continuation'
            assert size == int(keep)
            assert invalidations == ([] if keep else [True])
            assert (id(old) in runner.model._captured_arities) == keep
    hook.rollback()


@pytest.mark.parametrize('change', ['identical', 'tokens', 'blocks', 'features'])
@pytest.mark.parametrize('v2', [False, True])
def test_keep_replay_reuses_only_proven_same_prompt_layout(change, v2):
    class Runner:
        model = ta._ReplayModel(object())
        def execute_model(self, scheduled):
            return len(self.model._replays)

    module = SimpleNamespace(GPUModelRunner=Runner)
    runner = Runner()
    req = SimpleNamespace(req_id='a', prompt_token_ids=[11, 12], block_ids=([5],),
                          mm_features=[], lora_request=None, num_computed_tokens=0)
    def run():
        if v2:
            req.prefill_token_ids = req.prompt_token_ids.copy()
        return runner.execute_model(SimpleNamespace(
            scheduled_new_reqs=[req], num_scheduled_tokens={req.req_id: 2}))
    with tx.runtime_hook('decode-prompt-' + uuid.uuid4().hex) as hook:
        with patch.dict(os.environ, {'JITTOR_VLLM_DECODE_REPLAY': '1',
                                     'JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH': '1'}), \
                patch('importlib.import_module', return_value=module):
            assert ta._install_decode_replay()
            assert run() == 0
            runner.model._replays[(1,)] = SimpleNamespace(invalidate=lambda: None)
            req.req_id = 'b'
            if change == 'tokens': req.prompt_token_ids[1] = 13
            if change == 'blocks': req.block_ids[0][0] = 8
            if change == 'features': req.mm_features = [object()]
            assert run() == int(change == 'identical')
    hook.rollback()


@pytest.mark.parametrize('prefill', [[11], [11, 13], [11, 12, 13]])
def test_decode_replay_refuses_partial_changed_or_extended_v2_prefill(prefill):
    req = SimpleNamespace(prompt_token_ids=[11, 12], block_ids=([5],),
                          prefill_token_ids=prefill, num_computed_tokens=0)
    assert ta._prompt_layout([req]) is None


def test_decode_replay_refuses_mixed_token_mask_even_for_matching_v2_history():
    req = SimpleNamespace(prompt_token_ids=[11, 12], block_ids=([5],),
                          prefill_token_ids=[11, 12], num_computed_tokens=0,
                          prompt_is_token_ids=[True, False])
    assert ta._prompt_layout([req]) is None

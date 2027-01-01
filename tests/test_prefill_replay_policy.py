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


@pytest.mark.parametrize('query_len', [129, 293, 451, 478, 2048])
def test_fp32_prefill_above_native_limit_declines_capture(setup_prefill, query_len):
    model, context, meta, cache, captures = setup_prefill
    cache.dtype = 'float32'
    meta.max_query_len = meta.max_seq_len = query_len
    meta.num_actual_tokens = query_len
    meta.seq_lens = Tensor((1,))
    meta.block_table = Tensor((1, 32))
    meta.slot_mapping = Tensor((query_len,))
    meta.query_start_loc = Tensor((2,))
    out = model._prefill_call(
        (), {'input_ids': Tensor((query_len,)), 'positions': Tensor((query_len,))}
    )
    assert out is None and not captures


def test_bfloat16_uniform_long_prefill_still_accepts_capture(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    cache.dtype = 'torch.bfloat16'
    meta.max_query_len = meta.max_seq_len = 293
    meta.num_actual_tokens = 293
    meta.seq_lens = Tensor((1,))
    meta.block_table = Tensor((1, 32))
    meta.slot_mapping = Tensor((293,))
    meta.query_start_loc = Tensor((2,))
    with patch.dict(os.environ, {
        'JITTOR_VLLM_CUDNN_PREFILL_ATTENTION': '1',
        'VLLM_BATCH_INVARIANT': '0',
    }):
        out = model._prefill_call(
            (), {'input_ids': Tensor((293,)), 'positions': Tensor((293,))}
        )
    assert out is captures[0]


def test_bfloat16_ragged_long_prefill_requires_varlen_support(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    cache.dtype = 'torch.bfloat16'
    meta.max_query_len = meta.max_seq_len = 293
    meta.num_actual_tokens = 400
    meta.seq_lens = Tensor((2,))
    meta.block_table = Tensor((2, 32))
    meta.slot_mapping = Tensor((400,))
    meta.query_start_loc = Tensor((3,))
    with patch.dict(os.environ, {'JITTOR_VLLM_CUDNN_VARLEN_PREFILL': '0'}):
        out = model._prefill_call(
            (), {'input_ids': Tensor((400,)), 'positions': Tensor((400,))}
        )
    assert out is None and not captures
    fake_nn = SimpleNamespace(varlen_scaled_dot_product_attention=lambda *a, **k: None)
    with patch.dict(os.environ, {
             'JITTOR_VLLM_CUDNN_PREFILL_ATTENTION': '1',
             'VLLM_BATCH_INVARIANT': '0',
             'JITTOR_VLLM_CUDNN_VARLEN_PREFILL': '1',
         }), \
         patch.object(ta.jt, 'nn', fake_nn, create=True):
        out = model._prefill_call(
            (), {'input_ids': Tensor((400,)), 'positions': Tensor((400,))}
        )
    assert out is captures[0]


@pytest.mark.parametrize('case_name', [
    'fp32_non_pow2_head_dim',
    'fp32_tokens_above_4096',
    'bf16_long_head_dim_not_mult8',
    'bf16_long_head_dim_below_32',
    'bad_gqa_head_ratio',
])
def test_prefill_replay_declines_shapes_unsupported_by_capturable_kernels(setup_prefill, case_name):
    model, context, meta, cache, captures = setup_prefill
    tokens = 40
    if case_name == 'fp32_non_pow2_head_dim':
        context.no_compile_layers['layer'].kv_cache = Tensor((73, 8, 16, 192), dtype='float32')
    elif case_name == 'fp32_tokens_above_4096':
        tokens = 4160
        meta.max_query_len = meta.max_seq_len = 65
        meta.num_actual_tokens = tokens
        meta.seq_lens = Tensor((64,))
        meta.block_table = Tensor((64, 8))
        meta.slot_mapping = Tensor((tokens,))
        meta.query_start_loc = Tensor((65,))
    elif case_name == 'bf16_long_head_dim_not_mult8':
        context.no_compile_layers['layer'].kv_cache = Tensor((73, 8, 16, 200), dtype='torch.bfloat16')
        tokens = 293
        meta.max_query_len = meta.max_seq_len = 293
        meta.num_actual_tokens = 293
        meta.seq_lens = Tensor((1,))
        meta.block_table = Tensor((1, 32))
        meta.slot_mapping = Tensor((293,))
        meta.query_start_loc = Tensor((2,))
    elif case_name == 'bf16_long_head_dim_below_32':
        context.no_compile_layers['layer'].kv_cache = Tensor((73, 8, 16, 32), dtype='torch.bfloat16')
        tokens = 293
        meta.max_query_len = meta.max_seq_len = 293
        meta.num_actual_tokens = 293
        meta.seq_lens = Tensor((1,))
        meta.block_table = Tensor((1, 32))
        meta.slot_mapping = Tensor((293,))
        meta.query_start_loc = Tensor((2,))
    elif case_name == 'bad_gqa_head_ratio':
        context.no_compile_layers['layer'].impl = SimpleNamespace(
            head_size=128, num_heads=10, num_kv_heads=3
        )
    out = model._prefill_call(
        (), {'input_ids': Tensor((tokens,)), 'positions': Tensor((tokens,))}
    )
    assert out is None and not captures


def test_prefill_call_invalidates_and_falls_back_on_uncapturable_error(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    previous = object()
    model._template = previous
    def raise_uncapturable(*args, **kwargs):
        raise ta._UncapturablePrefillError("external triton fallback")
    with patch.object(model, '_invoke_step', side_effect=raise_uncapturable):
        out = call(model)
    assert out is None
    assert len(captures) == 1 and captures[0].invalidated
    assert not model._prefill_steps
    assert not model._prefill_cache_owners
    assert model._template is previous
    assert not ta._PURE_NEW_PREFILL_STEP
    assert not issubclass(ta._UncapturablePrefillError, RuntimeError)


@pytest.mark.parametrize('env_overrides', [
    {'JITTOR_VLLM_CUDNN_PREFILL_ATTENTION': '1', 'VLLM_BATCH_INVARIANT': '0'},
    {'JITTOR_VLLM_CUDNN_PREFILL_ATTENTION': '0', 'VLLM_BATCH_INVARIANT': '0'},
    {'JITTOR_VLLM_CUDNN_PREFILL_ATTENTION': '1', 'VLLM_BATCH_INVARIANT': '1'},
])
def test_prefill_max_query_env_also_caps_native_prefill(setup_prefill, env_overrides):
    model, context, meta, cache, captures = setup_prefill
    cache.dtype = 'float32'
    meta.max_query_len = meta.max_seq_len = 64
    meta.num_actual_tokens = 64
    meta.seq_lens = Tensor((1,))
    meta.block_table = Tensor((1, 8))
    meta.slot_mapping = Tensor((64,))
    meta.query_start_loc = Tensor((2,))
    env = dict(env_overrides, JITTOR_VLLM_PREFILL_REPLAY_MAX_QUERY='32')
    with patch.dict(os.environ, env):
        out = model._prefill_call(
            (), {'input_ids': Tensor((64,)), 'positions': Tensor((64,))}
        )
    assert out is None and not captures


def test_prefill_native_cap_stays_bounded_when_cudnn_disabled(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    cache.dtype = 'float32'
    meta.max_query_len = meta.max_seq_len = 129
    meta.num_actual_tokens = 129
    meta.seq_lens = Tensor((1,))
    meta.block_table = Tensor((1, 16))
    meta.slot_mapping = Tensor((129,))
    meta.query_start_loc = Tensor((2,))
    env = {
        'JITTOR_VLLM_CUDNN_PREFILL_ATTENTION': '0',
        'JITTOR_VLLM_PREFILL_REPLAY_MAX_QUERY': '2048',
    }
    with patch.dict(os.environ, env):
        out = model._prefill_call(
            (), {'input_ids': Tensor((129,)), 'positions': Tensor((129,))}
        )
    assert out is None and not captures


def test_forward_refuses_external_triton_fallback_during_cuda_prefill_capture():
    original_called = []

    class DummyImpl:
        scale = 1.0
        def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                    output=None, output_scale=None, output_block_scale=None):
            original_called.append(True)
            return "original"

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            return None

    fake_mod = SimpleNamespace(TritonAttentionImpl=DummyImpl)
    with tx.runtime_hook('prefill-guard-' + uuid.uuid4().hex) as hook:
        ta.patch_triton_attention_impl(fake_mod)
        impl = DummyImpl()
        cache = Tensor((4, 2, 16, 256), dtype='float32', device='cuda')
        query = Tensor((293, 4, 128), dtype='float32', device='cuda')
        key = Tensor((293, 2, 128), dtype='float32', device='cuda')
        value = Tensor((293, 2, 128), dtype='float32', device='cuda')
        meta = SimpleNamespace(
            max_query_len=293, max_seq_len=293, num_actual_tokens=293,
            seq_lens=Tensor((1,)), block_table=Tensor((1, 32)),
            slot_mapping=Tensor((293,)), query_start_loc=Tensor((2,)),
        )
        prev_pure = ta._PURE_NEW_PREFILL_STEP
        ta._PURE_NEW_PREFILL_STEP = True
        try:
            with patch.object(ta, '_acl_active', return_value=False), \
                 patch.object(ta, '_prefill_cudnn_sdpa', return_value=None), \
                 patch.object(ta, '_prefill_shapes', return_value=False), \
                 patch.object(ta.jt, 'flags', SimpleNamespace(keep_graph=2, no_grad=1), create=True):
                with pytest.raises(ta._UncapturablePrefillError):
                    impl.forward(SimpleNamespace(), query, key, value, cache, meta, None)
        finally:
            ta._PURE_NEW_PREFILL_STEP = prev_pure
    hook.rollback()
    assert not original_called

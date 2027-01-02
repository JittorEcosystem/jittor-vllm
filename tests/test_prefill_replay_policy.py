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


@pytest.mark.parametrize('pooling_signal', ['none', 'runner_type', 'runner_flag', 'model_flag'])
def test_decode_replay_excludes_pooling_models(pooling_signal):
    import jittor_vllm.buffers as jb
    raw_model = SimpleNamespace(is_pooling_model=(pooling_signal == 'model_flag'))
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_dbo=False,
        ),
        speculative_config=None,
        lora_config=None,
        model_config=SimpleNamespace(
            runner_type='pooling' if pooling_signal == 'runner_type' else 'generate',
            is_encoder_decoder=False,
            quantization=None,
            dtype='torch.float32',
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )

    class Runner:
        def __init__(self):
            self.model = raw_model
            self.vllm_config = cfg
            self.is_pooling_model = (pooling_signal == 'runner_flag')

        def execute_model(self, scheduled):
            return self.model

    module = SimpleNamespace(GPUModelRunner=Runner)
    with tx.runtime_hook('pooling-replay-excl-' + uuid.uuid4().hex) as hook:
        with patch.object(jb, '_native_cuda_active', return_value=True), \
             patch.dict(os.environ, {'JITTOR_VLLM_DECODE_REPLAY': '1'}), \
             patch('importlib.import_module', return_value=module):
            assert ta._install_decode_replay()
            runner = Runner()
            seen = runner.execute_model(SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={}))
            if pooling_signal == 'none':
                assert isinstance(runner.model, ta._ReplayModel)
                assert seen is runner.model
            else:
                assert seen is raw_model
                assert not isinstance(runner.model, ta._ReplayModel)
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


def test_batch_invariant_bypasses_replay_wrapping_and_capture(setup_prefill):
    model, context, meta, cache, captures = setup_prefill
    # Direct prefill replay declines under VLLM_BATCH_INVARIANT=1 because batch-invariant
    # linear/norm kernels dispatch external Triton launches outside Jittor step capture.
    with patch.dict(os.environ, {'VLLM_BATCH_INVARIANT': '1'}):
        assert call(model) is None and not captures

    # Direct decode replay bypasses _ReplayModel capture and delegates straight to the inner model.
    inner_calls = []
    inner = lambda *a, **k: (inner_calls.append((a, k)), "eager_out")[1]
    wrapped = ta._ReplayModel(inner, prefill_scope=True, decode_scope=True)
    with patch.dict(os.environ, {'VLLM_BATCH_INVARIANT': '1'}), \
         patch.object(ta, '_acl_active', return_value=False), \
         patch.object(ta, '_decode_metadata_now', side_effect=AssertionError("must not enter decode replay")):
        res = wrapped(input_ids=Tensor((4,)), positions=Tensor((4,)))
    assert res == "eager_out" and len(inner_calls) == 1

    # _install_decode_replay does not wrap runner.model when VLLM_BATCH_INVARIANT=1.
    raw_model = SimpleNamespace(_jittor_qwen35_mode=None)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_dbo=False,
        ),
        speculative_config=None,
        lora_config=None,
        model_config=SimpleNamespace(is_encoder_decoder=False, quantization=None, dtype="float16"),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )

    class Runner:
        def __init__(self):
            self.model = raw_model
            self.vllm_config = cfg

        def execute_model(self, scheduled):
            return self.model

    import jittor_vllm.buffers as jv_buffers
    module = SimpleNamespace(GPUModelRunner=Runner)
    with tx.runtime_hook('bi-no-replay-' + uuid.uuid4().hex) as hook:
        with patch.dict(os.environ, {'JITTOR_VLLM_DECODE_REPLAY': '1', 'VLLM_BATCH_INVARIANT': '1'}), \
             patch.object(jv_buffers, '_native_cuda_active', return_value=True), \
             patch('importlib.import_module', return_value=module):
            assert ta._install_decode_replay()
            runner = Runner()
            out_model = runner.execute_model(SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={}))
            assert out_model is raw_model
            assert not isinstance(runner.model, ta._ReplayModel)
    hook.rollback()


def test_kv_connector_factory_keeps_mirrors_and_lazy_kv_writes_coherent():
    events = []
    flushed_raws = []
    synced_batches = []

    class FakeKV(jt.Var):
        def __init__(self, is_finished=False):
            self.is_finished = is_finished

    class FakeConnector:
        def __init__(self, role):
            self.role = role

        def start_load_kv(self, forward_context, **kwargs):
            events.append(("start_load_kv", forward_context))
            for layer in forward_context.no_compile_layers.values():
                layer.kv_cache.is_finished = False

        def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
            events.append(("save_kv_layer", layer_name, kv_layer))

    class FakeFactory:
        @classmethod
        def create_connector(cls, config, role, kv_cache_config):
            return FakeConnector(role)

    factory_mod = SimpleNamespace(KVConnectorFactory=FakeFactory)
    orig_create = FakeFactory.create_connector
    kv_layer = FakeKV(is_finished=True)
    mirror_entry = [kv_layer, object(), False, False]
    fc = SimpleNamespace(no_compile_layers={"l0": SimpleNamespace(kv_cache=kv_layer)})

    def fake_flush(raw):
        flushed_raws.append(raw)
        events.append(("flush_mirror", raw))

    def fake_sync(vars_list, blocking):
        synced_batches.append((list(vars_list), blocking))
        for v in vars_list:
            v.is_finished = True

    with tx.runtime_hook("kv-conn-coherence-" + uuid.uuid4().hex) as hook:
        assert ta.patch_kv_connector_factory(factory_mod) is True
        assert ta.patch_kv_connector_factory(factory_mod) is False
        with patch.dict(ta._MIRRORS, {id(kv_layer): mirror_entry}, clear=True), \
             patch.object(ta, "_flush_mirror_to_raw", side_effect=fake_flush), \
             patch.object(ta.jt, "sync", side_effect=fake_sync, create=True):
            # Scheduler role is returned untouched.
            sched_conn = FakeFactory.create_connector(None, SimpleNamespace(name="SCHEDULER"), None)
            assert not getattr(sched_conn, ta._WORKER_KV_UTILS_PATCHED, False)

            # Worker role wraps start_load_kv and save_kv_layer.
            worker_conn = FakeFactory.create_connector(config=None, role=SimpleNamespace(name="WORKER"), kv_cache_config=None)
            assert getattr(worker_conn, ta._WORKER_KV_UTILS_PATCHED, False) is True

            epoch_before = ta._EXTERNAL_KV_EPOCH
            worker_conn.start_load_kv(forward_context=fc)
            assert events[0] == ("flush_mirror", kv_layer)
            assert events[1] == ("start_load_kv", fc)
            assert synced_batches == [([kv_layer], False)]
            assert kv_layer.is_finished is True
            assert mirror_entry[2] is True
            assert ta._EXTERNAL_KV_EPOCH == epoch_before + 1

            # When mirror is clean again, save_kv_layer flushes before saving.
            mirror_entry[2] = False
            events.clear()
            cached_start_load = worker_conn.start_load_kv
            cached_save_layer = worker_conn.save_kv_layer
            worker_conn.save_kv_layer("l0", kv_layer, {})
            assert events == [("flush_mirror", kv_layer), ("save_kv_layer", "l0", kv_layer)]
        hook.rollback()
    assert FakeFactory.create_connector == orig_create
    # Rollback also restores previously created worker instances cleanly.
    assert not (vars(worker_conn).keys() & {"start_load_kv", "save_kv_layer", ta._WORKER_KV_UTILS_PATCHED})
    events.clear()
    synced_batches.clear()
    with patch.dict(ta._MIRRORS, {id(kv_layer): mirror_entry}, clear=True), \
         patch.object(ta, "_flush_mirror_to_raw", side_effect=fake_flush), \
         patch.object(ta.jt, "sync", side_effect=fake_sync, create=True):
        mirror_entry[2] = False
        epoch_after = ta._EXTERNAL_KV_EPOCH
        worker_conn.start_load_kv(forward_context=fc)
        worker_conn.save_kv_layer("l0", kv_layer, {})
        cached_start_load(forward_context=fc)
        cached_save_layer("l0", kv_layer, {})
    assert synced_batches == []
    assert ta._EXTERNAL_KV_EPOCH == epoch_after
    assert [e[0] for e in events] == ["start_load_kv", "save_kv_layer", "start_load_kv", "save_kv_layer"]

    # Re-install after uninstall works cleanly as well.
    with tx.runtime_hook("kv-conn-reinstall-" + uuid.uuid4().hex) as hook2:
        assert ta.patch_kv_connector_factory(factory_mod) is True
        worker2 = FakeFactory.create_connector(None, SimpleNamespace(name="WORKER"), None)
        assert getattr(worker2, ta._WORKER_KV_UTILS_PATCHED, False) is True
        hook2.rollback()
    assert not (vars(worker2).keys() & {"start_load_kv", "save_kv_layer", ta._WORKER_KV_UTILS_PATCHED})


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


def test_element_size_and_tensor_nbytes_cover_int8_pools():
    assert ta._element_size("int8") == 1
    assert ta._element_size("torch.uint8") == 1
    assert ta._element_size("bool") == 1
    assert ta._element_size("float8_e4m3fn") == 1
    assert ta._element_size("float16") == 2
    assert ta._element_size("bfloat16") == 2
    assert ta._element_size("float32") == 4
    assert ta._element_size("float64") == 8

    class FakePool:
        def __init__(self, numel, dtype, nbytes=None):
            self._n = numel
            self.dtype = dtype
            if nbytes is not None:
                self.nbytes = nbytes

        def numel(self):
            return self._n

    assert ta._tensor_nbytes(FakePool(16 << 30, "int8")) == (16 << 30)
    assert ta._tensor_nbytes(FakePool(100, "float32", nbytes=1234)) == 1234
    assert ta._tensor_nbytes(FakePool(100, "float16", nbytes=True)) == 200


def test_fused_decode_bshd_template_and_capture_dep_token():
    class FakeVar:
        def __init__(self, shape, dtype="float16", contig=True):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self._contig = contig

        def is_contiguous(self):
            return self._contig

    calls = []

    def fake_code(out_shape, out_dtype, inputs, cuda_src=None):
        calls.append((out_shape, out_dtype, list(inputs), cuda_src))
        return FakeVar(out_shape, out_dtype)

    fake_jt = ModuleType("jittor")
    fake_jt.flags = SimpleNamespace(use_cuda=1, use_acl=0, keep_graph=0)
    fake_jt.compiler = SimpleNamespace(has_cuda=1, has_acl=0)
    fake_jt.Var = FakeVar
    fake_jt.float16 = "float16"
    fake_jt.bfloat16 = "bfloat16"
    fake_jt.float32 = "float32"
    fake_jt.code = fake_code

    q = FakeVar((2, 16, 128), "float16")
    bshd_phys = FakeVar((8, 16, 8, 256), "float16", contig=True)
    bshd_noncontig = FakeVar((8, 16, 8, 256), "float16", contig=False)
    bhsd_cache = FakeVar((8, 8, 16, 256), "float16", contig=True)
    seq_lens = FakeVar((2,), "int32")
    block_table = FakeVar((2, 8), "int32")
    tok = FakeVar((1,), "int32")

    with patch.object(ta, "jt", fake_jt), \
         patch.object(ta, "_tensor_is_contiguous", side_effect=lambda t: t._contig):
        assert ta._decode_attention_fused(
            q, bshd_noncontig, seq_lens, block_table, 0.125, is_bshd=True
        ) is None
        out = ta._decode_attention_fused(
            q, bshd_phys, seq_lens, block_table, 0.125, is_bshd=True
        )
        assert out is not None
        assert len(calls[-1][2]) == 4
        assert "decode_attn_bshd" in calls[-1][3]
        assert "int S = in1_shape1;\n    int KH = in1_shape2;" in calls[-1][3]
        assert "@in1(blk, off, kh, d)" in calls[-1][3]
        assert "@in1(blk, off, kh, D + d)" in calls[-1][3]
        assert "@in4(0)" not in calls[-1][3]

        fake_jt.flags.keep_graph = 2
        with patch.object(ta, "_CAPTURED_SCATTER_TOKENS", {id(bshd_phys): (bshd_phys, tok)}):
            out2 = ta._decode_attention_fused(
                q, bshd_phys, seq_lens, block_table, 0.125, is_bshd=True
            )
            assert out2 is not None
            assert len(calls[-1][2]) == 5
            assert calls[-1][2][4] is tok
            assert "if (@in4(0) == 0x7fffffff) return;" in calls[-1][3]

            out3 = ta._decode_attention_fused(
                q, bhsd_cache, seq_lens, block_table, 0.125, is_bshd=False
            )
            assert out3 is not None
            assert len(calls[-1][2]) == 4
            assert "decode_attn(" in calls[-1][3]
            assert "@in1(blk, kh, off, d)" in calls[-1][3]
            assert "@in4(0)" not in calls[-1][3]

        # _prefill_attention must decline non-contiguous caches when direct
        # physical resolution is unavailable instead of copying the full cache.
        cu = FakeVar((3,), "int32")
        with patch.object(ta, "_kv_cache_physical", return_value=None):
            assert ta._prefill_attention(
                q, bshd_noncontig, block_table, seq_lens, cu, 0.125
            ) is None


def test_decode_mirror_admitted_vram_budget_and_caching():
    class FakeTensor:
        def __init__(self, numel, dtype, base=None, device="cuda:0"):
            self._n = numel
            self.dtype = dtype
            self._base = base
            self.device = device

        def numel(self):
            return self._n

    fake_jt = SimpleNamespace(
        flags=SimpleNamespace(use_cuda=1, use_acl=0, keep_graph=0),
        compiler=SimpleNamespace(has_cuda=1, has_acl=0),
        Var=FakeTensor,
    )

    big_pool = FakeTensor(16 << 30, "int8")
    layer0 = FakeTensor(256 << 20, "float16", base=big_pool)
    layer1 = FakeTensor(256 << 20, "float16", base=big_pool)
    small_pool = FakeTensor(4 << 30, "int8")
    small_layer = FakeTensor(128 << 20, "float16", base=small_pool)
    standalone_big = FakeTensor(256 << 20, "float32")

    ta._MIRROR_BUDGET_DECISIONS.clear()
    try:
        with patch.object(ta, "jt", fake_jt), patch.object(ta, "_MIRROR", True):
            with patch.object(ta, "_cuda_free_memory_bytes", return_value=6 << 30) as mock_free:
                assert ta._decode_mirror_admitted(layer0) is False
                assert ta._decode_mirror_admitted(layer1) is False
                assert mock_free.call_count == 1

            with patch.object(ta, "_cuda_free_memory_bytes", return_value=16 << 30) as mock_free:
                assert ta._decode_mirror_admitted(small_layer) is True
                assert mock_free.call_count == 1

            with patch.object(ta, "_cuda_free_memory_bytes", return_value=2 << 30):
                assert ta._decode_mirror_admitted(standalone_big) is False

            ta.release_runtime_caches(kv_caches=[layer0])
            assert id(big_pool) not in ta._MIRROR_BUDGET_DECISIONS
            assert id(small_pool) in ta._MIRROR_BUDGET_DECISIONS
            ta.release_runtime_caches(clear_all_mirrors=True)
            assert len(ta._MIRROR_BUDGET_DECISIONS) == 0

            fake_jt.flags.keep_graph = 2
            with patch.object(
                ta, "_cuda_free_memory_bytes",
                side_effect=AssertionError("must not query in capture"),
            ):
                assert ta._decode_mirror_admitted(layer0) is False
                tiny_pool = FakeTensor(64 << 20, "int8")
                tiny_layer = FakeTensor(16 << 20, "float16", base=tiny_pool)
                assert ta._decode_mirror_admitted(tiny_layer) is True

            # Real vLLM 0.29.0 / Jittor scenario: 28 per-layer 586 MiB FP16
            # caches with _base=None inside forward_context.no_compile_layers
            # (16.4 GiB total) on 24 GiB GPU with 6 GiB free -> MUST deny ALL
            # 28 layers on Layer 0 with a single mem_get_info query!
            fake_jt.flags.keep_graph = 0
            ta._MIRROR_BUDGET_DECISIONS.clear()
            per_layer = [FakeTensor(293 << 20, "float16", base=None) for _ in range(28)]
            fc_ctx = SimpleNamespace(
                no_compile_layers={
                    f"layer_{i}": SimpleNamespace(kv_cache=[t])
                    for i, t in enumerate(per_layer)
                }
            )
            fc_mod = SimpleNamespace(get_forward_context=lambda: fc_ctx)
            with patch.dict(sys.modules, {"vllm.forward_context": fc_mod}), \
                 patch.object(ta, "_cuda_free_memory_bytes", return_value=6 << 30) as mock_free:
                for t in per_layer:
                    assert ta._decode_mirror_admitted(t) is False
                assert mock_free.call_count == 1

            # Resizing a cached tensor in place must invalidate its cached decision.
            ta._MIRROR_BUDGET_DECISIONS.clear()
            resizable = FakeTensor(64 << 20, "float16")
            with patch.object(ta, "_cuda_free_memory_bytes", return_value=4 << 30) as mock_free:
                assert ta._decode_mirror_admitted(resizable) is True
                assert ta._decode_mirror_admitted(resizable) is True
                assert mock_free.call_count == 1
                resizable._n = 2 << 30  # resized to 4 GiB -> must re-evaluate and deny
                assert ta._decode_mirror_admitted(resizable) is False
                assert mock_free.call_count == 2
    finally:
        ta._MIRROR_BUDGET_DECISIONS.clear()


@pytest.mark.parametrize(
    "dtype_name,direct_ok,safe_ok,fused_ok,expect_orig_upd,expect_orig_fwd",
    [
        ("float16", True, False, True, False, False),
        ("float32", False, True, True, False, False),
        ("float16", False, False, False, True, True),
    ],
)
def test_unmirrored_bshd_decode_never_copies_or_creates_mirror(
    dtype_name, direct_ok, safe_ok, fused_ok, expect_orig_upd, expect_orig_fwd
):
    class FakeVar:
        def __init__(self, shape, dtype="float16", contig=True):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self._contig = contig

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def swap(self, other):
            self._swapped = other

        def __getitem__(self, _idx):
            return self

    fake_jt = SimpleNamespace(
        flags=SimpleNamespace(use_cuda=1, use_acl=0, keep_graph=0, auto_graph_replay=0),
        compiler=SimpleNamespace(has_cuda=1, has_acl=0),
        Var=FakeVar,
    )

    events = []

    class TritonAttentionImpl:
        attn_type = "decoder"
        scale = 0.125

        def forward(self, *args, **kwargs):
            events.append("orig_fwd")
            return "orig_fwd"

        def do_kv_cache_update(self, *args, **kwargs):
            events.append("orig_upd")
            return "orig_upd"

    mod = SimpleNamespace(TritonAttentionImpl=TritonAttentionImpl)
    q = FakeVar((1, 16, 128), dtype_name, contig=True)
    k = FakeVar((1, 8, 128), dtype_name, contig=True)
    v = FakeVar((1, 8, 128), dtype_name, contig=True)
    raw_kv = FakeVar((8, 8, 16, 256), dtype_name, contig=False)
    phys_kv = FakeVar((8, 16, 8, 256), dtype_name, contig=True)
    slots = FakeVar((1,), "int64", contig=True)
    out = FakeVar((1, 16, 128), dtype_name, contig=True)
    meta = SimpleNamespace(
        causal=True,
        max_query_len=1,
        num_actual_tokens=1,
        seq_lens=FakeVar((1,), "int32"),
        block_table=FakeVar((1, 8), "int32"),
    )

    fused_calls = []

    def fake_fused(query, cache, sl, bt, sc, *, is_bshd=False):
        fused_calls.append((cache, is_bshd))
        if not fused_ok:
            return None
        return FakeVar(query.shape, query.dtype, contig=True)

    ta._PENDING[0] = None
    try:
        with tx.runtime_hook("bshd-unmirrored-" + uuid.uuid4().hex) as hook:
            with patch.object(ta, "jt", fake_jt), \
                 patch.object(ta, "_install_decode_replay", return_value=False), \
                 patch.object(ta, "_is_decode_step", return_value=True), \
                 patch.object(ta, "_decode_mirror_admitted", return_value=False), \
                 patch.object(ta, "_mirror_ready", side_effect=AssertionError("must not mirror")), \
                 patch.object(ta, "_scatter_kv", side_effect=AssertionError("must not copy-scatter")), \
                 patch.object(ta, "_decode_attention", side_effect=AssertionError("must not BHSD fallback")), \
                 patch.object(ta, "_tensor_is_contiguous", side_effect=lambda t: t._contig), \
                 patch.object(ta, "_kv_cache_physical", return_value=(phys_kv, True)), \
                 patch.object(ta, "_scatter_kv_direct", return_value=direct_ok) as m_direct, \
                 patch.object(ta, "_scatter_kv_cuda_safe", return_value=safe_ok) as m_safe, \
                 patch.object(ta, "_decode_attention_fused", side_effect=fake_fused):
                assert ta.patch_triton_attention_impl(mod) is True
                impl = TritonAttentionImpl()
                impl.do_kv_cache_update(None, k, v, raw_kv, slots)
                res = impl.forward(None, q, k, v, raw_kv, meta, out)
                assert m_direct.call_count == 1
                assert m_safe.call_count == (0 if direct_ok else 1)
                assert len(fused_calls) == 1
                assert fused_calls[0][0] is phys_kv
                assert fused_calls[0][1] is True
                assert ("orig_upd" in events) is expect_orig_upd
                assert ("orig_fwd" in events) is expect_orig_fwd
                if not expect_orig_fwd:
                    assert res is out
        hook.rollback()
    finally:
        ta._PENDING[0] = None

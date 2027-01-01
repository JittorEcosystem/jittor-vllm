"""Host contracts for Ascend ACL sliding-window attention, 5D KV allocation,
block-table validation caching, unified paged TND FIA, default block_size=128,
and startup ACLGraph decode warmup.
"""
import contextlib
import importlib.util
import os
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

from jittor_vllm import acl_platform, backend, triton_attn as ta


class _FakeVar:
    """Minimal array-backed stand-in for jittor.Var in host unit tests."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    @property
    def dtype(self):
        return str(self._arr.dtype)

    def numel(self):
        return int(self._arr.size)

    def numpy(self):
        return self._arr

    def cast(self, dt):
        return _FakeVar(self._arr.astype(dt))

    def contiguous(self):
        return self

    def _storage_is_contiguous(self):
        return True

    def reshape(self, shape):
        return _FakeVar(self._arr.reshape(shape))

    def __getitem__(self, item):
        return _FakeVar(self._arr[item])

    def __ge__(self, other):
        o = other._arr if isinstance(other, _FakeVar) else other
        return _FakeVar(self._arr >= o)

    def __lt__(self, other):
        o = other._arr if isinstance(other, _FakeVar) else other
        return _FakeVar(self._arr < o)

    def __or__(self, other):
        o = other._arr if isinstance(other, _FakeVar) else other
        return _FakeVar(np.logical_or(self._arr, o))

    def __sub__(self, other):
        o = other._arr if isinstance(other, _FakeVar) else other
        return _FakeVar(self._arr - o)


def _fake_jt():
    jt_mod = types.SimpleNamespace(
        flags=types.SimpleNamespace(keep_graph=0, auto_graph_replay=0, use_acl=1),
        where=lambda cond, a, b: _FakeVar(
            np.where(cond._arr, a._arr, b._arr)
        ),
        zeros_like=lambda x: _FakeVar(np.zeros_like(x._arr)),
        arange=lambda n, dtype="int32": _FakeVar(np.arange(n, dtype=dtype)),
        array=lambda x, dtype=None: _FakeVar(
            np.asarray(x, dtype=dtype) if dtype else np.asarray(x)
        ),
        sync=lambda xs: None,
        gc=lambda: None,
    )

    @contextlib.contextmanager
    def _flag_scope(**_kwargs):
        yield

    jt_mod.flag_scope = _flag_scope
    return jt_mod


def test_route_default_decoder_admits_sliding_window_only_on_acl():
    module = types.ModuleType("vllm.platforms.cuda")
    module.AttentionBackendEnum = types.SimpleNamespace(TRITON_ATTN="TRITON_ATTN")

    class CudaPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, config, num_heads=None):
            return selected_backend

    module.CudaPlatformBase = CudaPlatformBase
    assert backend.route_default_decoder_attention(module) is True

    sw_cfg = types.SimpleNamespace(attn_type="decoder", has_sliding_window=True)
    mla_sw_cfg = types.SimpleNamespace(
        attn_type="decoder", has_sliding_window=True, use_mla=True
    )

    with patch("jittor_vllm.buffers._acl_active", return_value=False):
        assert CudaPlatformBase.get_attn_backend_cls(None, sw_cfg) is None

    with patch("jittor_vllm.buffers._acl_active", return_value=True):
        assert CudaPlatformBase.get_attn_backend_cls(None, sw_cfg) == "TRITON_ATTN"
        assert CudaPlatformBase.get_attn_backend_cls("FLASH_ATTN", sw_cfg) == "FLASH_ATTN"
        assert CudaPlatformBase.get_attn_backend_cls(None, mla_sw_cfg) is None


def test_sliding_window_left_and_eligibility():
    assert ta._sliding_window_left(types.SimpleNamespace(sliding_window=None)) is None
    assert ta._sliding_window_left(types.SimpleNamespace(sliding_window=(-1, -1))) is None
    assert ta._sliding_window_left(types.SimpleNamespace(sliding_window=(4095, 0))) == 4095
    assert ta._sliding_window_left(types.SimpleNamespace(sliding_window=4096)) == 4095
    assert ta._sliding_window_left(types.SimpleNamespace(sliding_window=(4095, 1))) == -2

    impl_sw = types.SimpleNamespace(sliding_window=(4095, 0), attn_type="decoder")
    impl_bidir = types.SimpleNamespace(sliding_window=(4095, 1), attn_type="decoder")
    with patch.object(ta, "_acl_active", return_value=False):
        assert ta._plain_causal_decoder_eligible(impl_sw) is False
        assert ta._plain_causal_decoder_eligible(impl_sw, allow_sliding_window=True) is True
        assert ta._plain_causal_decoder_eligible(impl_bidir, allow_sliding_window=True) is False
    with patch.object(ta, "_acl_active", return_value=True):
        assert ta._plain_causal_decoder_eligible(impl_sw) is True
        assert ta._plain_causal_decoder_eligible(impl_bidir) is False


def test_decode_invariants_applies_sliding_window_drop_mask_on_acl():
    fake_jt = _fake_jt()
    seq_lens = _FakeVar(np.array([6, 10], dtype=np.int32))
    bt = _FakeVar(np.array([[0, 1], [2, 3]], dtype=np.int32))
    with patch.object(ta, "jt", fake_jt), patch.object(ta, "_acl_active", return_value=True):
        _, _, drop_full = ta._decode_invariants(
            seq_lens, bt, block_size=8, max_seq_len=10, sliding_window_left=None
        )
        _, _, drop_sw = ta._decode_invariants(
            seq_lens, bt, block_size=8, max_seq_len=10, sliding_window_left=3
        )
        _, _, drop_within = ta._decode_invariants(
            seq_lens, bt, block_size=8, max_seq_len=10, sliding_window_left=15
        )
    # Full causal: req 0 keeps [0..5], req 1 keeps [0..9]
    np.testing.assert_array_equal(
        np.where(~drop_full.numpy()[0, 0, 0])[0], np.arange(0, 6)
    )
    np.testing.assert_array_equal(
        np.where(~drop_full.numpy()[1, 0, 0])[0], np.arange(0, 10)
    )
    # sw_left=3 (window=4): req 0 keeps [2..5], req 1 keeps [6..9]
    np.testing.assert_array_equal(
        np.where(~drop_sw.numpy()[0, 0, 0])[0], np.arange(2, 6)
    )
    np.testing.assert_array_equal(
        np.where(~drop_sw.numpy()[1, 0, 0])[0], np.arange(6, 10)
    )
    # sw_left=15 >= max_seq_len=10: identical to full causal
    np.testing.assert_array_equal(drop_within.numpy(), drop_full.numpy())


def test_acl_block_bucket_collapses_bs128_short_contexts():
    with patch.object(ta, "_acl_active", return_value=True):
        assert ta._acl_block_bucket(512, 128, 16) == 16
        assert ta._acl_block_bucket(2048, 128, 16) == 16
        # Above 2048 tokens, bucket starts at 1024 tokens (8 blocks) instead of 128
        assert ta._acl_block_bucket(200, 128, 64) == 8
        assert ta._acl_block_bucket(1500, 128, 64) == 16


def test_call_acl_paged_fia_guards_block_size_and_passes_sliding_window():
    calls = []

    def fake_fia(*args, **kwargs):
        calls.append((args, kwargs))
        return lambda q, kv, **kw: ("ok", kwargs, kw)

    kv = _FakeVar(np.zeros((2, 8, 128, 4, 128), dtype=np.float16))
    q = _FakeVar(np.zeros((4, 8, 128), dtype=np.float16))
    bt = _FakeVar(np.zeros((2, 2), dtype=np.int32))
    mask = _FakeVar(np.zeros((2048, 2048), dtype=bool))

    # block_size > 512 (e.g. Qwen4 hybrid 640) must return None without calling CANN
    assert ta._call_acl_paged_fia(
        fake_fia, 8, 4, 0.1, [1, 4], [10, 3], 640, q, kv, mask, bt
    ) is None
    assert calls == []

    # Causal (no window triggered) -> sparse_mode=3, no pre_tokens
    res = ta._call_acl_paged_fia(
        fake_fia, 8, 4, 0.1, [1, 4], [10, 3], 128, q, kv, mask, bt,
        sliding_window_left=63,
    )
    assert res[0] == "ok"
    assert calls[-1][1]["sparse_mode"] == 3
    assert "pre_tokens" not in calls[-1][1]

    # Sliding window active (max_sl=100 > sw_left+1=64) -> sparse_mode=4, pre_tokens=63
    res_sw = ta._call_acl_paged_fia(
        fake_fia, 8, 4, 0.1, [1, 4], [100, 3], 128, q, kv, mask, bt,
        sliding_window_left=63,
    )
    assert res_sw[0] == "ok"
    assert calls[-1][1]["sparse_mode"] == 4
    assert calls[-1][1]["pre_tokens"] == 63
    assert calls[-1][1]["next_tokens"] == 0


def test_acl_prefill_caches_block_table_validation_and_hoists_safe_bt():
    fake_jt = _fake_jt()
    bt_numpy_calls = [0]

    class _SpyTensor(_FakeVar):
        def numpy(self):
            bt_numpy_calls[0] += 1
            return super().numpy()

        def __getitem__(self, item):
            return _SpyTensor(self._arr[item])

    bt_raw = np.array([[1, 2], [3, 0]], dtype=np.int32)
    bt_t = _SpyTensor(bt_raw.copy())
    bt_t._acl_bt_obj = types.SimpleNamespace(block_table=types.SimpleNamespace(np=bt_raw))

    meta = types.SimpleNamespace(
        num_actual_tokens=4,
        query_start_loc=_FakeVar(np.array([0, 1, 4], dtype=np.int32)),
        seq_lens=_FakeVar(np.array([200, 3], dtype=np.int32)),
        block_table=bt_t,
        _jittor_acl_query_start_loc_cpu=[0, 1, 4],
        _jittor_acl_seq_lens_exact=[200, 3],
    )
    q = _FakeVar(np.zeros((4, 8, 128), dtype=np.float16))
    k = _FakeVar(np.zeros((4, 4, 128), dtype=np.float16))
    v = _FakeVar(np.zeros((4, 4, 128), dtype=np.float16))
    kv = _FakeVar(np.zeros((2, 8, 128, 4, 128), dtype=np.float16))

    fia_calls = []

    def fake_fia(*args, **kwargs):
        fia_calls.append(kwargs)
        return lambda q_c, kv_c, **kw: q_c

    fake_kernels = types.ModuleType("jittor.kernels")
    fake_kernels.acl_fused_infer_attention = fake_fia
    cache = {}
    where_calls = [0]
    orig_where = fake_jt.where

    def spy_where(cond, a, b):
        where_calls[0] += 1
        return orig_where(cond, a, b)

    fake_jt.where = spy_where

    with patch.object(ta, "jt", fake_jt), \
         patch.object(ta, "_get_acl_causal_mask", return_value=_FakeVar(np.zeros((4, 4), dtype=bool))), \
         patch.dict(sys.modules, {"jittor.kernels": fake_kernels}):
        for _ in range(4):
            out = ta._acl_prefill_attention(q, k, v, kv, meta, 0.1, cache, sliding_window_left=63)
            assert out.shape == (4, 8, 128)

    # Across 4 layers in the same step: zero device D2H syncs (uses CPU shadow) and safe_bt build happens ONCE!
    assert bt_numpy_calls[0] == 0
    assert where_calls[0] == 1
    assert len(fia_calls) == 4
    assert all(c["sparse_mode"] == 4 and c["pre_tokens"] == 63 for c in fia_calls)

    # OOB active page must still raise ValueError
    bt_bad = _FakeVar(np.array([[1, 99], [3, 0]], dtype=np.int32))
    meta_bad = types.SimpleNamespace(
        num_actual_tokens=4,
        query_start_loc=_FakeVar(np.array([0, 1, 4], dtype=np.int32)),
        seq_lens=_FakeVar(np.array([200, 3], dtype=np.int32)),
        block_table=bt_bad,
        _jittor_acl_query_start_loc_cpu=[0, 1, 4],
        _jittor_acl_seq_lens_exact=[200, 3],
    )
    with patch.object(ta, "jt", fake_jt), \
         patch.object(ta, "_get_acl_causal_mask", return_value=_FakeVar(np.zeros((4, 4), dtype=bool))), \
         patch.dict(sys.modules, {"jittor.kernels": fake_kernels}):
        with pytest.raises(ValueError, match="out of range"):
            ta._acl_prefill_attention(q, k, v, kv, meta_bad, 0.1, {})


def test_acl_5d_kv_cache_allocates_for_sliding_window_spec():
    fake_jt = _fake_jt()

    class FullAttentionSpec:
        pass

    class SlidingWindowSpec:
        def __init__(self, block_size, num_kv_heads, head_size, dtype="bf16", use_mla=False):
            self.block_size = block_size
            self.num_kv_heads = num_kv_heads
            self.head_size = head_size
            self.dtype = dtype
            self.use_mla = use_mla

    class MLAAttentionSpec:
        pass

    class CircularBufferSpec:
        pass

    class MambaSpec:
        pass

    kv_iface = types.ModuleType("vllm.v1.kv_cache_interface")
    kv_iface.FullAttentionSpec = FullAttentionSpec
    kv_iface.SlidingWindowSpec = SlidingWindowSpec
    kv_iface.MLAAttentionSpec = MLAAttentionSpec
    kv_iface.CircularBufferSpec = CircularBufferSpec
    kv_iface.MambaSpec = MambaSpec
    kv_iface.compute_layer_kv_cache_shape_bytes = lambda spec, nb, bs: (nb, bs)

    allocated_shapes = []
    fake_torch = types.ModuleType("torch")
    fake_torch.zeros = lambda shape, dtype=None, device=None: (
        allocated_shapes.append(shape) or types.SimpleNamespace(shape=shape)
    )
    fake_torch.empty = lambda shape, dtype=None: types.SimpleNamespace(element_size=lambda: 2)

    worker_utils = types.ModuleType("vllm.v1.worker.utils")
    worker_utils.allocate_kv_cache = lambda *a, **kw: {"orig": True}

    spec = SlidingWindowSpec(block_size=128, num_kv_heads=8, head_size=128)
    kv_cfg = types.SimpleNamespace(
        num_blocks=10,
        kv_cache_tensors=[types.SimpleNamespace(layers=["layer.0"])],
        kv_cache_groups=[types.SimpleNamespace(kv_cache_spec=spec, layer_names=["layer.0"])],
    )

    vllm_pkg = types.ModuleType("vllm")
    vllm_v1_pkg = types.ModuleType("vllm.v1")
    vllm_pkg.v1 = vllm_v1_pkg
    vllm_v1_pkg.kv_cache_interface = kv_iface

    with patch.object(acl_platform, "jt", fake_jt), \
         patch.object(acl_platform, "_acl_active", return_value=True), \
         patch.dict(sys.modules, {
             "vllm": vllm_pkg,
             "vllm.v1": vllm_v1_pkg,
             "vllm.v1.kv_cache_interface": kv_iface,
             "torch": fake_torch,
         }):
        assert acl_platform.patch_worker_kv_cache_alloc(worker_utils) is True
        caches = worker_utils.allocate_kv_cache(kv_cfg, "cuda:0", "NHD")
    assert allocated_shapes == [(2, 10, 128, 8, 128)]
    assert caches["layer.0"].shape == (2, 10, 128, 8, 128)


def test_acl_default_block_size_128_and_kernel_block_sizes():
    # 1. Platform.update_block_size_for_backend promotes default 16 -> 128 when
    # max_model_len >= 128 and sliding_window is None or divisible by 128, and keeps 16
    # for max_model_len < 128, non-128 sliding_window, explicit --block-size, or env opt-out.
    plat_mod = types.ModuleType("vllm.platforms.interface")

    class Platform:
        @classmethod
        def update_block_size_for_backend(cls, vllm_config):
            if not vllm_config.cache_config.user_specified_block_size:
                vllm_config.cache_config.block_size = 16

    plat_mod.Platform = Platform
    with patch.object(acl_platform, "_acl_active", return_value=True):
        assert acl_platform.patch_platform_block_size_acl(plat_mod) is True

        for limit, win, explicit, env_bs128, expected in (
            (2048, 4096, None, "1", 128),
            (64, None, None, "1", 16),
            (2048, 64, None, "1", 16),
            (2048, 4096, 16, "1", 16),
            (2048, None, 640, "1", 640),
            (2048, 4096, None, "0", 16),
        ):
            cc = types.SimpleNamespace(
                block_size=(16 if explicit is None else explicit),
                user_specified_block_size=(explicit is not None),
            )
            mc = types.SimpleNamespace(
                max_model_len=limit,
                hf_text_config=types.SimpleNamespace(sliding_window=win),
                get_sliding_window=lambda w=win: w,
            )
            with patch.dict(os.environ, {"JITTOR_VLLM_ACL_DEFAULT_BS128": env_bs128}):
                Platform.update_block_size_for_backend(
                    types.SimpleNamespace(cache_config=cc, model_config=mc)
                )
            assert cc.block_size == expected, (limit, win, explicit, env_bs128, cc.block_size)

    # 2. TritonAttentionBackend.get_supported_kernel_block_sizes -> [128, 256, 512] by default,
    # falling back to [16..512] for explicit user --block-size 16, max_model_len < 128, or sliding_window=64.
    triton_mod = types.ModuleType("vllm.v1.attention.backends.triton_attn")

    class TritonAttentionBackend:
        @staticmethod
        def get_supported_kernel_block_sizes():
            return [16, 32]

    triton_mod.TritonAttentionBackend = TritonAttentionBackend
    triton_mod.TritonAttentionImpl = None
    with patch.object(ta, "_acl_active", return_value=True):
        ta.PATCHES["vllm.v1.attention.backends.triton_attn"](triton_mod)

    vllm_cfg_mod = types.ModuleType("vllm.config.vllm")
    state = {"cfg": types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=128, user_specified_block_size=False),
        model_config=types.SimpleNamespace(max_model_len=2048, get_sliding_window=lambda: 4096),
    )}
    vllm_cfg_mod.get_current_vllm_config = lambda: state["cfg"]

    with patch.dict(sys.modules, {"vllm.config.vllm": vllm_cfg_mod}):
        assert TritonAttentionBackend.get_supported_kernel_block_sizes() == [128, 256, 512]

        state["cfg"] = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=16, user_specified_block_size=True),
            model_config=types.SimpleNamespace(max_model_len=2048, get_sliding_window=lambda: 4096),
        )
        assert TritonAttentionBackend.get_supported_kernel_block_sizes() == [16, 32, 64, 128, 256, 512]

        state["cfg"] = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=16, user_specified_block_size=False),
            model_config=types.SimpleNamespace(max_model_len=2048, get_sliding_window=lambda: 64),
        )
        assert TritonAttentionBackend.get_supported_kernel_block_sizes() == [16, 32, 64, 128, 256, 512]

        state["cfg"] = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=16, user_specified_block_size=False),
            model_config=types.SimpleNamespace(max_model_len=64, get_sliding_window=lambda: None),
        )
        assert TritonAttentionBackend.get_supported_kernel_block_sizes() == [16, 32, 64, 128, 256, 512]

        state["cfg"] = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=128, user_specified_block_size=False),
            model_config=types.SimpleNamespace(max_model_len=2048, get_sliding_window=lambda: 4096),
        )
        with patch.dict(os.environ, {"JITTOR_VLLM_ACL_DEFAULT_BS128": "0"}):
            assert TritonAttentionBackend.get_supported_kernel_block_sizes() == [16, 32, 64, 128, 256, 512]


def test_acl_compile_fallback_and_startup_capture_restores_raw_model():
    # 1. patch_cuda_platform_acl_compile disables inductor/cudagraph when torch.fx is absent
    # while preserving enforce_eager=False.
    comp_mod = types.ModuleType("vllm.config.compilation")
    comp_mod.CompilationMode = types.SimpleNamespace(NONE="NONE", VLLM_COMPILE="VLLM_COMPILE")
    comp_mod.CUDAGraphMode = types.SimpleNamespace(NONE="NONE", FULL_AND_PIECEWISE="FULL")

    cuda_plat_mod = types.ModuleType("vllm.platforms.cuda")

    class CudaPlatformBase:
        @classmethod
        def check_and_update_config(cls, vllm_config):
            pass

    cuda_plat_mod.CudaPlatformBase = CudaPlatformBase
    vcfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enforce_eager=False),
        compilation_config=types.SimpleNamespace(
            mode="VLLM_COMPILE",
            cudagraph_mode="FULL",
            cudagraph_capture_sizes=[1, 2, 4],
            max_cudagraph_capture_size=4,
        ),
    )

    with patch.object(acl_platform, "_acl_active", return_value=True), \
         patch.object(importlib.util, "find_spec", return_value=None), \
         patch.dict(sys.modules, {"vllm.config.compilation": comp_mod}):
        assert acl_platform.patch_cuda_platform_acl_compile(cuda_plat_mod) is True
        CudaPlatformBase.check_and_update_config(vcfg)
    assert vcfg.model_config.enforce_eager is False
    assert vcfg.compilation_config.mode == "NONE"
    assert vcfg.compilation_config.cudagraph_mode == "NONE"
    assert vcfg.compilation_config.cudagraph_capture_sizes == []
    assert vcfg.compilation_config.max_cudagraph_capture_size == 0

    # 2. acl_capture_model warms canonical buckets with 3+delay calls, restores raw_model
    # for get_supported_tasks(), and acl_model_forward re-attaches stashed _ReplayModel.
    fake_jt = _fake_jt()
    runner_mod = types.ModuleType("vllm.v1.worker.gpu_model_runner")

    class RawModel:
        pass

    dummy_calls = []

    class GPUModelRunner:
        def __init__(self):
            self.model = RawModel()
            self.model_config = types.SimpleNamespace(enforce_eager=False)
            self.max_num_reqs = 4

        def _dummy_run(self, batch_size, force_attention=False, uniform_decode=False):
            assert isinstance(self.model, ta._ReplayModel)
            dummy_calls.append((batch_size, force_attention, uniform_decode))

        def capture_model(self):
            return "captured"

        def _model_forward(self, *args, **kwargs):
            return self.model

    runner_mod.GPUModelRunner = GPUModelRunner
    with patch.object(acl_platform, "jt", fake_jt), \
         patch.object(acl_platform, "_acl_active", return_value=True):
        assert acl_platform.patch_gpu_model_runner_replay(runner_mod) is True
        runner = GPUModelRunner()
        raw = runner.model
        with patch.dict(os.environ, {
            "JITTOR_VLLM_DECODE_REPLAY": "1",
            "JITTOR_VLLM_ACL_WARMUP_DECODE": "1",
            "JITTOR_VLLM_ACL_RECORD_DELAY": "0",
        }):
            assert runner.capture_model() == "captured"
            # Buckets <= 4 are (1, 2, 4), each invoked 3 times (seen -> capture -> record)
            assert dummy_calls == [
                (1, True, True), (1, True, True), (1, True, True),
                (2, True, True), (2, True, True), (2, True, True),
                (4, True, True), (4, True, True), (4, True, True),
            ]
            # Raw model is restored so isinstance(runner.model, VllmModelForTextGeneration) works
            assert runner.model is raw
            stashed = runner._jittor_acl_replay_model
            assert isinstance(stashed, ta._ReplayModel)
            # First live _model_forward re-attaches the exact pre-warmed _ReplayModel
            active = runner._model_forward()
            assert active is stashed
            assert runner.model is stashed


def test_acl_decode_invariants_sliding_window_exact_across_bucket_boundary():
    """Captured decode mask at seq_len <= window stays exact when replayed past window."""
    fake_jt = _fake_jt()
    bt = _FakeVar(np.arange(1, 65, dtype=np.int32).reshape(1, 64))
    with patch.object(ta, "jt", fake_jt), patch.object(ta, "_acl_active", return_value=True):
        # Capture max_seq_len=4093 (inside window=4096), then evaluate live seq_lens up to 4098.
        for n in (4093, 4094, 4095, 4096, 4097, 4098):
            sl = _FakeVar(np.array([n], dtype=np.int32))
            _, _, replayed = ta._decode_invariants(sl, bt, 128, max_seq_len=4093, sliding_window_left=4095)
            _, _, eager = ta._decode_invariants(sl, bt, 128, max_seq_len=n, sliding_window_left=4095)
            kept_replay = np.flatnonzero(~replayed.numpy().ravel())
            kept_eager = np.flatnonzero(~eager.numpy().ravel())
            assert np.array_equal(kept_replay, kept_eager)
            assert len(kept_replay) == min(4096, n)
            if n > 4096:
                assert kept_replay[0] == n - 4096


def test_acl_prefill_reused_metadata_tracks_inplace_block_table_mutations():
    """Reusing attn_metadata after in-place block_table mutations never serves stale safe_bt or skips OOB check."""
    fake_jt = _fake_jt()
    q = _FakeVar(np.zeros((4, 1, 64), dtype=np.float16))
    kv = _FakeVar(np.zeros((2, 8, 128, 1, 64), dtype=np.float16))
    bt = _FakeVar(np.array([[1, 2], [3, 0]], dtype=np.int32))
    bt._acl_bt_obj = types.SimpleNamespace(block_table=types.SimpleNamespace(np=bt.numpy()))
    meta = types.SimpleNamespace(
        num_actual_tokens=4,
        block_table=bt,
        query_start_loc=_FakeVar(np.array([0, 2, 4], dtype=np.int32)),
        seq_lens=_FakeVar(np.array([200, 5], dtype=np.int32)),
        _jittor_acl_seq_lens_exact=(200, 5),
    )

    def _fia(*args, **kw):
        return lambda *a, block_table, **k: (list(kw["actual_seq_lengths_kv"]), block_table.numpy().tolist())

    cache = {}
    with patch.object(ta, "jt", fake_jt), \
         patch.object(ta, "_get_acl_causal_mask", return_value=None), \
         patch.dict(sys.modules, {"jittor.kernels": types.SimpleNamespace(acl_fused_infer_attention=_fia)}):
        assert ta._acl_prefill_attention(q, q, q, kv, meta, 0.1, cache) == ([200, 5], [[1, 2], [3, 0]])
        bt.numpy()[0, 1] = 6
        assert ta._acl_prefill_attention(q, q, q, kv, meta, 0.1, cache) == ([200, 5], [[1, 6], [3, 0]])
        bt.numpy()[0, 1] = 99
        with pytest.raises(ValueError, match="out of range"):
            ta._acl_prefill_attention(q, q, q, kv, meta, 0.1, cache)
        bt._arr = np.array([[1, 5], [3, 0]], dtype=np.int32)
        bt._acl_bt_obj.block_table.np = bt.numpy()
        meta.seq_lens = _FakeVar(np.array([201, 5], dtype=np.int32))
        meta._jittor_acl_seq_lens_exact = (201, 5)
        assert ta._acl_prefill_attention(q, q, q, kv, meta, 0.1, cache) == ([201, 5], [[1, 5], [3, 0]])


def test_acl_5d_kv_cache_excludes_sliding_window_mla_spec():
    """SlidingWindowMLASpec subclasses SlidingWindowSpec with head_size_v=0 and must NOT allocate 5D 2x KV."""
    fake_jt = _fake_jt()
    kv_iface = types.ModuleType("vllm.v1.kv_cache_interface")

    class FullAttentionSpec:
        pass

    class MLAAttentionSpec:
        pass

    class CircularBufferSpec:
        pass

    class MambaSpec:
        pass

    class SlidingWindowSpec:
        def __init__(self, block_size=64, num_kv_heads=1, head_size=512, dtype="bf16", head_size_v=512):
            self.block_size = block_size
            self.num_kv_heads = num_kv_heads
            self.head_size = head_size
            self.head_size_v = head_size_v
            self.dtype = dtype

    class SlidingWindowMLASpec(SlidingWindowSpec):
        def __init__(self, **kw):
            super().__init__(head_size_v=0, **kw)

    kv_iface.FullAttentionSpec = FullAttentionSpec
    kv_iface.MLAAttentionSpec = MLAAttentionSpec
    kv_iface.CircularBufferSpec = CircularBufferSpec
    kv_iface.MambaSpec = MambaSpec
    kv_iface.SlidingWindowSpec = SlidingWindowSpec
    kv_iface.SlidingWindowMLASpec = SlidingWindowMLASpec
    kv_iface.compute_layer_kv_cache_shape_bytes = (
        lambda spec, nb, bs=None: (nb, spec.num_kv_heads, bs or spec.block_size, spec.head_size * 2)
    )

    vllm_v1_pkg = types.ModuleType("vllm.v1")
    vllm_v1_pkg.kv_cache_interface = kv_iface
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.v1 = vllm_v1_pkg

    fake_torch = types.ModuleType("torch")
    fake_torch.zeros = lambda shape, **kw: types.SimpleNamespace(shape=tuple(shape))
    fake_torch.empty = lambda *a, **kw: types.SimpleNamespace(element_size=lambda: 2)

    worker_utils = types.ModuleType("vllm.v1.worker.utils")
    worker_utils.allocate_kv_cache = lambda *a, **kw: {}
    kv_utils = types.ModuleType("vllm.v1.core.kv_cache_utils")
    kv_utils.get_kv_cache_configs = lambda *a, **kw: []

    with patch.object(acl_platform, "jt", fake_jt), \
         patch.object(acl_platform, "_acl_active", return_value=True), \
         patch.dict(sys.modules, {
             "vllm": vllm_pkg,
             "vllm.v1": vllm_v1_pkg,
             "vllm.v1.kv_cache_interface": kv_iface,
             "torch": fake_torch,
         }):
        assert acl_platform.patch_worker_kv_cache_alloc(worker_utils) is True
        assert acl_platform.patch_kv_cache_utils_acl(kv_utils) is True
        import inspect
        estimate = inspect.getclosurevars(kv_utils.get_kv_cache_configs).nonlocals["_estimate_standalone_kv_bytes"]

        sw_spec = SlidingWindowSpec()
        sw_cfg = types.SimpleNamespace(
            num_blocks=8,
            kv_cache_tensors=[types.SimpleNamespace(layers=["layer.sw"])],
            kv_cache_groups=[types.SimpleNamespace(layer_names=["layer.sw"], kv_cache_spec=sw_spec)],
        )
        assert worker_utils.allocate_kv_cache(sw_cfg, "cuda:0", "NHD")["layer.sw"].shape == (2, 8, 64, 1, 512)
        assert estimate(sw_cfg, False, 0) == 2 * 8 * 64 * 1 * 512 * 2

        mla_spec = SlidingWindowMLASpec()
        mla_cfg = types.SimpleNamespace(
            num_blocks=8,
            kv_cache_tensors=[types.SimpleNamespace(layers=["layer.mla"])],
            kv_cache_groups=[types.SimpleNamespace(layer_names=["layer.mla"], kv_cache_spec=mla_spec)],
        )
        assert worker_utils.allocate_kv_cache(mla_cfg, "cuda:0", "NHD")["layer.mla"].shape == (8, 1, 64, 512)
        assert estimate(mla_cfg, False, 0) == 8 * 1 * 64 * 512 * 2


def test_host_lengths_reflects_untracked_inplace_writes():
    """host_lengths must not serve stale values when a tensor mutates without bumping _autograd_version."""
    import jittor_vllm.flash_attn as fa

    class _MutVar:
        def __init__(self, vals):
            self._arr = np.array(vals, dtype=np.int32)
            self.shape = self._arr.shape

        def _autograd_version(self):
            return 0

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    fake_jt = types.SimpleNamespace(Var=_MutVar)
    v = _MutVar([0, 4, 8])
    with patch.object(fa, "jt", fake_jt):
        assert fa.host_lengths(v) == [0, 4, 8]
        v._arr[:] = [0, 2, 10]
        assert fa.host_lengths(v) == [0, 2, 10]


def test_bootstrap_arm_does_not_touch_deprecated_use_acl_or_load_acl_modules_on_cuda():
    """bootstrap.arm() must gate _ACL_PATCH_MODULES strictly on compiler.has_acl, not flags.use_acl."""
    import jittor_vllm.bootstrap as bs

    class _StrictFlags:
        @property
        def use_acl(self):
            raise AssertionError("bootstrap.arm() must not read deprecated jt.flags.use_acl")

    fake_jt = types.SimpleNamespace(
        compiler=types.SimpleNamespace(has_acl=False),
        flags=_StrictFlags(),
    )
    registered = []
    with patch.dict(sys.modules, {"jittor": fake_jt}):
        bs.arm(register_callback=lambda path, patch_fn, **kw: registered.append(path))
    assert "vllm.models.qwen4_exp" not in registered
    assert "vllm.model_executor.layers.quantization.fp8" not in registered


def test_decode_invariants_no_truncation_off_acl_and_decode_attention_handles_acl_drop_mask():
    """Off-ACL _decode_invariants must not truncate block_table; _decode_attention must accept ACL (safe, None, drop)."""
    fake_jt = _fake_jt()
    sl = _FakeVar(np.array([10], dtype=np.int32))
    bt = _FakeVar(np.arange(32, dtype=np.int32).reshape(1, 32))
    with patch.object(ta, "jt", fake_jt), patch.object(ta, "_acl_active", return_value=False):
        safe_table, mask, drop_mask = ta._decode_invariants(sl, bt, 16, max_seq_len=10)
        assert safe_table.shape == (1, 32)
        assert mask is not None and drop_mask is None

    # Verify _decode_attention handles ACL invariants (safe_table, None, drop_mask) without TypeError.
    class _AttnArr(_FakeVar):
        def reshape(self, shape):
            return _AttnArr(self._arr.reshape(shape))

        def permute(self, *axes):
            return _AttnArr(np.transpose(self._arr, axes))

        def __getitem__(self, item):
            if isinstance(item, _FakeVar):
                return _AttnArr(self._arr[item._arr])
            return _AttnArr(self._arr[item])

        def __mul__(self, other):
            rhs = other._arr if isinstance(other, _FakeVar) else other
            return _AttnArr(self._arr * rhs)

    inv_acl = (
        _AttnArr(np.array([[0]], dtype=np.int32)),
        None,
        _AttnArr(np.array([[[[False, False, True, True]]]], dtype=np.bool_)),
    )

    fake_jt.logical_not = lambda x: _AttnArr(np.logical_not(x._arr))
    fake_jt.full_like = lambda x, val: _AttnArr(np.full_like(x._arr, val))
    fake_jt.where = lambda cond, a, b: _AttnArr(np.where(cond._arr, a._arr, b._arr))
    fake_jt.nn = types.SimpleNamespace(
        matmul=lambda a, b: _AttnArr(np.matmul(a._arr, b._arr)),
        softmax=lambda x, dim=-1: _AttnArr(
            np.exp(x._arr - np.max(x._arr, axis=dim, keepdims=True))
            / np.sum(np.exp(x._arr - np.max(x._arr, axis=dim, keepdims=True)), axis=dim, keepdims=True)
        ),
    )
    q = _AttnArr(np.ones((1, 1, 2), dtype=np.float32))
    kv = _AttnArr(np.zeros((1, 1, 4, 4), dtype=np.float32))
    kv._arr[0, 0, 0] = [1.0, 0.0, 2.0, 3.0]
    kv._arr[0, 0, 1] = [1.0, 0.0, 4.0, 5.0]
    kv._arr[0, 0, 2] = [100.0, 0.0, 99.0, 99.0]  # masked out by drop_mask
    kv._arr[0, 0, 3] = [100.0, 0.0, 99.0, 99.0]
    with patch.object(ta, "jt", fake_jt):
        out = ta._decode_attention(q, kv, sl, bt, 1.0, invariants=inv_acl)
    assert out.shape == (1, 1, 2)
    assert np.allclose(out._arr, [[[3.0, 4.0]]], atol=1e-5)


def test_decode_mirror_disabled_when_acl_activates_after_import():
    with patch.object(ta, "_MIRROR", True), patch.object(ta, "_acl_active", return_value=True):
        assert ta._decode_mirror_enabled() is False
    with patch.object(ta, "_MIRROR", True), patch.object(ta, "_acl_active", return_value=False):
        assert ta._decode_mirror_enabled() is True
    with patch.object(ta, "_MIRROR", False), patch.object(ta, "_acl_active", return_value=False):
        assert ta._decode_mirror_enabled() is False

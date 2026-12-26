"""Host-safe static and behavioral contracts for Ascend Qwen3.8/Qwen4 fast paths.

These checks intentionally avoid importing native Jittor (`jittor_core`) or CANN.
Device numerical coverage belongs to the NPU validation jobs, while these tests
verify metadata, lifetime, thread-safety, fallback, and non-regression invariants
in host CI.
"""
from collections import deque
import ctypes
from pathlib import Path
import sys
import threading
import types

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / "jittor_vllm" / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Static source contracts
# ---------------------------------------------------------------------------

def test_gdn_cached_prefill_plan_validates_plan_slots():
    source = read("acl_qwen_gdn.py")
    assert "_check_gdn_prefill_slots(plan[1], conv_state, ssm_state)" in source
    assert "gdn_prefill_chunked_v2(" in source


def test_gdn_prefill_kernel_has_slot_upper_bound():
    source = read("acl_qwen_gdn.py")
    assert "static_cast<uint32_t>(slot) < num_slots" in source
    assert "acl_gdn_conv1d_prefill_v2_kernel" in source
    assert "_record_gdn_state_side_effect" in source


def test_decode_uses_bucketed_table_width():
    source = read("triton_attn.py")
    needle = "max_blocks = int(safe_table.shape[1])"
    assert source.count(needle) >= 2


def test_prefill_mask_has_long_context_buckets():
    source = read("triton_attn.py")
    assert "def _get_acl_causal_mask(size=2048)" in source
    assert "4096 if size <= 4096 else 8192" in source
    assert "atten_mask=_get_acl_causal_mask(2048)" in source


def test_fp8_loader_drops_aliases_before_gc():
    source = read("acl_fp8.py")
    assert "del w_raw, scale_param" in source
    assert "jt.gc()" in source


def test_kv_fallback_clears_partial_pool():
    source = read("acl_platform.py")
    assert "kv_caches.clear()" in source
    assert "Do not enter the original allocator with partially allocated" in source


def test_gdn_replay_plan_includes_current_slot_signature():
    source = read("acl_qwen_gdn.py")
    assert "_jittor_acl_pf_plan_sig" in source
    assert "tuple(idx_list)" in source


def test_gdn_v2_and_mix_abis_include_num_slots():
    source = read("acl_qwen_gdn.py")
    assert "using GdnConvV2Fn" in source
    assert "using GdnChunkHMixFn" in source
    assert "acl_gdn_chunk_h_mix_v3_launch" in source
    assert "acl_asc_gdn_v6e" in source
    assert "Cast(wf, b0, RoundMode::CAST_NONE, FP_HD);\n    PipeBarrier<PIPE_ALL>();" in source
    assert "acl_gdn_mul_cast_bf16_kernel" in source
    assert "N, H_v, TotalNC, num_slots" in source
    assert "slot >= 0 && static_cast<uint32_t>(slot) < num_slots" in source
    assert "def gdn_prefill_chunked(" not in source


def test_gdn_replay_fields_are_captured_and_rebound():
    source = read("triton_attn.py")
    assert "_GDN_REPLAY_FIELDS" in source
    assert "prefill_state_indices" in source
    assert "prefill_query_start_loc" in source
    assert "prefill_has_initial_state" in source
    assert "for fname in _GDN_REPLAY_FIELDS" in source


def test_decode_pad_and_replay_contracts():
    source = read("triton_attn.py")
    idx_init = source.index("_padded_unpadded_b = 0")
    idx_multi = source.index("if multi:", idx_init - 200)
    assert idx_init < idx_multi
    assert "_ACL_CACHE_LAYERS_MEMO" not in source
    assert "values, value_roles = _metadata_tensors_with_roles(metadata)" in source
    assert "slot_id: int = 0" in source
    assert "cap._specialize_inputs = False" in source
    assert "_cand_rv._call_signature(_p_tuple, {}) != _cap_sig" in source
    assert "def _slice_padded(obj):" in source
    assert "slot_src = template_slots if template_slots is not None else original_slots" in source
    assert 'dev_id = int(getattr(getattr(jt, "flags", None), "cuda_device", 0) or 0)' in source


def test_qsa_bounds_layout_and_dependency_contracts():
    qsa = read("acl_qwen4_qsa.py")
    assert "int32_t cs_rows," in qsa
    assert "int64_t _maxp = (int64_t)cs_rows - 1;" in qsa
    assert 'key = ("li_dec", H, D, int(block_topk), dep_tok is not None)' in qsa
    assert "jt.maximum((sl // int(compress_ratio)).int32(), 1)" in qsa
    assert "if req < -1 or req >= B:" in qsa
    assert "hm[5] == id(page_table)" in qsa
    assert "_pf_dep_tok = _CACHE_DEP_TOKENS.get(id(k_cache))" in qsa
    assert "if (slot < 0) continue;" in qsa

    assert 'tuple(int(d) for d in raw_key_cache.shape[1:]) != (4, 1, 128)' in qsa
    assert 'tuple(int(d) for d in comp_key_cache.shape[2:]) != (1, 128)' in qsa
    assert 'tuple(int(d) for d in rope_position_cache.shape[1:]) != (4, 1, 3)' in qsa

    q4 = read("acl_qwen4.py")
    assert "def _is_mtp_qsa_layer(layer)" in q4
    assert "kv_cache._acl_kv512_layout = True" in q4
    assert 'if native_kv512 or getattr(kv_cache, "_acl_kv512_layout", False):' in q4
    assert 'or getattr(layer, "_acl_topk_skipped_dense", False)):' in q4

    plat = read("acl_platform.py")
    assert "aclrtRecordEvent(bridge_ev, prev_s)" in plat
    assert "aclrtStreamWaitEvent(cs, bridge_ev)" in plat
    assert "self.sampled_token_ids_cpu = arr" not in plat


def test_acl_fp8_world_group_and_dtype_fallback_contracts():
    source = read("acl_fp8.py")
    assert "_global_ws is not None" in source
    assert "_ranks is not None" in source
    assert "isinstance(_h, int) and _h > 0" in source
    assert "def _acl_bf16_nd_linear(" in source
    assert "w_use = w_nd if x_dt == w_dt else w_nd.cast(x_dt)" in source


def test_buffers_logits_indices_fallback_has_no_stale_name():
    source = read("buffers.py")
    assert "_li_src" not in source
    assert "li_buf[:len(li_arr)].copy_(jt.array(li_arr, dtype=li_buf.dtype))" in source


def test_layers_does_not_override_gemma_rmsnorm_on_non_acl(monkeypatch):
    from jittor_vllm import layers

    monkeypatch.setattr(layers, "_acl_active", lambda _jt: False)
    calls = []

    class _FakeRMSNorm:
        def forward_native(self, x, residual=None):
            return ("rms_native", x)

        def forward_cuda(self, x, residual=None):
            return ("rms_cuda", x)

    class _FakeGemmaRMSNorm:
        def forward_native(self, x, residual=None):
            calls.append("gemma_native")
            return x

        def forward_cuda(self, x, residual=None):
            calls.append("gemma_cuda")
            return x

    orig_gemma_cuda = _FakeGemmaRMSNorm.forward_cuda
    orig_gemma_native = _FakeGemmaRMSNorm.forward_native
    fake_mod = types.SimpleNamespace(RMSNorm=_FakeRMSNorm, GemmaRMSNorm=_FakeGemmaRMSNorm)
    assert layers.patch_rms_norm(fake_mod) is True
    # GemmaRMSNorm must remain completely untouched by layers.patch_rms_norm!
    assert _FakeGemmaRMSNorm.forward_cuda is orig_gemma_cuda
    assert _FakeGemmaRMSNorm.forward_native is orig_gemma_native


# ---------------------------------------------------------------------------
# Behavioral host-safe concurrency, lifecycle, and bounds tests
# ---------------------------------------------------------------------------

def _make_mock_d2h_mgr(n_slots=4):
    from jittor_vllm.acl_platform import _AclAsyncD2HManager

    mgr = _AclAsyncD2HManager.__new__(_AclAsyncD2HManager)
    host_bufs = [(ctypes.c_int64 * 8)() for _ in range(n_slots)]
    sync_rc = [0]
    query_status = [0]
    sync_hook = [None]

    class _FakeLib:
        def aclrtSynchronizeEvent(self, ev):
            if sync_hook[0] is not None:
                sync_hook[0](ev)
            return sync_rc[0]

        def aclrtQueryEventStatus(self, ev, status_ptr):
            status_ptr._obj.value = query_status[0]
            return 0

    mgr._libacl = _FakeLib()
    mgr._done_evs = [ctypes.c_void_p(i + 1) for i in range(n_slots)]
    mgr._host_bufs = [ctypes.addressof(b) for b in host_bufs]
    mgr._sub_off = 1 + 3 * n_slots
    mgr._meta_arr = (ctypes.c_uint64 * (1 + 4 * n_slots))()
    for i in range(n_slots):
        mgr._meta_arr[mgr._sub_off + i] = 1
    mgr._lock = threading.Lock()
    mgr._free_slots = deque(range(n_slots))
    mgr._deferred_release = deque()
    mgr._slot_refs = [None] * n_slots
    mgr._retire_refs = deque()
    mgr._leaked_refs = []
    mgr._poisoned = False
    mgr._slot_tags = [object() for _ in range(n_slots)]
    return mgr, host_bufs, sync_rc, query_status, sync_hook


def test_async_d2h_manager_race_drain_blocking_reclaim_and_enqueue_error(monkeypatch):
    import jittor as jt
    from jittor_vllm.acl_platform import _AclDeferredCpuTensor

    mgr, host_bufs, sync_rc, query_status, sync_hook = _make_mock_d2h_mgr(n_slots=4)
    host_bufs[0][0] = 42
    host_bufs[0][1] = 99
    mgr._free_slots = deque([2, 3])

    # 1. Force main thread to drain immediately while bg thread is still inside materialize!
    destroyed_on = []
    main_tid = threading.current_thread().ident
    bg_entered_lock_release = threading.Event()
    main_drained = threading.Event()

    class _TrackedRef:
        def __del__(self):
            destroyed_on.append(threading.current_thread().ident)

    mgr._slot_refs[0] = _TrackedRef()

    orig_append = mgr._retire_refs.append
    out_holder = {}
    worker_tid = [None]

    def _bg():
        worker_tid[0] = threading.current_thread().ident
        out_holder["arr"] = mgr.materialize((0, (2, 1), "int64"))

    # Intercept _lock release by racing main-thread drain right after bg finishes lock
    class _RacingLock:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.acquire()
            return self

        def __exit__(self, *exc):
            self._inner.release()
            bg_entered_lock_release.set()
            main_drained.wait(timeout=2.0)

    mgr._lock = _RacingLock(threading.Lock())
    t = threading.Thread(target=_bg)
    t.start()
    assert bg_entered_lock_release.wait(timeout=2.0)
    # Main thread drains WHILE bg thread is still paused inside materialize() before return!
    mgr._lock = mgr._lock._inner
    mgr._drain_retired_main_thread()
    main_drained.set()
    t.join()

    assert isinstance(out_holder["arr"], np.ndarray)
    assert out_holder["arr"].tolist() == [[42], [99]]
    # Destructor MUST have executed strictly on main_tid, NEVER on worker_tid!
    assert destroyed_on == [main_tid]
    assert main_tid != worker_tid[0]

    # 2. Blocking _reclaim_deferred(block_one=True) sync failure must quarantine slot & poison mgr!
    mgr2, _, sync_rc2, query_status2, _ = _make_mock_d2h_mgr(n_slots=2)
    mgr2._free_slots = deque()
    pinned_ref = object()
    mgr2._slot_refs[0] = pinned_ref
    mgr2.release_unused((0, (1, 1), "int64"))
    query_status2[0] = 0
    sync_rc2[0] = 507001
    mgr2._reclaim_deferred(block_one=True)
    assert mgr2._poisoned is True
    assert 0 not in mgr2._free_slots
    assert pinned_ref in mgr2._leaked_refs

    # 3. enqueue() submit failure must quarantine slot, pin source refs, and poison mgr!
    mgr3, _, _, _, _ = _make_mock_d2h_mgr(n_slots=2)

    class _FakeVar:
        dtype = "int64"
        shape = (2, 1)
        ndim = 2
        def _storage_is_contiguous(self):
            return True
        def _storage_offset(self):
            return 0
        def reshape(self, s):
            return self

    monkeypatch.setattr(jt, "Var", _FakeVar, raising=False)
    monkeypatch.setattr(jt, "code", lambda *a, **kw: [object()], raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("sync boom")), raising=False)
    v = _FakeVar()
    with pytest.raises(RuntimeError, match="sync boom"):
        mgr3.enqueue(v)
    assert mgr3._poisoned is True
    assert 0 not in mgr3._free_slots
    assert len(mgr3._leaked_refs) == 1
    assert mgr3.enqueue(v) is None

    # 4. Concurrent dual consumers of _AclDeferredCpuTensor materialize exactly once and share result/error
    mgr4, host_bufs4, sync_rc4, _, sync_hook4 = _make_mock_d2h_mgr(n_slots=2)
    host_bufs4[0][0] = 777
    mgr4._free_slots = deque([1])
    materialize_calls = [0]
    barrier = threading.Barrier(2)

    orig_mat = mgr4.materialize
    def _counting_mat(h):
        materialize_calls[0] += 1
        return orig_mat(h)
    mgr4.materialize = _counting_mat

    dt_shared = _AclDeferredCpuTensor(mgr4, (0, (1, 1), "int64"), (1, 1))
    results = [None, None]
    def _reader(idx):
        barrier.wait()
        results[idx] = dt_shared.tolist()
    t1 = threading.Thread(target=_reader, args=(0,))
    t2 = threading.Thread(target=_reader, args=(1,))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert materialize_calls[0] == 1
    assert results == [[[777]], [[777]]]

    # Dual consumers on failure both receive the same RuntimeError (not "already consumed")
    sync_rc4[0] = 507001
    dt_fail = _AclDeferredCpuTensor(mgr4, (1, (1, 1), "int64"), (1, 1))
    errs = [None, None]
    barrier2 = threading.Barrier(2)
    def _fail_reader(idx):
        barrier2.wait()
        try:
            dt_fail.tolist()
        except Exception as e:
            errs[idx] = str(e)
    t1 = threading.Thread(target=_fail_reader, args=(0,))
    t2 = threading.Thread(target=_fail_reader, args=(1,))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert all("aclrtSynchronizeEvent failed" in e for e in errs)

    # 5. Repeated _ensure() / get_output()-style reads stay idempotent on the same proxy
    assert dt_shared.tolist() == [[777]]
    assert dt_shared.tolist() == [[777]]


def test_pinned_h2d_manager_slot_tag_owner_thread_and_epoch_rollover(monkeypatch):
    import jittor as jt
    from jittor_vllm.acl_platform import (
        _ACL_PINNED_H2D_EPOCHS,
        _ACL_PINNED_H2D_EPOCH_BYTES,
        _ACL_PINNED_H2D_RING,
        _AclPinnedH2DManager,
    )

    mgr = _AclPinnedH2DManager.__new__(_AclPinnedH2DManager)
    ep_bufs = [(ctypes.c_uint8 * _ACL_PINNED_H2D_EPOCH_BYTES)() for _ in range(_ACL_PINNED_H2D_EPOCHS)]
    synced_evs = []
    submitted_tags = []

    class _FakeLib:
        def aclrtSynchronizeEvent(self, ev):
            synced_evs.append(int(ev.value))
            return 0

    mgr._libacl = _FakeLib()
    mgr._epochs = [ctypes.addressof(b) for b in ep_bufs]
    mgr._epoch_evs = [ctypes.c_void_p(100 + i) for i in range(_ACL_PINNED_H2D_EPOCHS)]
    mgr._epoch_used = [False] * _ACL_PINNED_H2D_EPOCHS
    mgr._epoch_ev_slot = [-1] * _ACL_PINNED_H2D_EPOCHS
    mgr._poisoned = False
    mgr._done_off = 2 + _ACL_PINNED_H2D_RING * 4
    meta = (ctypes.c_uint64 * (2 + _ACL_PINNED_H2D_RING * 5))()
    meta[1] = 999
    for i in range(_ACL_PINNED_H2D_RING):
        meta[mgr._done_off + i] = 1
    mgr._meta_arr = meta
    mgr._lock = threading.Lock()
    mgr._owner_tid = threading.get_ident()
    mgr._slot_tags = [types.SimpleNamespace(tag_slot=i) for i in range(_ACL_PINNED_H2D_RING)]
    mgr._head = 0
    mgr._cur_ep = 0
    mgr._cur_off = 0
    mgr._prev_tok = None

    fail_submit = [False]

    def _fake_code(shapes, dtypes, inputs, **kwargs):
        if fail_submit[0]:
            raise RuntimeError("submit boom")
        # Must explicitly carry slot tag as inputs[1]
        assert len(inputs) == 2
        sl = inputs[1].tag_slot
        submitted_tags.append(sl)
        mgr._meta_arr[mgr._done_off + sl] = 1
        return [object()]

    monkeypatch.setattr(jt, "code", _fake_code, raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **kw: None, raising=False)

    class _FakeVar:
        ndim = 1
        def reshape(self, s):
            return self

    # Non-owner thread must cleanly refuse and return False without mutating _head
    other_res = [None]
    def _other():
        other_res[0] = mgr.copy_bytes(_FakeVar(), np.array([1, 2], dtype=np.int32))
    th = threading.Thread(target=_other)
    th.start(); th.join()
    assert other_res[0] is False
    assert mgr._head == 0

    # Zero-byte no-op & oversized rejected
    assert mgr.copy_bytes(_FakeVar(), np.empty(0, dtype=np.int32)) is True
    assert mgr._head == 0
    big = np.zeros(_ACL_PINNED_H2D_EPOCH_BYTES // 4 + 1, dtype=np.int32)
    assert mgr.copy_bytes(_FakeVar(), big) is False

    # Epoch rollover across all 4 epochs syncs epoch 0 event and passes monotonic slot tags
    half = np.arange(_ACL_PINNED_H2D_EPOCH_BYTES // 8 + 16, dtype=np.int32)
    for _ in range(_ACL_PINNED_H2D_EPOCHS + 1):
        assert mgr.copy_bytes(_FakeVar(), half, dst_byte_off=16) is True
    assert synced_evs == [100]
    assert submitted_tags == list(range(_ACL_PINNED_H2D_EPOCHS + 1))

    # Wait timeout during epoch switch must NOT mutate _cur_ep/_cur_off and must poison manager
    ep_before, off_before = mgr._cur_ep, mgr._cur_off
    mgr._cur_off = _ACL_PINNED_H2D_EPOCH_BYTES - 32
    orig_wait = mgr._wait_slot_done
    mgr._wait_slot_done = lambda sl: (_ for _ in ()).throw(RuntimeError("wait timeout"))
    assert mgr.copy_bytes(_FakeVar(), np.arange(32, dtype=np.int32)) is False
    assert mgr._poisoned is True
    assert mgr._cur_ep == ep_before
    assert mgr._cur_off == _ACL_PINNED_H2D_EPOCH_BYTES - 32
    mgr._wait_slot_done = orig_wait
    assert mgr.copy_bytes(_FakeVar(), np.array([1, 2], dtype=np.int32)) is False

    # Fresh manager: submit failure also poisons permanently
    mgr._poisoned = False
    mgr._cur_off = off_before
    fail_submit[0] = True
    assert mgr.copy_bytes(_FakeVar(), np.array([1, 2], dtype=np.int32)) is False
    assert mgr._poisoned is True
    fail_submit[0] = False
    assert mgr.copy_bytes(_FakeVar(), np.array([1, 2], dtype=np.int32)) is False


def test_shared_experts_owner_stack_and_moe_runner_exception_cleanup(monkeypatch):
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_qwen4_moe as mod

    monkeypatch.setattr(mod, "_acl_active", lambda _jt: True)

    class _FakeDownProj:
        def __init__(self, reduce_results=False):
            self.reduce_results = reduce_results

        def __call__(self, x):
            return (x, None)

    class Qwen3NextMLP:
        def __init__(self, reduce_results=False):
            self.expert_gate = lambda x: (x, None)
            self.gate_up_proj = lambda x: (x, None)
            self.act_fn = lambda x: x
            self.down_proj = _FakeDownProj(reduce_results=reduce_results)

        def forward(self, x):
            return x

    class UnknownCustomMLP:
        def __init__(self):
            self.expert_gate = lambda x: x
            self.gate_up_proj = lambda x: x
            self.act_fn = lambda x: x
            self.down_proj = _FakeDownProj(reduce_results=False)

        def forward(self, x):
            return x

    class _FakeOrder:
        MULTI_STREAM_OVERLAPPED = 1
        NO_OVERLAP = 2

    class _FakeSharedExperts:
        def __init__(self, layer):
            self._layer = layer
            self._stream = object()
            self._output = [None]
            self._output_idx = 0
            self.orig_calls = 0

        def _determine_shared_experts_order(self, x):
            return _FakeOrder.MULTI_STREAM_OVERLAPPED

        def forward(self, x, order):
            self.orig_calls += 1
            return "orig"

    fake_envs = types.SimpleNamespace(VLLM_DISABLE_SHARED_EXPERTS_STREAM=False)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
    fake_vllm = sys.modules.get("vllm") or types.ModuleType("vllm")
    monkeypatch.setattr(fake_vllm, "envs", fake_envs, raising=False)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    fake_mod = types.SimpleNamespace(
        SharedExperts=_FakeSharedExperts,
        SharedExpertsOrder=_FakeOrder,
    )
    assert mod.patch_shared_experts_acl(fake_mod) is True

    se_ok = _FakeSharedExperts(Qwen3NextMLP(reduce_results=False))
    se_other = _FakeSharedExperts(Qwen3NextMLP(reduce_results=False))
    assert se_ok._acl_has_deferrable_gate is True
    assert se_ok._stream is None
    assert se_ok._determine_shared_experts_order(None) == _FakeOrder.NO_OVERLAP
    assert _FakeSharedExperts(Qwen3NextMLP(reduce_results=True))._acl_has_deferrable_gate is False
    assert _FakeSharedExperts(UnknownCustomMLP())._acl_has_deferrable_gate is False

    # Owner-bound stack: while se_ok is active, calling se_other.forward MUST NOT hijack se_ok!
    mod._DEFER_GATE_STACK.clear()
    frame = [se_ok, None]
    mod._DEFER_GATE_STACK.append(frame)
    try:
        assert se_other.forward("x", _FakeOrder.NO_OVERLAP) == "orig"
        assert se_other.orig_calls == 1
        assert frame[1] is None
        assert se_ok.forward("x_ok", _FakeOrder.NO_OVERLAP) is None
        assert frame[1] == "x_ok"
    finally:
        mod._DEFER_GATE_STACK.pop()
    assert len(mod._DEFER_GATE_STACK) == 0

    # MoERunner exception must ALWAYS pop _DEFER_GATE_STACK cleanly
    orig_called = []

    class _FakeMoERunner:
        def __init__(self, se, *, reduced=False, scale=1.0, sp=False):
            self.shared_experts = se
            self._fused_output_is_reduced = reduced
            self.routed_scaling_factor = scale
            self.moe_config = types.SimpleNamespace(
                is_sequence_parallel=sp, pcp_size=1, hidden_dim_unpadded=0
            )
            self.do_naive_dispatch_combine = False
            self.has_routed_output_transform = False
            self._quant_method = types.SimpleNamespace(has_unpadded_output=False)

        def forward(self, hidden_states, router_logits, input_ids=None, shared_experts_input=None):
            orig_called.append(True)
            return "orig_fwd"

        def apply_routed_input_transform(self, h):
            return h, h

        def _maybe_pad_hidden_states(self, se_in, h):
            return h, None, None

        def _encode_layer_name(self):
            return "layer0"

        def _forward_entry(self, *args, **kwargs):
            mod._DEFER_GATE_STACK[-1][1] = "leaked_logit"
            raise ValueError("forward_entry failed")

    fake_runner_mod = types.SimpleNamespace(MoERunner=_FakeMoERunner, _unpack=lambda r: r)
    assert mod.patch_moe_runner_acl(fake_runner_mod) is True
    assert _FakeMoERunner(se_ok, reduced=True).forward(1, 2) == "orig_fwd"
    assert _FakeMoERunner(se_ok, scale=0.5).forward(1, 2) == "orig_fwd"
    assert _FakeMoERunner(se_ok, sp=True).forward(1, 2) == "orig_fwd"
    assert len(orig_called) == 3

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    with pytest.raises(ValueError, match="forward_entry failed"):
        _FakeMoERunner(se_ok).forward(1, 2)
    assert len(mod._DEFER_GATE_STACK) == 0

    # Same-owner re-entry must push a disabled sentinel so nested call never hijacks outer logit!
    outer_frame = [se_ok, "outer_logit"]
    mod._DEFER_GATE_STACK.append(outer_frame)
    se_ok.orig_calls = 0
    class _ReentrantRunner:
        def __init__(self, se):
            self.shared_experts = se
            self._fused_output_is_reduced = False
            self.routed_scaling_factor = 1.0
            self.moe_config = types.SimpleNamespace(is_sequence_parallel=False, pcp_size=1, hidden_dim_unpadded=0)
            self.do_naive_dispatch_combine = False
            self.has_routed_output_transform = False
            self._quant_method = types.SimpleNamespace(has_unpadded_output=False)
        def forward(self, hidden_states, router_logits, input_ids=None, shared_experts_input=None):
            # Inner orig_fwd calls se_ok.forward; must run orig (not defer) & leave outer_frame untouched!
            assert se_ok.forward("inner_x", _FakeOrder.NO_OVERLAP) == "orig"
            return "reentrant_orig"
    fake_re_mod = types.SimpleNamespace(MoERunner=_ReentrantRunner, _unpack=lambda r: r)
    assert mod.patch_moe_runner_acl(fake_re_mod) is True
    try:
        assert _ReentrantRunner(se_ok).forward(1, 2) == "reentrant_orig"
        assert se_ok.orig_calls == 1
        assert outer_frame[1] == "outer_logit"
    finally:
        mod._DEFER_GATE_STACK.pop()
    assert len(mod._DEFER_GATE_STACK) == 0


def test_v1_block_table_pure_decode_fastpath_and_invalid_slot_fallback(monkeypatch):
    from jittor_vllm import acl_platform, buffers

    monkeypatch.setattr(buffers, "_acl_active", lambda _jt: True)
    copied = []
    monkeypatch.setattr(
        acl_platform,
        "acl_copy_prefix_async",
        lambda dst, arr, dst_byte_off=0: (copied.append(arr.tolist()), True)[1],
    )

    class _FakeGpu:
        def _storage_is_contiguous(self):
            return True

    class _FakeBuf:
        def __init__(self, arr):
            self.np = np.array(arr)
            self.gpu = _FakeGpu()

        def copy_to_gpu(self, n):
            copied.append(self.np[:n].tolist())

    class _FakeBlockTable:
        def __init__(self, runner, bt, nbpr, block_size=16):
            self._jittor_acl_runner = runner
            self.pcp_world_size = 1
            self.dcp_world_size = 1
            self.block_size = block_size
            self.max_num_batched_tokens = 16
            self.block_table = _FakeBuf(bt)
            self.num_blocks_per_row = np.array(nbpr, dtype=np.int32)
            self.slot_mapping = _FakeBuf(np.full(16, -1, dtype=np.int64))

        def compute_slot_mapping(self, num_reqs, query_start_loc, positions):
            raise AssertionError("original Triton kernel should not run on ACL")

        def append_row(self, block_ids, row_idx):
            return None

        def add_row(self, block_ids, row_idx):
            return None

        def clear_row(self, row_idx):
            return None

        def move_row(self, src, tgt):
            return None

        def swap_row(self, src, tgt):
            return None

        def clear(self):
            return None

        def commit_block_table(self, num_reqs):
            self.commits = getattr(self, "commits", 0) + 1

        def get_device_tensor(self, num_reqs):
            return types.SimpleNamespace()

    fake_mod = types.SimpleNamespace(BlockTable=_FakeBlockTable, PAD_SLOT_ID=-1)
    assert buffers.patch_v1_block_table_metadata(fake_mod) is True

    class _FakePos:
        def __init__(self, n):
            self.ndim = 1
            self.shape = (n,)

    runner = types.SimpleNamespace(
        query_start_loc=_FakeBuf([0, 1, 2]),
        query_pos=_FakeBuf([0, 0]),
        req_indices=_FakeBuf([0, 1]),
        input_batch=types.SimpleNamespace(num_computed_tokens_cpu=np.array([17, 3], dtype=np.int64)),
    )
    bt = _FakeBlockTable(runner, bt=[[3, 5], [2, 4]], nbpr=[2, 2], block_size=16)
    bt.compute_slot_mapping(2, None, _FakePos(2))
    assert copied[-1] == [81, 35]

    runner_oob = types.SimpleNamespace(
        query_start_loc=_FakeBuf([0, 1, 2]),
        query_pos=_FakeBuf([0, 0]),
        req_indices=_FakeBuf([0, 1]),
        input_batch=types.SimpleNamespace(num_computed_tokens_cpu=np.array([40, 3], dtype=np.int64)),
    )
    bt_oob = _FakeBlockTable(runner_oob, bt=[[3, 5], [2, 4]], nbpr=[2, 2], block_size=16)
    with pytest.raises(IndexError, match="outside allocated KV blocks"):
        bt_oob.compute_slot_mapping(2, None, _FakePos(2))

    runner_perm = types.SimpleNamespace(
        query_start_loc=_FakeBuf([0, 1, 2]),
        query_pos=_FakeBuf([0, 0]),
        req_indices=_FakeBuf([1, 0]),
        input_batch=types.SimpleNamespace(num_computed_tokens_cpu=np.array([17, 3], dtype=np.int64)),
    )
    bt_perm = _FakeBlockTable(runner_perm, bt=[[3, 5], [2, 4]], nbpr=[2, 2], block_size=16)
    bt_perm.compute_slot_mapping(2, None, _FakePos(2))
    assert bt_perm.slot_mapping.np[:2].tolist() == [51, 65]

    bt.commit_block_table(2)
    bt.commit_block_table(2)
    assert bt.commits == 1
    bt.append_row([9], 0)
    bt.commit_block_table(2)
    assert bt.commits == 2


def test_replay_slot_mapping_alias_sig_and_live_layer_cache_rebind(monkeypatch):
    import jittor as jt
    from jittor_vllm.triton_attn import _decode_layer_caches, _slot_mapping_structure_sig

    class _FakeVar:
        pass

    monkeypatch.setattr(jt, "Var", _FakeVar, raising=False)
    s0, s1 = _FakeVar(), _FakeVar()
    assert _slot_mapping_structure_sig(None) is None

    # Swapping slot bindings across layers MUST produce distinct signatures!
    sig_ab = _slot_mapping_structure_sig({"a": s0, "b": s1}, values=[s0, s1])
    sig_ba = _slot_mapping_structure_sig({"a": s1, "b": s0}, values=[s0, s1])
    assert sig_ab != sig_ba

    # Dict vs list container MUST produce distinct signatures!
    sig_list = _slot_mapping_structure_sig([{"a": s0, "b": s1}], values=[s0, s1])
    assert sig_ab != sig_list

    # Replacing a layer in-place inside no_compile_layers MUST return the new KV cache!
    kv_old, kv_new = _FakeVar(), _FakeVar()
    layers_dict = {"layer0": types.SimpleNamespace(kv_cache=kv_old)}
    fake_fc = types.SimpleNamespace(
        get_forward_context=lambda: types.SimpleNamespace(no_compile_layers=layers_dict)
    )
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fake_fc)
    meta = {"layer0": object()}
    assert _decode_layer_caches(meta) == (kv_old,)
    layers_dict["layer0"] = types.SimpleNamespace(kv_cache=kv_new)
    assert _decode_layer_caches(meta) == (kv_new,)


def test_hc_entrypoints_validate_hc_count_and_strides(monkeypatch):
    from jittor_vllm import acl_qwen4_hc as hc

    class _FakeT:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = "bfloat16"
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n
        def new_empty(self, sh):
            return _FakeT(sh)

    monkeypatch.setattr(hc, "_to_jt_contig", lambda t: t)
    with pytest.raises(ValueError, match="hc_count"):
        hc.acl_grouped_gemma_rmsnorm(_FakeT((2, 64)), _FakeT((64,)), 1e-6, 17)
    with pytest.raises(ValueError, match="divisible"):
        hc.acl_grouped_gemma_rmsnorm(_FakeT((2, 65)), _FakeT((65,)), 1e-6, 4)
    with pytest.raises(ValueError, match="out_dim"):
        hc.acl_hc_silu(_FakeT((2, 32)), 4, out_dim=64)
    # Valid gate has shape (N, DIM) = (2, 64), NOT (N, HC^2) = (2, 16)!
    with pytest.raises(ValueError, match="gate shape"):
        hc.acl_hc_gate_mix(_FakeT((2, 64)), _FakeT((2, 16)), 4)
    # Valid (2, 64) with N=0 returns cleanly without raising ValueError
    out_empty = hc.acl_hc_gate_mix(_FakeT((0, 64)), _FakeT((0, 64)), 4)
    assert out_empty is not None
    with pytest.raises(ValueError, match="inj_offset"):
        hc.acl_hc_combine(_FakeT((2, 64)), _FakeT((2, 16)), _FakeT((2, 6)), 4, inj_offset=4)
    with pytest.raises(ValueError, match="inj_offset"):
        hc.acl_hc_combine_norm(_FakeT((2, 64)), _FakeT((2, 16)), _FakeT((2, 6)), _FakeT((16,)), 1e-6, 4, inj_offset=4)


def test_qsa_dense_skip_topk_fallback_fails_closed(monkeypatch):
    """When max_seq_len <= budget skipped top-k and dense SFA misses, never read stale topk_indices_buffer."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_qwen4

    monkeypatch.setattr(acl_qwen4, "_acl_active", lambda _jt: True)

    class _FakeT:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n
        def __getitem__(self, item):
            return self
        def reshape(self, *s):
            return _FakeT(s, self.dtype)
        def contiguous(self):
            return self
        def float(self):
            return self
        def int32(self):
            return self
        def copy_(self, other):
            return self

    class _FakeImpl:
        def __init__(self, *a, **kw):
            self.scale = 1.0
            self.head_size = 256
        def do_kv_cache_update(self, *a, **kw):
            return None
        def forward_qsa(self, *a, **kw):
            raise AssertionError("orig forward_qsa should be replaced")

    class _FakeBackend:
        @staticmethod
        def get_impl_cls():
            return _FakeImpl
        @staticmethod
        def get_builder_cls():
            return None

    class _FakeAttn:
        def _run_qsa(self, *a, **kw):
            return None

    fake_mod = types.SimpleNamespace(
        Qwen4ExpQSAAttention=_FakeAttn,
        Qwen4ExpQSAFlashAttentionBackend=_FakeBackend,
        Qwen4ExpQSAFlashAttentionImpl=_FakeImpl,
        is_flash_attn_varlen_func_available=lambda: False,
    )
    fake_torch = types.SimpleNamespace(Tensor=lambda x: x, bfloat16="bfloat16")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert acl_qwen4.patch_qwen4_qsa_backend(fake_mod) is True

    impl = _FakeImpl()
    kv_cache = _FakeT((2, 8, 16, 1, 256))
    kv_cache._acl_kv512_layout = True
    layer = types.SimpleNamespace(
        indexer=types.SimpleNamespace(token_topk=2048, compress_ratio=4, skip_topk=False),
        _acl_last_selected=None,
        _acl_last_blk513=None,
        _acl_topk_skipped_dense=True,
        topk_indices_buffer=_FakeT((4, 2051), dtype="int32"),
    )
    # Dense chunked prefill with missing query_start_loc -> dense branch cannot return, must fail closed!
    attn_meta = types.SimpleNamespace(
        num_actual_tokens=4,
        max_seq_len=128,
        max_query_len=4,
        seq_lens=_FakeT((2,), dtype="int32"),
        block_table=_FakeT((2, 4), dtype="int32"),
        query_start_loc=None,
        _jittor_acl_seq_lens_exact=None,
        _jittor_acl_query_start_loc_cpu=None,
    )
    with pytest.raises(RuntimeError, match="unpopulated topk_indices_buffer"):
        impl.forward_qsa(
            layer,
            _FakeT((4, 4, 256)),
            _FakeT((4, 1, 256)),
            _FakeT((4, 1, 256)),
            kv_cache,
            attn_meta,
            _FakeT((4, 4, 256)),
            token_to_req=_FakeT((4,), dtype="int32"),
        )



def test_qsa_mtp_cross_threshold_skip_topk_recomputes_and_reuses(monkeypatch):
    """Crossing max_seq_len=budget -> budget+1 (or blk513-only -> skip_topk=True) must recompute fresh top-k."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_qwen4, acl_qwen4_qsa

    monkeypatch.setattr(acl_qwen4, "_acl_active", lambda _jt: True)
    fake_torch = types.SimpleNamespace(Tensor=lambda x: x, bfloat16="bfloat16")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeT:
        def __init__(self, shape, dtype="bfloat16", tag="t"):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)
            self.tag = tag
            self.populated = False
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n
        def __getitem__(self, item):
            new_shape = self.shape[1:] if isinstance(item, int) else self.shape
            s = _FakeT(new_shape, self.dtype, tag=f"{self.tag}_slice")
            s.parent = self
            return s
        def reshape(self, *s):
            return _FakeT(s, self.dtype, tag=self.tag)
        def contiguous(self):
            return self
        def zero_(self):
            return self
        def copy_(self, other):
            return self
        def int32(self):
            return self

    class _FakeImpl:
        def __init__(self):
            self.scale = 1.0
            self.head_size = 256
        def do_kv_cache_update(self, *a, **kw):
            return None
        def forward_qsa(self, *a, **kw):
            raise AssertionError("orig forward_qsa should be replaced")

    class _FakeBackend:
        @staticmethod
        def get_impl_cls():
            return _FakeImpl
        @staticmethod
        def get_builder_cls():
            return None

    class _FakeQSA:
        def _run_qsa(self, *a, **kw):
            raise AssertionError("orig _run_qsa should be replaced")

    fake_mod = types.SimpleNamespace(
        Qwen4ExpQSAAttention=_FakeQSA,
        Qwen4ExpQSAFlashAttentionBackend=_FakeBackend,
        Qwen4ExpQSAFlashAttentionImpl=_FakeImpl,
        is_flash_attn_varlen_func_available=lambda: False,
    )
    assert acl_qwen4.patch_qwen4_qsa_backend(fake_mod) is True

    sparse_calls = []
    dense_calls = []
    monkeypatch.setattr(
        acl_qwen4_qsa,
        "acl_qsa_sparse_paged_attention",
        lambda q, kc, vc, logical_indices, bt, t2r, out, dep_tok=None: sparse_calls.append(logical_indices),
    )
    monkeypatch.setattr(
        acl_qwen4_qsa,
        "acl_qsa_sfa_kv512",
        lambda *a, **kw: (dense_calls.append("sfa"), _FakeT((1, 1, 256)))[1],
    )
    monkeypatch.setattr(
        acl_qwen4_qsa,
        "acl_qsa_dense_blk513",
        lambda *a, **kw: _FakeT((1, 513), "int32", tag="dense_blk513"),
    )
    monkeypatch.setattr(
        acl_qwen4_qsa,
        "acl_qsa_pack_kv512_paged",
        lambda *a, **kw: _FakeT((1, 16, 1, 512), "bfloat16", tag="kv512_pa"),
    )
    from jittor_vllm import triton_attn
    monkeypatch.setattr(triton_attn, "_decode_invariants", lambda *a, **kw: ("inv",))
    monkeypatch.setattr(
        triton_attn,
        "_acl_decode_attention",
        lambda *a, **kw: (dense_calls.append("dec"), _FakeT((1, 1, 256)))[1],
    )
    monkeypatch.setattr(acl_qwen4.jt, "arange", lambda *a, **kw: _FakeT((1,), "int32"), raising=False)
    from jittor_vllm import acl_serving_kernels
    monkeypatch.setattr(acl_serving_kernels, "acl_kv_cache_scatter_5d", lambda *a, **kw: None)
    monkeypatch.setattr(acl_qwen4_qsa, "acl_qsa_scatter_kv512", lambda *a, **kw: None)

    class _FakeIndexer:
        def __init__(self, prefix):
            self.token_topk = 2048
            self.compress_ratio = 4
            self.skip_topk = False
            self.raw_key_cache = types.SimpleNamespace(prefix=prefix)
            self.calls = []
        def __call__(self, hs, pos, out):
            blk_only = bool(acl_qwen4_qsa._QSA_SFA_BLK513_ONLY_FLAG[0])
            self.calls.append((bool(self.skip_topk), blk_only))
            if self.skip_topk:
                return out
            if blk_only:
                return _FakeT((1, 513), "int32", tag=f"blk513_{len(self.calls)}")
            out.parent.populated = True
            return _FakeT(out.shape, "int32", tag=f"computed_{len(self.calls)}")

    def _make_layer(name, shared_buf, kv512=False):
        l = _FakeQSA()
        l.layer_name = name
        l.prefix = name
        l.indexer = _FakeIndexer(f"{name}.raw")
        l.topk_indices_buffer = shared_buf
        l.kv_cache = _FakeT((2, 4, 16, 1, 256), "bfloat16")
        if kv512:
            l.kv_cache._acl_kv512_layout = True
        l.impl = _FakeImpl()
        return l

    fc_mod = types.ModuleType("vllm.forward_context")
    state = {"meta": None}
    fc_mod.get_forward_context = lambda: types.SimpleNamespace(attn_metadata=state["meta"])
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fc_mod)

    def _meta(layer_name, raw_prefix, max_sl):
        m = types.SimpleNamespace(
            num_actual_tokens=1,
            max_seq_len=max_sl,
            max_query_len=1,
            num_prefills=0,
            seq_lens=_FakeT((1,), "int32"),
            query_start_loc=_FakeT((2,), "int32"),
            query_start_loc_cpu=types.SimpleNamespace(numpy=lambda: [0, 1]),
            _seq_lens_cpu=types.SimpleNamespace(numpy=lambda: [max_sl]),
            _jittor_acl_seq_lens_exact=[max_sl],
            _jittor_acl_query_start_loc_cpu=[0, 1],
            block_table=_FakeT((1, 4), "int32"),
            slot_mapping=_FakeT((1,), "int64"),
        )
        side = types.SimpleNamespace(token_to_req=_FakeT((1,), "int32"))
        return {layer_name: m, raw_prefix: side}

    q = _FakeT((1, 1, 256))
    k = _FakeT((1, 1, 256))
    v = _FakeT((1, 1, 256))
    out = _FakeT((1, 1, 256))

    # Scenario 1: Same MTP layer crosses 2048 -> 2049 with skip_topk=True
    mtp_buf = _FakeT((8, 2048), "int32", tag="mtp_buf")
    mtp_layer = _make_layer("mtp.layers.0.self_attn", mtp_buf)
    state["meta"] = _meta(mtp_layer.layer_name, mtp_layer.indexer.raw_key_cache.prefix, 2048)
    mtp_layer._run_qsa(q, q, q, k, v, out)
    assert mtp_layer.indexer.calls == [(True, False)]
    assert mtp_buf.populated is False
    assert getattr(mtp_buf, "_acl_topk_buf_unpopulated", False) is True

    mtp_layer.indexer.skip_topk = True
    state["meta"] = _meta(mtp_layer.layer_name, mtp_layer.indexer.raw_key_cache.prefix, 2049)
    mtp_layer._run_qsa(q, q, q, k, v, out)
    assert mtp_layer.indexer.calls == [(True, False), (False, False)]
    assert mtp_layer.indexer.skip_topk is True
    assert mtp_buf.populated is True
    assert getattr(mtp_buf, "_acl_topk_buf_unpopulated", False) is False
    assert sparse_calls[-1].tag == "computed_2"

    # Step 3 (2050, skip_topk=True): buffer is now valid -> reuses without recomputing!
    state["meta"] = _meta(mtp_layer.layer_name, mtp_layer.indexer.raw_key_cache.prefix, 2050)
    mtp_layer._run_qsa(q, q, q, k, v, out)
    assert mtp_layer.indexer.calls == [(True, False), (False, False), (True, False)]
    assert sparse_calls[-1].tag == "mtp_buf_slice"

    # Scenario 2: Shared buffer across layers after blk513-only (KV512) -> consumer recomputes!
    shared_buf = _FakeT((8, 2048), "int32", tag="shared_buf")
    layer_a = _make_layer("model.layers.0.self_attn", shared_buf, kv512=True)
    layer_b = _make_layer("mtp.layers.1.self_attn", shared_buf, kv512=False)
    state["meta"] = _meta(layer_a.layer_name, layer_a.indexer.raw_key_cache.prefix, 2049)
    layer_a._run_qsa(q, q, q, k, v, out)
    assert layer_a.indexer.calls == [(False, True)]
    assert shared_buf.populated is False
    assert getattr(shared_buf, "_acl_topk_buf_unpopulated", False) is True

    layer_b.indexer.skip_topk = True
    state["meta"] = _meta(layer_b.layer_name, layer_b.indexer.raw_key_cache.prefix, 2049)
    layer_b._run_qsa(q, q, q, k, v, out)
    assert layer_b.indexer.calls == [(False, False)]
    assert layer_b.indexer.skip_topk is True
    assert shared_buf.populated is True
    assert sparse_calls[-1].tag == "computed_1"

    # Scenario 3: Untouched external pre-populated buffer with skip_topk=True reuses directly.
    ext_buf = _FakeT((8, 2048), "int32", tag="ext_buf")
    ext_buf.populated = True
    layer_ext = _make_layer("mtp.layers.2.self_attn", ext_buf)
    layer_ext.indexer.skip_topk = True
    state["meta"] = _meta(layer_ext.layer_name, layer_ext.indexer.raw_key_cache.prefix, 2049)
    layer_ext._run_qsa(q, q, q, k, v, out)
    assert layer_ext.indexer.calls == [(True, False)]
    assert sparse_calls[-1].tag == "ext_buf_slice"


def test_qsa_shared_slots_buffer_cross_layer_safety(monkeypatch):
    """Shared __slots__ buffers (with or without __weakref__) never expose unpopulated indices across layers."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_qwen4, acl_qwen4_qsa, acl_serving_kernels, triton_attn

    monkeypatch.setattr(acl_qwen4, "_acl_active", lambda _jt: True)
    fake_torch = types.SimpleNamespace(Tensor=lambda x: x, bfloat16="bfloat16")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeT:
        def __init__(self, shape, dtype="bfloat16", tag="t"):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)
            self.tag = tag
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n
        def __getitem__(self, item):
            return _FakeT(self.shape[1:] if isinstance(item, int) else self.shape, self.dtype, tag=f"{self.tag}_s")
        def reshape(self, *s):
            return _FakeT(s, self.dtype, tag=self.tag)
        def contiguous(self):
            return self
        def zero_(self):
            return self
        def copy_(self, other):
            return self
        def int32(self):
            return self

    class _SlotsWeakBuf:
        __slots__ = ("__weakref__", "shape", "dtype", "ndim", "tag", "populated")
        def __init__(self, tag):
            self.shape = (8, 2048)
            self.dtype = "int32"
            self.ndim = 2
            self.tag = tag
            self.populated = False
        def __getitem__(self, item):
            s = _FakeT(self.shape, self.dtype, tag=f"{self.tag}_slice")
            s.parent = self
            return s

    class _SlotsBareBuf:
        __slots__ = ("shape", "dtype", "ndim", "tag", "populated")
        def __init__(self, tag):
            self.shape = (8, 2048)
            self.dtype = "int32"
            self.ndim = 2
            self.tag = tag
            self.populated = False
        def __getitem__(self, item):
            s = _FakeT(self.shape, self.dtype, tag=f"{self.tag}_slice")
            s.parent = self
            return s

    class _FakeImpl:
        def __init__(self):
            self.scale = 1.0
            self.head_size = 256
        def do_kv_cache_update(self, *a, **kw):
            return None
        def forward_qsa(self, *a, **kw):
            raise AssertionError("should be patched")

    class _FakeBackend:
        @staticmethod
        def get_impl_cls():
            return _FakeImpl
        @staticmethod
        def get_builder_cls():
            return None

    class _FakeQSA:
        def _run_qsa(self, *a, **kw):
            raise AssertionError("should be patched")

    fake_mod = types.SimpleNamespace(
        Qwen4ExpQSAAttention=_FakeQSA,
        Qwen4ExpQSAFlashAttentionBackend=_FakeBackend,
        Qwen4ExpQSAFlashAttentionImpl=_FakeImpl,
        is_flash_attn_varlen_func_available=lambda: False,
    )
    assert acl_qwen4.patch_qwen4_qsa_backend(fake_mod) is True

    sparse_calls = []
    monkeypatch.setattr(acl_qwen4_qsa, "acl_qsa_sparse_paged_attention", lambda q, kc, vc, li, *a, **kw: sparse_calls.append(li))
    monkeypatch.setattr(acl_qwen4_qsa, "acl_qsa_sfa_kv512", lambda *a, **kw: _FakeT((1, 1, 256)))
    monkeypatch.setattr(acl_qwen4_qsa, "acl_qsa_dense_blk513", lambda *a, **kw: _FakeT((1, 513), "int32"))
    monkeypatch.setattr(acl_qwen4_qsa, "acl_qsa_pack_kv512_paged", lambda *a, **kw: _FakeT((1, 16, 1, 512)))
    monkeypatch.setattr(acl_qwen4_qsa, "acl_qsa_scatter_kv512", lambda *a, **kw: None)
    monkeypatch.setattr(acl_serving_kernels, "acl_kv_cache_scatter_5d", lambda *a, **kw: None)
    monkeypatch.setattr(triton_attn, "_decode_invariants", lambda *a, **kw: ("inv",))
    monkeypatch.setattr(triton_attn, "_acl_decode_attention", lambda *a, **kw: _FakeT((1, 1, 256)))
    monkeypatch.setattr(acl_qwen4.jt, "arange", lambda *a, **kw: _FakeT((1,), "int32"), raising=False)

    class _FakeIndexer:
        def __init__(self, prefix):
            self.token_topk = 2048
            self.compress_ratio = 4
            self.skip_topk = False
            self.raw_key_cache = types.SimpleNamespace(prefix=prefix)
            self.calls = []
        def __call__(self, hs, pos, out):
            blk_only = bool(acl_qwen4_qsa._QSA_SFA_BLK513_ONLY_FLAG[0])
            self.calls.append((bool(self.skip_topk), blk_only))
            if self.skip_topk:
                return out
            if blk_only:
                return _FakeT((1, 513), "int32", tag="blk513")
            out.parent.populated = True
            return _FakeT(out.shape, "int32", tag="computed")

    def _make_layer(name, buf, kv512=False):
        l = _FakeQSA()
        l.layer_name = name
        l.prefix = name
        l.indexer = _FakeIndexer(f"{name}.raw")
        l.topk_indices_buffer = buf
        l.kv_cache = _FakeT((2, 4, 16, 1, 256), "bfloat16")
        if kv512:
            l.kv_cache._acl_kv512_layout = True
        l.impl = _FakeImpl()
        return l

    fc_mod = types.ModuleType("vllm.forward_context")
    state = {"meta": None}
    fc_mod.get_forward_context = lambda: types.SimpleNamespace(attn_metadata=state["meta"])
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fc_mod)

    def _meta(layer_name, raw_prefix, max_sl):
        m = types.SimpleNamespace(
            num_actual_tokens=1,
            max_seq_len=max_sl,
            max_query_len=1,
            num_prefills=0,
            seq_lens=_FakeT((1,), "int32"),
            query_start_loc=_FakeT((2,), "int32"),
            block_table=_FakeT((1, 4), "int32"),
            slot_mapping=_FakeT((1,), "int64"),
        )
        return {layer_name: m, raw_prefix: types.SimpleNamespace(token_to_req=_FakeT((1,), "int32"))}

    q = k = v = out = _FakeT((1, 1, 256))

    # Case A: __slots__ WITH __weakref__ -> WeakSet tracks across layers for both dense-2048 and blk513-only
    for mode, max_sl_a, kv512_a in (("dense", 2048, False), ("blk513", 2049, True)):
        wbuf = _SlotsWeakBuf(f"weak_{mode}")
        la = _make_layer(f"model.layers.0.{mode}", wbuf, kv512=kv512_a)
        lb = _make_layer(f"mtp.layers.0.{mode}", wbuf, kv512=False)
        state["meta"] = _meta(la.layer_name, la.indexer.raw_key_cache.prefix, max_sl_a)
        la._run_qsa(q, q, q, k, v, out)
        assert wbuf.populated is False
        assert id(wbuf) in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS

        lb.indexer.skip_topk = True
        state["meta"] = _meta(lb.layer_name, lb.indexer.raw_key_cache.prefix, 2049)
        lb._run_qsa(q, q, q, k, v, out)
        assert lb.indexer.calls == [(False, False)]
        assert lb.indexer.skip_topk is True
        assert wbuf.populated is True
        assert id(wbuf) not in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS

    # Case B: bare __slots__ WITHOUT __weakref__ -> producer MUST populate buffer (never skip!)
    for mode, max_sl_a, kv512_a in (("dense", 2048, False), ("blk513", 2049, True)):
        bbuf = _SlotsBareBuf(f"bare_{mode}")
        la = _make_layer(f"model.layers.1.{mode}", bbuf, kv512=kv512_a)
        lb = _make_layer(f"mtp.layers.1.{mode}", bbuf, kv512=False)
        state["meta"] = _meta(la.layer_name, la.indexer.raw_key_cache.prefix, max_sl_a)
        la._run_qsa(q, q, q, k, v, out)
        assert la.indexer.calls == [(False, False)]
        assert bbuf.populated is True

        lb.indexer.skip_topk = True
        state["meta"] = _meta(lb.layer_name, lb.indexer.raw_key_cache.prefix, 2049)
        lb._run_qsa(q, q, q, k, v, out)
        assert lb.indexer.calls == [(True, False)]
        assert bbuf.populated is True

    # Case C: Two distinct __slots__+__weakref__ buffers with IDENTICAL __hash__ and __eq__==True
    # must stay isolated by object identity (clearing buf_a must NEVER clear buf_b).
    class _EqualSlotsWeakBuf:
        __slots__ = ("__weakref__", "shape", "dtype", "ndim", "tag", "populated")
        def __init__(self, tag):
            self.shape = (8, 2048)
            self.dtype = "int32"
            self.ndim = 2
            self.tag = tag
            self.populated = False
        def __hash__(self):
            return 42
        def __eq__(self, other):
            return isinstance(other, _EqualSlotsWeakBuf)
        def __getitem__(self, item):
            s = _FakeT(self.shape, self.dtype, tag=f"{self.tag}_slice")
            s.parent = self
            return s

    for mode, max_sl_a, kv512_a in (("dense", 2048, False), ("blk513", 2049, True)):
        buf_a = _EqualSlotsWeakBuf(f"eq_a_{mode}")
        buf_b = _EqualSlotsWeakBuf(f"eq_b_{mode}")
        assert buf_a == buf_b and hash(buf_a) == hash(buf_b) and buf_a is not buf_b
        pa = _make_layer(f"model.layers.2.{mode}", buf_a, kv512=kv512_a)
        pb = _make_layer(f"model.layers.3.{mode}", buf_b, kv512=kv512_a)
        ca = _make_layer(f"mtp.layers.2.{mode}", buf_a, kv512=False)
        cb = _make_layer(f"mtp.layers.3.{mode}", buf_b, kv512=False)

        state["meta"] = _meta(pa.layer_name, pa.indexer.raw_key_cache.prefix, max_sl_a)
        pa._run_qsa(q, q, q, k, v, out)
        state["meta"] = _meta(pb.layer_name, pb.indexer.raw_key_cache.prefix, max_sl_a)
        pb._run_qsa(q, q, q, k, v, out)
        assert id(buf_a) in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS
        assert id(buf_b) in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS

        # Consumer A clears buf_a only; buf_b MUST remain marked unpopulated!
        ca.indexer.skip_topk = True
        state["meta"] = _meta(ca.layer_name, ca.indexer.raw_key_cache.prefix, 2049)
        ca._run_qsa(q, q, q, k, v, out)
        assert ca.indexer.calls == [(False, False)] and buf_a.populated is True
        assert id(buf_a) not in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS
        assert id(buf_b) in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS and buf_b.populated is False

        # Consumer B MUST still recompute buf_b (never read unpopulated b_slice)!
        cb.indexer.skip_topk = True
        state["meta"] = _meta(cb.layer_name, cb.indexer.raw_key_cache.prefix, 2049)
        cb._run_qsa(q, q, q, k, v, out)
        assert cb.indexer.calls == [(False, False)] and buf_b.populated is True
        assert id(buf_b) not in acl_qwen4._ACL_UNPOPULATED_TOPK_REFS

    # Case D: buf=None passes out=None to indexer without crashing on None[:num_tokens]
    lnone = _make_layer("model.layers.4.none", None, kv512=False)
    seen_out = []
    def _none_idx(hs, pos, out_arg):
        seen_out.append((bool(lnone.indexer.skip_topk), out_arg))
        return _FakeT((1, 2048), "int32", tag="none_computed")
    lnone.indexer = type("_NIdx", (), {
        "token_topk": 2048, "compress_ratio": 4, "skip_topk": False,
        "raw_key_cache": types.SimpleNamespace(prefix="model.layers.4.none.raw"),
        "__call__": lambda _s, hs, pos, out_arg: _none_idx(hs, pos, out_arg),
    })()
    state["meta"] = _meta(lnone.layer_name, lnone.indexer.raw_key_cache.prefix, 2048)
    lnone._run_qsa(q, q, q, k, v, out)
    assert seen_out == [(False, None)]


def test_qwen4_decoder_mc2_guard_scopes_disable_without_global_env(monkeypatch):
    """patch_qwen4_model_mc2_guard disables KFC MC2 only on Qwen4ExpDecoderLayer children."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_fp8, acl_qwen4

    monkeypatch.setattr(acl_qwen4, "_acl_active", lambda _jt: True)
    monkeypatch.delenv("JITTOR_VLLM_ACL_MC2", raising=False)

    class _FakeRow:
        def __init__(self):
            self.input_is_parallel = True

    class _FakeDec:
        def __init__(self):
            self.out_proj = _FakeRow()
        def modules(self):
            return [self, self.out_proj]

    fake_mod = types.SimpleNamespace(Qwen4ExpDecoderLayer=_FakeDec)
    assert acl_qwen4.patch_qwen4_model_mc2_guard(fake_mod) is True
    q4_dec = _FakeDec()
    other_row = _FakeRow()
    assert acl_fp8._acl_mc2_enabled_for_layer(q4_dec.out_proj) is False
    assert acl_fp8._acl_mc2_enabled_for_layer(other_row) is True
    monkeypatch.setenv("JITTOR_VLLM_ACL_MC2", "force")
    assert acl_fp8._acl_mc2_enabled_for_layer(q4_dec.out_proj) is True
    monkeypatch.setenv("JITTOR_VLLM_ACL_MC2", "0")
    assert acl_fp8._acl_mc2_enabled_for_layer(other_row) is False


def test_unquantized_moe_acl_native_bf16_contracts(monkeypatch):
    """UnquantizedFusedMoEMethod patches native BF16 cleanly with RL update & strict guards."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_qwen4_moe

    # 1. Non-ACL isolation: returns False and leaves class untouched
    monkeypatch.setattr(acl_qwen4_moe, "_acl_active", lambda _jt: False)
    class _Base:
        def __init__(self, moe):
            self.moe = moe
            self.moe_kernel = None
        def process_weights_after_loading(self, layer):
            layer._base_proc = True
    class _NonAclU(_Base):
        @property
        def supports_eplb(self): return True
        def apply(self, *a, **k): return "orig"
    orig_non_acl_apply = _NonAclU.apply
    m_off = types.SimpleNamespace(UnquantizedFusedMoEMethod=_NonAclU)
    assert acl_qwen4_moe.patch_unquantized_moe_acl(m_off) is False
    assert _NonAclU.apply is orig_non_acl_apply

    # 2. ACL active: test mode default (native BF16 stays bf16_nz even at TP=2!),
    #    1-shot NZ permute bit-identity, RL weight update address stability, and fail-closed guards.
    monkeypatch.setattr(acl_qwen4_moe, "_acl_active", lambda _jt: True)
    monkeypatch.delenv("JITTOR_ACL_MOE_MODE", raising=False)
    monkeypatch.delenv("JT_ACL_MOE_MODE", raising=False)
    assert acl_qwen4_moe.acl_moe_mode(is_fp8=False) == "bf16_nz"

    class _FakeArr:
        def __init__(self, arr, dtype="bfloat16"):
            self._arr = np.asarray(arr)
            self.dtype = dtype
            self.device = "acl:0"
        @property
        def shape(self): return self._arr.shape
        def numel(self): return self._arr.size
        def reshape(self, *sh):
            shape = sh[0] if len(sh) == 1 and isinstance(sh[0], tuple) else sh
            return _FakeArr(self._arr.reshape(shape), self.dtype)
        def permute(self, *axes): return _FakeArr(np.transpose(self._arr, axes), self.dtype)
        def contiguous(self): return _FakeArr(np.ascontiguousarray(self._arr), self.dtype)
        def stop_grad(self): return self
        def copy_(self, other):
            self._arr[...] = other._arr
            return self
        def __getitem__(self, item): return _FakeArr(self._arr[item], self.dtype)

    class _FakeParam:
        def __init__(self, arr, dtype="bfloat16"):
            self._var = _FakeArr(arr, dtype)
            self.data = self._var
            self.dtype = dtype
            self.device = "acl:0"
        def numel(self): return self._var.numel()

    fake_torch = types.SimpleNamespace(
        bfloat16="bfloat16",
        empty=lambda shape, dtype=None, device=None: _FakeArr(np.empty(shape, dtype=np.float32), dtype or "bfloat16"),
        zeros=lambda shape, dtype=None, device=None: _FakeArr(np.zeros(shape, dtype=np.float32), dtype or "bfloat16"),
        Tensor=lambda v: v,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(acl_qwen4_moe.jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(acl_qwen4_moe.jt, "gc", lambda *a, **k: None, raising=False)

    class _NoGrad:
        def __enter__(self): return None
        def __exit__(self, *a): return False
    monkeypatch.setattr(acl_qwen4_moe.jt, "no_grad", lambda: _NoGrad(), raising=False)

    # Verify 1-shot direct [E, N, K] -> FRACTAL_NZ matches 2-step [E, K, N] -> FRACTAL_NZ bit-for-bit
    E, I, H = 2, 16, 32
    raw13 = np.arange(E * 2 * I * H, dtype=np.int32).reshape(E, 2 * I, H)
    raw2 = np.arange(E * H * I, dtype=np.int32).reshape(E, H, I)
    nz13, sc13 = acl_qwen4_moe.pack_bf16_experts_to_nz(_FakeArr(raw13), mode="bf16_nz")
    assert sc13 is None
    ref13 = raw13.transpose(0, 2, 1).reshape(E, H // 16, 16, (2 * I) // 16, 16).transpose(0, 3, 1, 2, 4)
    assert np.array_equal(nz13._arr, ref13)

    class _UnqMethod(_Base):
        def __init__(self, moe):
            super().__init__(moe)
            self._orig_init_called = True
        @property
        def supports_eplb(self): return True
        @property
        def is_monolithic(self): return True
        @property
        def topk_indices_dtype(self): return "int64"
        def process_weights_after_loading(self, layer):
            layer._orig_proc_called = True
        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            return ("orig_apply", layer)

    mod = types.SimpleNamespace(UnquantizedFusedMoEMethod=_UnqMethod)
    assert acl_qwen4_moe.patch_unquantized_moe_acl(mod) is True
    assert acl_qwen4_moe.patch_unquantized_moe_acl(mod) is False

    moe_ok = types.SimpleNamespace(
        is_act_and_mul=True, has_bias=False, ep_size=1, w13_num_shards=2,
        moe_parallel_config=types.SimpleNamespace(enable_eplb=False),
    )
    m = _UnqMethod(moe_ok)
    assert m._acl_moe_eligible is True
    assert m.supports_eplb is False
    assert m.is_monolithic is False
    assert m.topk_indices_dtype is None

    layer = types.SimpleNamespace(
        w13_weight=_FakeParam(raw13),
        w2_weight=_FakeParam(raw2),
        activation="silu",
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    m.process_weights_after_loading(layer)
    assert layer._acl_moe_packed is True
    assert layer._acl_moe_mode == "bf16_nz"
    assert layer._acl_num_experts == E and layer._acl_hidden_size == H and layer._acl_inter_size == I
    assert layer.w13_weight.data.numel() == 0

    # Calling process_weights_after_loading again with freed static params is a safe no-op
    orig_w13_obj = layer._acl_w13_nz
    orig_w2_obj = layer._acl_w2_nz
    orig_w13_ptr = layer._acl_w13_nz._arr.ctypes.data
    orig_w2_ptr = layer._acl_w2_nz._arr.ctypes.data
    m.process_weights_after_loading(layer)
    assert layer._acl_w13_nz is orig_w13_obj
    assert layer._acl_w13_nz._arr.ctypes.data == orig_w13_ptr

    # Sharded RL reload WITHOUT replacing Parameter: weight_loader auto-restages freed (0,)
    # param from packed NZ (preserving untouched experts bit-identically!), applies shard slice,
    # updates packed buffer IN PLACE at identical storage address, and frees staging back to (0,).
    def _shard_loader(param, shard, expert_id, start, end):
        param.data[expert_id, start:end].copy_(shard)
    layer.w13_weight.weight_loader = _shard_loader
    # Re-attach reload wrapper cleanly via one round-trip, or test fresh layer with weight_loader from start
    shard_layer = types.SimpleNamespace(
        w13_weight=_FakeParam(raw13.copy()),
        w2_weight=_FakeParam(raw2.copy()),
        activation="silu",
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    shard_layer.w13_weight.weight_loader = _shard_loader
    shard_layer.w2_weight.weight_loader = _shard_loader
    m.process_weights_after_loading(shard_layer)
    assert shard_layer.w13_weight.data.shape == (0,)
    s_w13_obj = shard_layer._acl_w13_nz
    s_w2_obj = shard_layer._acl_w2_nz
    s_w13_ptr = s_w13_obj._arr.ctypes.data
    s_w2_ptr = s_w2_obj._arr.ctypes.data

    # Partial sharded update on expert 0 rows [0:16] of w13 ONLY (w2 untouched!)
    new_shard = _FakeArr(np.full((16, H), 999, dtype=np.int32))
    shard_layer.w13_weight.weight_loader(shard_layer.w13_weight, new_shard, 0, 0, 16)
    assert shard_layer.w13_weight.data.shape == (E, 2 * I, H)
    assert shard_layer.w2_weight.data.shape == (0,)
    m.process_weights_after_loading(shard_layer)
    # Packed buffer identity & raw data pointer MUST stay identical (ACLGraph-safe)
    assert shard_layer._acl_w13_nz is s_w13_obj
    assert shard_layer._acl_w13_nz._arr.ctypes.data == s_w13_ptr
    assert shard_layer._acl_w2_nz is s_w2_obj
    assert shard_layer._acl_w2_nz._arr.ctypes.data == s_w2_ptr
    assert shard_layer.w13_weight.data.shape == (0,)
    expected_raw13 = raw13.copy()
    expected_raw13[0, 0:16] = 999
    expected_nz13 = expected_raw13.transpose(0, 2, 1).reshape(E, H // 16, 16, (2 * I) // 16, 16).transpose(0, 3, 1, 2, 4)
    assert np.array_equal(shard_layer._acl_w13_nz._arr, expected_nz13)
    # Untouched expert 1 stayed bit-identical!
    assert np.array_equal(shard_layer._acl_w13_nz._arr[1], ref13[1])

    # Second consecutive sharded update via layer.weight_loader also works!
    shard_layer.weight_loader = _shard_loader
    acl_qwen4_moe._install_reload_weight_loaders(
        shard_layer, shard_layer.w13_weight, shard_layer.w2_weight,
        E, H, I, "bfloat16", "acl:0", "bfloat16", "acl:0",
    )
    new_shard2 = _FakeArr(np.full((16, H), 777, dtype=np.int32))
    shard_layer.weight_loader(shard_layer.w13_weight, new_shard2, 1, 16, 32)
    m.process_weights_after_loading(shard_layer)
    assert shard_layer._acl_w13_nz is s_w13_obj
    assert shard_layer._acl_w13_nz._arr.ctypes.data == s_w13_ptr
    expected_raw13[1, 16:32] = 777
    expected_nz13_2 = expected_raw13.transpose(0, 2, 1).reshape(E, H // 16, 16, (2 * I) // 16, 16).transpose(0, 3, 1, 2, 4)
    assert np.array_equal(shard_layer._acl_w13_nz._arr, expected_nz13_2)
    assert shard_layer.w13_weight.data.shape == (0,)

    # Full Parameter replacement update also updates packed buffers IN PLACE and frees staging
    layer.w13_weight = _FakeParam(raw13 + 7)
    layer.w2_weight = _FakeParam(raw2 + 3)
    m.process_weights_after_loading(layer)
    assert layer._acl_w13_nz is orig_w13_obj
    assert layer._acl_w2_nz is orig_w2_obj
    assert layer._acl_w13_nz._arr.ctypes.data == orig_w13_ptr
    assert layer._acl_w2_nz._arr.ctypes.data == orig_w2_ptr
    assert np.array_equal(layer._acl_w13_nz._arr, ref13 + 7)
    assert layer.w13_weight.data.shape == (0,)

    # Regression for R2 P1-2: replaced Parameter with NO weight_loader on a layer with NO layer.weight_loader
    # must reject sharding kwargs / mismatched shard shapes instead of broadcast-copying across all experts!
    with pytest.raises(ValueError, match="sharding arguments"):
        layer.w13_weight.weight_loader(layer.w13_weight, new_shard, expert_id=0, shard_id="w1")
    with pytest.raises(ValueError, match="shape mismatch"):
        layer.w13_weight.weight_loader(layer.w13_weight, new_shard)
    assert layer.w13_weight.data.shape == (0,)
    # Exact full-tensor copy with no shard args succeeds cleanly
    layer.w13_weight.weight_loader(layer.w13_weight, _FakeArr(raw13 + 11))
    m.process_weights_after_loading(layer)
    assert np.array_equal(layer._acl_w13_nz._arr, ref13 + 11)
    assert layer.w13_weight.data.shape == (0,)

    # Replaced Parameter with NO weight_loader on shard_layer (which HAS layer.weight_loader)
    # delegates sharded calls cleanly to the original layer.weight_loader!
    shard_layer.w13_weight = _FakeParam(expected_raw13.copy())
    m.process_weights_after_loading(shard_layer)
    assert shard_layer.w13_weight.data.shape == (0,)
    new_shard3 = _FakeArr(np.full((16, H), 555, dtype=np.int32))
    shard_layer.w13_weight.weight_loader(shard_layer.w13_weight, new_shard3, 0, 16, 32)
    m.process_weights_after_loading(shard_layer)
    expected_raw13[0, 16:32] = 555
    expected_nz13_3 = expected_raw13.transpose(0, 2, 1).reshape(E, H // 16, 16, (2 * I) // 16, 16).transpose(0, 3, 1, 2, 4)
    assert np.array_equal(shard_layer._acl_w13_nz._arr, expected_nz13_3)

    # Regression for R2 P1-1: w8a8_nz mode fails closed on sharded reload after freeing raw weights
    # (never zero-inits staging and silently wipes untouched experts!)
    w8_layer = types.SimpleNamespace(
        _acl_moe_mode="w8a8_nz",
        _acl_w13_nz=orig_w13_obj,
        _acl_w2_nz=orig_w2_obj,
        _acl_num_experts=E,
        _acl_hidden_size=H,
        _acl_inter_size=I,
        w13_weight=_FakeParam(np.empty((0,), dtype=np.float32)),
        w2_weight=_FakeParam(np.empty((0,), dtype=np.float32)),
    )
    w8_layer.w13_weight.weight_loader = _shard_loader
    acl_qwen4_moe._install_reload_weight_loaders(
        w8_layer, w8_layer.w13_weight, w8_layer.w2_weight,
        E, H, I, "bfloat16", "acl:0", "bfloat16", "acl:0",
    )
    with pytest.raises(NotImplementedError, match="bf16_nz"):
        w8_layer.w13_weight.weight_loader(w8_layer.w13_weight, new_shard, 0, 0, 16)
    assert w8_layer.w13_weight.data.shape == (0,)

    # _prepare_acl_moe_inputs rejects unaligned hidden sizes (e.g., H=33 or 47 against H=32 NZ weights)
    for bad_h in (33, 47):
        with pytest.raises(ValueError, match="aligned positive dims"):
            acl_qwen4_moe._prepare_acl_moe_inputs(
                _FakeArr(np.zeros((2, bad_h), dtype=np.float32)),
                layer._acl_w13_nz,
                layer._acl_w2_nz,
                _FakeArr(np.ones((2, 1), dtype=np.float32)),
                _FakeArr(np.zeros((2, 1), dtype=np.int32), dtype="int32"),
                E, I, "bfloat16", "test_moe",
            )

    # Unsupported layer activation fails closed
    bad_layer = types.SimpleNamespace(
        w13_weight=_FakeParam(raw13), w2_weight=_FakeParam(raw2),
        activation="gelu", apply_router_weight_on_input=False, expert_map=None,
    )
    with pytest.raises(NotImplementedError):
        m.process_weights_after_loading(bad_layer)

    # Unsupported moe_config (e.g., has_bias=True) delegates cleanly to original
    moe_bias = types.SimpleNamespace(
        is_act_and_mul=True, has_bias=True, ep_size=1, w13_num_shards=2,
        moe_parallel_config=types.SimpleNamespace(enable_eplb=False),
    )
    m_bias = _UnqMethod(moe_bias)
    assert m_bias._acl_moe_eligible is False
    assert m_bias.supports_eplb is True


def test_block_table_col0_preserves_acl_bt_obj_and_qsa_unpacks_10_tuple(monkeypatch):
    """BlockTable cached prefix view carries both _acl_bt_obj and _jittor_acl_bt_col0,
    and QSA select_paged_tokens unpacks 10-element _acl_qsa_host_meta without ValueError."""
    from jittor_vllm import acl_platform, acl_qwen4_qsa

    monkeypatch.setattr(acl_platform, "_acl_active", lambda _jt: True)

    class _View:
        def __init__(self):
            self.var_ptr = 12345

    class _FakeBT:
        def __init__(self):
            self.block_table = types.SimpleNamespace(
                gpu=_View(),
                np=np.array([[10, 11], [20, 21]], dtype=np.int32),
            )
        def get_device_tensor(self, num_reqs):
            return _View()

    monkeypatch.setattr("jittor_vllm.buffers._cached_prefix_view", lambda gpu, n: _View())
    bt_mod = types.SimpleNamespace(BlockTable=_FakeBT)
    assert acl_platform.patch_block_table_acl_col0(bt_mod) is True
    bt = _FakeBT()
    dev_t = bt.get_device_tensor(2)
    assert getattr(dev_t, "_acl_bt_obj", None) is bt
    assert list(getattr(dev_t, "_jittor_acl_bt_col0")) == [10, 20]

    # Verify QSA source uses slice hm[1:5] instead of fixed 8-element unpacking
    qsa_src = read("acl_qwen4_qsa.py")
    assert "t2r_np, qpos_np, sl_np, pt_np = hm[1:5]" in qsa_src
    assert "_, t2r_np, qpos_np, sl_np, pt_np, _, _, _ = hm" not in qsa_src


def test_hc_gate_mix_rejects_3d_gate(monkeypatch):
    """acl_hc_gate_mix strictly requires 2D gate shape (N, DIM)."""
    from jittor_vllm import acl_qwen4_hc

    class _DummyVar:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = "bfloat16"
        def _storage_is_contiguous(self): return True
        def contiguous(self): return self

    monkeypatch.setattr(acl_qwen4_hc, "_to_jt_contig", lambda t: t)
    with pytest.raises(ValueError, match="gate shape"):
        acl_qwen4_hc.acl_hc_gate_mix(_DummyVar((2, 64)), _DummyVar((2, 64, 1)), 4)


def test_qsa_and_ple_kernels_keep_runtime_shapes_dynamic():
    """Verify QSA/PLE jt.code kernels avoid baking dynamic K/NB/num_slots into cuda_src."""
    qsa = read("acl_qwen4_qsa.py")
    assert "_ACLNN_ONLY_HEADER" in qsa
    # score_reduce_mask reads K dynamically from out0->shape[1] so varying seq_lens never trigger g++ compiles
    assert "int32_t K = static_cast<int32_t>(out0->shape[1]);" in qsa
    assert "int32_t NB = static_cast<int32_t>(in0->shape[0]);" in qsa
    assert "int32_t cs_rows = static_cast<int32_t>(in1->shape[0]);" in qsa
    assert "int32_t NB_c = static_cast<int32_t>(in7->shape[0]);" in qsa
    assert "int32_t PS_c = static_cast<int32_t>(in7->shape[1]);" in qsa
    assert "int32_t MB = static_cast<int32_t>(in3->shape[1]);" in qsa

    ple = read("acl_qwen4_ple.py")
    assert ple.count("static_cast<int32_t>(in2->shape[0])") >= 2

    moe = read("acl_qwen4_moe.py")
    assert "acl_asc_qwen4_moe_gated_v1c" in moe


def test_bf16_mc2_skips_m1_large_k_and_keeps_other_shapes(monkeypatch):
    """RowParallelLinear BF16 MC2 avoids CANN 8.5 M=1 K>4096 tiling cliff while keeping M>=2 and small-K."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_fp8, acl_mc2

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.delenv("JITTOR_VLLM_ACL_MC2", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_MC2_MIN_M", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_MC2_MAX_TP", raising=False)
    monkeypatch.delenv("JT_ACL_PACK_BF16_LINEAR", raising=False)

    class _FakeVar:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = shape
            self.dtype = dtype
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

    monkeypatch.setattr(acl_fp8.jt, "Var", _FakeVar, raising=False)

    mc2_calls = []
    orig_calls = []
    monkeypatch.setattr(
        acl_mc2,
        "acl_bf16_matmul_all_reduce",
        lambda x, w, out_n, group_id=0: (mc2_calls.append((x.shape, w.shape, out_n, group_id)), "mc2_out")[1],
    )

    fake_dist = types.SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(distributed=fake_dist))
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    fake_ps = types.SimpleNamespace(
        get_tp_group=lambda: types.SimpleNamespace(
            world_size=2,
            ranks=[0, 1],
            device_group=types.SimpleNamespace(_backend_kind="hccl"),
        )
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_ps)

    class _FakeUnq:
        def apply(self, layer, x, bias=None):
            return "unq"

    class _FakeRow:
        def __init__(self, k, n):
            self.input_is_parallel = True
            self.reduce_results = True
            self.tp_size = 2
            self.bias = None
            self.skip_bias_add = False
            self.return_bias = False
            self._acl_unquant_bf16_w_nd = _FakeVar((n, k))
        def forward(self, input_):
            orig_calls.append(input_.shape)
            return "orig_out"

    fake_mod = types.SimpleNamespace(UnquantizedLinearMethod=_FakeUnq, RowParallelLinear=_FakeRow)
    assert acl_fp8.patch_unquantized_linear_nz(fake_mod) is True

    # M=1, K=8704 -> skips MC2 (falls back to orig ND+AR)
    row_big = _FakeRow(8704, 5120)
    assert row_big.forward(_FakeVar((1, 8704))) == "orig_out"
    assert len(mc2_calls) == 0 and orig_calls == [(1, 8704)]

    # M=16, K=8704 -> uses MC2
    assert row_big.forward(_FakeVar((16, 8704))) == "mc2_out"
    assert len(mc2_calls) == 1 and mc2_calls[-1][0] == (16, 8704)

    # M=1, K=4096 -> uses MC2 (small/medium K does not hit large-K cliff)
    row_mid = _FakeRow(4096, 5120)
    assert row_mid.forward(_FakeVar((1, 4096))) == "mc2_out"
    assert len(mc2_calls) == 2 and mc2_calls[-1][0] == (1, 4096)

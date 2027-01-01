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

def test_gdn_adapter_delegates_to_core_kernels():
    source = read("acl_qwen_gdn.py")
    assert "jtk.acl_gdn_decode_fused(" in source
    assert "jtk.acl_gdn_prefill_chunked(" in source
    assert "jtk.acl_gdn_build_prefill_plan(" in source
    assert "_record_gdn_state_side_effect" in source
    assert "acl_compile_ascendc_kernel" not in source


def test_acl_platform_has_no_raw_ctypes_dma_managers():
    source = read("acl_platform.py")
    assert "libascendcl.so" not in source
    assert "JT_ACL_D2H_META" not in source
    assert "JT_ACL_H2D_META" not in source
    assert '"acl_copy_h2d_async"' in source
    assert '"acl_copy_d2h_async"' in source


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


def test_gdn_adapter_has_no_legacy_prefill_path():
    source = read("acl_qwen_gdn.py")
    assert "def gdn_prefill_chunked(" not in source
    assert "_ASCENDC_GDN_SRC" not in source
    assert "bisheng" not in source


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
    assert "replay_obj._call_signature(_p_tuple, {})" in source
    assert "def _slice_padded(obj):" in source
    assert "slot_src = template_slots if template_slots is not None else original_slots" in source
    assert 'dev_id = int(getattr(getattr(jt, "flags", None), "cuda_device", 0) or 0)' in source


def test_qsa_bounds_layout_and_dependency_contracts():
    qsa = read("acl_qwen4_qsa.py")
    assert "int32_t cs_rows," in qsa
    assert "int64_t _maxp = (int64_t)cs_rows - 1;" in qsa
    assert "acl_lightning_indexer(" in qsa
    assert "acl_sparse_flash_attention(" in qsa
    assert "jt.maximum((sl // int(compress_ratio)).int32(), 1)" in qsa
    assert "_qsa_group_runs_np(" in qsa
    assert "hm[5] == id(page_table)" in qsa
    assert "dep_token=_CACHE_DEP_TOKENS.get(id(comp_kc))" in qsa
    assert "_dep_tok = _CACHE_DEP_TOKENS.get(id(k_cache))" in qsa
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
    assert '"acl_copy_h2d_async"' in plat
    assert '"acl_copy_d2h_async"' in plat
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

def test_deferred_cpu_tensor_concurrency_query_and_release():
    from jittor_vllm.acl_platform import _AclDeferredCpuTensor, _AclDeferredEvent

    wait_calls = [0]
    release_calls = [0]
    ready = [False]
    fail = [False]

    class _FakeHandle:
        def __init__(self, payload, shape=(1, 1), dtype="int64"):
            self._payload = payload
            self.shape = shape
            self.dtype = dtype

        def wait_bytes(self):
            wait_calls[0] += 1
            if fail[0]:
                raise RuntimeError("aclrtSynchronizeEvent failed rc=507001")
            ready[0] = True
            return self._payload

        def query(self):
            return ready[0]

        def release(self):
            release_calls[0] += 1

    # 1. Concurrent dual consumers materialize exactly once and share result
    payload = np.array([[777]], dtype=np.int64).tobytes()
    h1 = _FakeHandle(payload, shape=(1, 1), dtype="int64")
    dt_shared = _AclDeferredCpuTensor(h1)
    ev = _AclDeferredEvent(dt_shared)
    assert ev.query() is False
    barrier = threading.Barrier(2)
    results = [None, None]

    def _reader(idx):
        barrier.wait()
        results[idx] = dt_shared.tolist()

    t1 = threading.Thread(target=_reader, args=(0,))
    t2 = threading.Thread(target=_reader, args=(1,))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert wait_calls[0] == 1
    assert release_calls[0] == 1
    assert results == [[[777]], [[777]]]
    assert ev.query() is True
    assert dt_shared.tolist() == [[777]]

    # 2. Dual consumers on failure both receive the same RuntimeError
    fail[0] = True
    h2 = _FakeHandle(payload, shape=(1, 1), dtype="int64")
    dt_fail = _AclDeferredCpuTensor(h2)
    errs = [None, None]
    barrier2 = threading.Barrier(2)

    def _fail_reader(idx):
        barrier2.wait()
        try:
            dt_fail.tolist()
        except Exception as exc:
            errs[idx] = str(exc)

    t1 = threading.Thread(target=_fail_reader, args=(0,))
    t2 = threading.Thread(target=_fail_reader, args=(1,))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert all("aclrtSynchronizeEvent failed" in e for e in errs)

    # 3. Dropping an unconsumed proxy triggers handle.release()
    fail[0] = False
    before_rel = release_calls[0]
    h3 = _FakeHandle(payload, shape=(1, 1), dtype="int64")
    dt_unused = _AclDeferredCpuTensor(h3)
    del dt_unused
    assert release_calls[0] == before_rel + 1


def test_acl_copy_prefix_async_delegates_to_core_h2d_with_fallback(monkeypatch):
    import jittor as jt
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    import jittor.kernels as jtk
    from jittor_vllm import acl_platform

    monkeypatch.setattr(acl_platform, "_acl_active", lambda _jt: True)
    if not hasattr(jt, "flags"):
        monkeypatch.setattr(jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    else:
        monkeypatch.setattr(jt.flags, "keep_graph", 0, raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_PINNED_H2D", raising=False)

    calls = []

    def _fake_h2d(dst, arr, off=0):
        calls.append(("h2d", dst, arr.shape, str(arr.dtype), off))
        return True

    def _fake_fallback(dst, src):
        calls.append(("fallback", dst, src))
        return True

    monkeypatch.setattr(jtk, "acl_copy_h2d_async", _fake_h2d, raising=False)
    monkeypatch.setattr(jtk, "copy_prefix_async", _fake_fallback, raising=False)

    class _FakeVar:
        dtype = "int32"
        is_cuda = True
        requires_grad = False
        def numel(self): return 16
        def _storage_is_contiguous(self): return True
        def _storage_offset(self): return 0

    monkeypatch.setattr(jt, "Var", _FakeVar, raising=False)
    dst = _FakeVar()
    src = np.arange(4, dtype=np.int32)
    assert acl_platform.acl_copy_prefix_async(dst, src, dst_byte_off=16) is True
    assert calls == [("h2d", dst, (4,), "int32", 16)]

    # OOB offset cleanly declines without calling fallback
    calls.clear()
    assert acl_platform.acl_copy_prefix_async(dst, src, dst_byte_off=60) is False
    assert calls == []

    # When ACL core H2D exists and declines (e.g. pending lazy consumer), NEVER
    # bypass core safety guards by calling raw copy_prefix_async!
    calls.clear()
    monkeypatch.setattr(jtk, "acl_copy_h2d_async", lambda *a, **k: False, raising=False)
    monkeypatch.setattr(jt, "array", lambda a, dtype=None: ("arr", a.shape, dtype), raising=False)
    assert acl_platform.acl_copy_prefix_async(dst, src, dst_byte_off=0) is False
    assert calls == []

    # When core lacks acl_copy_h2d_async (older Jittor core), fallback copy_prefix_async runs
    monkeypatch.setattr(jtk, "acl_copy_h2d_async", None, raising=False)
    assert acl_platform.acl_copy_prefix_async(dst, src, dst_byte_off=0) is True
    assert calls[0][0] == "fallback"

    # D2H submission RuntimeError cleanly falls back to None instead of propagating
    monkeypatch.setattr(
        jtk,
        "acl_copy_d2h_async",
        lambda _t: (_ for _ in ()).throw(RuntimeError("ACL async D2H enqueue failed")),
        raising=False,
    )
    assert acl_platform._enqueue_acl_async_d2h(dst) is None


def test_shared_experts_owner_stack_and_moe_runner_exception_cleanup(monkeypatch):
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_qwen4_moe as mod

    monkeypatch.setattr(mod, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(
        mod, "jtk", types.SimpleNamespace(acl_moe_add_gated_shared=lambda r, s, g: r), raising=False
    )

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
    fake_jtk = types.SimpleNamespace(
        acl_flash_attention=lambda *a, **k: None,
        acl_fused_infer_attention=lambda *a, **k: None,
        acl_sparse_flash_attention=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "jittor.kernels", fake_jtk)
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
    fake_jtk = types.SimpleNamespace(
        acl_flash_attention=lambda *a, **k: None,
        acl_fused_infer_attention=lambda *a, **k: None,
        acl_sparse_flash_attention=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "jittor.kernels", fake_jtk)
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
    fake_jtk = types.SimpleNamespace(
        acl_flash_attention=lambda *a, **k: None,
        acl_fused_infer_attention=lambda *a, **k: None,
        acl_sparse_flash_attention=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "jittor.kernels", fake_jtk)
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
    from contextlib import nullcontext
    monkeypatch.setattr(acl_qwen4_moe.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_qwen4_moe.jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(acl_qwen4_moe.jt, "gc", lambda *a, **k: None, raising=False)

    class _NoGrad:
        def __enter__(self): return None
        def __exit__(self, *a): return False
    monkeypatch.setattr(acl_qwen4_moe.jt, "no_grad", lambda: _NoGrad(), raising=False)

    def _mock_pack(w, mode="bf16_nz", **_kw):
        e_d, n_d, k_d = w.shape
        return _FakeArr(w._arr.reshape(e_d, n_d // 16, 16, k_d // 16, 16).transpose(0, 1, 3, 4, 2).copy()), None

    def _mock_unpack(w_nz, e_d, n_d, k_d):
        return _FakeArr(w_nz._arr.transpose(0, 1, 4, 2, 3).reshape(e_d, n_d, k_d).copy())

    fake_moe_jtk = types.SimpleNamespace(
        acl_pack_moe_weights_nz=_mock_pack,
        acl_unpack_bf16_moe_weights_nz=_mock_unpack,
        acl_fused_moe_bf16_nz=lambda *a, **k: None,
    )
    monkeypatch.setattr(acl_qwen4_moe, "jtk", fake_moe_jtk, raising=False)

    E, I, H = 2, 16, 32
    raw13 = np.arange(E * 2 * I * H, dtype=np.int32).reshape(E, 2 * I, H)
    raw2 = np.arange(E * H * I, dtype=np.int32).reshape(E, H, I)
    nz13, sc13 = acl_qwen4_moe.jtk.acl_pack_moe_weights_nz(_FakeArr(raw13), mode="bf16_nz")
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
    assert "_ACLNN_ONLY_HEADER" not in qsa
    assert "jtk.acl_flash_attention(" in qsa
    assert "jtk.acl_fused_infer_attention(" in qsa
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
    assert "jtk.acl_moe_add_gated_shared(" in moe


def test_bf16_mc2_skips_m1_large_k_and_keeps_other_shapes(monkeypatch):
    """RowParallelLinear BF16 MC2 avoids CANN 8.5 M=1 K>4096 tiling cliff while keeping M>=2 and small-K."""
    if "jittor.kernels" not in sys.modules:
        monkeypatch.setitem(sys.modules, "jittor.kernels", types.ModuleType("jittor.kernels"))
    from jittor_vllm import acl_fp8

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
    fake_jtk = types.SimpleNamespace(
        acl_pack_linear_weight=lambda w: w,
        acl_packed_linear=lambda x, w, k, n, bias=None: x,
        acl_bf16_matmul_all_reduce=lambda x, w, out_n, group_id=0: (
            mc2_calls.append((x.shape, w.shape, out_n, group_id)), "mc2_out"
        )[1],
    )
    monkeypatch.setattr(acl_fp8, "jtk", fake_jtk, raising=False)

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


def test_gdn_compact_remap_preserves_negative_padding_sentinels():
    """Negative padding IDs (-1) must stay -1 rather than colliding on slot 0."""
    import ast
    src_path = Path(__file__).resolve().parents[1] / "jittor_vllm" / "acl_platform.py"
    tree = ast.parse(src_path.read_text())
    remap_fn_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_remap_ids":
            remap_fn_node = node
            break
    assert remap_fn_node is not None
    ns = {}
    exec(compile(ast.Module(body=[remap_fn_node], type_ignores=[]), str(src_path), "exec"), ns)
    from collections import OrderedDict
    builder = types.SimpleNamespace(
        _acl_slot_map=OrderedDict(),
        _acl_free_slots=[1, 2, 3],
        _acl_mamba_slots=4,
    )
    assert ns["_remap_ids"](builder, [7, -1, -1]) == [1, -1, -1]
    assert ns["_remap_ids"](builder, [0, 7, 9, -1]) == [0, 1, 2, -1]


def test_kv512_rejects_non_bf16_and_non_contiguous_storage():
    """KV512 fast path and kernels must enforce contiguous offset-0 bfloat16 caches."""
    from jittor_vllm import acl_qwen4_qsa

    class _BadCache:
        def __init__(self, shape, dtype, contig=True, offset=0):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self._contig = contig
            self._offset = offset
        def _storage_is_contiguous(self): return self._contig
        def _storage_offset(self): return self._offset
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

    for bad in (
        _BadCache((2, 16, 1, 512), "uint8"),
        _BadCache((2, 16, 1, 512), "float16"),
        _BadCache((2, 16, 1, 512), "bfloat16", contig=False),
        _BadCache((2, 16, 1, 512), "bfloat16", offset=16),
        _BadCache((2, 16, 1, 256), "bfloat16"),
    ):
        with pytest.raises(ValueError):
            acl_qwen4_qsa._validate_kv512_bf16_cache(bad, "test_kv512")


def test_core_capability_guards_decline_on_old_jittor_core(monkeypatch):
    """ACL adapters must return False cleanly when Jittor core lacks new ops."""
    from jittor_vllm import acl_fp8, acl_qwen4_moe, acl_qwen_gdn
    empty_jtk = types.SimpleNamespace()
    for mod in (acl_fp8, acl_qwen4_moe, acl_qwen_gdn):
        monkeypatch.setattr(mod, "_acl_active", lambda _jt: True)
        monkeypatch.setattr(mod, "jtk", empty_jtk, raising=False)
    dummy = types.SimpleNamespace(
        QwenGatedDeltaNetAttention=type("G", (), {}),
        Fp8MoEMethod=type("F", (), {}),
        UnquantizedFusedMoEMethod=type("U", (), {}),
        Fp8LinearMethod=type("L", (), {}),
        UnquantizedLinearMethod=type("UL", (), {"apply": lambda *a: None}),
        fused_topk=lambda *a: None,
        MoERunner=type("M", (), {"forward": lambda *a: None}),
    )
    assert acl_qwen_gdn.patch_qwen_gdn_acl(dummy) is False
    assert acl_qwen4_moe.patch_fp8_moe_acl(dummy) is False
    assert acl_qwen4_moe.patch_unquantized_moe_acl(dummy) is False
    assert acl_qwen4_moe.patch_fused_topk_acl(dummy) is False
    assert acl_qwen4_moe.patch_moe_runner_acl(dummy) is False
    assert acl_fp8.patch_fp8_linear_acl(dummy) is False
    assert acl_fp8.patch_unquantized_linear_nz(dummy) is False


def test_fp8_moe_reload_in_place_and_rejects_partial(monkeypatch):
    """FP8 MoE full reload updates packed buffers in place; empty/partial reload raises."""
    from jittor_vllm import acl_qwen4_moe

    monkeypatch.setattr(acl_qwen4_moe, "_acl_active", lambda _jt: True)
    monkeypatch.setenv("JITTOR_ACL_MOE_MODE", "bf16_nz")

    class _Arr:
        def __init__(self, arr, dtype="uint8"):
            self._arr = np.asarray(arr)
            self.dtype = dtype
            self.device = "acl:0"
        @property
        def shape(self): return self._arr.shape
        @property
        def ndim(self): return self._arr.ndim
        def numel(self): return self._arr.size
        def copy_(self, other):
            self._arr[...] = other._arr
            return self

    class _Param:
        def __init__(self, arr, dtype="uint8"):
            self._var = _Arr(arr, dtype)
            self.dtype = dtype
            self.device = "acl:0"
        @property
        def data(self): return self._var
        @data.setter
        def data(self, value): self._var = value
        @property
        def shape(self): return self._var.shape
        @property
        def ndim(self): return self._var.ndim
        def numel(self): return self._var.numel()

    fake_torch = types.SimpleNamespace(
        uint8="uint8", float32="float32", bfloat16="bfloat16",
        empty=lambda sh, dtype=None, device=None: _Arr(np.empty(sh, dtype=np.float32), dtype or "uint8"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    from contextlib import nullcontext
    monkeypatch.setattr(acl_qwen4_moe.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_qwen4_moe.jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(acl_qwen4_moe.jt, "gc", lambda *a, **k: None, raising=False)

    fake_jtk = types.SimpleNamespace(
        acl_pack_fp8_moe_weights_nz=lambda w, s, **_k: (_Arr(w._arr.copy(), "bfloat16"), None),
        acl_fused_moe_w8a8_nz=lambda *a, **k: None,
        acl_fused_moe_bf16_nz=lambda *a, **k: None,
    )
    monkeypatch.setattr(acl_qwen4_moe, "jtk", fake_jtk, raising=False)

    class _Base:
        def __init__(self, moe): self.moe = moe
    class _Fp8Method(_Base):
        pass

    mod = types.SimpleNamespace(Fp8MoEMethod=_Fp8Method)
    assert acl_qwen4_moe.patch_fp8_moe_acl(mod) is True
    moe = types.SimpleNamespace(
        is_act_and_mul=True, has_bias=False, ep_size=1, w13_num_shards=2,
        moe_parallel_config=types.SimpleNamespace(enable_eplb=False),
    )
    qcfg = types.SimpleNamespace(weight_block_size=(128, 128))
    m = _Fp8Method(qcfg, types.SimpleNamespace(moe_config=moe))
    layer = types.SimpleNamespace(
        w13_weight=_Param(np.ones((2, 32, 16), dtype=np.uint8)),
        w2_weight=_Param(np.ones((2, 16, 16), dtype=np.uint8)),
        w13_weight_scale_inv=_Param(np.ones((2, 1, 1), dtype=np.float32), "float32"),
        w2_weight_scale_inv=_Param(np.ones((2, 1, 1), dtype=np.float32), "float32"),
        activation="silu",
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    m.process_weights_after_loading(layer)
    orig_w13_nz = layer._acl_w13_nz
    orig_w2_nz = layer._acl_w2_nz

    # Partial reload with released empty weights must fail fast
    with pytest.raises(RuntimeError, match="full non-empty"):
        m.process_weights_after_loading(layer)

    # Full reload updates packed buffers IN-PLACE preserving object identity (replay address!)
    layer.w13_weight = _Param(np.full((2, 32, 16), 7, dtype=np.uint8))
    layer.w2_weight = _Param(np.full((2, 16, 16), 9, dtype=np.uint8))
    layer.w13_weight_scale_inv = _Param(np.ones((2, 1, 1), dtype=np.float32), "float32")
    layer.w2_weight_scale_inv = _Param(np.ones((2, 1, 1), dtype=np.float32), "float32")
    m.process_weights_after_loading(layer)
    assert layer._acl_w13_nz is orig_w13_nz
    assert layer._acl_w2_nz is orig_w2_nz
    assert int(layer._acl_w13_nz._arr[0, 0, 0]) == 7
    assert int(layer._acl_w2_nz._arr[0, 0, 0]) == 9


def test_acl_fia_paged_capability_guard_falls_back_on_old_core(monkeypatch):
    """Paged FIA guard must detect FusedInferAttentionACL.__init__ through (*args, **kwargs)."""
    from jittor_vllm import triton_attn

    class _FakeTensor:
        def __init__(self, shape, dtype="bfloat16", data=None):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self._data = data
        def _storage_is_contiguous(self): return True
        def contiguous(self): return self
        def numpy(self): return np.asarray(self._data)
        def cast(self, dt): return _FakeTensor(self.shape, dt, self._data)
        def __ge__(self, other): return self
        def reshape(self, *sh):
            s = sh[0] if len(sh) == 1 and isinstance(sh[0], tuple) else sh
            return _FakeTensor(s, self.dtype)
        def transpose(self, a, b):
            sh = list(self.shape)
            sh[a], sh[b] = sh[b], sh[a]
            return _FakeTensor(sh, self.dtype)
        def permute(self, *axes):
            return _FakeTensor([self.shape[a] for a in axes], self.dtype)
        def __getitem__(self, item):
            if isinstance(item, slice):
                start, stop, _ = item.indices(self.shape[0])
                return _FakeTensor((stop - start,) + self.shape[1:], self.dtype)
            if isinstance(item, int):
                return _FakeTensor(self.shape[1:], self.dtype)
            if isinstance(item, tuple):
                out_sh = []
                for idx, dim in zip(item, self.shape):
                    if isinstance(idx, slice):
                        a, b, _ = idx.indices(dim)
                        out_sh.append(b - a)
                    elif isinstance(idx, int):
                        pass
                    else:
                        out_sh.append(dim)
                out_sh.extend(self.shape[len(item):])
                sub_data = None if self._data is None else np.asarray(self._data)[item]
                return _FakeTensor(out_sh, self.dtype, sub_data)
            sub_data = None if self._data is None else np.asarray(self._data)[item]
            return _FakeTensor(self.shape, self.dtype, sub_data)

    monkeypatch.setattr(triton_attn, "_get_acl_causal_mask", lambda n: None)
    monkeypatch.setattr(triton_attn.jt, "concat", lambda parts, dim=0: parts[0], raising=False)
    monkeypatch.setattr(triton_attn.jt, "zeros_like", lambda x: x, raising=False)
    monkeypatch.setattr(triton_attn.jt, "where", lambda c, a, b: a, raising=False)

    q = _FakeTensor((4, 8, 128))
    k = _FakeTensor((4, 2, 128))
    v = _FakeTensor((4, 2, 128))
    kv_cache = _FakeTensor((2, 8, 16, 2, 128))
    meta = types.SimpleNamespace(
        num_actual_tokens=4,
        query_start_loc=_FakeTensor((2,), "int32", [0, 4]),
        seq_lens=_FakeTensor((1,), "int32", [20]),
        block_table=_FakeTensor((1, 4), "int32", [[0, 1, 2, 3]]),
        max_query_len=4,
    )

    # 1. Old Core: (*args, **kwargs) forwarding to FusedInferAttentionACL without block_size
    old_calls = []

    class _OldFiaCls:
        def __init__(self, num_heads, num_kv_heads, scale, layout="BNSD", sparse_mode=0,
                     inner_precise=0, next_tokens=0, actual_seq_lengths=None, actual_seq_lengths_kv=None):
            old_calls.append((layout, sparse_mode))
        def __call__(self, q_in, k_in, v_in, atten_mask=None):
            return q_in

    def _old_factory(*args, **kwargs):
        return _OldFiaCls(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(acl_fused_infer_attention=_old_factory))

    out_old = triton_attn._acl_prefill_attention(q, k, v, kv_cache, meta, 0.1, {})
    assert out_old.shape == (4, 8, 128)
    assert old_calls == [("BNSD", 3)]
    assert getattr(_old_factory, "_jittor_vllm_supports_paged") is False
    # Second call remembers unsupported paged FIA without re-raising TypeError
    out_old2 = triton_attn._acl_prefill_attention(q, k, v, kv_cache, meta, 0.1, {})
    assert out_old2.shape == (4, 8, 128)
    assert old_calls == [("BNSD", 3), ("BNSD", 3)]

    # 2. New Core: (*args, **kwargs) forwarding to FusedInferAttentionACL WITH block_size
    new_calls = []

    class _NewFiaCls:
        def __init__(self, num_heads, num_kv_heads, scale, layout="BNSD", sparse_mode=0,
                     inner_precise=0, next_tokens=0, actual_seq_lengths=None,
                     actual_seq_lengths_kv=None, block_size=0):
            new_calls.append((layout, sparse_mode, block_size))
        def __call__(self, q_in, kv_in, atten_mask=None, block_table=None):
            assert block_table is not None
            return q_in

    def _new_factory(*args, **kwargs):
        return _NewFiaCls(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(acl_fused_infer_attention=_new_factory))

    out_new = triton_attn._acl_prefill_attention(q, k, v, kv_cache, meta, 0.1, {})
    assert out_new.shape == (4, 8, 128)
    assert new_calls == [("TND", 3, 16)]
    assert getattr(_new_factory, "_jittor_vllm_supports_paged", True) is True


def test_acl_qsa_group_runs_and_batched_li_contract(monkeypatch):
    """Verify vectorized run grouping and single-call batched LightningIndexer across M % 4 in {0..3}."""
    import numpy as np
    from jittor_vllm import acl_qwen4_qsa as qsa

    # 1. _qsa_group_runs_np edge cases and bounds checks
    assert qsa._qsa_group_runs_np(np.array([], dtype=np.int32), 0, 4) == []
    assert qsa._qsa_group_runs_np(np.array([2], dtype=np.int32), 1, 4) == [(2, 0, 1)]
    assert qsa._qsa_group_runs_np(np.array([0, 1, -1, -1, 2, 2, 2], dtype=np.int32), 7, 4) == [
        (0, 0, 1), (1, 1, 2), (-1, 2, 4), (2, 4, 7),
    ]
    with pytest.raises(ValueError, match=r"token_to_req\[2\]=4 out of bounds for B=4"):
        qsa._qsa_group_runs_np(np.array([0, 1, 4, 2], dtype=np.int32), 4, 4)
    with pytest.raises(ValueError, match=r"token_to_req\[1\]=-2 out of bounds for B=3"):
        qsa._qsa_group_runs_np(np.array([0, -2, 1], dtype=np.int32), 3, 3)

    # 2. acl_qsa_lightning_indexer_batched: exact bucket packing & zero-stride un-transpose
    class _Arr:
        def __init__(self, arr):
            self.arr = np.asarray(arr)
        @property
        def shape(self):
            return self.arr.shape
        @property
        def dtype(self):
            return str(self.arr.dtype)
        def contiguous(self):
            return _Arr(np.ascontiguousarray(self.arr))
        def int32(self):
            return _Arr(self.arr.astype(np.int32))
        def reshape(self, *sh):
            if len(sh) == 1 and isinstance(sh[0], tuple):
                sh = sh[0]
            return _Arr(self.arr.reshape(sh))
        def transpose(self, a, b):
            axes = list(range(self.arr.ndim))
            axes[a], axes[b] = axes[b], axes[a]
            return _Arr(np.transpose(self.arr, axes))
        def __getitem__(self, idx):
            if isinstance(idx, _Arr):
                return _Arr(self.arr[idx.arr])
            return _Arr(self.arr[idx])

    calls = []

    def _fake_li(sparse_count, sparse_mode, layout_query, layout_key):
        def _run(q_all, kv, w_ones, aq, ak, block_table=None, dep_token=None):
            calls.append((
                sparse_count, sparse_mode, layout_query, layout_key,
                aq.arr.tolist(), ak.arr.tolist(), block_table.arr[:, 0].tolist(),
                dep_token,
            ))
            # Encode each query's original token tag from q_all[:, 0, 0] into output column 0
            # and its bucket's ak value into output column 1 so un-transpose + ak are verified!
            T_tot = q_all.shape[0]
            out = np.zeros((T_tot, sparse_count), dtype=np.int32)
            out[:, 0] = q_all.arr[:, 0, 0].astype(np.int32)
            prev = 0
            for b_end, ak_v in zip(aq.arr.tolist(), ak.arr.tolist()):
                out[prev:b_end, 1] = ak_v
                prev = b_end
            return _Arr(out)
        return _run

    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(acl_lightning_indexer=_fake_li))
    monkeypatch.setattr(qsa, "_contig", lambda x: x.contiguous())
    monkeypatch.setattr(qsa, "_get_qsa_ones_bf16", lambda t, h: _Arr(np.ones((t, h), dtype=np.float32)))
    monkeypatch.setattr(qsa.jt, "array", lambda x, dtype=None: _Arr(np.asarray(x, dtype=np.int32 if dtype == "int32" else None)), raising=False)
    monkeypatch.setattr(qsa.jt, "concat", lambda parts, dim=0: _Arr(np.concatenate([p.arr for p in parts], axis=dim)), raising=False)

    H, D, btk = 4, 8, 4
    # Items: 1 decode (req 0), pf M=8 (M%4==0, req 1), pf M=5 (M%4==1, req 2), pf M=3 (M<4, req 3)
    def _mk_q(tags):
        a = np.zeros((len(tags), H, D), dtype=np.float32)
        a[:, 0, 0] = tags
        return _Arr(a)

    items = [
        ("dec", _mk_q([100]), 0, 600),
        ("pf", _mk_q(list(range(200, 208))), 1, np.array([513, 513, 513, 513, 514, 514, 514, 514], dtype=np.int32)),
        ("pf", _mk_q(list(range(300, 305))), 2, np.array([520, 520, 520, 521, 521], dtype=np.int32)),
        ("pf", _mk_q([400, 401, 402]), 3, np.array([530, 530, 531], dtype=np.int32)),
    ]
    pt_np = np.array([[10, 11], [20, 21], [30, 31], [40, 41]], dtype=np.int32)
    kv = _Arr(np.zeros((1, 16, 1, D), dtype=np.float32))
    res = qsa.acl_qsa_lightning_indexer_batched(items, kv, _Arr(pt_np), pt_np, btk, compress_ratio=4, dep_tok="DEP")

    # Exactly ONE hardware acl_lightning_indexer call for all 4 items!
    assert len(calls) == 1
    sc, sm, lq, lk, aq, ak, bt0, dep = calls[0]
    assert (sc, sm, lq, lk, dep) == (btk, 3, "TND", "PA_BSND", "DEP")
    # Buckets: dec(1) + req1(2,2,2,2) + req2(1,1,1,1,1) + req3(1,1,1) = 13 buckets, total 17 tokens
    assert aq == [1, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    assert ak == [600, 514, 514, 514, 514, 520, 520, 520, 521, 521, 530, 530, 531]
    assert bt0 == [10, 20, 20, 20, 20, 30, 30, 30, 30, 30, 40, 40, 40]
    # Reconstructed outputs must preserve exact original token tags in order
    flat = np.concatenate([p.arr for parts in res for p in parts], axis=0)
    assert flat[:, 0].tolist() == [100] + list(range(200, 208)) + list(range(300, 305)) + [400, 401, 402]


def test_acl_qwen_gdn_mixed_forward_dispatch_and_fallback(monkeypatch):
    """Verify acl_qwen_gdn Case 3 executes zero-copy acl_gdn_mixed_forward and falls back cleanly on old Core."""
    import numpy as np
    from jittor_vllm import acl_qwen_gdn as gdn

    class _Var:
        def __init__(self, shape, dtype="bfloat16", data=None):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._data = data
        def _storage_is_contiguous(self):
            return True
        def contiguous(self):
            return self
        def int32(self):
            return self
        def float32(self):
            return _Var(self.shape, "float32", self._data)
        def bfloat16(self):
            return _Var(self.shape, "bfloat16", self._data)
        def stop_grad(self):
            return self
        def transpose(self, a, b):
            sh = list(self.shape)
            sh[a], sh[b] = sh[b], sh[a]
            return _Var(sh, self.dtype)
        def reshape(self, sh):
            return _Var(sh, self.dtype)
        def numpy(self):
            return np.asarray(self._data)
        def __getitem__(self, sl):
            if isinstance(sl, slice):
                a, b, _ = sl.indices(self.shape[0])
                sub = self._data[sl] if self._data is not None else None
                return _Var((b - a,) + self.shape[1:], self.dtype, sub)
            return _Var(self.shape[1:], self.dtype)

    class _FakeLayer:
        num_k_heads = 4
        num_v_heads = 8
        tp_size = 1
        prefix = "layer.0"
        def __init__(self):
            self._acl_conv_w_4d = _Var((4, 2048))
            self._acl_gdn_params = (_Var((8,), "float32"), _Var((8,)), _Var((128,)), 1e-6, 0)
            self.out_proj = lambda x: (x, None)
        def in_proj_qkvz(self, x):
            return _Var((x.shape[0], 3072)), None
        def in_proj_ba(self, x):
            return _Var((x.shape[0], 16)), None
        def forward_cuda(self, *a, **kw):
            raise AssertionError("original forward_cuda should not run")
        def forward_native(self, *a, **kw):
            raise AssertionError("original forward_native should not run")

    monkeypatch.setattr(gdn, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(gdn, "_ensure_standalone_gdn_states", lambda _l: (_Var((8, 3, 2048)), _Var((8, 8, 128, 128), "float32")))
    monkeypatch.setattr(gdn, "_record_gdn_state_side_effect", lambda *a: None)
    monkeypatch.setattr(gdn.jt, "concat", lambda parts, dim=0: _Var((sum(p.shape[0] for p in parts),) + parts[0].shape[1:]), raising=False)
    monkeypatch.setattr(gdn.jt, "zeros", lambda sh, dtype="bfloat16": _Var(sh, dtype), raising=False)

    def _mk_meta():
        return types.SimpleNamespace(
            num_actual_tokens=10,
            num_decodes=2,
            num_prefills=1,
            num_decode_tokens=2,
            non_spec_state_indices_tensor=_Var((3,), "int32", [0, 1, 2]),
            prefill_query_start_loc=_Var((2,), "int32", [0, 8]),
            prefill_state_indices=None,
            prefill_has_initial_state=None,
            has_initial_state=_Var((3,), "bool", [True, True, False]),
        )

    # 1. New Core WITH acl_gdn_mixed_forward: executes single zero-copy call on full (10, 3072) batch
    mixed_calls = []
    old_calls = []
    new_jtk = types.SimpleNamespace(
        acl_gdn_build_prefill_plan=lambda cu, idx, init: ("PLAN", tuple(cu), tuple(idx), tuple(init)),
        acl_gdn_decode_fused=lambda *a, **kw: (old_calls.append("dec"), _Var((a[0].shape[0], 8, 128)))[1],
        acl_gdn_prefill_chunked=lambda *a, **kw: (old_calls.append("pf"), _Var((a[0].shape[0], 8, 128)))[1],
        acl_gdn_mixed_forward=lambda *a, **kw: (mixed_calls.append((a[0].shape, a[8], kw.get("plan"), kw.get("decode_state_idx_list"))), _Var((a[0].shape[0], 8, 128)))[1],
    )
    monkeypatch.setattr(gdn, "jtk", new_jtk)
    meta1 = _mk_meta()
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(
        get_forward_context=lambda: types.SimpleNamespace(attn_metadata={"layer.0": meta1})
    ))
    mod1 = types.SimpleNamespace(QwenGatedDeltaNetAttention=type("GDN1", (_FakeLayer,), {}))
    assert gdn.patch_qwen_gdn_acl(mod1) is True
    out1 = mod1.QwenGatedDeltaNetAttention().forward_cuda(_Var((10, 1024)))
    assert out1.shape == (10, 1024)
    assert len(mixed_calls) == 1 and mixed_calls[0][0] == (10, 3072) and mixed_calls[0][1] == 2
    assert mixed_calls[0][3] == [0, 1]
    assert old_calls == []

    # 2. Old Core WITHOUT acl_gdn_mixed_forward: falls back cleanly to decode + prefill + concat
    old_jtk = types.SimpleNamespace(
        acl_gdn_build_prefill_plan=new_jtk.acl_gdn_build_prefill_plan,
        acl_gdn_decode_fused=new_jtk.acl_gdn_decode_fused,
        acl_gdn_prefill_chunked=new_jtk.acl_gdn_prefill_chunked,
    )
    monkeypatch.setattr(gdn, "jtk", old_jtk)
    meta2 = _mk_meta()
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(
        get_forward_context=lambda: types.SimpleNamespace(attn_metadata={"layer.0": meta2})
    ))
    mod2 = types.SimpleNamespace(QwenGatedDeltaNetAttention=type("GDN2", (_FakeLayer,), {}))
    assert gdn.patch_qwen_gdn_acl(mod2) is True
    out2 = mod2.QwenGatedDeltaNetAttention().forward_cuda(_Var((10, 1024)))
    assert out2.shape == (10, 1024)
    assert old_calls == ["dec", "pf"]


def test_acl_qsa_fused_prefill_uac_and_li_plan_contracts(monkeypatch):
    """Verify v19 fused prefill/mixed UAC dispatch, LI plan caching/bijection, and idx_forward paths."""
    import numpy as np
    from jittor_vllm import acl_qwen4_qsa as qsa

    class _T:
        def __init__(self, arr, dtype_str=None, contig=True, vptr=None):
            self.arr = np.asarray(arr)
            self._dtype_str = dtype_str or str(self.arr.dtype)
            self._contig = contig
            self.var_ptr = vptr
            self.device = "cpu"
        @property
        def shape(self):
            return self.arr.shape
        @property
        def ndim(self):
            return self.arr.ndim
        @property
        def dtype(self):
            return self._dtype_str
        def numel(self):
            return int(self.arr.size)
        def is_contiguous(self):
            return self._contig
        def reshape(self, *sh):
            if len(sh) == 1 and isinstance(sh[0], tuple):
                sh = sh[0]
            return _T(self.arr.reshape(sh), self._dtype_str, self._contig, self.var_ptr)
        def __getitem__(self, idx):
            return _T(self.arr[idx], self._dtype_str, self._contig, self.var_ptr)

    fake_torch = types.SimpleNamespace(
        Tensor=lambda x: x if isinstance(x, _T) else _T(x),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(qsa, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(qsa, "_as_jt", lambda x: x)
    monkeypatch.setattr(qsa, "_contig", lambda x: x)
    monkeypatch.setattr(qsa.jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)

    # 1. _get_or_build_qsa_li_plan bijection, caching, invalidation, dense-only, and non-contig fallback
    arr_calls = []
    sync_calls = []
    monkeypatch.setattr(qsa.jt, "array", lambda x, dtype=None: (arr_calls.append(np.asarray(x).copy()), _T(x))[1], raising=False)
    monkeypatch.setattr(qsa.jt, "sync", lambda deps, wait=True: sync_calls.append((len(deps), wait)), raising=False)
    qsa._QSA_STEP_LI_PLAN_CACHE.clear()

    # Mixed batch: req0 decode@4095 (sparse), req1 decode@100 (dense), req2 prefill 2055@0 (dense+sparse), req3 prefill 13@2044 (sparse, k=3, rem=1), + 2 pad(-1)
    qpos = np.concatenate([
        np.array([4095, 100], dtype=np.int64),
        np.arange(0, 2055, dtype=np.int64),
        np.arange(2044, 2057, dtype=np.int64),
        np.array([-1, -1], dtype=np.int64),
    ])
    t2r = np.concatenate([
        np.array([0, 1], dtype=np.int32),
        np.full(2055, 2, dtype=np.int32),
        np.full(13, 3, dtype=np.int32),
        np.array([-1, -1], dtype=np.int32),
    ])
    sl = np.array([4096, 101, 2055, 2057], dtype=np.int32)
    pt_np = np.arange(4 * 8, dtype=np.int32).reshape(4, 8)
    T = len(t2r)
    B = 4
    bt_t = _T(pt_np, "int32", vptr=9001)
    buf_id = 424242
    qsa._QSA_BUF_GEN[buf_id] = 11
    hm = (11, t2r, qpos, sl, pt_np, id(bt_t), False, buf_id, 9001, None)

    plan = qsa._get_or_build_qsa_li_plan(hm, bt_t, T, B, block_topk=512, cr=4, H=4)
    assert plan is not None and plan["has_fallback"] is False
    q_map = plan["q_src_map"].arr
    oi_map = plan["oi_src_map"].arr
    aq = plan["aq"].arr
    ak = plan["ak"].arr
    # Expected sparse rows: req0 (1) + req2 pos 2051..2054 (4) + req3 pos 2051..2056 (6) = 11
    assert plan["total_q"] == 11 and len(q_map) == 11 and int(aq[-1]) == 11
    for r in range(T):
        if t2r[r] == -1 or (qpos[r] + 1) // 4 <= 512:
            assert int(oi_map[r]) == -1
        else:
            pos_out = int(oi_map[r])
            assert 0 <= pos_out < 11 and int(q_map[pos_out]) == r
    # Verify causal ak for every query in every bucket
    prev_aq = 0
    for bi in range(len(aq)):
        cur_aq = int(aq[bi])
        k_len = cur_aq - prev_aq
        for j in range(k_len):
            tok_r = int(q_map[prev_aq + j])
            expected_vis = int(qpos[tok_r] + 1) // 4
            got_vis = int(ak[bi]) - (k_len - 1 - j)
            assert got_vis == expected_vis
        prev_aq = cur_aq

    # Second call with identical sig must hit step plan cache (zero new jt.array/jt.sync)
    n_arr, n_sync = len(arr_calls), len(sync_calls)
    plan2 = qsa._get_or_build_qsa_li_plan(hm, bt_t, T, B, block_topk=512, cr=4, H=4)
    assert plan2 is plan and len(arr_calls) == n_arr and len(sync_calls) == n_sync

    # Stale gen must return None
    qsa._QSA_BUF_GEN[buf_id] = 12
    assert qsa._get_or_build_qsa_li_plan(hm, bt_t, T, B, block_topk=512, cr=4, H=4) is None

    # Dense-only batch -> total_q == 0, has_fallback == False
    hm_dense = (12, np.zeros(8, dtype=np.int32), np.arange(8, dtype=np.int64), np.array([8], dtype=np.int32), pt_np[:1], id(bt_t), False, buf_id, 9001, None)
    plan_dense = qsa._get_or_build_qsa_li_plan(hm_dense, _T(pt_np[:1], "int32", vptr=9001), 8, 1, block_topk=512, cr=4, H=4)
    assert plan_dense is not None and plan_dense["has_fallback"] is False and plan_dense["total_q"] == 0

    # Non-contiguous sparse qpos -> has_fallback == True
    hm_nc = (12, np.zeros(4, dtype=np.int32), np.array([2051, 2052, 2055, 2056], dtype=np.int64), np.array([2060], dtype=np.int32), pt_np[:1], id(bt_t), False, buf_id, 9001, None)
    plan_nc = qsa._get_or_build_qsa_li_plan(hm_nc, _T(pt_np[:1], "int32", vptr=9001), 4, 1, block_topk=512, cr=4, H=4)
    assert plan_nc is not None and plan_nc["has_fallback"] is True

    # 2. patch_qsa_indexer_acl: acl_update_and_compress + acl_idx_forward fused prefill/mixed dispatch
    uac_calls = []
    qnorm_calls = []
    li_calls = []
    oi_calls = []
    select_calls = []
    orig_uac_calls = []
    orig_fwd_calls = []

    monkeypatch.setattr(qsa, "acl_qsa_prefill_uac", lambda *a, **kw: uac_calls.append((a[0].shape, kw["row_stride"], kw["k_col_off"])))
    monkeypatch.setattr(qsa, "acl_qsa_qnorm_rope_gather_r64", lambda *a, **kw: (qnorm_calls.append(a[4] is not None), _T(np.zeros((11 if a[4] is not None else T, 4, 128), dtype=np.float32), "bfloat16"))[1])
    monkeypatch.setattr(qsa, "acl_qsa_oi_to_blk513", lambda *a, **kw: (oi_calls.append(a[0].shape), _T(np.zeros((T, 513), dtype=np.int32), "int32"))[1])
    monkeypatch.setattr(qsa, "_get_qsa_ones_bf16", lambda M, H: _T(np.ones((M, H), dtype=np.float32), "bfloat16"))
    monkeypatch.setattr(qsa, "_get_sfa_neg1_i32", lambda r, c: _T(np.full((r, c), -1, dtype=np.int32), "int32"))
    li_dep_tokens = []
    monkeypatch.setattr(qsa, "jtk", types.SimpleNamespace(
        has_acl_lightning_indexer=lambda: True,
        acl_lightning_indexer=lambda **kw: (lambda q, k, w, aq, ak, block_table=None, dep_token=None: (li_calls.append(q.shape), li_dep_tokens.append(dep_token), _T(np.zeros((q.shape[0], 512), dtype=np.int32), "int32"))[2]),
    ))

    class _FakeIdxCls:
        compress_ratio = 4
        index_head_dim = 128
        index_kv_heads = 1
        index_n_heads = 4
        token_topk = 2048
        skip_topk = False
        def __init__(self, meta):
            self._m = meta
            self.raw_key_cache = types.SimpleNamespace(
                key_cache=_T(np.zeros((8, 4, 1, 128), dtype=np.float32), "bfloat16"),
                rope_position_cache=None,
                kv_cache=None,
            )
            self.compressed_key_cache = types.SimpleNamespace(
                kv_cache=_T(np.zeros((32, 128, 1, 128), dtype=np.float32), "bfloat16"),
            )
            self.rotary_emb = types.SimpleNamespace(
                rotary_dim=64, is_neox_style=True,
                cos_sin_cache=_T(np.zeros((8192, 64), dtype=np.float32), "float32"),
                mrope_section=[16, 8, 8], mrope_interleaved=True,
            )
            self.q_layernorm = types.SimpleNamespace(weight=_T(np.zeros(128, dtype=np.float32), "bfloat16"), variance_epsilon=1e-6)
            self.k_layernorm = types.SimpleNamespace(weight=_T(np.zeros(128, dtype=np.float32), "bfloat16"), variance_epsilon=1e-6)
        def _metadata(self):
            return self._m
        def index_qk_proj(self, hs):
            return _T(np.zeros((hs.shape[0], 640), dtype=np.float32), "bfloat16"), None
        def _select(self, q, cmeta, out):
            select_calls.append(q.shape)
            return out
        def _update_and_compress(self, *a, **kw):
            orig_uac_calls.append(True)
        def forward(self, *a, **kw):
            orig_fwd_calls.append(True)
            return "ORIG_FWD"

    fake_mod = types.SimpleNamespace(QSAIndexer=_FakeIdxCls)
    assert qsa.patch_qsa_indexer_acl(fake_mod) is True

    t2r_t = _T(t2r, "int32")
    qsa._QSA_BUF_GEN[buf_id] = 11
    t2r_t._acl_qsa_host_meta = hm
    raw_meta = types.SimpleNamespace(
        num_actual_tokens=T,
        token_to_req=t2r_t,
        query_start_loc=_T(np.array([0, 1, 2, 2057, 2070], dtype=np.int32), "int32"),
        logical_positions=_T(qpos, "int64"),
        slot_mapping=_T(np.arange(T, dtype=np.int64), "int64"),
        block_table=bt_t,
    )
    comp_meta = types.SimpleNamespace(
        num_actual_tokens=T,
        token_to_req=t2r_t,
        logical_positions=_T(qpos, "int64"),
        seq_lens=_T(sl, "int32"),
        slot_mapping=_T(np.arange(T, dtype=np.int64), "int64"),
        block_table=bt_t,
    )
    idx = _FakeIdxCls((raw_meta, comp_meta))
    hs = _T(np.zeros((T, 2048), dtype=np.float32), "bfloat16")
    pos_t = _T(qpos, "int64")

    # 2a. Direct _update_and_compress uses fused acl_qsa_prefill_uac
    idx._update_and_compress(_T(np.zeros((T, 1, 128), dtype=np.float32), "bfloat16"), pos_t, raw_meta, comp_meta)
    assert len(uac_calls) == 1 and uac_calls[-1] == ((T, 128), 128, 0) and orig_uac_calls == []

    # 2b. Full fused prefill/mixed forward with blk513_only -> uac + sparse gather + LI (with dep_token) + oi_to_blk513
    monkeypatch.setattr(qsa, "_QSA_SFA_BLK513_ONLY_FLAG", [True])
    qsa._CACHE_DEP_TOKENS[id(idx.compressed_key_cache.kv_cache)] = "COMP_DEP_TOK"
    try:
        out_blk = idx.forward(hs, pos_t)
    finally:
        qsa._CACHE_DEP_TOKENS.pop(id(idx.compressed_key_cache.kv_cache), None)
    assert out_blk.shape == (T, 513)
    assert uac_calls[-1] == ((T, 640), 640, 512)
    assert qnorm_calls == [True] and li_calls == [(11, 4, 128)] and li_dep_tokens == ["COMP_DEP_TOK"] and oi_calls == [(11, 512)] and select_calls == []

    # 2c. skip_topk=True runs uac only and returns out (or raises when out is None)
    idx.skip_topk = True
    assert idx.forward(hs, pos_t, out="REUSE_BUF") == "REUSE_BUF"
    assert len(qnorm_calls) == 1 and len(li_calls) == 1
    with pytest.raises(RuntimeError):
        idx.forward(hs, pos_t, out=None)
    idx.skip_topk = False

    # 2d. Non-blk513 path falls back to full qnorm_rope_gather + _select
    monkeypatch.setattr(qsa, "_QSA_SFA_BLK513_ONLY_FLAG", [False])
    assert idx.forward(hs, pos_t, out="OUT_SEL") == "OUT_SEL"
    assert qnorm_calls[-1] is False and select_calls == [(T, 4, 128)]

    # 2e. Env disable falls back to orig_uac and orig_fwd
    monkeypatch.setenv("JITTOR_VLLM_ACL_QSA_FUSED_PREFILL", "0")
    idx._update_and_compress(_T(np.zeros((T, 1, 128), dtype=np.float32), "bfloat16"), pos_t, raw_meta, comp_meta)
    assert orig_uac_calls == [True]
    assert idx.forward(hs, pos_t) == "ORIG_FWD" and orig_fwd_calls == [True]



def test_acl_qwen4_masked_fia_multi_req_and_threshold(monkeypatch):
    """Verify QSA Path 2b handles multi-request & mixed batches, head-aware threshold, and env clamp."""
    import numpy as np
    from jittor_vllm import acl_qwen4 as q4
    from jittor_vllm import acl_qwen4_qsa as qsa

    assert q4._acl_qsa_mfia_max_len(4) == 65536
    assert q4._acl_qsa_mfia_max_len(8) == 36864

    class _FakeT:
        def __init__(self, arr, dtype="bfloat16"):
            self.arr = np.asarray(arr)
            self.dtype = dtype
        @property
        def shape(self):
            return self.arr.shape
        @property
        def ndim(self):
            return self.arr.ndim
        def numel(self):
            return int(self.arr.size)
        def is_contiguous(self):
            return True
        def _storage_is_contiguous(self):
            return True
        def int32(self):
            return _FakeT(self.arr.astype(np.int32), "int32")
        def reshape(self, *sh):
            if len(sh) == 1 and isinstance(sh[0], tuple):
                sh = sh[0]
            return _FakeT(self.arr.reshape(sh), self.dtype)
        def copy_(self, other):
            self.arr[...] = other.arr
            return self
        def __getitem__(self, idx):
            return _FakeT(self.arr[idx], self.dtype)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(Tensor=lambda x: x, bfloat16="bfloat16"))
    monkeypatch.setattr(q4, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(qsa, "_as_jt", lambda x: x)
    monkeypatch.setattr(q4.jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    monkeypatch.setattr(q4.jt, "concat", lambda xs, dim=0: _FakeT(np.concatenate([x.arr for x in xs], axis=dim)), raising=False)
    monkeypatch.setattr(q4.jt, "array", lambda x, dtype=None: _FakeT(np.asarray(x, dtype=np.int32), "int32"), raising=False)
    monkeypatch.setattr(q4.jt, "sync", lambda *a, **kw: None, raising=False)

    fa_calls = []
    sfa_calls = []
    monkeypatch.setattr(qsa, "acl_qsa_unpack_kv512_paged", lambda kv, bt_row, L_r, dep_tok=None: (_FakeT(np.zeros((L_r, 1, 256))), _FakeT(np.zeros((L_r, 1, 256)))))
    monkeypatch.setattr(qsa, "acl_qsa_sparse_masked_fia_prefill", lambda q_r, k_u, v_u, blk_r, sp, sc, compress_ratio=4: (fa_calls.append((q_r.shape[0], k_u.shape[0], sp)), _FakeT(np.full(q_r.shape, 7.0)))[1])
    monkeypatch.setattr(qsa, "acl_qsa_sfa_kv512", lambda q_s, kv, blk_s, bt_s, aq_s, sl_s, sc, **kw: (sfa_calls.append((q_s.shape[0], aq_s.arr.tolist(), sl_s.arr.tolist())), _FakeT(np.full(q_s.shape, 3.0)))[1])

    class _DummyAttn:
        def _run_qsa(self, *a, **kw):
            return None

    class _DummyBackend:
        @staticmethod
        def get_builder_cls():
            return None

    class _DummyImpl:
        scale = 1.0
        head_size = 256
        def forward_qsa(self, *a, **kw):
            raise AssertionError("fallback forward_qsa should not run")

    fake_jtk = types.SimpleNamespace(
        acl_flash_attention=lambda *a, **k: None,
        acl_fused_infer_attention=lambda *a, **k: None,
        acl_sparse_flash_attention=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "jittor.kernels", fake_jtk)
    monkeypatch.setattr(q4.jt, "kernels", fake_jtk, raising=False)
    mod = types.SimpleNamespace(
        Qwen4ExpQSAAttention=_DummyAttn,
        Qwen4ExpQSAFlashAttentionBackend=_DummyBackend,
        Qwen4ExpQSAFlashAttentionImpl=_DummyImpl,
        is_flash_attn_varlen_func_available=lambda: False,
    )
    assert q4.patch_qwen4_qsa_backend(mod) is True
    impl = _DummyImpl()

    # Mixed batch: req0 dec(1 @ L=4097), req1 dec(1 @ L=4097), req2 chunked prefill(300 @ L=50000)
    # With HQ=4: L=50000 <= 65536 -> req0+req1 merged into 1 SFA segment (zero-H2D qsl[1:3]), req2 -> FA_V2!
    T = 302
    kv512 = _FakeT(np.zeros((2, 4, 16, 1, 256), dtype=np.float32))
    kv512._acl_kv512_layout = True
    layer = types.SimpleNamespace(
        indexer=types.SimpleNamespace(token_topk=2048, compress_ratio=4, skip_topk=False),
        _acl_last_blk513=_FakeT(np.zeros((T, 513), dtype=np.int32), "int32"),
    )
    meta = types.SimpleNamespace(
        num_actual_tokens=T,
        max_seq_len=50000,
        max_query_len=300,
        seq_lens=_FakeT(np.array([4097, 4097, 50000], dtype=np.int32), "int32"),
        block_table=_FakeT(np.zeros((3, 4096), dtype=np.int32), "int32"),
        query_start_loc=_FakeT(np.array([0, 1, 2, 302], dtype=np.int32), "int32"),
        _jittor_acl_seq_lens_exact=(4097, 4097, 50000),
        _jittor_acl_query_start_loc_cpu=(0, 1, 2, 302),
    )
    out4 = _FakeT(np.zeros((T, 4, 256), dtype=np.float32))
    impl.forward_qsa(layer, _FakeT(np.zeros((T, 4, 256))), _FakeT(np.zeros((T, 1, 256))), _FakeT(np.zeros((T, 1, 256))), kv512, meta, out4, _FakeT(np.zeros(T, dtype=np.int32)))
    assert sfa_calls == [(2, [1, 2], [4097, 4097])]
    assert fa_calls == [(300, 50000, 49700)]
    assert float(out4.arr[:2].min()) == 3.0 and float(out4.arr[2:].min()) == 7.0

    # With HQ=8: L=50000 > 36864 -> falls back to unified PA_BSND SFA (zero FA_V2 calls)
    fa_calls.clear(); sfa_calls.clear()
    out8 = _FakeT(np.zeros((T, 8, 256), dtype=np.float32))
    impl.forward_qsa(layer, _FakeT(np.zeros((T, 8, 256))), _FakeT(np.zeros((T, 1, 256))), _FakeT(np.zeros((T, 1, 256))), kv512, meta, out8, _FakeT(np.zeros(T, dtype=np.int32)))
    assert fa_calls == [] and len(sfa_calls) == 1 and sfa_calls[0][0] == T


def test_acl_qsa_r2_hardening_contracts(monkeypatch):
    """Verify short t2r rejection, backing stride/offset validation, dep_token forwarding, RoPE bounds, and GDN spec fallback."""
    import numpy as np
    from jittor_vllm import acl_qwen4_qsa as qsa
    from jittor_vllm import acl_qwen_gdn as gdn

    # 1. _qsa_group_runs_np rejects short t2r and OOB req
    with pytest.raises(ValueError):
        qsa._qsa_group_runs_np([0], 4, 1)
    with pytest.raises(ValueError):
        qsa._qsa_group_runs_np([0, 2], 2, 2)

    # 2. _validate_qsa_backing_views rejects strided slice & overlapping rope offset
    class _View:
        def __init__(self, shape, strides, contig=False):
            self.shape = shape
            self._st = strides
            self._c = contig
        @property
        def ndim(self):
            return len(self.shape)
        def stride(self, d):
            return self._st[d]
        def is_contiguous(self):
            return self._c

    backing = _View((8, 8, 1, 140), (8 * 140, 140, 140, 1), contig=True)
    bad_kc = _View((8, 4, 1, 128), (8 * 140, 280, 140, 1), contig=False)
    good_kc = _View((8, 4, 1, 128), (8 * 140, 140, 140, 1), contig=False)
    good_rpc = _View((8, 4, 1, 3), (8 * 140 // 4, 140 // 4, 35, 1), contig=False)
    assert qsa._validate_qsa_backing_views(bad_kc, good_rpc, backing, 128) is False
    assert qsa._validate_qsa_backing_views(good_kc, good_rpc, backing, 120) is False  # overlaps K[0:128]!
    assert qsa._validate_qsa_backing_views(good_kc, good_rpc, backing, 128) is True

    # 3. acl_qsa_lightning_indexer_batched handles empty items without jt.concat([])
    monkeypatch.setattr(qsa.jt, "empty", lambda sh, dtype=None: (sh, dtype), raising=False)
    assert qsa.acl_qsa_lightning_indexer_batched([], None, None, None, 512) == []

    # 4. acl_qsa_rope_r64 rejects D < 64 and empty cos_sin_cache
    monkeypatch.setattr(qsa, "_as_jt", lambda x: x)
    monkeypatch.setattr(qsa, "_contig", lambda x: x)
    bad_x = types.SimpleNamespace(ndim=3, shape=(2, 4, 32), dtype="bfloat16")
    cs_ok = types.SimpleNamespace(ndim=2, shape=(16, 64), dtype="float32")
    pos_ok = types.SimpleNamespace(ndim=1, shape=(2,), dtype="int64")
    with pytest.raises(ValueError):
        qsa.acl_qsa_rope_r64(bad_x, cs_ok, pos_ok)
    good_x = types.SimpleNamespace(ndim=3, shape=(2, 4, 128), dtype="bfloat16")
    cs_empty = types.SimpleNamespace(ndim=2, shape=(0, 64), dtype="float32")
    with pytest.raises(ValueError):
        qsa.acl_qsa_rope_r64(good_x, cs_empty, pos_ok)

    # 5. GDN multi-token decode per request delegates cleanly to original forward before state update
    orig_called = []
    class _SpecGDN:
        prefix = "layer.0"
        def forward_cuda(self, hs):
            orig_called.append(hs)
            return "ORIG_SPEC_OUT"
        def forward_native(self, hs):
            return "ORIG_NATIVE"
    monkeypatch.setattr(gdn, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(gdn, "jtk", types.SimpleNamespace(
        acl_gdn_decode_fused=lambda *a, **kw: None,
        acl_gdn_prefill_chunked=lambda *a, **kw: None,
        acl_gdn_build_prefill_plan=lambda *a, **kw: None,
    ))
    cur_meta = [types.SimpleNamespace(num_decodes=2, num_decode_tokens=3, num_prefills=0)]
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(
        get_forward_context=lambda: types.SimpleNamespace(attn_metadata={"layer.0": cur_meta[0]})
    ))
    mod_g = types.SimpleNamespace(QwenGatedDeltaNetAttention=_SpecGDN)
    assert gdn.patch_qwen_gdn_acl(mod_g) is True
    assert _SpecGDN().forward_cuda("HS_IN") == "ORIG_SPEC_OUT" and orig_called == ["HS_IN"]
    # Also delegate when num_decodes==0 but num_decode_tokens>0
    cur_meta[0] = types.SimpleNamespace(num_decodes=0, num_decode_tokens=1, num_prefills=0)
    assert _SpecGDN().forward_cuda("HS_IN0") == "ORIG_SPEC_OUT" and orig_called == ["HS_IN", "HS_IN0"]

    # 6. T==B non-pure-decode with missing/stale host metadata must NOT enter decode pre-indexer
    class _Arr2:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = tuple(shape)
            self.dtype = dtype
        @property
        def ndim(self):
            return len(self.shape)
        def numel(self):
            p = 1
            for d in self.shape:
                p *= d
            return p
        def is_contiguous(self):
            return True
        def __getitem__(self, idx):
            return self
    pre_dec_calls = []
    pf_uac_calls = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(Tensor=lambda x: x))
    monkeypatch.setattr(qsa, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(qsa.jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    monkeypatch.setattr(qsa, "acl_qsa_pre_indexer_decode", lambda *a, **kw: pre_dec_calls.append(True))
    monkeypatch.setattr(qsa, "acl_qsa_prefill_uac", lambda *a, **kw: pf_uac_calls.append(True))
    monkeypatch.setattr(qsa, "acl_qsa_qnorm_rope_gather_r64", lambda *a, **kw: _Arr2((2, 4, 128)))
    monkeypatch.setattr(qsa, "_QSA_SFA_BLK513_ONLY_FLAG", [False])
    raw_m2 = types.SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=_Arr2((2,), "int32"),  # missing _acl_qsa_host_meta!
        query_start_loc=_Arr2((3,), "int32"),
        logical_positions=_Arr2((2,), "int64"),
        slot_mapping=_Arr2((2,), "int64"),
        block_table=_Arr2((2, 4), "int32"),
    )
    comp_m2 = types.SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=_Arr2((2,), "int32"),
        slot_mapping=_Arr2((2,), "int64"),
        block_table=_Arr2((2, 4), "int32"),
    )
    class _IdxTB:
        compress_ratio = 4
        index_head_dim = 128
        index_kv_heads = 1
        index_n_heads = 4
        token_topk = 2048
        skip_topk = False
        raw_key_cache = types.SimpleNamespace(key_cache=_Arr2((4, 4, 1, 128)), rope_position_cache=None, kv_cache=None)
        compressed_key_cache = types.SimpleNamespace(kv_cache=_Arr2((4, 16, 1, 128)))
        rotary_emb = types.SimpleNamespace(rotary_dim=64, is_neox_style=True, cos_sin_cache=_Arr2((32, 64), "float32"))
        q_layernorm = types.SimpleNamespace(weight=_Arr2((128,)), variance_epsilon=1e-6)
        k_layernorm = types.SimpleNamespace(weight=_Arr2((128,)), variance_epsilon=1e-6)
        def _metadata(self):
            return (raw_m2, comp_m2)
        def index_qk_proj(self, hs):
            return _Arr2((2, 640)), None
        def _select(self, q, cm, out):
            return "SELECTED"
        def _update_and_compress(self, *a, **kw):
            return None
        def forward(self, *a, **kw):
            return "ORIG"
    mod_i = types.SimpleNamespace(QSAIndexer=_IdxTB)
    assert qsa.patch_qsa_indexer_acl(mod_i) is True
    assert _IdxTB().forward(_Arr2((2, 2048)), _Arr2((2,), "int64")) == "SELECTED"
    assert pre_dec_calls == [] and pf_uac_calls == [True]


def test_w2_long_context_bounds_and_runtime_mask_contracts(monkeypatch):
    """W2 contracts: runtime start_pos mask (zero JIT variants), 128K cap, LI table bounds,
    QK-RoPE cs_rows & shared FP32 table, and paged FIA active negative page rejection."""
    import numpy as np
    from jittor_vllm import acl_platform as plat
    from jittor_vllm import acl_qk_rope as qkr
    from jittor_vllm import acl_qwen4 as q4
    from jittor_vllm import acl_qwen4_qsa as qsa
    from jittor_vllm import triton_attn as ta

    # 1. acl_qsa_blk513_to_mask: single compiled source across start_pos values + >131072 rejection
    code_calls = []
    class _FakeBlk:
        def __init__(self, shape):
            self.shape = tuple(shape)
        def int32(self):
            return self
    monkeypatch.setattr(qsa, "_contig", lambda x: x)
    monkeypatch.setattr(qsa.jt, "code", lambda shapes, dtypes, ins, **kw: (code_calls.append(kw), ["MASK"])[1], raising=False)
    qsa._SRC_CACHE.clear()
    qsa.acl_qsa_blk513_to_mask(_FakeBlk((64, 513)), 0, 65536, 4)
    qsa.acl_qsa_blk513_to_mask(_FakeBlk((64, 513)), 4096, 131072, 4)
    qsa.acl_qsa_blk513_to_mask(_FakeBlk((64, 513)), 131008, 131072, 4)
    assert len({c["cuda_src"] for c in code_calls}) == 1
    assert [c["data"]["start_pos"] for c in code_calls] == [0.0, 4096.0, 131008.0]
    with pytest.raises(ValueError, match="131072"):
        qsa.acl_qsa_blk513_to_mask(_FakeBlk((64, 513)), 0, 131073, 4)
    with pytest.raises(ValueError, match="131072"):
        qsa.acl_qsa_blk513_to_mask(_FakeBlk((64, 513)), 0, 0, 4)

    # 2. _acl_qsa_mfia_max_len unified default + env + 131072 clamp
    monkeypatch.delenv("JITTOR_VLLM_ACL_QSA_MASKED_FIA_MAX_LEN", raising=False)
    assert q4._acl_qsa_mfia_max_len(4) == 65536
    assert q4._acl_qsa_mfia_max_len(8) == 36864
    monkeypatch.setenv("JITTOR_VLLM_ACL_QSA_MASKED_FIA_MAX_LEN", "262144")
    assert q4._acl_qsa_mfia_max_len(4) == 131072

    # 3. _get_or_build_qsa_li_plan rejects truncated compressed page_table or OOB/negative active page
    buf_id = 987654
    gen = 7
    monkeypatch.setitem(qsa._QSA_BUF_GEN, buf_id, gen)
    monkeypatch.setattr(qsa.jt, "array", lambda a, dtype=None: a, raising=False)
    monkeypatch.setattr(qsa.jt, "sync", lambda *a, **kw: None, raising=False)
    t2r = np.zeros(4, dtype=np.int32)
    qpos = np.arange(131068, 131072, dtype=np.int32)
    sl = np.array([131072], dtype=np.int32)
    pt_short_np = np.arange(255, dtype=np.int32).reshape(1, 255)
    pt_short = types.SimpleNamespace(shape=(1, 255), var_ptr=111)
    hm_short = (gen, t2r, qpos, sl, pt_short_np, id(pt_short), None, buf_id, 111, None)
    with pytest.raises(ValueError, match="page_table width 255 < required 256"):
        qsa._get_or_build_qsa_li_plan(
            hm_short, pt_short, 4, 1, 512, 4, 4, comp_page_size=128, num_comp_blocks=512
        )
    pt_bad_np = np.arange(256, dtype=np.int32).reshape(1, 256)
    pt_bad_np[0, 255] = -1
    pt_bad = types.SimpleNamespace(shape=(1, 256), var_ptr=222)
    hm_bad = (gen, t2r, qpos, sl, pt_bad_np, id(pt_bad), None, buf_id, 222, None)
    with pytest.raises(ValueError, match="out of range"):
        qsa._get_or_build_qsa_li_plan(
            hm_bad, pt_bad, 4, 1, 512, 4, 4, comp_page_size=128, num_comp_blocks=512
        )
    pt_ok_np = np.arange(256, dtype=np.int32).reshape(1, 256)
    pt_ok = types.SimpleNamespace(shape=(1, 256), var_ptr=333)
    hm_ok = (gen, t2r, qpos, sl, pt_ok_np, id(pt_ok), None, buf_id, 333, None)
    plan_ok = qsa._get_or_build_qsa_li_plan(
        hm_ok, pt_ok, 4, 1, 512, 4, 4, comp_page_size=128, num_comp_blocks=512
    )
    assert plan_ok is not None and plan_ok["has_fallback"] is False and plan_ok["total_q"] == 4

    # 4. acl_fused_qk_rmsnorm_rope_gate rejects OOB/negative positions even with smaller seq_len hint,
    #    caches bounds once per step on exact layer attn_metadata, and invalidates shared FP32 cache on mutation
    class _FakeVar:
        def __init__(self, arr, dtype="bfloat16", var_ptr=None, ver=(1,)):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = dtype
            self.var_ptr = var_ptr
            self.device_id = 0
            self._ver = list(ver)
        def _saved_storage_version(self):
            return tuple(self._ver)
        def numel(self):
            return int(self._arr.size)
        def _storage_is_contiguous(self):
            return True
        def contiguous(self):
            return self
        def stop_grad(self):
            return self
        def float32(self):
            return _FakeVar(self._arr.astype(np.float32), "float32", var_ptr=(self.var_ptr or 0) + 1, ver=self._ver)
        def bfloat16(self):
            return _FakeVar(self._arr.astype(np.float32), "bfloat16", var_ptr=(self.var_ptr or 0) + 2, ver=self._ver)
        def int32(self):
            return _FakeVar(self._arr.astype(np.int32), "int32", var_ptr=self.var_ptr, ver=self._ver)
        def int64(self):
            return _FakeVar(self._arr.astype(np.int64), "int64", var_ptr=self.var_ptr, ver=self._ver)
        @property
        def ndim(self):
            return self._arr.ndim
        def __getitem__(self, idx):
            return _FakeVar(self._arr[idx], self.dtype, var_ptr=self.var_ptr, ver=self._ver)
        def numpy(self):
            return self._arr
    monkeypatch.setattr(qkr.jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    qk_calls = []
    monkeypatch.setattr(qkr.jt, "code", lambda shapes, dtypes, ins, **kw: (qk_calls.append((shapes, kw)), ("Q", "K", "V", "G"))[1], raising=False)
    qkv_v = _FakeVar(np.zeros((4, (2 * 2 + 2 * 1) * 256), dtype=np.float32), "bfloat16")
    qw_v = _FakeVar(np.zeros((256,), dtype=np.float32), "bfloat16", var_ptr=100)
    kw_v = _FakeVar(np.zeros((256,), dtype=np.float32), "bfloat16", var_ptr=200)
    cs_v = _FakeVar(np.zeros((16, 64), dtype=np.float32), "float32", var_ptr=300)
    # Direct OOB and negative positions must be rejected even if max_position_hint=3
    with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, qw_v, kw_v, cs_v, _FakeVar(np.array([13, 14, 15, 16], dtype=np.int64), "int64"), 2, 1, max_position_hint=3)
    with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, qw_v, kw_v, cs_v, _FakeVar(np.array([-1, 0, 1, 2], dtype=np.int64), "int64"), 2, 1, max_position_hint=3)
    with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, qw_v, kw_v, cs_v, _FakeVar(np.array([0, 1, 2, 3], dtype=np.int64), "int64"), 2, 1, max_position_hint=16)
    # Direct dtype/weight shape checks reject malformed inputs
    with pytest.raises(ValueError, match="1D bfloat16 qw"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, _FakeVar(np.zeros((128,), dtype=np.float32), "bfloat16"), kw_v, cs_v, _FakeVar(np.array([0, 1, 2, 3], dtype=np.int64), "int64"), 2, 1)
    with pytest.raises(ValueError, match="float32 cos_sin_f32"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, qw_v, kw_v, _FakeVar(np.zeros((16, 64), dtype=np.float32), "bfloat16"), _FakeVar(np.array([0, 1, 2, 3], dtype=np.int64), "int64"), 2, 1)

    # Step-level position bounds cache reads positions.numpy() only ONCE across multiple layers
    pos_reads = [0]
    class _TrackedPos(_FakeVar):
        def numpy(self):
            pos_reads[0] += 1
            return super().numpy()
    pos_good = _TrackedPos(np.array([0, 1, 2, 15], dtype=np.int64), "int64", var_ptr=900)
    step_meta = types.SimpleNamespace(_jittor_acl_seq_lens_exact=(16,))
    qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, qw_v, kw_v, cs_v, pos_good, 2, 1, max_position_hint=15, pos_bounds_cache_owner=step_meta)
    qkr.acl_fused_qk_rmsnorm_rope_gate(qkv_v, qw_v, kw_v, cs_v, pos_good, 2, 1, max_position_hint=15, pos_bounds_cache_owner=step_meta)
    assert len(qk_calls) == 2 and pos_reads[0] == 1 and qk_calls[0][1]["data"]["use_batched"] == 1.0

    # Verify shared FP32 cos_sin_cache across layers + version invalidation + exact prefix lookup
    cs_cast_count = [0]
    class _TrackedCS(_FakeVar):
        def float32(self):
            cs_cast_count[0] += 1
            return super().float32()
    shared_raw_cs = _TrackedCS(np.ones((32, 64), dtype=np.float32), "bfloat16", var_ptr=5555, ver=(1,))
    monkeypatch.setattr(plat, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(plat.jt, "Var", _FakeVar, raising=False)
    monkeypatch.setattr(plat.jt, "sync", lambda *a, **kw: None, raising=False)
    seen_cs = []
    monkeypatch.setattr(qkr, "acl_fused_qk_rmsnorm_rope_gate", lambda qkv, qw, kw, cs, pos, *a, **kwargs: (seen_cs.append((cs, qw, kwargs.get("max_position_hint"), kwargs.get("pos_bounds_cache_owner"))), "OK")[1])
    other_meta = types.SimpleNamespace(max_seq_len=999)
    l0_meta = types.SimpleNamespace(_jittor_acl_seq_lens_exact=(16,))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(
        get_forward_context=lambda: types.SimpleNamespace(attn_metadata={"other.layer": other_meta, "layer.0": l0_meta})
    ))
    class _FakeQ3Next:
        def __init__(self, prefix):
            self.prefix = prefix
            self.attn_output_gate = True
            self.head_dim = 256
            self.num_heads = 2
            self.num_kv_heads = 1
            self.rotary_emb = types.SimpleNamespace(rotary_dim=64, is_neox_style=True, cos_sin_cache=shared_raw_cs, mrope_section=(11, 11, 10), mrope_interleaved=True)
            self.q_norm = types.SimpleNamespace(weight=qw_v, variance_epsilon=1e-6)
            self.k_norm = types.SimpleNamespace(weight=kw_v, variance_epsilon=1e-6)
        def _project_qkv_gate(self, qkv, pos):
            return "ORIG"
    mod_q3 = types.SimpleNamespace(Qwen3NextAttention=_FakeQ3Next)
    assert plat.patch_qwen3_next_attn_acl(mod_q3) is True
    l0, l1 = _FakeQ3Next("layer.0"), _FakeQ3Next("layer.1")
    assert l0._project_qkv_gate(qkv_v, pos_good) == "OK"
    assert l1._project_qkv_gate(qkv_v, pos_good) == "OK"
    # Shared FP32 table built once; l1 unmatched prefix gets None (NOT other_meta's 999!)
    assert cs_cast_count[0] == 1 and seen_cs[0][0] is seen_cs[1][0]
    assert seen_cs[0][2] == 15 and seen_cs[0][3] is l0_meta
    assert seen_cs[1][2] is None and seen_cs[1][3] is None
    # In-place mutation bumping storage version invalidates shared FP32 table; Q weight replacement refreshes qw
    shared_raw_cs._ver[0] += 1
    assert l0._project_qkv_gate(qkv_v, pos_good) == "OK"
    assert cs_cast_count[0] == 2 and seen_cs[2][0] is not seen_cs[0][0]
    l0.q_norm.weight = _FakeVar(np.ones((256,), dtype=np.float32), "bfloat16", var_ptr=777)
    assert l0._project_qkv_gate(qkv_v, pos_good) == "OK"
    assert seen_cs[3][1] is not seen_cs[2][1]

    # 5. _acl_prefill_attention rejects active negative/OOB physical pages on BOTH paged TND FIA and mixed split
    class _FakeBT:
        def __init__(self, arr, attach_cpu=True):
            self._arr = np.asarray(arr, dtype=np.int32)
            self.shape = self._arr.shape
            self.dtype = "int32"
            if attach_cpu:
                self._acl_bt_obj = types.SimpleNamespace(block_table=types.SimpleNamespace(np=self._arr))
        def __getitem__(self, idx):
            return self
        def __ge__(self, other):
            return self
        def numpy(self):
            return self._arr
    fia_called = []
    fake_jtk = types.SimpleNamespace(
        acl_fused_infer_attention=lambda *a, **kw: (lambda *args, **kwargs: (fia_called.append(kw), "FIA_OUT")[1]),
        acl_paged_incre_flash_attention=lambda *a, **kw: (lambda *args, **kwargs: _FakeVar(np.zeros((1, 12, 256), dtype=np.float32))),
    )
    monkeypatch.setitem(sys.modules, "jittor.kernels", fake_jtk)
    kv5d = types.SimpleNamespace(ndim=5, shape=(2, 8, 128, 2, 256))
    # Prefix prefill (q_len=128 < seq_len=256) enters paged TND FIA
    q_pf = types.SimpleNamespace(shape=(128, 12, 256), dtype="bfloat16", _storage_is_contiguous=lambda: True)
    k_pf = types.SimpleNamespace(shape=(128, 2, 256), dtype="bfloat16")
    v_pf = types.SimpleNamespace(shape=(128, 2, 256), dtype="bfloat16")
    meta_bad_bt = types.SimpleNamespace(
        num_actual_tokens=128,
        _jittor_acl_query_start_loc_cpu=(0, 128),
        _jittor_acl_seq_lens_exact=(256,),
        block_table=_FakeBT(np.array([[0, -1]], dtype=np.int32), attach_cpu=True),
    )
    with pytest.raises(ValueError, match="active block_table pages"):
        ta._acl_prefill_attention(q_pf, k_pf, v_pf, kv5d, meta_bad_bt, 0.0625, {})
    # Also rejects OOB page when CPU mirror is absent (eager fallback check)
    meta_oob_bt = types.SimpleNamespace(
        num_actual_tokens=128,
        _jittor_acl_query_start_loc_cpu=(0, 128),
        _jittor_acl_seq_lens_exact=(256,),
        block_table=_FakeBT(np.array([[0, 8]], dtype=np.int32), attach_cpu=False),
    )
    with pytest.raises(ValueError, match="active block_table pages"):
        ta._acl_prefill_attention(q_pf, k_pf, v_pf, kv5d, meta_oob_bt, 0.0625, {})
    # Mixed split (req0=decode with seq_len=256, req1=fresh prefill 128) must ALSO reject active -1!
    meta_mixed_bad = types.SimpleNamespace(
        num_actual_tokens=129,
        _jittor_acl_query_start_loc_cpu=(0, 1, 129),
        _jittor_acl_seq_lens_exact=(256, 128),
        block_table=_FakeBT(np.array([[0, -1], [2, -1]], dtype=np.int32), attach_cpu=True),
    )
    q_m = types.SimpleNamespace(shape=(129, 12, 256), dtype="bfloat16", _storage_is_contiguous=lambda: True)
    k_m = types.SimpleNamespace(shape=(129, 2, 256), dtype="bfloat16")
    v_m = types.SimpleNamespace(shape=(129, 2, 256), dtype="bfloat16")
    with pytest.raises(ValueError, match="active block_table pages"):
        ta._acl_prefill_attention(q_m, k_m, v_m, kv5d, meta_mixed_bad, 0.0625, {})
    # Padding -1 beyond active n_blk_r for shorter prefix req in multi-req batch is allowed
    meta_pad_bt = types.SimpleNamespace(
        num_actual_tokens=256,
        _jittor_acl_query_start_loc_cpu=(0, 128, 256),
        _jittor_acl_seq_lens_exact=(256, 128),
        block_table=_FakeBT(np.array([[0, 1], [2, -1]], dtype=np.int32), attach_cpu=True),
    )
    q_p2 = types.SimpleNamespace(shape=(256, 12, 256), dtype="bfloat16", _storage_is_contiguous=lambda: True)
    k_p2 = types.SimpleNamespace(shape=(256, 2, 256), dtype="bfloat16")
    v_p2 = types.SimpleNamespace(shape=(256, 2, 256), dtype="bfloat16")
    monkeypatch.setattr(ta.jt, "where", lambda *a, **kw: meta_pad_bt.block_table, raising=False)
    monkeypatch.setattr(ta.jt, "zeros_like", lambda x: x, raising=False)
    monkeypatch.setattr(ta, "_get_acl_causal_mask", lambda n: "MASK", raising=False)
    assert ta._acl_prefill_attention(q_p2, k_p2, v_p2, kv5d, meta_pad_bt, 0.0625, {}) == "FIA_OUT"
    assert len(fia_called) == 1 and fia_called[0]["block_size"] == 128

    # 6. QSA decode LI (even without host_meta or for short mixed-length seq) and batched LI validate page table
    monkeypatch.setattr(qsa.jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    monkeypatch.setattr(qsa, "_as_jt", lambda x: x)
    monkeypatch.setattr(qsa, "_contig", lambda x: x)
    # Short decode request (seq_len=128 -> n_comp=32 <= block_topk=512) with OOB page 8 in 8-block cache must fail!
    q_d = _FakeVar(np.zeros((1, 4, 128), dtype=np.float32), "bfloat16")
    kv_d = _FakeVar(np.zeros((8, 128, 1, 128), dtype=np.float32), "bfloat16")
    pt_d_oob = _FakeVar(np.array([[8]], dtype=np.int32), "int32")
    sl_d = _FakeVar(np.array([128], dtype=np.int32), "int32")
    qpos_d = _FakeVar(np.array([127], dtype=np.int64), "int64")
    t2r_d = _FakeVar(np.array([0], dtype=np.int32), "int32")
    with pytest.raises(ValueError, match="page_table active pages"):
        qsa.acl_qsa_select_paged_tokens(q_d, kv_d, pt_d_oob, t2r_d, qpos_d, sl_d, token_topk=2048, compress_ratio=4)
    # Prefill batched LI with OOB page 8 at end of 4096-token seq (1024 comp tokens -> 8 pages) must fail!
    q_p = _FakeVar(np.zeros((2052, 4, 128), dtype=np.float32), "bfloat16")
    pt_p_oob = _FakeVar(np.array([[0, 1, 2, 3, 4, 5, 6, 8]], dtype=np.int32), "int32")
    sl_p = _FakeVar(np.array([4096], dtype=np.int32), "int32")
    qpos_p = _FakeVar(np.arange(2044, 4096, dtype=np.int64), "int64")
    t2r_p = _FakeVar(np.zeros(2052, dtype=np.int32), "int32")
    monkeypatch.setattr(qsa, "jtk", types.SimpleNamespace(has_acl_lightning_indexer=lambda: True), raising=False)
    with pytest.raises(ValueError, match="page_table active pages"):
        qsa.acl_qsa_select_paged_tokens(q_p, kv_d, pt_p_oob, t2r_p, qpos_p, sl_p, token_topk=2048, compress_ratio=4)

    # 7. Missing-host-meta fallback handles multi-element Tensor.__bool__ safely and invalidates on version bump
    class _StrictBoolVar(_FakeVar):
        def __bool__(self):
            if self._arr.size != 1:
                raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
            return bool(self._arr.item())
        def is_contiguous(self):
            return True
    uac_ok = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(Tensor=lambda x: x))
    monkeypatch.setattr(qsa, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(qsa, "acl_qsa_prefill_uac", lambda *a, **kw: uac_ok.append(True))
    monkeypatch.setattr(qsa, "acl_qsa_qnorm_rope_gather_r64", lambda *a, **kw: _StrictBoolVar(np.zeros((2, 4, 128), dtype=np.float32)))
    monkeypatch.setattr(qsa, "_QSA_SFA_BLK513_ONLY_FLAG", [False])
    fb_t2r = _StrictBoolVar(np.array([0, 0], dtype=np.int32), "int32", var_ptr=9101, ver=(1,))
    fb_qp = _StrictBoolVar(np.array([0, -1], dtype=np.int64), "int64", var_ptr=9102, ver=(1,))
    fb_sl = _StrictBoolVar(np.array([4], dtype=np.int32), "int32", var_ptr=9103, ver=(1,))
    fb_pos = _StrictBoolVar(np.array([0, -1], dtype=np.int64), "int64", var_ptr=9104, ver=(1,))
    raw_fb = types.SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=fb_t2r,
        query_start_loc=_StrictBoolVar(np.array([0, 1], dtype=np.int32), "int32"),
        logical_positions=fb_qp,
        slot_mapping=_StrictBoolVar(np.array([0, -1], dtype=np.int64), "int64"),
        block_table=_StrictBoolVar(np.zeros((1, 4), dtype=np.int32), "int32"),
    )
    comp_fb = types.SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=fb_t2r,
        logical_positions=fb_qp,
        seq_lens=fb_sl,
        slot_mapping=_StrictBoolVar(np.array([0, -1], dtype=np.int64), "int64"),
        block_table=_StrictBoolVar(np.zeros((1, 4), dtype=np.int32), "int32"),
    )
    class _IdxFb:
        compress_ratio = 4
        index_head_dim = 128
        index_kv_heads = 1
        index_n_heads = 4
        token_topk = 2048
        skip_topk = False
        raw_key_cache = types.SimpleNamespace(key_cache=_StrictBoolVar(np.zeros((4, 4, 1, 128), dtype=np.float32)), rope_position_cache=None, kv_cache=None)
        compressed_key_cache = types.SimpleNamespace(kv_cache=_StrictBoolVar(np.zeros((4, 16, 1, 128), dtype=np.float32)))
        rotary_emb = types.SimpleNamespace(rotary_dim=64, is_neox_style=True, cos_sin_cache=_StrictBoolVar(np.zeros((32, 64), dtype=np.float32), "float32"))
        q_layernorm = types.SimpleNamespace(weight=_StrictBoolVar(np.zeros((128,), dtype=np.float32)), variance_epsilon=1e-6)
        k_layernorm = types.SimpleNamespace(weight=_StrictBoolVar(np.zeros((128,), dtype=np.float32)), variance_epsilon=1e-6)
        def _metadata(self):
            return (raw_fb, comp_fb)
        def index_qk_proj(self, hs):
            return _StrictBoolVar(np.zeros((2, 640), dtype=np.float32)), None
        def _select(self, q, cm, out):
            return "SEL_FB"
        def _update_and_compress(self, *a, **kw):
            return None
        def forward(self, *a, **kw):
            return "ORIG"
    mod_fb = types.SimpleNamespace(QSAIndexer=_IdxFb)
    assert qsa.patch_qsa_indexer_acl(mod_fb) is True
    idx_fb = _IdxFb()
    hs_fb = _StrictBoolVar(np.zeros((2, 2048), dtype=np.float32))
    # Trailing (t2r=0, qpos=-1) passes without Tensor.__bool__ error
    assert idx_fb.forward(hs_fb, fb_pos) == "SEL_FB" and len(uac_ok) == 1
    # In-place mutation of logical_positions bumping version invalidates fallback cache and rejects qpos==seq_len
    fb_qp._arr[0] = 4
    fb_qp._ver[0] += 1
    with pytest.raises(ValueError, match="exceeds request seq_len"):
        idx_fb.forward(hs_fb, fb_pos)


def test_w3_acl_proactive_decode_buckets_and_zero_alloc_staging(monkeypatch):
    """W3: canonical decode buckets, zero-alloc padded staging, proactive scalar updates,
    and QSA _acl_replay_pure_decode confirmation on Call 1 warmup."""
    import contextlib
    import jittor as jt
    import jittor_vllm.triton_attn as ta
    import jittor_vllm.acl_qwen4_qsa as qsa
    import numpy as np

    monkeypatch.setattr(ta, "_acl_active", lambda _jt: True)
    monkeypatch.delenv("JITTOR_VLLM_ACL_DECODE_BATCH_BUCKETS", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_DECODE_BUCKETS", raising=False)

    # 1. Canonical batch bucket ladder and coarse KV block bucket ladder
    assert [ta._acl_decode_batch_bucket(b) for b in (1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 24, 25, 32, 33, 48, 49, 64, 65)] == [
        1, 2, 4, 4, 8, 8, 8, 12, 12, 16, 16, 24, 24, 32, 32, 48, 48, 64, 64, 80
    ]
    assert ta._acl_decode_bucket_lens([512, 4096], 4608) is None
    assert ta._acl_block_bucket(4224, 128, 64) == 36  # 4608 / 128 = 36 blocks (0 transitions for P4096+128)
    assert ta._acl_block_bucket(640, 128, 64) == 8    # 1024 / 128 = 8 blocks

    # 2. _acl_padded_key matches exact target_b key including 2D M-RoPE positions
    base_key = (
        (3,),
        (3, 3),
        ((3,), (3, 16), (3,), (4,)),
        ("query_start_loc", "ngram_context"),
        ((4,), (3, 4)),
        False,
        36,
        None,
        ("dict", ()),
    )
    pk = ta._acl_padded_key(base_key, 3, 4, ["one", "zero", "neg1", "qsl"], ("query_start_loc", "ngram_context"))
    assert pk == (
        (4,),
        (3, 4),
        ((4,), (4, 16), (4,), (5,)),
        ("query_start_loc", "ngram_context"),
        ((5,), (4, 4)),
        False,
        36,
        None,
        ("dict", ()),
    )

    # 3. _acl_stage_padded_args invokes Core PR F _try_stage_padded_step_inputs and falls back cleanly
    class _SimVar:
        def __init__(self, arr, dtype_str=None):
            self._arr = np.asarray(arr).copy()
            self.shape = tuple(self._arr.shape)
            self.dtype = dtype_str or str(self._arr.dtype)
            self.ndim = self._arr.ndim
        def numel(self):
            return int(self._arr.size)
        def clone(self):
            return _SimVar(self._arr.copy(), self.dtype)
        def __getitem__(self, item):
            return _SimVar(self._arr[item], self.dtype)

    monkeypatch.setattr(jt, "Var", _SimVar, raising=False)
    monkeypatch.setattr(jt, "zeros", lambda sh, dtype="int32": _SimVar(np.zeros(sh, dtype=np.bool_ if dtype == "bool" else dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "ones", lambda sh, dtype="int32": _SimVar(np.ones(sh, dtype=dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "full", lambda sh, val, dtype="int32": _SimVar(np.full(sh, val, dtype=dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "arange", lambda s, e=None, dtype="int32": _SimVar(np.arange(s, e, dtype=dtype) if e is not None else np.arange(s, dtype=dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "concat", lambda xs, dim=0: _SimVar(np.concatenate([x._arr for x in xs], axis=dim), xs[0].dtype), raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **k: None, raising=False)
    ta._ACL_PAD_TAIL_CACHE.clear()

    stage_calls = []
    def _fake_stage_padded(targets, sources, tails, axes, resolve_pending=False):
        stage_calls.append((len(targets), list(axes)))
        for dst, src, tail, ax in zip(targets, sources, tails, axes):
            if dst.shape == src.shape:
                dst._arr[...] = src._arr
            else:
                dst._arr[...] = np.concatenate([src._arr, tail._arr], axis=ax)
        return True

    monkeypatch.setattr(jt, "core", types.SimpleNamespace(_try_stage_padded_step_inputs=_fake_stage_padded), raising=False)
    rm = ta._ReplayModel(lambda **kw: kw["input_ids"])
    ids = _SimVar(np.array([11, 22, 33], dtype=np.int64), "int64")
    pos = _SimVar(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.int64), "int64")
    sl = _SimVar(np.array([10, 20, 30], dtype=np.int32), "int32")
    sm = _SimVar(np.array([100, 101, 102], dtype=np.int64), "int64")
    qsl = _SimVar(np.array([0, 1, 2, 3], dtype=np.int32), "int32")
    orig_all = (ids, pos, sl, sm, qsl, qsl)  # note aliased qsl!
    orig_roles = ("zero", "pos", "one", "neg1", "qsl", "qsl")
    staged = rm._acl_stage_padded_args(pk, orig_all, orig_roles, 3, 4)
    assert staged is not None
    assert len(stage_calls) == 1 and stage_calls[0] == (4, [0, 1, 0, 0])
    assert staged[4] is staged[5]  # alias preserved!
    assert staged[0]._arr.tolist() == [11, 22, 33, 0]
    assert staged[1]._arr.tolist() == [[1, 2, 3, 0], [4, 5, 6, 0], [7, 8, 9, 0]]
    assert staged[2]._arr.tolist() == [10, 20, 30, 1]
    assert staged[3]._arr.tolist() == [100, 101, 102, -1]
    assert staged[4]._arr.tolist() == [0, 1, 2, 3, 4]
    # Second call with same bucket reuses identical persistent staging buffers (zero alloc!)
    staged2 = rm._acl_stage_padded_args(pk, orig_all, orig_roles, 3, 4)
    assert all(a is b for a, b in zip(staged, staged2))
    # Fallback works cleanly when Core PR F API is absent (old Core)
    monkeypatch.setattr(jt, "core", types.SimpleNamespace(), raising=False)
    staged_fb = rm._acl_stage_padded_args(pk, orig_all, orig_roles, 3, 4)
    assert staged_fb is not None and staged_fb[0]._arr.tolist() == [11, 22, 33, 0] and staged_fb[4] is staged_fb[5]

    # 4. _ReplayModel._step updates scalar metadata fields, clears skewed KV buckets (P1-1),
    #    and sets _acl_replay_pure_decode on proactive capture.
    seen_meta = []
    meta_tmpl = types.SimpleNamespace(
        seq_lens=sl,
        block_table=_SimVar(np.zeros((3, 4), dtype=np.int32), "int32"),
        slot_mapping=sm,
        query_start_loc=qsl,
        num_actual_tokens=3,
        num_decodes=3,
        num_decode_tokens=3,
        num_reqs=3,
        num_prefills=0,
        _jittor_acl_decode_buckets=None,
        _jittor_acl_seq_lens_upper=(1700, 1700, 1700),
    )
    fc_obj = types.SimpleNamespace(attn_metadata={"l0": meta_tmpl}, slot_mapping=None)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(get_forward_context=lambda: fc_obj))
    monkeypatch.setattr(jt, "flag_scope", lambda **kw: contextlib.nullcontext(), raising=False)
    def _rec_model(input_ids, positions, intermediate_tensors=None, **kw):
        m = fc_obj.attn_metadata["l0"]
        seen_meta.append((
            m.num_actual_tokens, m.num_decodes, m.num_reqs,
            m._acl_replay_pure_decode, m._jittor_acl_decode_buckets, m._jittor_acl_seq_lens_upper,
        ))
        return input_ids
    rm2 = ta._ReplayModel(_rec_model)
    object.__setattr__(rm2, "_template", {"l0": meta_tmpl})
    out = rm2._step(
        staged[0], staged[1], staged[2],
        _SimVar(np.zeros((4, 4), dtype=np.int32), "int32"),
        staged[3], staged[4],
    )
    assert out is staged[0]
    assert seen_meta == [(4, 4, 4, True, False, None)]
    assert meta_tmpl.num_actual_tokens == 3  # caller template untouched!
    assert meta_tmpl._jittor_acl_seq_lens_upper == (1700, 1700, 1700)

    # 4b. P1-1 regression: with JITTOR_VLLM_ACL_DECODE_BUCKETS=1, proactive 5->8 capture
    #     must NOT re-derive skewed [2048]*5+[256]*3 buckets in _acl_decode_attention!
    monkeypatch.setenv("JITTOR_VLLM_ACL_DECODE_BUCKETS", "1")
    recorded_fia_lens = []
    monkeypatch.setitem(
        sys.modules, "jittor.kernels",
        types.SimpleNamespace(
            acl_paged_incre_flash_attention=lambda h, kvh, bsz, sc, alens, layout="BNSD": (
                recorded_fia_lens.append(list(alens)) or (lambda q, kv, bt, atten_mask=None: q)
            )
        ),
    )
    monkeypatch.setattr(jt, "logical_not", lambda x: x, raising=False)
    class _FiaVar(_SimVar):
        def cast(self, dt):
            return self
        def reshape(self, sh):
            return _FiaVar(np.zeros(sh, dtype=np.float32), self.dtype)
    q8 = _FiaVar(np.zeros((8, 4, 128), dtype=np.float32), "bfloat16")
    kv5d = _FiaVar(np.zeros((2, 32, 128, 1, 128), dtype=np.float32), "bfloat16")
    bt8 = _FiaVar(np.zeros((8, 16), dtype=np.int32), "int32")
    dm8 = _FiaVar(np.zeros((8, 1, 1, 2048), dtype=np.bool_), "bool")
    # Cloned proactive metadata has _jittor_acl_decode_buckets=False, _jittor_acl_seq_lens_upper=None
    proactive_meta8 = types.SimpleNamespace(_jittor_acl_decode_buckets=False, _jittor_acl_seq_lens_upper=(1700,)*5 + (1,)*3)
    ta._acl_decode_attention(q8, kv5d, _FiaVar(np.ones((8,), dtype=np.int32), "int32"), bt8, 0.1, (bt8, None, dm8), attn_metadata=proactive_meta8)
    assert recorded_fia_lens == [[2048] * 8]
    monkeypatch.delenv("JITTOR_VLLM_ACL_DECODE_BUCKETS", raising=False)

    # 4c. P2-1 regression: _metadata_binding_sig distinguishes [A,A,B] vs [A,B,B] across GDN layers
    va = _SimVar(np.array([1, 2], dtype=np.int32), "int32")
    vb = _SimVar(np.array([3, 4], dtype=np.int32), "int32")
    m_aab = {
        "g0": types.SimpleNamespace(non_spec_state_indices_tensor=va),
        "g1": types.SimpleNamespace(non_spec_state_indices_tensor=va),
        "g2": types.SimpleNamespace(non_spec_state_indices_tensor=vb),
    }
    m_abb = {
        "g0": types.SimpleNamespace(non_spec_state_indices_tensor=va),
        "g1": types.SimpleNamespace(non_spec_state_indices_tensor=vb),
        "g2": types.SimpleNamespace(non_spec_state_indices_tensor=vb),
    }
    vals_aab, _ = ta._metadata_tensors_with_roles(m_aab)
    vals_abb, _ = ta._metadata_tensors_with_roles(m_abb)
    assert ta._metadata_binding_sig(m_aab, vals_aab) != ta._metadata_binding_sig(m_abb, vals_abb)

    # 4d. P2-4 regression: Core _try_stage_padded_step_inputs returning False falls back cleanly
    monkeypatch.setattr(jt, "core", types.SimpleNamespace(_try_stage_padded_step_inputs=lambda *a, **k: False), raising=False)
    staged_false_fb = rm._acl_stage_padded_args(pk, orig_all, orig_roles, 3, 4)
    assert staged_false_fb is not None and staged_false_fb[0]._arr.tolist() == [11, 22, 33, 0] and staged_false_fb[4] is staged_false_fb[5]

    # 5. _capture passes record_delay=0 on ACL and falls back on old Core capture_step without record_delay
    cap_calls = []
    def _cap_new(fn, *, record=True, record_delay=2):
        cap_calls.append(("new", record, record_delay))
        return types.SimpleNamespace(_record_delay=record_delay, _specialize_inputs=True)
    monkeypatch.setattr(jt, "capture_step", _cap_new, raising=False)
    c1 = rm2._capture()
    assert cap_calls[-1] == ("new", True, 0) and c1._specialize_inputs is False
    def _cap_old(fn, *, record=True):
        cap_calls.append(("old", record))
        return types.SimpleNamespace(_record_delay=2, _specialize_inputs=True)
    monkeypatch.setattr(jt, "capture_step", _cap_old, raising=False)
    c2 = rm2._capture()
    assert cap_calls[-1] == ("old", True) and c2._record_delay == 0

    # 6. P2-4 regression: real QSA acl_idx_forward routes to acl_qsa_pre_indexer_decode on Call 1
    #    (keep_graph=0, missing host_meta) when _acl_replay_pure_decode=True, and falls through when False.
    dec_calls = []
    monkeypatch.setattr(qsa, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    monkeypatch.setattr(qsa, "acl_qsa_pre_indexer_decode", lambda *a, **k: (dec_calls.append(a[0].shape[0]), _SimVar(np.zeros((4, 4, 128), dtype=np.float32), "bfloat16"))[1])
    class _QsaSimVar(_SimVar):
        def _storage_is_contiguous(self):
            return True
    raw_q = types.SimpleNamespace(
        num_actual_tokens=4,
        block_table=_QsaSimVar(np.zeros((4, 4), dtype=np.int32), "int32"),
        query_start_loc=_QsaSimVar(np.arange(5, dtype=np.int32), "int32"),
        logical_positions=_QsaSimVar(np.zeros((4,), dtype=np.int64), "int64"),
        slot_mapping=_QsaSimVar(np.array([0, 1, 2, -1], dtype=np.int64), "int64"),
        token_to_req=_QsaSimVar(np.arange(4, dtype=np.int32), "int32"),
        _acl_replay_pure_decode=True,
    )
    comp_q = types.SimpleNamespace(
        num_actual_tokens=4,
        slot_mapping=_QsaSimVar(np.array([0, 1, 2, -1], dtype=np.int64), "int64"),
        token_to_req=raw_q.token_to_req,
    )
    class _IdxW3:
        compress_ratio = 4
        index_head_dim = 128
        index_kv_heads = 1
        index_n_heads = 4
        token_topk = 2048
        skip_topk = False
        raw_key_cache = types.SimpleNamespace(key_cache=_QsaSimVar(np.zeros((4, 4, 1, 128), dtype=np.float32), "bfloat16"), rope_position_cache=None, kv_cache=None)
        compressed_key_cache = types.SimpleNamespace(kv_cache=_QsaSimVar(np.zeros((4, 16, 1, 128), dtype=np.float32), "bfloat16"))
        rotary_emb = types.SimpleNamespace(rotary_dim=64, is_neox_style=True, cos_sin_cache=_QsaSimVar(np.zeros((32, 64), dtype=np.float32), "float32"), mrope_section=None, mrope_interleaved=False)
        q_layernorm = types.SimpleNamespace(weight=_QsaSimVar(np.zeros((128,), dtype=np.float32), "bfloat16"), variance_epsilon=1e-6)
        k_layernorm = types.SimpleNamespace(weight=_QsaSimVar(np.zeros((128,), dtype=np.float32), "bfloat16"), variance_epsilon=1e-6)
        def _metadata(self):
            return (raw_q, comp_q)
        def index_qk_proj(self, hs):
            return _QsaSimVar(np.zeros((4, 640), dtype=np.float32), "bfloat16"), None
        def _select(self, q, cm, out):
            return "DEC_SEL"
        def _update_and_compress(self, *a, **k):
            return None
        def forward(self, *a, **k):
            return "ORIG"
    mod_idx = types.SimpleNamespace(QSAIndexer=_IdxW3)
    assert qsa.patch_qsa_indexer_acl(mod_idx) is True
    idx_w3 = _IdxW3()
    assert idx_w3.forward(_QsaSimVar(np.zeros((4, 256)), "bfloat16"), _QsaSimVar(np.zeros((4,), dtype=np.int64), "int64")) == "DEC_SEL"
    assert dec_calls == [4]
    # Without _acl_replay_pure_decode (and keep_graph=0, no host_meta), fused decode pre-indexer does NOT fire
    monkeypatch.setenv("JITTOR_VLLM_ACL_QSA_FUSED_PREFILL", "0")
    raw_q._acl_replay_pure_decode = False
    assert idx_w3.forward(_QsaSimVar(np.zeros((4, 256)), "bfloat16"), _QsaSimVar(np.zeros((4,), dtype=np.int64), "int64")) == "ORIG"
    assert dec_calls == [4]


def test_w3_acl_mixed_gdn_cpu_metadata_and_mamba_apc_copy(monkeypatch):
    """W3: mixed GDN skips .numpy() D2H stalls via version-tagged CPU metadata, and
    Mamba/GDN/PLE APC copy handles temporal + conv (including overlap) without Triton."""
    import contextlib
    import jittor as jt
    import jittor_vllm.acl_platform as ap
    import jittor_vllm.acl_qwen_gdn as gdn
    import numpy as np

    # 1. Mixed GDN uses version-tagged CPU metadata (zero .numpy() calls) and invalidates on version bump
    class _NoD2HVar:
        def __init__(self, arr, dtype="int32", ver=1):
            self._arr = np.asarray(arr)
            self.shape = tuple(self._arr.shape)
            self.dtype = dtype
            self.ndim = self._arr.ndim
            self._version = ver
            self.d2h_calls = 0
        def _storage_is_contiguous(self):
            return True
        def numel(self):
            return int(self._arr.size)
        def contiguous(self):
            return self
        def int32(self):
            return self
        def reshape(self, sh):
            return _NoD2HVar(self._arr.reshape(sh), self.dtype, self._version)
        def __getitem__(self, item):
            return _NoD2HVar(self._arr[item], self.dtype, self._version)
        def numpy(self):
            self.d2h_calls += 1
            return self._arr.copy()

    built_plans = []
    mixed_calls = []
    monkeypatch.setattr(gdn, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(jt, "Var", _NoD2HVar, raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(gdn, "jtk", types.SimpleNamespace(
        acl_gdn_decode_fused=lambda *a, **k: None,
        acl_gdn_prefill_chunked=lambda *a, **k: None,
        acl_gdn_build_prefill_plan=lambda cu, idx, init: (built_plans.append((list(cu), list(idx), list(init))), ("PLAN", cu, idx, init))[1],
        acl_gdn_mixed_forward=lambda *a, **k: (mixed_calls.append(k.get("decode_state_idx_list")), _NoD2HVar(np.zeros((a[0].shape[0], 256), dtype=np.float32), "bfloat16"))[1],
    ), raising=False)

    qsl_pf = _NoD2HVar(np.array([0, 4], dtype=np.int32), "int32", ver=7)
    si_all = _NoD2HVar(np.array([10, 11, 20], dtype=np.int32), "int32", ver=8)
    si_pf = _NoD2HVar(np.array([20], dtype=np.int32), "int32", ver=9)
    init_pf = _NoD2HVar(np.array([1], dtype=np.int32), "int32", ver=10)
    meta_mix = types.SimpleNamespace(
        num_prefills=1,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=6,
        non_spec_state_indices_tensor=si_all,
        non_spec_query_start_loc=_NoD2HVar(np.array([0, 1, 2, 6], dtype=np.int32), "int32"),
        prefill_query_start_loc=qsl_pf,
        prefill_state_indices=si_pf,
        prefill_has_initial_state=init_pf,
        has_initial_state=None,
        _jittor_acl_pf_qsl_cpu=(id(qsl_pf), [0, 4], 7),
        _jittor_acl_non_spec_si_cpu=(id(si_all), [10, 11, 20], 8),
        _jittor_acl_pf_si_cpu=(id(si_pf), [20], 9),
        _jittor_acl_pf_init_cpu=(id(init_pf), [1], 10),
    )
    fc_mix = types.SimpleNamespace(attn_metadata={"gdn0": meta_mix})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(get_forward_context=lambda: fc_mix))

    class _FakeGDN:
        prefix = "gdn0"
        num_k_heads = 2
        num_v_heads = 2
        tp_size = 1
        kv_cache = (_NoD2HVar(np.zeros((32, 3, 256)), "bfloat16"), _NoD2HVar(np.zeros((32, 2, 128, 128)), "float32"))
        _acl_conv_w_4d = _NoD2HVar(np.zeros((4, 256)), "bfloat16")
        _acl_gdn_params = (_NoD2HVar(np.zeros((2,)), "float32"), _NoD2HVar(np.zeros((2,)), "bfloat16"), _NoD2HVar(np.zeros((128,)), "bfloat16"), 1e-6, 0)
        def in_proj_qkvz(self, x):
            return _NoD2HVar(np.zeros((x.shape[0], 512)), "bfloat16"), None
        def in_proj_ba(self, x):
            return _NoD2HVar(np.zeros((x.shape[0], 4)), "bfloat16"), None
        def out_proj(self, x):
            return x, None
        def forward_cuda(self, x):
            return "ORIG"

    mod_gdn = types.SimpleNamespace(QwenGatedDeltaNetAttention=_FakeGDN)
    assert gdn.patch_qwen_gdn_acl(mod_gdn) is True
    layer0 = _FakeGDN()
    layer1 = _FakeGDN()
    hs = _NoD2HVar(np.zeros((6, 256)), "bfloat16")
    layer0.forward_cuda(hs)
    assert built_plans == [([0, 4], [20], [1])]
    assert mixed_calls == [[10, 11]]
    # ZERO D2H .numpy() calls on any GPU metadata tensor!
    assert qsl_pf.d2h_calls == 0 and si_all.d2h_calls == 0 and si_pf.d2h_calls == 0 and init_pf.d2h_calls == 0
    # P1-2 regression: cross-layer in-place mutation of prefill_state_indices bumping _version
    # MUST invalidate fast_key WITHOUT manually clearing _jittor_acl_pf_fast_key!
    si_pf._arr[0] = 23
    si_pf._version = 99
    layer1.forward_cuda(hs)
    assert built_plans[-1] == ([0, 4], [23], [1])
    assert si_pf.d2h_calls == 1

    # 2. P1-3 + P2-3: patch_mamba_utils_acl copies temporal, overlapping conv, chained 0->1/1->2
    #    with parallel semantics, and fails closed on Triton spec-decode / batch_memcpy paths.
    monkeypatch.setattr(ap, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(jt, "no_grad", lambda: contextlib.nullcontext(), raising=False)
    def _conv_fn(*a, **k): pass
    def _temp_fn(*a, **k): pass
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.mamba.mamba_utils",
        types.SimpleNamespace(get_conv_copy_spec=_conv_fn, get_temporal_copy_spec=_temp_fn),
    )

    class _NpTensor:
        def __init__(self, arr):
            self.arr = arr
            self.shape = arr.shape
        def __getitem__(self, item):
            return _NpTensor(self.arr[item])
        def clone(self):
            return _NpTensor(self.arr.copy())
        def copy_(self, src):
            self.arr[...] = src.arr

    class _SpecCtx:
        def run_fused_precopy(self, *a, **k):
            return "TRITON"
        def run_fused_postprocess(self, *a, **k):
            return "TRITON"

    conv_s = _NpTensor(np.arange(3 * 4 * 2, dtype=np.int32).reshape(3, 4, 2))
    ssm_s = _NpTensor(np.arange(3 * 2 * 2, dtype=np.int32).reshape(3, 2, 2))
    mod_mu = types.SimpleNamespace(
        is_conv_state_dim_first=lambda: False,
        _get_mamba_spec_for_layer=lambda grp, ln: types.SimpleNamespace(mamba_type="m2"),
        collect_mamba_copy_meta=lambda *a, **k: None,
        do_mamba_copy_block=lambda *a, **k: (_ for _ in ()).throw(AssertionError("Triton path must not run")),
        batch_memcpy=lambda *a, **k: "TRITON",
        MambaSpecDecodeGPUContext=_SpecCtx,
    )
    assert ap.patch_mamba_utils_acl(mod_mu) is True
    cb = types.SimpleNamespace(offset=0)
    kv_cfg = types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(layer_names=["l0"])])
    req_st = types.SimpleNamespace(block_ids=[[0, 1, 2]])
    fwd_ctx = {"l0": types.SimpleNamespace(kv_cache=[conv_s, ssm_s])}
    # Non-overlapping block 1 -> block 2 (temporal + conv)
    mod_mu.collect_mamba_copy_meta(cb, kv_cfg, {"m2": (_conv_fn, _temp_fn)}, [0], 1, 2, 0, req_st, fwd_ctx)
    assert cb.offset == 2
    mod_mu.do_mamba_copy_block(cb)
    assert cb.offset == 0
    assert np.array_equal(conv_s.arr[2], conv_s.arr[1])
    assert np.array_equal(ssm_s.arr[2], ssm_s.arr[1])
    # Same-block left-shift overlap (conv_s[0, 1:] -> conv_s[0, :3]) must be memmove-safe
    orig_b0 = conv_s.arr[0].copy()
    mod_mu.collect_mamba_copy_meta(cb, kv_cfg, {"m2": (_conv_fn,)}, [0], 0, 0, 1, req_st, fwd_ctx)
    mod_mu.do_mamba_copy_block(cb)
    assert np.array_equal(conv_s.arr[0, :3], orig_b0[1:])
    # P2-3 regression: chained 0->1 then 1->2 preserves parallel batch_memcpy semantics
    ssm_s.arr[0].fill(10)
    ssm_s.arr[1].fill(20)
    ssm_s.arr[2].fill(30)
    fwd_ctx_ssm = {"l0": types.SimpleNamespace(kv_cache=[ssm_s])}
    mod_mu.collect_mamba_copy_meta(cb, kv_cfg, {"m2": (_temp_fn,)}, [0], 0, 1, 0, req_st, fwd_ctx_ssm)
    mod_mu.collect_mamba_copy_meta(cb, kv_cfg, {"m2": (_temp_fn,)}, [0], 1, 2, 0, req_st, fwd_ctx_ssm)
    mod_mu.do_mamba_copy_block(cb)
    assert np.all(ssm_s.arr[0] == 10) and np.all(ssm_s.arr[1] == 10) and np.all(ssm_s.arr[2] == 20)
    # P1-3 regression: speculative align fused paths and raw batch_memcpy fail closed cleanly
    with pytest.raises(NotImplementedError):
        mod_mu.batch_memcpy(None, None, None)
    with pytest.raises(NotImplementedError):
        _SpecCtx().run_fused_precopy()
    with pytest.raises(NotImplementedError):
        _SpecCtx().run_fused_postprocess()

    # 3. P2-2 + P2-4 regression: real patch_gdn_attn_acl builder -> consumer zero-D2H and
    #    padding-request (zero-length QSL) rejection of CPU snapshots.
    class _CpuArr:
        is_cuda = False
        def __init__(self, arr):
            self._arr = np.asarray(arr)
        def numpy(self):
            return self._arr
    class _BuilderBase:
        num_spec = 0
        use_full_cuda_graph = False
        use_replayssm = False
        def __init__(self, vcfg):
            self.vllm_config = vcfg
        def build(self, common_prefix_len, common_attn_metadata, **kw):
            qsl = common_attn_metadata.query_start_loc
            si = _NoD2HVar(np.array([10, 11, 20], dtype=np.int32), "int32", ver=11)
            hi = _NoD2HVar(np.array([0, 0, 1], dtype=np.int32), "int32", ver=12)
            return types.SimpleNamespace(
                num_prefills=1,
                num_decodes=2,
                num_decode_tokens=2,
                num_actual_tokens=6,
                spec_sequence_masks=None,
                non_spec_query_start_loc=qsl,
                non_spec_state_indices_tensor=si,
                prefill_query_start_loc=_NoD2HVar(np.array([0, 4], dtype=np.int32), "int32", ver=13),
                prefill_state_indices=_NoD2HVar(np.array([20], dtype=np.int32), "int32", ver=14),
                prefill_has_initial_state=_NoD2HVar(np.array([1], dtype=np.int32), "int32", ver=15),
                has_initial_state=hi,
            )
    gdn_mod_fake = types.SimpleNamespace(GDNAttentionMetadataBuilder=_BuilderBase, GDNAttentionMetadata=types.SimpleNamespace)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.gdn_attn", gdn_mod_fake)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(int32="int32", zeros=lambda *a, **k: None, tensor=lambda *a, **k: None))
    assert ap.patch_gdn_attn_acl(gdn_mod_fake) is True
    vcfg_np = types.SimpleNamespace(cache_config=types.SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False))
    bldr = _BuilderBase(vcfg_np)
    bt_clean = types.SimpleNamespace(_jittor_acl_bt_col0=np.array([10, 11, 20], dtype=np.int32))
    qsl_gpu = _NoD2HVar(np.array([0, 1, 2, 6], dtype=np.int32), "int32", ver=16)
    cm_clean = types.SimpleNamespace(
        max_query_len=4,
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=_CpuArr([0, 1, 2, 6]),
        block_table_tensor=bt_clean,
        _num_computed_tokens_cpu=_CpuArr([0, 0, 5]),
    )
    built_clean = bldr.build(0, cm_clean)
    assert hasattr(built_clean, "_jittor_acl_pf_qsl_cpu") and built_clean._jittor_acl_pf_qsl_cpu[1] == [0, 4]
    assert hasattr(built_clean, "_jittor_acl_pf_si_cpu") and built_clean._jittor_acl_pf_si_cpu[1] == [20]
    assert hasattr(built_clean, "_jittor_acl_pf_init_cpu") and built_clean._jittor_acl_pf_init_cpu[1] == [1]
    # Zero-length padding request in QSL ([0, 1, 2, 6, 6]) must refuse CPU snapshots!
    cm_padded = types.SimpleNamespace(
        max_query_len=4,
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=_CpuArr([0, 1, 2, 6, 6]),
        block_table_tensor=bt_clean,
        _num_computed_tokens_cpu=_CpuArr([0, 0, 5, 9]),
    )
    built_padded = bldr.build(0, cm_padded)
    assert not hasattr(built_padded, "_jittor_acl_pf_qsl_cpu")
    assert not hasattr(built_padded, "_jittor_acl_pf_si_cpu")
    assert not hasattr(built_padded, "_jittor_acl_pf_init_cpu")


def test_w4_acl_int8_linear_opt_in_and_moe_mode_validation(monkeypatch):
    """W4: opt-in dense INT8 FRACTAL_NZ linear gating, scope matching, capability checks
    before weight deletion, MC2 precedence, and strict MoE mode validation."""
    import contextlib
    import jittor as jt
    import jittor_vllm.acl_fp8 as af
    import jittor_vllm.acl_qwen4_moe as am

    # Isolate external env vars so host CI does not inherit caller overrides
    for _env_k in (
        "JITTOR_ACL_MOE_MODE",
        "JT_ACL_MOE_MODE",
        "JITTOR_ACL_LINEAR_MODE",
        "JITTOR_ACL_LINEAR_SCOPE",
        "JITTOR_ACL_LINEAR_W8A16_MAX_M",
        "JITTOR_ACL_LINEAR_MIN_DIM",
        "JT_ACL_PACK_BF16_LINEAR",
    ):
        monkeypatch.delenv(_env_k, raising=False)

    # 1. Strict JITTOR_ACL_MOE_MODE validation & W8A8 capability fail-fast
    monkeypatch.setenv("JITTOR_ACL_MOE_MODE", "w8a8_typo")
    with pytest.raises(ValueError, match="Unsupported JITTOR_ACL_MOE_MODE"):
        am.acl_moe_mode(is_fp8=False)
    monkeypatch.setenv("JITTOR_ACL_MOE_MODE", "w8a8_nz")
    assert am.acl_moe_mode(is_fp8=False) == "w8a8_nz"
    monkeypatch.setattr(
        am, "jtk",
        types.SimpleNamespace(acl_fused_moe_w8a8_nz=lambda *a, **k: None, has_acl_moe_w8a8=lambda: False),
        raising=False,
    )
    with pytest.raises(NotImplementedError, match="CANN symbols are unavailable"):
        am._ensure_acl_moe_mode_capable("w8a8_nz")
    monkeypatch.delenv("JITTOR_ACL_MOE_MODE", raising=False)

    # 2. _acl_linear_int8_config parsing and error validation
    monkeypatch.delenv("JITTOR_ACL_LINEAR_MODE", raising=False)
    assert af._acl_linear_int8_config() is None
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "bf16")
    assert af._acl_linear_int8_config() is None
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "bad_mode")
    with pytest.raises(ValueError, match="Unsupported JITTOR_ACL_LINEAR_MODE"):
        af._acl_linear_int8_config()
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "int8_nz")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_SCOPE", "bad_scope")
    with pytest.raises(ValueError, match="Unsupported JITTOR_ACL_LINEAR_SCOPE"):
        af._acl_linear_int8_config()
    monkeypatch.setenv("JITTOR_ACL_LINEAR_SCOPE", "mlp")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_W8A16_MAX_M", "-1")
    with pytest.raises(ValueError, match="W8A16_MAX_M"):
        af._acl_linear_int8_config()
    monkeypatch.setenv("JITTOR_ACL_LINEAR_W8A16_MAX_M", "64")
    assert af._acl_linear_int8_config() == ("auto", "mlp", 64, 1024)

    # 3. Scope matching & hard exclusions
    def _L(prefix):
        return types.SimpleNamespace(prefix=prefix)

    assert af._acl_linear_scope_matches(_L("model.language_model.layers.0.mlp.gate_up_proj"), "mlp") is True
    assert af._acl_linear_scope_matches(_L("model.language_model.layers.0.mlp.down_proj"), "mlp") is True
    assert af._acl_linear_scope_matches(_L("model.language_model.layers.0.linear_attn.in_proj_qkv"), "mlp") is False
    assert af._acl_linear_scope_matches(_L("model.language_model.layers.0.linear_attn.in_proj_qkv"), "mlp_gdn") is True
    assert af._acl_linear_scope_matches(_L("model.language_model.layers.0.linear_attn.in_proj_ba"), "mlp_gdn") is False
    assert af._acl_linear_scope_matches(_L("model.language_model.layers.0.self_attn.qkv_proj"), "all") is True
    for excluded in (
        "",
        "lm_head",
        "model.embed_tokens",
        "visual.blocks.0.mlp.gate_up_proj",
        "mtp.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.shared_expert.gate_up_proj",
        "model.layers.0.mlp.gate",
        "model.layers.0.ple.key_proj",
    ):
        assert af._acl_linear_scope_matches(_L(excluded), "all") is False

    # 4. Precedence before MC2 & fail-fast capability check preserves layer.weight
    class _FakeVar:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.ndim = len(shape)
        def cast(self, dt):
            return _FakeVar(self.shape, dt)
        def contiguous(self):
            return self
        def stop_grad(self):
            return self
        def _storage_is_contiguous(self):
            return True

    pack_calls = []
    apply_calls = []
    bf16_pack_calls = []
    cap_state = {"w8a8": False, "w8a16": True}
    fake_jtk = types.SimpleNamespace(
        acl_pack_linear_weight=lambda w: (bf16_pack_calls.append(w.shape), _FakeVar((1, 1, 16, 16), w.dtype))[1],
        acl_packed_linear=lambda x, w, k, n, bias=None: _FakeVar(x.shape[:-1] + (n,), x.dtype),
        acl_pack_linear_int8_nz=lambda w, scale_dtype="bfloat16": (
            pack_calls.append((w.shape, scale_dtype)),
            (_FakeVar((w.shape[0] // 32, w.shape[1] // 16, 16, 32), "int8"), _FakeVar((w.shape[0],), scale_dtype)),
        )[1],
        acl_int8_linear_nz=lambda x, wn, ws, k, n, bias=None, mode="auto", w8a16_max_m=64: (
            apply_calls.append((x.shape, x.dtype, k, n, bias is not None, mode, w8a16_max_m)),
            _FakeVar(x.shape[:-1] + (n,), "bfloat16"),
        )[1],
        has_acl_w8a8_linear=lambda: cap_state["w8a8"],
        has_acl_w8a16_linear=lambda: cap_state["w8a16"],
    )
    monkeypatch.setattr(af, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(af, "jtk", fake_jtk, raising=False)
    monkeypatch.setattr(jt, "Var", _FakeVar, raising=False)
    monkeypatch.setattr(jt, "no_grad", contextlib.nullcontext, raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(jt, "gc", lambda: None, raising=False)
    monkeypatch.setattr(af, "_can_use_bf16_mc2", lambda layer, k, n: True)

    class _UnquantMethod:
        def process_weights_after_loading(self, layer):
            return None
        def apply(self, layer, x, bias=None):
            return "ORIG"

    mod_lin = types.SimpleNamespace(UnquantizedLinearMethod=_UnquantMethod)
    assert af.patch_unquantized_linear_nz(mod_lin) is True
    meth = _UnquantMethod()

    # 4a. Capability failure must raise BEFORE deleting layer.weight
    layer_fail = types.SimpleNamespace(
        prefix="model.language_model.layers.0.mlp.down_proj",
        weight=_FakeVar((2048, 2048), "bfloat16"),
    )
    with pytest.raises(NotImplementedError, match="both CANN W8A16 and W8A8"):
        meth.process_weights_after_loading(layer_fail)
    assert hasattr(layer_fail, "weight") and not hasattr(layer_fail, "_acl_unquant_i8_w_nz")

    # 4b. When capable, down_proj takes INT8 NZ (not BF16 MC2 or BF16 NZ) and deletes weight
    cap_state["w8a8"] = True
    meth.process_weights_after_loading(layer_fail)
    assert not hasattr(layer_fail, "weight")
    assert hasattr(layer_fail, "_acl_unquant_i8_w_nz")
    assert not hasattr(layer_fail, "_acl_unquant_bf16_w_nd")
    assert not hasattr(layer_fail, "_acl_unquant_w_nz")
    assert pack_calls == [((2048, 2048), "bfloat16")]

    out_f16 = meth.apply(layer_fail, _FakeVar((4, 2048), "float16"), bias=_FakeVar((2048,), "float16"))
    assert out_f16.dtype == "float16" and out_f16.shape == (4, 2048)
    assert apply_calls == [((4, 2048), "bfloat16", 2048, 2048, True, "auto", 64)]

    # 4c. Out-of-scope layer still takes BF16 MC2 path untouched
    layer_attn = types.SimpleNamespace(
        prefix="model.language_model.layers.0.self_attn.o_proj",
        weight=_FakeVar((2048, 2048), "bfloat16"),
    )
    meth.process_weights_after_loading(layer_attn)
    assert hasattr(layer_attn, "_acl_unquant_bf16_w_nd")
    assert not hasattr(layer_attn, "_acl_unquant_i8_w_nz")

    # 4d. R1 P1 regression: bidirectional reload clears stale packed representations
    # INT8 -> FP16 (bf16_nz): stale _acl_unquant_i8_w_nz must be removed so apply() uses new nz weight
    layer_fail.weight = _FakeVar((2048, 2048), "float16")
    meth.process_weights_after_loading(layer_fail)
    assert hasattr(layer_fail, "_acl_unquant_w_nz")
    assert not hasattr(layer_fail, "_acl_unquant_i8_w_nz")
    assert not hasattr(layer_fail, "_acl_unquant_bf16_w_nd")
    prev_i8_calls = len(apply_calls)
    out_reloaded_f16 = meth.apply(layer_fail, _FakeVar((4, 2048), "float16"))
    assert out_reloaded_f16.dtype == "float16" and len(apply_calls) == prev_i8_calls

    # BF16 MC2 -> INT8: stale _acl_unquant_bf16_w_nd must be removed so MC2 cannot hijack apply()
    monkeypatch.setenv("JITTOR_ACL_LINEAR_SCOPE", "all")
    layer_attn.weight = _FakeVar((2048, 2048), "bfloat16")
    meth.process_weights_after_loading(layer_attn)
    assert hasattr(layer_attn, "_acl_unquant_i8_w_nz")
    assert not hasattr(layer_attn, "_acl_unquant_bf16_w_nd")
    assert not hasattr(layer_attn, "_acl_unquant_w_nz")

    # 4e. R1 P2 regression: native BF16 MoE is_update branch checks W8A8 capability before packing
    monkeypatch.setattr(am, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(am, "jtk", types.SimpleNamespace(
        acl_pack_moe_weights_nz=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not pack")),
        acl_fused_moe_bf16_nz=lambda *a, **k: None,
        acl_fused_moe_w8a8_nz=lambda *a, **k: None,
        has_acl_moe_w8a8=lambda: False,
    ), raising=False)
    class _MoEBase:
        def __init__(self, moe):
            self.moe = moe
        def process_weights_after_loading(self, layer):
            return None
        def apply(self, *a, **k):
            return None
    class _UnqMoE(_MoEBase):
        pass
    moe_mod = types.SimpleNamespace(UnquantizedFusedMoEMethod=_UnqMoE)
    assert am.patch_unquantized_moe_acl(moe_mod) is True
    moe_cfg = types.SimpleNamespace(is_act_and_mul=True, has_bias=False, ep_size=1, moe_parallel_config=None, w13_num_shards=2)
    um = _UnqMoE(moe_cfg)
    class _MoEVar:
        def __init__(self, sh):
            self.shape = sh
            self.dtype = "bfloat16"
        def numel(self):
            return 1
    upd_layer = types.SimpleNamespace(
        _acl_moe_packed=True, _acl_moe_mode="w8a8_nz",
        _acl_num_experts=2, _acl_hidden_size=32, _acl_inter_size=32,
        w13_weight=_MoEVar((2, 64, 32)), w2_weight=_MoEVar((2, 32, 32)),
        activation="silu", apply_router_weight_on_input=False, expert_map=None,
    )
    with pytest.raises(NotImplementedError, match="CANN symbols are unavailable"):
        um.process_weights_after_loading(upd_layer)

    monkeypatch.delenv("JITTOR_ACL_LINEAR_MODE", raising=False)
    monkeypatch.delenv("JITTOR_ACL_LINEAR_SCOPE", raising=False)
    monkeypatch.delenv("JITTOR_ACL_LINEAR_W8A16_MAX_M", raising=False)


def test_w5_acl_vlm_multimodal_replay_and_vit_ops(monkeypatch):
    """W5: ACL multimodal decode replay (embeds / ids_embeds), prefill safety,
    flash_attn ViT RoPE & D=72 varlen attention guards, and bilinear pos_embed."""
    import contextlib
    import jittor as jt
    import jittor_vllm.triton_attn as ta
    import jittor_vllm.flash_attn as fa
    import jittor_vllm.multimodal as mm
    import numpy as np

    class _SimVar:
        def __init__(self, arr, dtype_str=None, dev="cuda", pb=None, dev_idx=None):
            self._arr = np.asarray(arr).copy()
            self.shape = tuple(self._arr.shape)
            self.dtype = dtype_str or str(self._arr.dtype)
            self.ndim = self._arr.ndim
            self.device = types.SimpleNamespace(type=dev, index=dev_idx)
            if pb is not None:
                self.placement_backend = pb
        def numel(self):
            return int(self._arr.size)
        def numpy(self):
            return self._arr.copy()
        def clone(self):
            return _SimVar(self._arr.copy(), self.dtype, self.device.type)
        def contiguous(self):
            return self
        def _storage_is_contiguous(self):
            return True
        def __getitem__(self, item):
            return _SimVar(self._arr[item], self.dtype, self.device.type)

    monkeypatch.setattr(jt, "Var", _SimVar, raising=False)
    monkeypatch.setattr(jt, "zeros", lambda sh, dtype="int32": _SimVar(np.zeros(sh, dtype=np.bool_ if dtype == "bool" else (np.float32 if dtype in ("bfloat16", "float16") else dtype)), dtype), raising=False)
    monkeypatch.setattr(jt, "ones", lambda sh, dtype="int32": _SimVar(np.ones(sh, dtype=dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "full", lambda sh, val, dtype="int32": _SimVar(np.full(sh, val, dtype=dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "arange", lambda s, e=None, dtype="int32": _SimVar(np.arange(s, e, dtype=dtype) if e is not None else np.arange(s, dtype=dtype), dtype), raising=False)
    monkeypatch.setattr(jt, "concat", lambda xs, dim=0: _SimVar(np.concatenate([x._arr for x in xs], axis=dim), xs[0].dtype), raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(jt, "gc", lambda: None, raising=False)
    monkeypatch.setattr(jt, "flag_scope", lambda **kw: contextlib.nullcontext(), raising=False)
    monkeypatch.setattr(jt, "flags", types.SimpleNamespace(no_grad=1, keep_graph=0, cuda_device=0), raising=False)
    monkeypatch.setattr(jt, "core", types.SimpleNamespace(), raising=False)
    ta._ACL_PAD_TAIL_CACHE.clear()

    # 1. _acl_padded_key supports 2D embeds primary shape and preserves trailing input_mode tag
    emb_key = (
        (3, 64),
        (3, 3),
        ((3,), (3, 16), (3,), (4,)),
        (),
        (),
        False,
        36,
        None,
        ("dict", ()),
        ("dict", ()),
        "embeds",
    )
    pk_emb = ta._acl_padded_key(emb_key, 3, 4, ["one", "zero", "neg1", "qsl"], ())
    assert pk_emb is not None and pk_emb[0] == (4, 64) and pk_emb[1] == (3, 4) and pk_emb[-1] == "embeds"

    ie_key = (
        (3,),
        (3, 3),
        ((3,), (3, 16), (3,), (4,)),
        ("inputs_embeds", "query_start_loc", "ngram_context"),
        ((3, 64), (4,), (3, 2)),
        False,
        0,
        None,
        ("dict", ()),
        ("dict", ()),
        "ids_embeds",
    )
    pk_ie = ta._acl_padded_key(
        ie_key, 3, 4, ["one", "zero", "neg1", "qsl"],
        ("inputs_embeds", "query_start_loc", "ngram_context"),
    )
    assert pk_ie is not None and pk_ie[0] == (4,) and pk_ie[4] == ((4, 64), (5,), (4, 2)) and pk_ie[-1] == "ids_embeds"

    # 2. _ReplayModel multimodal ACL decode admission, padding, consecutive replay,
    #    DeepStack internal-state guard, single-token prefill guard, and non-ACL isolation
    class _FakeReplay:
        def __init__(self, fn):
            self._fn = fn
            self._cuda_graph = 1
            self._capture = types.SimpleNamespace(constant_inputs=None, signature=None)
            self.stats = {"graph": 0}
            self._graph_refused = None
        def __call__(self, *a):
            if self._capture.signature is None:
                self._capture.signature = self._call_signature(a, {})
            self.stats["graph"] += 1
            return self._fn(*a)
        def _call_signature(self, a, k):
            seen = {}
            specs = []
            for x in a:
                if id(x) in seen:
                    specs.append(("var_alias", seen[id(x)]))
                else:
                    seen[id(x)] = len(seen)
                    specs.append(("var", type(x), tuple(int(d) for d in x.shape), str(x.dtype)))
            return tuple(specs)
        def invalidate(self):
            pass

    monkeypatch.setattr(jt, "capture_step", lambda fn, record=True: _FakeReplay(fn), raising=False)
    monkeypatch.setattr(ta, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(ta, "_decode_layer_caches", lambda _m: [])
    monkeypatch.setenv("JITTOR_VLLM_REPLAY_SKIP", "1")
    monkeypatch.delenv("JITTOR_VLLM_ACL_DECODE_PAD", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_DECODE_BATCH_BUCKETS", raising=False)

    model_calls = []
    class _RecVlmModel:
        def __init__(self):
            self.deepstack_input_embeds = []
            self.deepstack_input_embeds_num_tokens = 0
        def __call__(self, **kw):
            model_calls.append({
                "has_ids": kw.get("input_ids") is not None,
                "ids_sh": kw["input_ids"].shape if kw.get("input_ids") is not None else None,
                "has_emb": kw.get("inputs_embeds") is not None,
                "emb_sh": kw["inputs_embeds"].shape if kw.get("inputs_embeds") is not None else None,
                "pos_sh": kw["positions"].shape,
                "extra": sorted(k for k in kw if k not in ("input_ids", "inputs_embeds", "positions", "intermediate_tensors")),
            })
            src = kw["inputs_embeds"] if kw.get("inputs_embeds") is not None else kw["input_ids"]
            return _SimVar(np.ones((src.shape[0], 16), dtype=np.float32), "float32")

    def _make_meta(b, *, num_prefills=0, num_decodes=None, num_decode_tokens=None):
        nd = b if num_decodes is None else num_decodes
        ndt = b if num_decode_tokens is None else num_decode_tokens
        return {
            "l0": types.SimpleNamespace(
                seq_lens=_SimVar(np.full((b,), 8, dtype=np.int32), "int32"),
                block_table=_SimVar(np.zeros((b, 4), dtype=np.int32), "int32"),
                slot_mapping=_SimVar(np.arange(b, dtype=np.int64), "int64"),
                query_start_loc=_SimVar(np.arange(b + 1, dtype=np.int32), "int32"),
                num_actual_tokens=b,
                num_decodes=nd,
                num_decode_tokens=ndt,
                num_reqs=b,
                num_prefills=num_prefills,
                max_query_len=1,
                max_seq_len=64,
                block_size=16,
                causal=True,
                use_cascade=False,
            )
        }

    # Use REAL production _decode_metadata_now and _decode_metadata_matches_shape!
    ncl = {"l0": types.SimpleNamespace(impl=types.SimpleNamespace(attn_type="decoder", sliding_window=(-1, -1)))}
    meta3 = _make_meta(3)
    fc_holder = [types.SimpleNamespace(attn_metadata=meta3, slot_mapping=None, no_compile_layers=ncl)]
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(get_forward_context=lambda: fc_holder[0]))

    vlm_mod = _RecVlmModel()
    rm = ta._ReplayModel(vlm_mod)
    emb3 = _SimVar(np.ones((3, 64), dtype=np.float32), "bfloat16")
    pos3 = _SimVar(np.zeros((3, 3), dtype=np.int64), "int64")

    # 2a. Mode "embeds": capture + consecutive replay hit (verifies _capture.signature & staging reuse)
    out_emb1 = rm(input_ids=None, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    out_emb2 = rm(input_ids=None, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    assert out_emb1.shape == (3, 16) and out_emb2.shape == (3, 16)
    assert len(model_calls) == 2
    assert model_calls[-1]["has_ids"] is False and model_calls[-1]["emb_sh"] == (4, 64) and model_calls[-1]["pos_sh"] == (3, 4)
    emb_replays = [rv for rk, rv in object.__getattribute__(rm, "_replays").items() if rk[-1] == "embeds"]
    assert len(emb_replays) == 1 and emb_replays[0].stats["graph"] == 2
    # Embeds-only call must NOT have prematurely poisoned _real=True for subsequent all-zero IDs dummy calls!
    assert object.__getattribute__(rm, "_real") is False

    # 2b. R1 P1-1 regression: DeepStack internal state empty -> active (3) -> empty
    vlm_mod.deepstack_input_embeds_num_tokens = 3
    out_ds_active = rm(input_ids=None, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    assert out_ds_active.shape == (3, 16) and model_calls[-1]["emb_sh"] == (3, 64)  # stayed eager unpadded!
    assert emb_replays[0].stats["graph"] == 2  # replay NOT invoked while DeepStack active!
    vlm_mod.deepstack_input_embeds_num_tokens = 0
    out_ds_cleared = rm(input_ids=None, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    assert out_ds_cleared.shape == (3, 16) and model_calls[-1]["emb_sh"] == (4, 64)
    assert emb_replays[0].stats["graph"] == 3  # replay cleanly resumes when DeepStack cleared!

    # 2c. R1 P1-2 regression: single-token prefill (max_query_len=1, num_prefills=3, num_decodes=0)
    #     must stay eager BOTH with an existing B=4 decode replay cached AND on cold replay!
    meta_pf1 = _make_meta(3, num_prefills=3, num_decodes=0, num_decode_tokens=0)
    fc_holder[0] = types.SimpleNamespace(attn_metadata=meta_pf1, slot_mapping=None, no_compile_layers=ncl)
    out_pf1_cached = rm(input_ids=None, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    assert out_pf1_cached.shape == (3, 16) and model_calls[-1]["emb_sh"] == (3, 64)
    assert emb_replays[0].stats["graph"] == 3  # cached decode replay NOT reused for prefill!
    rm_cold_pf1 = ta._ReplayModel(_RecVlmModel())
    out_pf1_cold = rm_cold_pf1(input_ids=None, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    assert out_pf1_cold.shape == (3, 16) and model_calls[-1]["emb_sh"] == (3, 64)
    assert len(object.__getattribute__(rm_cold_pf1, "_replays")) == 0
    # FlashAttentionMetadata / QSA pure decode leaves DCP num_decode_tokens=0 (no num_decodes/num_prefills) -> MUST admit!
    meta_fa_dec = {"qsa": types.SimpleNamespace(max_query_len=1, num_decode_tokens=0, num_prefill_reqs=0, num_prefill_tokens=0)}
    meta_fa_pf = {"qsa": types.SimpleNamespace(max_query_len=1, num_decode_tokens=0, num_prefill_reqs=1, num_prefill_tokens=3)}
    assert ta._is_acl_pure_decode_metadata(meta_fa_dec, 3) is True
    assert ta._is_acl_pure_decode_metadata(meta_fa_pf, 3) is False
    fc_holder[0] = types.SimpleNamespace(attn_metadata=meta3, slot_mapping=None, no_compile_layers=ncl)

    # 2d. Mode "ids_embeds": capture + consecutive replay hit + rank-2 input_ids (1, 3) rejection (R1 P2-1)
    ids3 = _SimVar(np.array([10, 20, 30], dtype=np.int64), "int64")
    qsl3 = _SimVar(np.arange(4, dtype=np.int32), "int32")
    nctx3 = _SimVar(np.zeros((3, 2), dtype=np.int32), "int32")
    out_ie1 = rm(
        input_ids=ids3, positions=pos3, inputs_embeds=emb3,
        intermediate_tensors=None, query_start_loc=qsl3, ngram_context=nctx3,
    )
    out_ie2 = rm(
        input_ids=ids3, positions=pos3, inputs_embeds=emb3,
        intermediate_tensors=None, query_start_loc=qsl3, ngram_context=nctx3,
    )
    assert out_ie1.shape == (3, 16) and out_ie2.shape == (3, 16)
    assert model_calls[-1]["has_ids"] is True and model_calls[-1]["ids_sh"] == (4,)
    assert model_calls[-1]["has_emb"] is True and model_calls[-1]["emb_sh"] == (4, 64)
    assert model_calls[-1]["extra"] == ["ngram_context", "query_start_loc"]
    ie_replays = [rv for rk, rv in object.__getattribute__(rm, "_replays").items() if rk[-1] == "ids_embeds"]
    assert len(ie_replays) == 1 and ie_replays[0].stats["graph"] == 2
    # Rank-2 input_ids (1, 3) with embeds (3, 64) must stay eager!
    ids_2d = _SimVar(np.array([[10, 20, 30]], dtype=np.int64), "int64")
    out_2d = rm(input_ids=ids_2d, positions=pos3, inputs_embeds=emb3, intermediate_tensors=None)
    assert out_2d.shape == (3, 16) and model_calls[-1]["emb_sh"] == (3, 64) and ie_replays[0].stats["graph"] == 2

    # 2e. Deepstack kwarg & ACL uniform prefill replay with inputs_embeds must stay eager
    prev_keys = set(object.__getattribute__(rm, "_replays").keys())
    out_ds = rm(input_ids=None, positions=pos3, inputs_embeds=emb3, deepstack_visual_embeds=[emb3])
    assert out_ds.shape == (3, 16) and model_calls[-1]["emb_sh"] == (3, 64)
    assert set(object.__getattribute__(rm, "_replays").keys()) == prev_keys

    fc_holder[0] = types.SimpleNamespace(attn_metadata=None, slot_mapping=None, no_compile_layers=ncl)
    pf_called = []
    monkeypatch.setattr(ta, "_uniform_prefill_metadata_now", lambda max_tokens=256: pf_called.append(True) or (meta3, (1, 3)))
    out_pf = rm(input_ids=ids3, positions=pos3, inputs_embeds=emb3)
    assert out_pf.shape == (3, 16) and pf_called == []

    # 2f. Non-ACL (CUDA/ROCm): embeds and ids_embeds must NOT enter replay
    fc_holder[0] = types.SimpleNamespace(attn_metadata=meta3, slot_mapping=None, no_compile_layers=ncl)
    monkeypatch.setattr(ta, "_acl_active", lambda _jt: False)
    rm_cuda = ta._ReplayModel(_RecVlmModel(), decode_scope=True)
    out_c = rm_cuda(input_ids=None, positions=pos3, inputs_embeds=emb3)
    assert out_c.shape == (3, 16) and model_calls[-1]["emb_sh"] == (3, 64)
    assert len(object.__getattribute__(rm_cuda, "_replays")) == 0

    # 3. flash_attn: ViT RoPE & D=72 varlen attention capability guards, dynamic env toggle,
    #    non-positive scale fallback, and old-Core fallback (without new Core PR H APIs)
    import jittor_vllm.buffers as bufs
    monkeypatch.setattr(bufs, "_acl_active", lambda _jt: True)
    rope_calls = []
    varlen_calls = []
    sdpa_calls = []
    rope_enabled = [True]

    class _FakeTorchTensor(_SimVar):
        def to(self, dtype): return _FakeTorchTensor(self._arr, dtype, self.device.type)
        def unsqueeze(self, d): return _FakeTorchTensor(np.expand_dims(self._arr, axis=d), self.dtype, self.device.type)
        def squeeze(self, d): return _FakeTorchTensor(np.squeeze(self._arr, axis=d), self.dtype, self.device.type)
        def transpose(self, d0, d1):
            axes = list(range(self._arr.ndim))
            axes[d0], axes[d1] = axes[d1], axes[d0]
            return _FakeTorchTensor(self._arr.transpose(axes), self.dtype, self.device.type)
        def chunk(self, n, dim=-1):
            half = self._arr.shape[dim] // 2
            return (_FakeTorchTensor(self._arr[..., :half], self.dtype), _FakeTorchTensor(self._arr[..., half:], self.dtype))
        def __mul__(self, o): return _FakeTorchTensor(self._arr * o._arr, self.dtype)
        def __sub__(self, o): return _FakeTorchTensor(self._arr - o._arr, self.dtype)
        def __add__(self, o): return _FakeTorchTensor(self._arr + o._arr, self.dtype)
        def __getitem__(self, item): return _FakeTorchTensor(self._arr[item], self.dtype, self.device.type)

    def _fake_sdpa(q, k, v, is_causal=False, scale=None, enable_gqa=False):
        sdpa_calls.append((q.shape, scale))
        return _FakeTorchTensor(np.zeros((q.shape[0], q.shape[1], q.shape[2], v.shape[3]), dtype=np.float32), q.dtype, q.device.type)

    fake_f = types.SimpleNamespace(scaled_dot_product_attention=_fake_sdpa)
    fake_nn = types.SimpleNamespace(functional=fake_f)
    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTorchTensor,
        nn=fake_nn,
        as_tensor=lambda v: v if isinstance(v, _FakeTorchTensor) else _FakeTorchTensor(v._arr, v.dtype),
        cat=lambda xs, dim=-1: _FakeTorchTensor(np.concatenate([x._arr for x in xs], axis=dim), xs[0].dtype),
        stack=lambda xs, dim=-1: _FakeTorchTensor(np.stack([x._arr for x in xs], axis=dim), xs[0].dtype),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    monkeypatch.setitem(
        sys.modules, "jittor.kernels",
        types.SimpleNamespace(
            has_acl_apply_rotary_emb=lambda: rope_enabled[0],
            acl_apply_rotary_emb=lambda x, c, s, interleaved=False: (rope_calls.append((x.shape, c.shape)) or _SimVar(x._arr, x.dtype)),
            has_acl_varlen_attention=lambda: True,
            acl_varlen_attention=lambda q, k, v, cq, ck, scale=None: (varlen_calls.append((q.shape, list(cq), scale)) or _SimVar(q._arr, q.dtype)),
        ),
    )
    x_vit = _FakeTorchTensor(np.ones((2, 16, 8, 72), dtype=np.float32), "bfloat16")
    cos_v = _FakeTorchTensor(np.ones((16, 36), dtype=np.float32), "bfloat16")
    sin_v = _FakeTorchTensor(np.zeros((16, 36), dtype=np.float32), "bfloat16")
    r_out = fa.apply_rotary_emb(x_vit, cos_v, sin_v)
    assert isinstance(r_out, _FakeTorchTensor) and rope_calls == [((2, 16, 8, 72), (16, 36))]
    # Explicit ACL placement (placement_backend=2 -> device.type=="npu") must also hit ACL fast paths (R3 P1)
    x_npu = _FakeTorchTensor(np.ones((2, 16, 8, 72), dtype=np.float32), "bfloat16", dev="npu", pb=2, dev_idx=0)
    cos_npu = _FakeTorchTensor(np.ones((16, 36), dtype=np.float32), "bfloat16", dev="npu", pb=2, dev_idx=0)
    sin_npu = _FakeTorchTensor(np.zeros((16, 36), dtype=np.float32), "bfloat16", dev="npu", pb=2, dev_idx=0)
    r_npu = fa.apply_rotary_emb(x_npu, cos_npu, sin_npu)
    assert isinstance(r_npu, _FakeTorchTensor) and len(rope_calls) == 2
    # CPU / CUDA explicit placement (pb=0 or pb=1) must NOT enter ACL RoPE
    x_cpu = _FakeTorchTensor(np.ones((2, 16, 8, 72), dtype=np.float32), "bfloat16", dev="cpu", pb=0)
    r_cpu = fa.apply_rotary_emb(x_cpu, cos_npu, sin_npu)
    assert r_cpu.shape == (2, 16, 8, 72) and len(rope_calls) == 2
    # Dynamic 1 -> 0 toggle must immediately fall back without stale cache (R1 P2-3)
    rope_enabled[0] = False
    r_fb = fa.apply_rotary_emb(x_vit, cos_v, sin_v)
    assert isinstance(r_fb, _FakeTorchTensor) and r_fb.shape == (2, 16, 8, 72) and len(rope_calls) == 2

    q_vit = _FakeTorchTensor(np.ones((32, 8, 72), dtype=np.float32), "bfloat16")
    cu_v = [0, 16, 32]
    a_out = fa.flash_attn_varlen_func(q_vit, q_vit, q_vit, cu_v, cu_v, causal=False)
    assert isinstance(a_out, _FakeTorchTensor) and len(varlen_calls) == 1 and varlen_calls[0][0] == (32, 8, 72)
    # Explicit ACL placement (device.type=="npu", pb=2) hits acl_varlen_attention for D=72 and D=128 (R3 P1)
    q_npu72 = _FakeTorchTensor(np.ones((32, 8, 72), dtype=np.float32), "bfloat16", dev="npu", pb=2, dev_idx=0)
    a_npu72 = fa.flash_attn_varlen_func(q_npu72, q_npu72, q_npu72, cu_v, cu_v, causal=False)
    q_npu128 = _FakeTorchTensor(np.ones((32, 8, 128), dtype=np.float32), "bfloat16", dev="npu", pb=2, dev_idx=0)
    a_npu128 = fa.flash_attn_varlen_func(q_npu128, q_npu128, q_npu128, cu_v, cu_v, causal=False)
    assert isinstance(a_npu72, _FakeTorchTensor) and isinstance(a_npu128, _FakeTorchTensor) and len(varlen_calls) == 3
    # Non-positive scale must fall back to SDPA rather than raising Core ValueError (R1 P2-4)
    a_zero = fa.flash_attn_varlen_func(q_vit, q_vit, q_vit, cu_v, cu_v, softmax_scale=0.0, causal=False)
    assert isinstance(a_zero, _FakeTorchTensor) and len(varlen_calls) == 3 and len(sdpa_calls) == 2
    # Mismatched V head_dim (Q/K=72, V=64) must fall back to SDPA with V's dim rather than raising ValueError (R2 P2)
    v_d64 = _FakeTorchTensor(np.ones((32, 8, 64), dtype=np.float32), "bfloat16")
    a_vd64 = fa.flash_attn_varlen_func(q_vit, q_vit, v_d64, cu_v, cu_v, causal=False)
    assert isinstance(a_vd64, _FakeTorchTensor) and a_vd64.shape == (32, 8, 64) and len(varlen_calls) == 3 and len(sdpa_calls) == 4
    # Zero query_heads (hq=0, hk=8) must bypass acl_varlen_attention (R3 P2)
    q_h0 = _FakeTorchTensor(np.ones((32, 0, 72), dtype=np.float32), "bfloat16", dev="npu", pb=2, dev_idx=0)
    _ = fa.flash_attn_varlen_func(q_h0, q_npu72, q_npu72, cu_v, cu_v, causal=False)
    assert len(varlen_calls) == 3 and len(sdpa_calls) == 6
    # Old Core missing acl_varlen_attention & acl_apply_rotary_emb falls back cleanly
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace())
    r_old = fa.apply_rotary_emb(x_vit, cos_v, sin_v)
    a_old = fa.flash_attn_varlen_func(q_vit, q_vit, q_vit, cu_v, cu_v, causal=False)
    assert r_old.shape == (2, 16, 8, 72) and a_old.shape == (32, 8, 72) and len(sdpa_calls) == 8

    # 4. multimodal: acl_pos_embed_interpolate_native exact spatial-merge permutation,
    #    resized numerical parity vs reference, dtype preservation, t>1 repeat & non-ACL fallback
    orig_called = []
    def _orig_pos(w, t, h, w_sz, g, m, dt):
        orig_called.append((t, h, w_sz))
        return "ORIG"
    class _PosTensor:
        def __init__(self, arr, dtype="float32", dev="cuda", pb=None):
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=dev)
            if pb is not None:
                self.placement_backend = pb
        def reshape(self, *s): return _PosTensor(self._arr.reshape(*s), self.dtype, self.device.type)
        def permute(self, *dims): return _PosTensor(self._arr.transpose(*dims), self.dtype, self.device.type)
        def unsqueeze(self, d): return _PosTensor(np.expand_dims(self._arr, axis=d), self.dtype, self.device.type)
        def squeeze(self, d): return _PosTensor(np.squeeze(self._arr, axis=d), self.dtype, self.device.type)
        def float(self): return _PosTensor(self._arr.astype(np.float32), "float32", self.device.type)
        def to(self, dtype=None):
            dt = dtype or self.dtype
            arr = self._arr.astype(np.float16).astype(np.float32) if dt == "float16" else self._arr
            return _PosTensor(arr, dt, self.device.type)
        def expand(self, *s):
            target = tuple(self._arr.shape[i] if v == -1 else v for i, v in enumerate(s))
            return _PosTensor(np.broadcast_to(self._arr, target).copy(), self.dtype, self.device.type)
        def contiguous(self): return self

    interp_calls = []
    def _mock_interpolate(src, size, mode="nearest", align_corners=False):
        interp_calls.append((tuple(src.shape), tuple(size), mode, align_corners))
        assert mode == "bilinear" and align_corners is True
        arr = src._arr[0]  # [D, G, G]
        d_c, gh, gw = arr.shape
        nh, nw = size
        ys = np.linspace(0.0, gh - 1.0, nh, dtype=np.float64)
        xs = np.linspace(0.0, gw - 1.0, nw, dtype=np.float64)
        out = np.zeros((1, d_c, nh, nw), dtype=np.float32)
        for iy, y in enumerate(ys):
            y0 = int(np.floor(y)); y1 = min(y0 + 1, gh - 1); dy = y - y0
            for ix, x in enumerate(xs):
                x0 = int(np.floor(x)); x1 = min(x0 + 1, gw - 1); dx = x - x0
                out[0, :, iy, ix] = (
                    (1.0 - dy) * (1.0 - dx) * arr[:, y0, x0]
                    + (1.0 - dy) * dx * arr[:, y0, x1]
                    + dy * (1.0 - dx) * arr[:, y1, x0]
                    + dy * dx * arr[:, y1, x1]
                )
        return _PosTensor(out, "float32", src.device.type)

    fake_f.interpolate = _mock_interpolate
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.utils", types.SimpleNamespace(_flatten_embeddings=lambda x: x))
    fake_q3vl = types.SimpleNamespace(
        _merge_multimodal_embeddings=lambda *a, **k: None,
        Qwen3_VisionTransformer=type("Qwen3_VisionTransformer", (), {}),
        pos_embed_interpolate_native=_orig_pos,
    )
    assert mm.patch_qwen3_vl(fake_q3vl) is True
    rng = np.random.default_rng(55)
    w_grid = _PosTensor(rng.standard_normal((16, 8)).astype(np.float32), "bfloat16", dev="cuda")  # G=4, D=8
    # Exact grid match (h=w=G=4, t=2, m=2) bypasses interpolate
    out_exact = fake_q3vl.pos_embed_interpolate_native(w_grid, 2, 4, 4, 4, 2, "bfloat16")
    ref_exact = w_grid._arr.reshape(2, 2, 2, 2, 8).transpose(0, 2, 1, 3, 4).reshape(16, 8)
    assert out_exact.shape == (32, 8) and out_exact.dtype == "bfloat16" and interp_calls == []
    assert np.allclose(out_exact._arr[:16], ref_exact) and np.allclose(out_exact._arr[16:], ref_exact)
    # Resized grid (G=4 -> h=6, w=4, t=2, m=2): independently compute upstream 4-corner formula!
    out_res = fake_q3vl.pos_embed_interpolate_native(w_grid, 2, 6, 4, 4, 2, "float16")
    assert interp_calls == [((1, 8, 4, 4), (6, 4), "bilinear", True)]
    h_idx = np.linspace(0, 3, 6, dtype=np.float32)
    w_idx = np.linspace(0, 3, 4, dtype=np.float32)
    hf, wf = np.floor(h_idx).astype(np.int64), np.floor(w_idx).astype(np.int64)
    hc, wc = np.minimum(hf + 1, 3), np.minimum(wf + 1, 3)
    dh, dw = h_idx - hf, w_idx - wf
    dh_g, dw_g = np.meshgrid(dh, dw, indexing="ij")
    hf_g, wf_g = np.meshgrid(hf, wf, indexing="ij")
    hc_g, wc_g = np.meshgrid(hc, wc, indexing="ij")
    w11 = dh_g * dw_g
    w10 = dh_g - w11
    w01 = dw_g - w11
    w00 = 1.0 - dh_g - w01
    idx4 = np.stack([hf_g * 4 + wf_g, hf_g * 4 + wc_g, hc_g * 4 + wf_g, hc_g * 4 + wc_g]).reshape(4, -1)
    wts4 = np.stack([w00, w01, w10, w11]).reshape(4, -1, 1)
    ref_flat = (w_grid._arr[idx4] * wts4).sum(axis=0)
    ref_res = ref_flat.reshape(3, 2, 2, 2, 8).transpose(0, 2, 1, 3, 4).reshape(24, 8).astype(np.float16).astype(np.float32)
    assert out_res.shape == (48, 8) and out_res.dtype == "float16" and orig_called == []
    assert np.allclose(out_res._arr[:24], ref_res, atol=2e-3) and np.allclose(out_res._arr[24:], ref_res, atol=2e-3)
    # Explicit ACL placement (device.type=="npu", pb=2) also hits native bilinear fast path (R3 P1)
    w_npu = _PosTensor(w_grid._arr, "bfloat16", dev="npu", pb=2)
    out_npu = fake_q3vl.pos_embed_interpolate_native(w_npu, 2, 6, 4, 4, 2, "float16")
    assert out_npu.shape == (48, 8) and orig_called == [] and np.allclose(out_npu._arr[:24], ref_res, atol=2e-3)
    # CPU placement falls back cleanly even when ACL is active
    w_cpu = _PosTensor(w_grid._arr, "bfloat16", dev="cpu", pb=0)
    assert fake_q3vl.pos_embed_interpolate_native(w_cpu, 1, 6, 4, 4, 2, "bfloat16") == "ORIG"
    assert orig_called == [(1, 6, 4)]
    # Non-ACL falls back cleanly to original native implementation
    monkeypatch.setattr(bufs, "_acl_active", lambda _jt: False)
    assert fake_q3vl.pos_embed_interpolate_native(w_grid, 1, 6, 4, 4, 2, "bfloat16") == "ORIG"
    assert orig_called == [(1, 6, 4), (1, 6, 4)]


def test_old_core_fp8_loader_and_fia_import_guards(monkeypatch):
    """Pinned/older Jittor core lacking Core PR A/B/C exports must not break
    FP8 weight loading or D={64,128,192} non-causal varlen attention."""
    import numpy as np
    import jittor as jt
    import jittor_vllm.acl_fp8 as af
    import jittor_vllm.buffers as bufs
    import jittor_vllm.flash_attn as fa

    monkeypatch.setattr(af, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(bufs, "_acl_active", lambda _jt: True)

    # 1. FP8 E4M3FN LUT must decode 0x7f / 0xff as NaN per OCP E4M3FN spec
    assert np.isnan(af.FP8_E4M3_LUT[0x7F]) and np.isnan(af.FP8_E4M3_LUT[0xFF])
    assert af.FP8_E4M3_LUT[56] == 1.0

    # 2. patch_weight_utils_fp8 must stay disabled unless BOTH linear and MoE FP8 Core ops exist
    orig_iter = lambda *a, **k: iter(())
    mod_empty = types.SimpleNamespace(safetensors_weights_iterator=orig_iter)
    monkeypatch.setattr(af, "jtk", types.SimpleNamespace(), raising=False)
    assert af.patch_weight_utils_fp8(mod_empty) is False
    assert mod_empty.safetensors_weights_iterator is orig_iter

    # Linear-only (missing MoE ops) must still stay disabled so FP8 MoE weights are never delivered as uint8
    lin_only = types.SimpleNamespace(**{name: (lambda *a, **k: None) for name in af._ACL_FP8_LINEAR_KERNELS})
    monkeypatch.setattr(af, "jtk", lin_only, raising=False)
    assert af.patch_weight_utils_fp8(mod_empty) is False

    # Complete Core PR B + C exports enable loader cleanly
    full_k = types.SimpleNamespace(
        **{name: (lambda *a, **k: None) for name in (*af._ACL_FP8_LINEAR_KERNELS, *af._ACL_FP8_MOE_KERNELS)}
    )
    monkeypatch.setattr(af, "jtk", full_k, raising=False)
    assert af.patch_weight_utils_fp8(mod_empty) is True
    assert mod_empty.safetensors_weights_iterator is not orig_iter

    # 3. flash_attn_varlen_func with D in (64, 128, 192) on pinned Core missing acl_fused_infer_attention
    #    must fall back to SDPA cleanly without raising ImportError
    sdpa_dims = []

    class _MinTensor:
        def __init__(self, arr, dtype="bfloat16"):
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
            self.dtype = dtype
            self.device = types.SimpleNamespace(type="cuda", index=0)
        def unsqueeze(self, d): return _MinTensor(np.expand_dims(self._arr, axis=d), self.dtype)
        def squeeze(self, d): return _MinTensor(np.squeeze(self._arr, axis=d), self.dtype)
        def transpose(self, d0, d1):
            axes = list(range(self._arr.ndim))
            axes[d0], axes[d1] = axes[d1], axes[d0]
            return _MinTensor(self._arr.transpose(axes), self.dtype)
        def __getitem__(self, item): return _MinTensor(self._arr[item], self.dtype)

    def _sdpa(q, k, v, is_causal=False, scale=None, enable_gqa=False):
        sdpa_dims.append(int(q.shape[-1]))
        return _MinTensor(np.zeros((q.shape[0], q.shape[1], q.shape[2], v.shape[3]), dtype=np.float32), q.dtype)

    fake_f = types.SimpleNamespace(scaled_dot_product_attention=_sdpa)
    fake_nn = types.SimpleNamespace(functional=fake_f)
    fake_torch = types.SimpleNamespace(
        Tensor=_MinTensor,
        nn=fake_nn,
        as_tensor=lambda v: v,
        cat=lambda xs, dim=-1: _MinTensor(np.concatenate([x._arr for x in xs], axis=dim), xs[0].dtype),
    )
    monkeypatch.setattr(jt, "flags", types.SimpleNamespace(no_grad=1, keep_graph=0, cuda_device=0), raising=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace())

    for d in (64, 128, 192):
        q = _MinTensor(np.ones((8, 4, d), dtype=np.float32), "bfloat16")
        out = fa.flash_attn_varlen_func(q, q, q, [0, 8], [0, 8], causal=False)
        assert out.shape == (8, 4, d)
    assert sdpa_dims == [64, 128, 192]


def test_acl_fp8_nan_preservation_and_5d_nb2_kv_axis_guards(monkeypatch):
    """Verify OCP FP8 NaN preservation on Core builds whose LUT maps 0x7f/0xff to 0.0,
    explicit kv_axis=0 + NB==2 4D/dense fallbacks for paged FIA/IFA, and missing-FIA prefill guard."""
    import contextlib
    import numpy as np
    import jittor as jt
    import jittor_vllm.acl_fp8 as af
    import jittor_vllm.acl_qwen4_moe as am
    import jittor_vllm.triton_attn as ta

    class _NpVar:
        def __init__(self, arr, dtype=None):
            self._arr = np.asarray(arr)
            self.dtype = dtype or str(self._arr.dtype)
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
        def uint8(self): return _NpVar(self._arr.astype(np.uint8), "uint8")
        def float32(self): return _NpVar(self._arr.astype(np.float32), "float32")
        def cast(self, dt): return _NpVar(self._arr.copy(), str(dt))
        def contiguous(self): return self
        def _storage_is_contiguous(self): return True
        def reshape(self, shape): return _NpVar(self._arr.reshape(shape), self.dtype)
        def permute(self, *axes): return _NpVar(np.transpose(self._arr, axes), self.dtype)
        def transpose(self, a, b):
            ax = list(range(self._arr.ndim))
            ax[a], ax[b] = ax[b], ax[a]
            return _NpVar(np.transpose(self._arr, ax), self.dtype)
        def numpy(self): return self._arr
        def any(self): return _NpVar(np.array(np.any(self._arr)), "bool")
        def item(self): return self._arr.item()
        def __eq__(self, other): return _NpVar(self._arr == other, "bool")
        def __or__(self, other): return _NpVar(self._arr | other._arr, "bool")
        def __ge__(self, other):
            ov = other._arr if isinstance(other, _NpVar) else other
            return _NpVar(self._arr >= ov, "bool")
        def __getitem__(self, item):
            idx = item._arr if isinstance(item, _NpVar) else item
            return _NpVar(self._arr[idx], self.dtype)

    monkeypatch.setattr(jt, "array", lambda a, dtype=None: _NpVar(a, dtype), raising=False)
    monkeypatch.setattr(jt, "logical_or", lambda a, b: _NpVar(np.logical_or(a._arr, b._arr), "bool"), raising=False)
    monkeypatch.setattr(jt, "any", lambda a: _NpVar(np.array(np.any(a._arr)), "bool"), raising=False)
    monkeypatch.setattr(jt, "where", lambda c, a, b: _NpVar(np.where(c._arr, a._arr, b._arr), b.dtype), raising=False)
    monkeypatch.setattr(jt, "arange", lambda n, dtype="int32": _NpVar(np.arange(n, dtype=np.int32), "int32"), raising=False)
    monkeypatch.setattr(jt, "zeros_like", lambda x: _NpVar(np.zeros_like(x._arr), x.dtype), raising=False)
    monkeypatch.setattr(jt, "concat", lambda xs, dim=0: _NpVar(np.concatenate([x._arr for x in xs], axis=dim), xs[0].dtype), raising=False)
    monkeypatch.setattr(jt, "no_grad", lambda: contextlib.nullcontext(), raising=False)
    monkeypatch.setattr(ta, "_get_acl_causal_mask", lambda n: None)

    # 1. FP8 NaN preservation: old Core LUT maps 0x7f/0xff -> 0.0; adapter restores exact OCP NaN
    buggy_lut = af.FP8_E4M3_LUT.copy()
    buggy_lut[0x7F] = 0.0
    buggy_lut[0xFF] = 0.0

    def _buggy_core_fp8(w_u8, sc, block_size=(128, 128)):
        return _NpVar(buggy_lut[w_u8._arr] * sc._arr[0, 0], "bfloat16")

    def _fixed_core_fp8(w_u8, sc, block_size=(128, 128)):
        return _NpVar(af.FP8_E4M3_LUT[w_u8._arr] * sc._arr[0, 0], "bfloat16")

    moe_calls = []
    def _fake_pack_fp8_moe(w_u8, sc, mode="bf16_nz", block_size=(128, 128), scale_dtype="bfloat16"):
        moe_calls.append(("fp8_direct", w_u8.shape))
        return w_u8, None
    def _fake_pack_bf16_moe(w_bf, mode="bf16_nz", scale_dtype="bfloat16"):
        moe_calls.append(("bf16_nan_safe", w_bf._arr.copy()))
        return w_bf, None

    buggy_jtk = types.SimpleNamespace(
        acl_fp8_e4m3_to_bf16=_buggy_core_fp8,
        acl_pack_fp8_moe_weights_nz=_fake_pack_fp8_moe,
        acl_pack_moe_weights_nz=_fake_pack_bf16_moe,
    )
    monkeypatch.setattr(af, "jtk", buggy_jtk, raising=False)
    monkeypatch.setattr(am, "jtk", buggy_jtk, raising=False)
    assert af._core_fp8_e4m3_preserves_nan() is False

    all_bytes = _NpVar(np.arange(256, dtype=np.uint8).reshape(16, 16), "uint8")
    one_sc = _NpVar(np.ones((1, 1), dtype=np.float32), "float32")
    out_bf = af._acl_fp8_e4m3_to_bf16_nan_safe(all_bytes, one_sc, (16, 16))
    assert np.allclose(out_bf._arr.reshape(-1), af.FP8_E4M3_LUT, equal_nan=True)

    # MoE packing with 0x7f/0xff on buggy Core routes through NaN-safe BF16 packing
    w_moe_nan = _NpVar(np.array([[[56, 0x7F], [0xFF, 0]]], dtype=np.uint8), "uint8")
    sc_moe = _NpVar(np.ones((1, 1, 1), dtype=np.float32), "float32")
    am._pack_fp8_moe_weights_nz_nan_safe(w_moe_nan, sc_moe, "bf16_nz", (2, 2), "bfloat16")
    assert moe_calls[-1][0] == "bf16_nan_safe"
    got_vals = moe_calls[-1][1].reshape(-1)
    assert got_vals[0] == 1.0 and np.isnan(got_vals[1]) and np.isnan(got_vals[2]) and got_vals[3] == 0.0

    # Fixed Core LUT (#19042) probes True and uses fast direct MoE path
    fixed_jtk = types.SimpleNamespace(
        acl_fp8_e4m3_to_bf16=_fixed_core_fp8,
        acl_pack_fp8_moe_weights_nz=_fake_pack_fp8_moe,
        acl_pack_moe_weights_nz=_fake_pack_bf16_moe,
    )
    monkeypatch.setattr(af, "jtk", fixed_jtk, raising=False)
    monkeypatch.setattr(am, "jtk", fixed_jtk, raising=False)
    assert af._core_fp8_e4m3_preserves_nan() is True
    am._pack_fp8_moe_weights_nz_nan_safe(w_moe_nan, sc_moe, "bf16_nz", (2, 2), "bfloat16")
    assert moe_calls[-1][0] == "fp8_direct"

    # 1b. W8A16 per-channel asymmetric quantization includes 0.0 in [w_min, w_max]
    #     so one-sided/constant finite rows stay exact alongside NaN rows (matching Core).
    w_u8_mix = np.full((6, 128), 0x38, dtype=np.uint8)  # 1.0
    w_u8_mix[0, 0] = 0x7F  # +NaN
    w_u8_mix[1, 0] = 0xFF  # -NaN
    w_u8_mix[3, :] = 0xB8  # -1.0
    w_u8_mix[4, :] = 0x00  # 0.0
    w_u8_mix[5, :64] = 0x40  # 2.0
    w_u8_mix[5, 64:] = 0xB8  # -1.0
    w_f32_mix = af.dequant_block_fp8_to_f32(w_u8_mix, np.ones((1, 1), dtype=np.float32), block_size=(128, 128))
    q_i8, sc_f32, off_f32 = af.quant_per_channel_asym_int8(w_f32_mix)
    assert np.isnan(sc_f32[:2]).all() and np.isnan(off_f32[:2]).all()
    recon = (q_i8.astype(np.float32) + off_f32[:, None]) * sc_f32[:, None]
    assert np.allclose(recon[2], 1.0, atol=1e-2)
    assert np.allclose(recon[3], -1.0, atol=1e-2)
    assert np.allclose(recon[4], 0.0, atol=1e-6)
    assert np.allclose(recon[5, :64], 2.0, atol=2e-2)
    assert np.allclose(recon[5, 64:], -1.0, atol=2e-2)

    # 1c. Multi-partition non-block FP8 scales (merged projections: [32, 32] and [64, 32, 32])
    w_even = np.full((64, 128), 0x38, dtype=np.uint8)  # 1.0
    out_even = af.dequant_block_fp8_to_f32(w_even, np.array([1.0, 2.0], dtype=np.float32), block_size=(64, 128))
    assert np.allclose(out_even[:32], 1.0) and np.allclose(out_even[32:], 2.0)

    w_qkv = np.full((128, 128), 0x38, dtype=np.uint8)  # 1.0
    out_qkv = af.dequant_block_fp8_to_f32(
        w_qkv, np.array([1.0, 2.0, 3.0], dtype=np.float32), block_size=(128, 128), logical_widths=[64, 32, 32]
    )
    assert np.allclose(out_qkv[:64], 1.0)
    assert np.allclose(out_qkv[64:96], 2.0)
    assert np.allclose(out_qkv[96:], 3.0)

    # End-to-end acl_fp8_process_weights for merged non-block projections in both bf16_nz & w8a16_nz
    monkeypatch.setattr(af, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(af, "_can_use_bf16_mc2", lambda *a, **k: False)
    monkeypatch.setattr(jt, "sync", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(jt, "gc", lambda *a, **k: None, raising=False)

    class _WeightVar(_NpVar):
        def bfloat16(self): return _WeightVar(self._arr.astype(np.float32), "bfloat16")
        def stop_grad(self): return self
        def numel(self): return int(self._arr.size)

    monkeypatch.setattr(jt, "array", lambda a, dtype=None: _WeightVar(a, dtype), raising=False)
    pack_jtk = types.SimpleNamespace(
        acl_fp8_e4m3_to_bf16=_fixed_core_fp8,
        acl_fp8_e4m3_to_w8a16_asym=lambda *a, **k: None,
        acl_pack_linear_weight=lambda w: w,
        acl_pack_int8_weight_nz=lambda w: w,
        acl_weight_quant_matmul_nz=lambda *a, **k: None,
        acl_packed_linear=lambda *a, **k: None,
    )
    monkeypatch.setattr(af, "jtk", pack_jtk, raising=False)
    fake_param_mod = types.SimpleNamespace(
        ModelWeightParameter=object, BlockQuantScaleParameter=object, PerTensorScaleParameter=object
    )
    fake_fp8_utils_mod = types.SimpleNamespace(
        create_fp8_scale_parameter=lambda *a, **k: None, validate_fp8_block_shape=lambda *a, **k: None
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bfloat16", get_default_dtype=lambda: "bfloat16"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.parameter", fake_param_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.quantization.utils.fp8_utils", fake_fp8_utils_mod)

    class _DummyFp8Linear:
        pass
    fp8_mod = types.SimpleNamespace(Fp8LinearMethod=_DummyFp8Linear)
    assert af.patch_fp8_linear_acl(fp8_mod) is True
    method = _DummyFp8Linear(types.SimpleNamespace(weight_block_size=None, activation_scheme="dynamic"))

    for widths, scales in (([32, 32], [1.0, 2.0]), ([64, 32, 32], [1.0, 2.0, 3.0])):
        n_rows = sum(widths)
        expected_rows = np.repeat(np.array(scales, dtype=np.float32), widths)[:, None]
        for mode in ("bf16_nz", "w8a16_nz"):
            monkeypatch.setenv("JITTOR_VLLM_ACL_FP8_MODE", mode)
            lyr = types.SimpleNamespace(
                weight=_WeightVar(np.full((n_rows, 128), 0x38, dtype=np.uint8), "uint8"),
                weight_scale=_WeightVar(np.array(scales, dtype=np.float32), "float32"),
                logical_widths=widths,
            )
            method.process_weights_after_loading(lyr)
            assert lyr._acl_fp8_mode == mode
            if mode == "bf16_nz":
                assert np.allclose(lyr._acl_w_nz.numpy(), expected_rows)
            else:
                rec = (lyr._acl_w_nz.numpy().astype(np.float32) + lyr._acl_aq_offset.numpy()[:, None]) * lyr._acl_aq_scale.numpy()[:, None]
                assert np.allclose(rec, expected_rows, atol=2e-2)

    # Restore _NpVar jt.array before section 2
    monkeypatch.setattr(jt, "array", lambda a, dtype=None: _NpVar(a, dtype), raising=False)

    # 2. Paged FIA & IFA on 5D NB==2 KV cache: kv_axis=0 on new Core, 4D/dense fallback on older Core
    q_pf = _NpVar(np.ones((4, 8, 128), dtype=np.float32), "bfloat16")
    kv_pf = _NpVar(np.ones((4, 2, 128), dtype=np.float32), "bfloat16")
    cache_nb2 = _NpVar(np.ones((2, 2, 16, 2, 128), dtype=np.float32), "bfloat16")
    meta_nb2 = types.SimpleNamespace(
        num_actual_tokens=4,
        _jittor_acl_query_start_loc_cpu=[0, 4],
        _jittor_acl_seq_lens_exact=[20],
        block_table=_NpVar(np.array([[0, 1]], dtype=np.int32), "int32"),
    )

    # 2a. Pinned Core missing acl_fused_infer_attention -> returns None cleanly (no ImportError)
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace())
    assert ta._acl_prefill_attention(q_pf, kv_pf, kv_pf, cache_nb2, meta_nb2, 0.1, {}) is None

    # 2b. Core without kv_axis (a52640b): NB==2 paged FIA passes unambiguous separate 4D (k, v)
    fia_no_axis_calls = []
    class _FiaNoAxis:
        def __init__(self, h, kvh, sc, layout="BNSD", sparse_mode=0, inner_precise=0,
                     next_tokens=0, actual_seq_lengths=None, actual_seq_lengths_kv=None, block_size=0):
            pass
        def __call__(self, q_in, k_in, v_in=None, atten_mask=None, block_table=None):
            fia_no_axis_calls.append((k_in.ndim, None if v_in is None else v_in.ndim, k_in.shape))
            return q_in
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(
        acl_fused_infer_attention=lambda *a, **kw: _FiaNoAxis(*a, **kw),
    ))
    out_pf_a = ta._acl_prefill_attention(q_pf, kv_pf, kv_pf, cache_nb2, meta_nb2, 0.1, {})
    assert out_pf_a.shape == (4, 8, 128)
    assert fia_no_axis_calls == [(4, 4, (2, 16, 2, 128))]

    # 2c. Core WITH kv_axis (#19042): NB==2 paged FIA passes 5D cache + explicit kv_axis=0
    fia_axis_calls = []
    class _FiaWithAxis:
        def __init__(self, h, kvh, sc, layout="BNSD", sparse_mode=0, inner_precise=0,
                     next_tokens=0, actual_seq_lengths=None, actual_seq_lengths_kv=None,
                     block_size=0, kv_axis=None):
            self.kv_axis = kv_axis
        def __call__(self, q_in, kv_in, atten_mask=None, block_table=None):
            fia_axis_calls.append((kv_in.ndim, self.kv_axis))
            return q_in
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(
        acl_fused_infer_attention=lambda *a, **kw: _FiaWithAxis(*a, **kw),
    ))
    out_pf_b = ta._acl_prefill_attention(q_pf, kv_pf, kv_pf, cache_nb2, meta_nb2, 0.1, {})
    assert out_pf_b.shape == (4, 8, 128)
    assert fia_axis_calls == [(5, 0)]

    # 2d. Paged IFA decode on NB==2: dense fallback without kv_axis, paged kv_axis=0 with kv_axis
    q_dec = _NpVar(np.ones((1, 8, 128), dtype=np.float32), "bfloat16")
    drop = _NpVar(np.zeros((1, 1, 1, 32), dtype=bool), "bool")
    ifa_events = []
    class _PagedIfaNoAxis:
        def __init__(self, h, kvh, bs, sc, lens, layout="BNSD"):
            pass
        def __call__(self, q_in, kv_in, bt_in, atten_mask=None):
            ifa_events.append(("paged_no_axis", kv_in.shape))
            return q_in
    class _DenseIfa:
        def __init__(self, h, kvh, sc, layout="BNSD"):
            pass
        def __call__(self, q_in, k_in, v_in, mask=None):
            ifa_events.append(("dense", k_in.shape, v_in.shape))
            return q_in
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(
        acl_paged_incre_flash_attention=lambda *a, **kw: _PagedIfaNoAxis(*a, **kw),
        acl_incre_flash_attention=lambda *a, **kw: _DenseIfa(*a, **kw),
    ))
    out_dec_a = ta._acl_decode_attention(q_dec, cache_nb2, None, None, 0.1, (meta_nb2.block_table, None, drop))
    assert out_dec_a.shape == (1, 8, 128)
    assert ifa_events[-1] == ("dense", (1, 2, 32, 128), (1, 2, 32, 128))

    class _PagedIfaWithAxis:
        def __init__(self, h, kvh, bs, sc, lens, layout="BNSD", kv_axis=None):
            self.kv_axis = kv_axis
        def __call__(self, q_in, kv_in, bt_in, atten_mask=None):
            ifa_events.append(("paged_axis", self.kv_axis, kv_in.shape))
            return q_in
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(
        acl_paged_incre_flash_attention=lambda *a, **kw: _PagedIfaWithAxis(*a, **kw),
    ))
    out_dec_b = ta._acl_decode_attention(q_dec, cache_nb2, None, None, 0.1, (meta_nb2.block_table, None, drop))
    assert out_dec_b.shape == (1, 8, 128)
    assert ifa_events[-1] == ("paged_axis", 0, (2, 2, 16, 2, 128))


def test_acl_qwen_gdn_rejects_interleaved_layout_and_speculative_batches(monkeypatch):
    """acl_qwen_gdn must delegate interleaved Qwen3-Next layouts, non-128 head dims,
    and speculative decode batches instead of misrouting channels or slicing None indices."""
    import jittor_vllm.acl_qwen_gdn as gdn

    monkeypatch.setattr(gdn, "_acl_active", lambda _jt: True)
    kernel_calls = []
    monkeypatch.setattr(
        gdn,
        "jtk",
        types.SimpleNamespace(
            acl_gdn_decode_fused=lambda *a, **kw: kernel_calls.append("decode"),
            acl_gdn_prefill_chunked=lambda *a, **kw: kernel_calls.append("prefill"),
            acl_gdn_build_prefill_plan=lambda *a, **kw: kernel_calls.append("plan"),
        ),
    )

    meta_holder = [None]
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        types.SimpleNamespace(get_forward_context=lambda: types.SimpleNamespace(attn_metadata={"test": meta_holder[0]})),
    )

    fallback_calls = []

    class _FakeGdn:
        def __init__(self, *, interleaved=False, head_k_dim=128, head_v_dim=128, with_proj=True):
            self.prefix = "test"
            self.num_k_heads = 2
            self.num_v_heads = 4
            self.tp_size = 1
            self.gqa_interleaved_layout = interleaved
            self.head_k_dim = head_k_dim
            self.head_v_dim = head_v_dim
            if with_proj:
                self.in_proj_qkvz = lambda x: (x, None)
                self.in_proj_ba = lambda x: (x, None)

        def forward_cuda(self, hidden_states):
            fallback_calls.append(("cuda", hidden_states))
            return ("fallback", hidden_states)

        def forward_native(self, hidden_states):
            fallback_calls.append(("native", hidden_states))
            return ("fallback_native", hidden_states)

    mod = types.SimpleNamespace(QwenGatedDeltaNetAttention=_FakeGdn)
    assert gdn.patch_qwen_gdn_acl(mod) is True

    # 1. Qwen3-Next interleaved layout (gqa_interleaved_layout=True) falls back cleanly.
    meta_holder[0] = types.SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=1,
        num_actual_tokens=1,
        num_prefills=0,
        non_spec_state_indices_tensor=types.SimpleNamespace(shape=(1,), dtype="int32"),
    )
    layer_interleaved = _FakeGdn(interleaved=True)
    assert layer_interleaved.forward_cuda("x_interleaved") == ("fallback", "x_interleaved")

    # 2. Non-128 head_k_dim / head_v_dim and missing merged projections fall back cleanly.
    assert _FakeGdn(head_k_dim=64).forward_cuda("x_hd64") == ("fallback", "x_hd64")
    assert _FakeGdn(with_proj=False).forward_cuda("x_lora") == ("fallback", "x_lora")

    # 3. Pure speculative decode (non_spec_state_indices_tensor=None) and mixed spec+prefill fall back cleanly.
    layer_std = _FakeGdn(interleaved=False)
    meta_holder[0] = types.SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_state_indices_tensor=None,
        spec_state_indices_tensor=types.SimpleNamespace(shape=(1, 2), dtype="int32"),
        spec_sequence_masks=types.SimpleNamespace(shape=(1,), dtype="bool"),
    )
    assert layer_std.forward_cuda("x_pure_spec") == ("fallback", "x_pure_spec")

    meta_holder[0] = types.SimpleNamespace(
        num_prefills=1,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=2,
        num_actual_tokens=6,
        non_spec_state_indices_tensor=types.SimpleNamespace(shape=(1,), dtype="int32"),
        spec_state_indices_tensor=types.SimpleNamespace(shape=(1, 2), dtype="int32"),
        spec_sequence_masks=types.SimpleNamespace(shape=(2,), dtype="bool"),
    )
    assert layer_std.forward_cuda("x_mixed_spec") == ("fallback", "x_mixed_spec")

    # 4. Standalone patched class without original forward raises ValueError (never silently misroutes or TypeError).
    class _StandaloneGdn:
        prefix = "test"
        num_k_heads = 2
        num_v_heads = 4
        tp_size = 1
        gqa_interleaved_layout = True
        head_k_dim = 128
        head_v_dim = 128
        in_proj_qkvz = lambda self, x: (x, None)
        in_proj_ba = lambda self, x: (x, None)

    mod_standalone = types.SimpleNamespace(QwenGatedDeltaNetAttention=_StandaloneGdn)
    assert gdn.patch_qwen_gdn_acl(mod_standalone) is True
    with pytest.raises(ValueError, match="non-interleaved"):
        _StandaloneGdn().forward_cuda("x")

    _StandaloneGdn.gqa_interleaved_layout = False
    with pytest.raises(ValueError, match="speculative"):
        _StandaloneGdn().forward_cuda("x")

    assert kernel_calls == []
    assert [c[1] for c in fallback_calls] == [
        "x_interleaved", "x_hd64", "x_lora", "x_pure_spec", "x_mixed_spec"
    ]


def test_acl_unquant_bf16_mc2_unwraps_parameter_subclass_to_plain_var(monkeypatch):
    """BF16 MC2 weight caching unwraps Parameter subclasses to exact jt.Var to avoid __torch_function__ overhead."""
    import jittor_vllm.acl_fp8 as acl_fp8

    class _BaseVar:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
        def _storage_is_contiguous(self):
            return True
        def contiguous(self):
            return self
        def stop_grad(self):
            return self

    class _ParamSubclass(_BaseVar):
        pass

    reshape_calls = []
    def _fake_core_reshape(var, shape):
        reshape_calls.append((type(var), tuple(shape)))
        return _BaseVar(shape, dtype=var.dtype)

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(acl_fp8, "_can_use_bf16_mc2", lambda _layer, _k, _n: True)
    monkeypatch.setattr(acl_fp8, "_acl_linear_int8_config", lambda: None)
    monkeypatch.setattr(acl_fp8, "_maybe_batched_load_gc", lambda _nbytes: None)
    import contextlib
    monkeypatch.setattr(acl_fp8.jt, "Var", _BaseVar, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "sync", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "no_grad", contextlib.nullcontext, raising=False)
    monkeypatch.setattr(
        acl_fp8.jt,
        "core",
        types.SimpleNamespace(ops=types.SimpleNamespace(reshape=_fake_core_reshape)),
        raising=False,
    )
    monkeypatch.setattr(
        acl_fp8,
        "jtk",
        types.SimpleNamespace(
            acl_pack_linear_weight=lambda w: w,
            acl_packed_linear=lambda *a, **kw: None,
            acl_bf16_matmul_all_reduce=lambda *a, **kw: None,
        ),
    )

    class _UnquantMethod:
        def process_weights_after_loading(self, layer):
            return None
        def apply(self, layer, x, bias=None):
            return x

    mod = types.SimpleNamespace(UnquantizedLinearMethod=_UnquantMethod)
    assert acl_fp8.patch_unquantized_linear_nz(mod) is True

    layer = types.SimpleNamespace(weight=_ParamSubclass((64, 128), "bfloat16"))
    _UnquantMethod().process_weights_after_loading(layer)
    assert type(layer._acl_unquant_bf16_w_nd) is _BaseVar
    assert layer._acl_unquant_bf16_w_nd.shape == (64, 128)
    assert reshape_calls == [(_ParamSubclass, (64, 128))]
    assert not hasattr(layer, "weight")


def test_acl_qwen3_next_layer_name_lookup_and_pos_bounds_invalidation(monkeypatch):
    """Qwen3NextAttention resolves attn.layer_name and invalidates position bounds on storage or H2D writes."""
    import jittor_vllm.acl_platform as plat
    import jittor_vllm.acl_qk_rope as qkr

    class _TrackedPos:
        def __init__(self, arr, dtype="int64", var_ptr=900, ver=(1,)):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = dtype
            self.var_ptr = var_ptr
            self._ver = list(ver) if ver is not None else None
            self.is_cuda = True
            self.reads = 0
        def numel(self):
            return int(self._arr.size)
        def _storage_is_contiguous(self):
            return True
        def _storage_offset(self):
            return 0
        def contiguous(self):
            return self
        def float32(self):
            return _TrackedPos(self._arr.astype(np.float32), "float32", self.var_ptr, self._ver)
        def bfloat16(self):
            return _TrackedPos(self._arr, "bfloat16", self.var_ptr, self._ver)
        def int64(self):
            return self
        def stop_grad(self):
            return self
        def _saved_storage_version(self):
            return tuple(self._ver) if self._ver is not None else None
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            self.reads += 1
            return self._arr

    monkeypatch.setattr(qkr.jt, "code", lambda *a, **kw: ("q", "k", "v", "g"), raising=False)
    monkeypatch.setattr(qkr.jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)

    qkv = _TrackedPos(np.zeros((4, (2 * 2 + 2 * 1) * 256), dtype=np.float32), "bfloat16", var_ptr=1)
    qw = _TrackedPos(np.ones((256,), dtype=np.float32), "bfloat16", var_ptr=2)
    kw = _TrackedPos(np.ones((256,), dtype=np.float32), "bfloat16", var_ptr=3)
    cs = _TrackedPos(np.zeros((16, 64), dtype=np.float32), "float32", var_ptr=4)

    # 1. Stamped version-tagged bounds on positions skip host_numpy completely (0 reads)
    pos = _TrackedPos(np.array([[0, 1, 2, 15]] * 3, dtype=np.int64), "int64", var_ptr=910, ver=(7,))
    sig = (id(pos), pos.var_ptr, pos.shape, (7,), 0)
    pos._acl_qk_rope_pos_bounds = (sig, 0, 15)
    meta = types.SimpleNamespace(_jittor_acl_seq_lens_exact=(16,))
    qkr.acl_fused_qk_rmsnorm_rope_gate(qkv, qw, kw, cs, pos, 2, 1, pos_bounds_cache_owner=meta)
    assert pos.reads == 0

    # Stamped OOB bounds are still rejected without bypassing validation
    pos._acl_qk_rope_pos_bounds = (sig, 0, 16)
    with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv, qw, kw, cs, pos, 2, 1, pos_bounds_cache_owner=meta)
    pos._acl_qk_rope_pos_bounds = (sig, 0, 15)

    # 2. Storage version bump invalidates stamped bounds and catches newly written OOB value
    pos._arr = np.array([[0, 1, 2, 16]] * 3, dtype=np.int64)
    pos._ver[0] += 1
    with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv, qw, kw, cs, pos, 2, 1, pos_bounds_cache_owner=meta)
    assert pos.reads == 1

    # 3. Direct acl_copy_prefix_async write bumps _acl_h2d_write_gen and invalidates BOTH
    #    positions._acl_qk_rope_pos_bounds and step_meta._acl_qk_rope_pos_bounds
    pos._arr = np.array([[0, 1, 2, 10]] * 3, dtype=np.int64)
    pos._ver[0] += 1
    qkr.acl_fused_qk_rmsnorm_rope_gate(qkv, qw, kw, cs, pos, 2, 1, pos_bounds_cache_owner=meta)
    assert pos.reads == 2
    qkr.acl_fused_qk_rmsnorm_rope_gate(qkv, qw, kw, cs, pos, 2, 1, pos_bounds_cache_owner=meta)
    assert pos.reads == 2  # cached on meta

    monkeypatch.setattr(plat, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(plat.jt, "Var", _TrackedPos, raising=False)
    monkeypatch.setattr(plat.jt, "sync", lambda *a, **kw: None, raising=False)
    bad_arr = np.array([[0, 1, 2, 99]] * 3, dtype=np.int64)
    def _fake_h2d(dst_v, arr, _off):
        dst_v._arr = arr.copy()
        return True
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(acl_copy_h2d_async=_fake_h2d))
    assert plat.acl_copy_prefix_async(pos, bad_arr) is True
    assert pos._acl_h2d_write_gen == 1
    assert pos._acl_qk_rope_pos_bounds is None
    with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
        qkr.acl_fused_qk_rmsnorm_rope_gate(qkv, qw, kw, cs, pos, 2, 1, pos_bounds_cache_owner=meta)
    assert pos.reads == 3

    # 4. Positions without version tracking never trust self-stamped OR owner-cached bounds
    for shape in ((4,), (3, 4)):
        pos_unver = _TrackedPos(
            np.broadcast_to(np.arange(4, dtype=np.int64), shape).copy(),
            "int64",
            var_ptr=911,
            ver=None,
        )
        pos_unver._acl_qk_rope_pos_bounds = ((id(pos_unver), 911, shape, None, 0), 0, 3)
        owner = types.SimpleNamespace()
        qkr.acl_fused_qk_rmsnorm_rope_gate(
            qkv, qw, kw, cs, pos_unver, 2, 1, pos_bounds_cache_owner=owner
        )
        assert pos_unver.reads == 1
        assert not hasattr(owner, "_acl_qk_rope_pos_bounds")
        pos_unver._arr.flat[-1] = 99
        with pytest.raises(ValueError, match="out of cos_sin_cache rows"):
            qkr.acl_fused_qk_rmsnorm_rope_gate(
                qkv, qw, kw, cs, pos_unver, 2, 1, pos_bounds_cache_owner=owner
            )
        assert pos_unver.reads == 2

    # 5. Qwen3NextAttention resolves self.attn.layer_name even when self.prefix is absent or parent-scoped
    seen = []
    monkeypatch.setattr(
        qkr,
        "acl_fused_qk_rmsnorm_rope_gate",
        lambda *a, **kw: (seen.append((kw.get("max_position_hint"), kw.get("pos_bounds_cache_owner"))), "OK")[1],
    )
    shared_meta = types.SimpleNamespace(_jittor_acl_seq_lens_exact=(16,))
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        types.SimpleNamespace(
            get_forward_context=lambda: types.SimpleNamespace(
                attn_metadata={"model.layers.3.self_attn.attn": shared_meta}
            )
        ),
    )

    class _FakeQ3NextNested:
        def __init__(self, parent_prefix, attn_layer_name):
            self.prefix = parent_prefix
            self.attn = types.SimpleNamespace(layer_name=attn_layer_name)
            self.attn_output_gate = True
            self.head_dim = 256
            self.num_heads = 2
            self.num_kv_heads = 1
            self.rotary_emb = types.SimpleNamespace(
                rotary_dim=64, is_neox_style=True, cos_sin_cache=cs,
                mrope_section=(11, 11, 10), mrope_interleaved=True,
            )
            self.q_norm = types.SimpleNamespace(weight=qw, variance_epsilon=1e-6)
            self.k_norm = types.SimpleNamespace(weight=kw, variance_epsilon=1e-6)
        def _project_qkv_gate(self, _qkv, _pos):
            return "ORIG"

    mod = types.SimpleNamespace(Qwen3NextAttention=_FakeQ3NextNested)
    assert plat.patch_qwen3_next_attn_acl(mod) is True
    matched = _FakeQ3NextNested("model.layers.3.self_attn", "model.layers.3.self_attn.attn")
    unmatched = _FakeQ3NextNested("model.layers.7.self_attn", "model.layers.7.self_attn.attn")
    pos1d = _TrackedPos(np.array([0, 1, 2, 3], dtype=np.int64), "int64", var_ptr=912)
    assert matched._project_qkv_gate(qkv, pos1d) == "OK"
    assert unmatched._project_qkv_gate(qkv, pos1d) == "OK"
    assert seen == [(15, shared_meta), (None, None)]


def test_acl_mrope_contig_staging_flushes_on_padding_and_yields_on_recompute(monkeypatch):
    """Widened contiguous M-RoPE staging must flush on padded batches and yield to preprocess recomputes."""
    import jittor as jt
    import torch
    import jittor_vllm.acl_platform as plat
    import jittor_vllm.buffers as buf

    class _FakeVar:
        is_cuda = True

        def __init__(self, arr, dtype=None, tok=None, offset=0, track_ver=True):
            self.a = np.asarray(arr)
            self.dtype = dtype or str(self.a.dtype)
            self.shape = self.a.shape
            self.ndim = self.a.ndim
            self.var_ptr = id(self)
            self.tok = tok if tok is not None else [0]
            self._offset = offset
            self._track_ver = track_ver
            self.requires_grad = False

        def _storage_is_contiguous(self):
            return self.a.flags.c_contiguous

        def _storage_offset(self):
            return self._offset

        def _saved_storage_version(self):
            if not self._track_ver:
                return None
            return [self.var_ptr, id(self.tok), self.tok[0]]

        def numel(self):
            return self.a.size

        def __getitem__(self, key):
            return _FakeVar(self.a[key], self.dtype, self.tok, offset=0, track_ver=self._track_ver)

        def fill_(self, val):
            self.a.fill(val)
            self.tok[0] += 1

        def copy_(self, other):
            self.a[...] = other.a
            self.tok[0] += 1

    def _zeros(shape, dtype="int64", **kw):
        return _FakeVar(np.zeros(shape, dtype=dtype), dtype)

    def _h2d(v, arr, off):
        v.a.view("u1").ravel()[off : off + arr.nbytes] = arr.view("u1").ravel()
        v.tok[0] += 1
        return True

    monkeypatch.setattr(jt, "Var", _FakeVar, raising=False)
    monkeypatch.setattr(jt, "sync", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(jt, "flags", types.SimpleNamespace(keep_graph=0), raising=False)
    monkeypatch.setattr(jt, "array", lambda a, dtype: _FakeVar(np.asarray(a, dtype=dtype)), raising=False)
    monkeypatch.setattr(torch, "zeros", _zeros, raising=False)
    monkeypatch.setattr(torch, "Tensor", lambda v: v, raising=False)
    monkeypatch.setattr(plat, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(buf, "_acl_active", lambda _jt: True)
    monkeypatch.setitem(sys.modules, "jittor.kernels", types.SimpleNamespace(acl_copy_h2d_async=_h2d))

    class _Runner:
        def _prepare_inputs(self, *a):
            return "original"

        def _preprocess(self, sched, n, inter=None):
            if getattr(self, "recompute_in_place", False):
                self.mrope_positions.np[:, :n] = 7
                self.mrope_positions.gpu[:, :n].fill_(7)
            if getattr(self, "return_fresh_tensor", False):
                return (None, None, _FakeVar(np.full((3, n), 11, dtype=np.int64)), None, None, None)
            return (None, None, self.mrope_positions.gpu[:, :n], None, None, None)

        def _get_positions(self, n):
            return self.mrope_positions.gpu[:, :n]

        _model_forward = lambda self, *a, **kw: None
        _compute_prev_positions = lambda self, *a, **kw: None
        _prepare_input_ids = lambda self, *a, **kw: None
        _calc_mrope_positions = lambda self, *a, **kw: None
        _get_cumsum_and_arange = lambda self, counts, pos: np.cumsum(counts)

    mod = types.SimpleNamespace(GPUModelRunner=_Runner)
    assert buf.patch_model_runner_host_lengths(mod) is True
    assert plat.patch_gpu_model_runner_replay(mod) is True

    r = object.__new__(_Runner)
    r.is_multimodal_pruning_enabled = False
    r.recompute_in_place = False
    r.return_fresh_tensor = False
    r.uses_mrope = True
    r.device = "cuda"
    r.requests = {"a": types.SimpleNamespace(prompt_token_ids=[0] * 600, num_tokens=600)}
    r.input_batch = types.SimpleNamespace(
        block_table=types.SimpleNamespace(
            commit_block_table=lambda *a: None,
            compute_slot_mapping=lambda *a: None,
        ),
        num_reqs=1,
        req_ids=["a"],
        num_computed_tokens_cpu=np.zeros(1, np.int32),
        token_ids_cpu=np.arange(600).reshape(1, -1),
    )
    r.arange_np = np.arange(600)
    for key in (
        "query_start_loc",
        "query_pos",
        "req_indices",
        "num_scheduled_tokens",
        "num_accepted_tokens",
        "discard_request_mask",
    ):
        setattr(
            r,
            key,
            types.SimpleNamespace(
                np=np.arange(600, dtype=np.int32),
                gpu=_zeros((600,), "int32"),
                copy_to_gpu=lambda *a: None,
            ),
        )
    r.input_ids = types.SimpleNamespace(cpu=types.SimpleNamespace(data=np.zeros(600, np.int32)))
    r.optimistic_seq_lens_cpu = types.SimpleNamespace(data=np.zeros(1, np.int32))
    r.positions = _zeros((600,))
    r.seq_lens = _zeros((1,), "int32")
    r.num_computed_tokens = _zeros((1,), "int32")
    r.mrope_positions = types.SimpleNamespace(
        np=np.tile(np.arange(600, dtype=np.int64), (3, 1)),
        gpu=_FakeVar(np.full((3, 600), -1, dtype=np.int64)),
    )

    def _prepare(n):
        sched = types.SimpleNamespace(total_num_scheduled_tokens=n)
        r._prepare_inputs(sched, np.array([n], dtype=np.int32))
        return sched

    # 1. Batch > 512 writes 9s to mrope_positions.gpu
    r.mrope_positions.np.fill(9)
    _prepare(513)
    assert np.all(r.mrope_positions.gpu.a[:, :513] == 9)

    # 2. Unpadded batch of 127 uses contiguous buffer; padded preprocess (128) flushes 0..126 to gpu!
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    expected = np.tile(np.arange(127, dtype=np.int64), (3, 1))
    direct = r._preprocess(sched, 127)[2]
    assert np.array_equal(direct.a, expected)
    # Mutating host buffer after _prepare_inputs must not corrupt deferred flush copy
    r.mrope_positions.np[:, :127] = 55
    padded = r._preprocess(sched, 128)[2]
    assert np.array_equal(padded.a[:, :127], expected)
    assert np.array_equal(r._get_positions(128).a[:, :127], expected)

    # 3. Multimodal pruning enabled (both before and after _prepare_inputs) returns recomputed 7s
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    r.is_multimodal_pruning_enabled = True
    r.recompute_in_place = True
    sched = _prepare(127)
    assert r._acl_mrope_contig_active is None
    assert np.all(r._preprocess(sched, 127)[2].a == 7)

    # Even if pruning flag is False, an in-place gpu mutation inside _preprocess invalidates cbuf!
    r.is_multimodal_pruning_enabled = False
    r.recompute_in_place = True
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    assert r._acl_mrope_contig_active is not None
    assert np.all(r._preprocess(sched, 127)[2].a == 7)
    assert r._acl_mrope_contig_active is None
    assert np.all(r._get_positions(127).a == 7)

    # 4. Returning a fresh non-aliased tensor, clone, or offset slice from _preprocess never loses
    # current positions or overwrites the returned tensor with cbuf.
    r.recompute_in_place = False
    r.return_fresh_tensor = True
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    assert np.all(r._preprocess(sched, 127)[2].a == 11)
    assert r._acl_mrope_contig_active is None
    assert np.array_equal(r._get_positions(127).a, expected)

    # 5. External tail/partial writes, async prefix updates, and declined async writes on
    # mrope_positions.gpu never revert the active prefix to a previous batch's positions.
    r.return_fresh_tensor = False
    r.mrope_positions.np.fill(9)
    _prepare(513)
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    r.mrope_positions.gpu[:, 127:128].fill_(7)
    assert np.array_equal(r._preprocess(sched, 127)[2].a, expected)

    r.mrope_positions.np.fill(9)
    _prepare(513)
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    r.mrope_positions.gpu[:, :1].fill_(7)
    partial_exp = expected.copy()
    partial_exp[:, 0] = 7
    assert np.array_equal(r._preprocess(sched, 127)[2].a, partial_exp)

    r.mrope_positions.np.fill(9)
    _prepare(513)
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    assert plat.acl_copy_prefix_async(r.mrope_positions.gpu, np.array([7], dtype=np.int64))
    async_exp = expected.copy()
    async_exp[0, 0] = 7
    assert np.array_equal(r._preprocess(sched, 127)[2].a, async_exp)

    r.mrope_positions.np.fill(9)
    _prepare(513)
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    assert not plat.acl_copy_prefix_async(
        r.mrope_positions.gpu,
        np.array([7], dtype=np.int64),
        dst_byte_off=r.mrope_positions.gpu.a.nbytes,
    )
    assert np.array_equal(r._preprocess(sched, 127)[2].a, expected)

    # 6. Untrackable mrope_positions.gpu (_saved_storage_version() -> None) writes gpu directly
    r.mrope_positions.gpu = _FakeVar(np.full((3, 600), 9, dtype=np.int64), track_ver=False)
    r.mrope_positions.np[:] = np.arange(600, dtype=np.int64)
    sched = _prepare(127)
    assert r._acl_mrope_contig_active is None
    assert np.array_equal(r._preprocess(sched, 128)[2].a[:, :127], expected)


def test_acl_cpu_gpu_buffer_uint64_allocates_int64_view_without_uint64_zeros(monkeypatch):
    """On ACL, uint64 CpuGpuBuffer avoids uint64 device zeros (which hit CPU fallback) via int64.view(uint64)."""
    import jittor_vllm.buffers as buf
    import torch

    class _FakeDtype:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return f"torch.{self.name}"

        def __eq__(self, other):
            if type(other) is type(self):
                return self.name == other.name
            return NotImplemented

    u64_dt = getattr(torch, "uint64", None)
    i64_dt = getattr(torch, "int64", None)
    i32_dt = getattr(torch, "int32", None)
    if u64_dt is None:
        u64_dt = _FakeDtype("uint64")
        monkeypatch.setattr(torch, "uint64", u64_dt, raising=False)
    if i64_dt is None:
        i64_dt = _FakeDtype("int64")
        monkeypatch.setattr(torch, "int64", i64_dt, raising=False)
    if i32_dt is None:
        i32_dt = _FakeDtype("int32")
        monkeypatch.setattr(torch, "int32", i32_dt, raising=False)

    calls = []
    inf_mode_args = []

    class _InfCtx:
        def __init__(self, mode):
            inf_mode_args.append(mode)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class _FakeTensor:
        def __init__(self, shape, dtype, device, pin_memory=False):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device
            self.pin_memory = pin_memory
            np_dt = np.uint64 if dtype == u64_dt else np.int64
            self.data = np.zeros(self.shape, dtype=np_dt)

        def view(self, new_dtype):
            calls.append(("view", self.shape, self.dtype, new_dtype, self.device))
            out = _FakeTensor(self.shape, new_dtype, self.device, self.pin_memory)
            out.data = self.data.view(np.uint64 if new_dtype == u64_dt else np.int64)
            return out

        def numpy(self):
            return self.data

        def _jt_host_numpy(self):
            return self.data

    acl_enabled = [True]

    def _fake_zeros(*size, dtype=None, device=None, pin_memory=False):
        if len(size) == 1 and isinstance(size[0], (tuple, list)):
            shape = tuple(size[0])
        else:
            shape = tuple(size)
        dev_type = getattr(device, "type", None) or str(device).lower().split(":", 1)[0]
        calls.append(("zeros", shape, dtype, str(device), pin_memory))
        if acl_enabled[0] and dtype == u64_dt and dev_type in ("cuda", "npu", "acl"):
            raise AssertionError("uint64 device zeros should not be called on ACL")
        return _FakeTensor(shape, dtype, device, pin_memory)

    class _FakeCpuGpuBuffer:
        def __init__(self, *size, dtype, device, pin_memory=True, with_numpy=True, **extra):
            calls.append(("orig_init", size, dtype, str(device), pin_memory, with_numpy, tuple(sorted(extra))))
            self.cpu = _fake_zeros(*size, dtype=dtype, device="cpu", pin_memory=pin_memory)
            self.gpu = _fake_zeros(self.cpu.shape, dtype=dtype, device=device)
            if with_numpy:
                self.np = self.cpu.numpy()

        def copy_to_gpu(self, n=None):
            return self.gpu

    # Notice PIN_MEMORY=False on module while original_init default is pin_memory=True:
    # signature default of original_init must win, matching Python's default-arg binding.
    mod = types.SimpleNamespace(CpuGpuBuffer=_FakeCpuGpuBuffer, PIN_MEMORY=False)
    monkeypatch.setattr(torch, "zeros", _fake_zeros, raising=False)
    monkeypatch.setattr(torch, "inference_mode", _InfCtx, raising=False)
    monkeypatch.setattr(buf, "_acl_active", lambda _jt: acl_enabled[0])
    assert buf.patch_cpu_gpu_buffer(mod) is True
    # Idempotence: second patch returns False without double-wrapping
    assert buf.patch_cpu_gpu_buffer(mod) is False

    # 1. ACL + uint64 + cuda device allocates gpu as int64 then views as uint64
    dev_ctor = getattr(torch, "device", None)
    if callable(dev_ctor):
        cuda0 = dev_ctor("cuda", 0)
    else:
        class _FakeDevice:
            def __init__(self, dev_type, index=None):
                self.type = dev_type
                self.index = index

            def __str__(self):
                return f"{self.type}:{self.index}" if self.index is not None else self.type

        cuda0 = _FakeDevice("cuda", 0)
    b1 = _FakeCpuGpuBuffer(16, dtype=u64_dt, device=cuda0)
    assert b1.cpu.dtype == u64_dt and b1.cpu.pin_memory is True
    assert b1.gpu.dtype == u64_dt and b1.gpu.shape == (16,)
    assert b1.np.dtype == np.uint64 and b1.np.shape == (16,)
    assert ("zeros", (16,), i64_dt, str(cuda0), False) in calls
    assert ("view", (16,), i64_dt, u64_dt, cuda0) in calls
    assert inf_mode_args[-1] is False

    # 2. 0-element, 0-D scalar, 2D tuple-arg, pin_memory=False, and with_numpy=False
    b2 = _FakeCpuGpuBuffer((2, 4), dtype=u64_dt, device="npu:0", pin_memory=False, with_numpy=False)
    assert b2.cpu.shape == (2, 4) and b2.cpu.pin_memory is False
    assert b2.gpu.shape == (2, 4) and b2.gpu.dtype == u64_dt
    with pytest.raises(AttributeError, match="with_numpy=False"):
        _ = b2.np

    b0 = _FakeCpuGpuBuffer(0, dtype=u64_dt, device="cuda")
    assert b0.gpu.shape == (0,) and b0.gpu.dtype == u64_dt

    bs = _FakeCpuGpuBuffer(dtype=u64_dt, device="cuda")
    assert bs.gpu.shape == () and bs.gpu.dtype == u64_dt

    # 3. CPU device, non-uint64 dtype, string spoof, extra kwargs, or non-ACL delegate verbatim
    calls.clear()
    _FakeCpuGpuBuffer(8, dtype=u64_dt, device="cpu")
    _FakeCpuGpuBuffer(8, dtype=i32_dt, device="cuda")
    _FakeCpuGpuBuffer(8, dtype="torch.uint64", device="cuda")
    _FakeCpuGpuBuffer(8, dtype=u64_dt, device="cpu", extra_flag=1)
    acl_enabled[0] = False
    _FakeCpuGpuBuffer(8, dtype=u64_dt, device="cuda")
    assert sum(1 for c in calls if c[0] == "orig_init") == 5

    # 4. Transaction rollback restores original __init__, np, and copy_to_gpu
    class _BareCpuGpuBuffer:
        def __init__(self, *size, dtype, device, pin_memory=False, with_numpy=True):
            self.orig = True

        def copy_to_gpu(self, n=None):
            return None

    orig_init = _BareCpuGpuBuffer.__init__
    orig_copy = _BareCpuGpuBuffer.copy_to_gpu
    bare_mod = types.SimpleNamespace(CpuGpuBuffer=_BareCpuGpuBuffer)
    from jittor.compat.transaction import InstallTransaction
    tx = InstallTransaction("test_acl_u64")
    tx.acquire()
    try:
        assert buf.patch_cpu_gpu_buffer(bare_mod) is True
        assert _BareCpuGpuBuffer.__init__ is not orig_init
        tx.rollback()
    finally:
        tx.release()
    assert _BareCpuGpuBuffer.__init__ is orig_init
    assert _BareCpuGpuBuffer.copy_to_gpu is orig_copy
    assert not hasattr(_BareCpuGpuBuffer, "_jittor_numpy_view")

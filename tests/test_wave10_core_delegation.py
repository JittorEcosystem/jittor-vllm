"""Tests for Wave 10 Core delegation paths and pinned-Jittor compatibility fallbacks."""

import math
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest

import jittor as jt
from jittor_vllm import (
    _guards,
    async_output,
    ds_mla_cache,
    flash_attn_paged,
    grouped_block_metadata,
    indexer_cache,
    indexer_gather,
    moe_ops,
    triton_attn,
)


class _FakeVar(jt.Var):
    _next_ptr = 1048576

    def __init__(self, shape, dtype="float32", device="cuda:0", *, contiguous=True, offset=0, base=None, view=False):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        self._contiguous = contiguous
        self._offset = offset
        self._base = base
        self._view_flag = view
        self.is_finished = True
        self.ptr = _FakeVar._next_ptr
        _FakeVar._next_ptr += max(1048576, self.numel() * self.element_size() + 65536)
        self._strides = tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))
        self.copied = []
        self.slice_copied = []
        self.values = None

    def is_contiguous(self):
        return self._contiguous

    def _is_view(self):
        return self._view_flag

    def storage_offset(self):
        return self._offset

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return {"uint8": 1, "bool": 1, "float16": 2, "bfloat16": 2, "int32": 4, "float32": 4, "int64": 8}.get(
            str(self.dtype).removeprefix("torch."), 4
        )

    def copy_(self, src):
        self.copied.append(src)
        return self

    def to(self, dtype):
        return ("cast", self, dtype)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def __getitem__(self, key):
        parent = self

        class _Slice:
            def copy_(self, src):
                parent.slice_copied.append((key, src))
                return self

        return _Slice()


def test_core_kernel_op_and_is_root_contiguous_var(monkeypatch):
    fn = lambda *a, **kw: ("ok", a, kw)
    fake_jt = SimpleNamespace(kernels=SimpleNamespace(fetch_async=fn, not_callable=123))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    assert _guards.core_kernel_op("fetch_async", fake_jt) is fn
    assert _guards.core_kernel_op("not_callable", fake_jt) is None
    assert _guards.core_kernel_op("missing", fake_jt) is None
    assert _guards.core_kernel_op("fetch_async", SimpleNamespace()) is None

    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    assert _guards.core_kernel_op("fetch_async", fake_jt) is None

    root = _FakeVar((2, 4))
    assert _guards.is_root_contiguous_var(root) is True
    assert _guards.is_root_contiguous_var(_FakeVar((2, 4), contiguous=False)) is False
    assert _guards.is_root_contiguous_var(_FakeVar((2, 4), offset=1)) is False
    assert _guards.is_root_contiguous_var(_FakeVar((2, 4), base=root)) is False
    assert _guards.is_root_contiguous_var(_FakeVar((2, 4), view=True)) is False

    pending_view = _FakeVar((2, 4))
    pending_view.is_finished = False
    pending_view._producer_is_view = lambda: True
    assert _guards.is_root_contiguous_var(pending_view) is False


def test_capture_acl_prefill_prefers_public_prime_over_private_seen(monkeypatch):
    primed = []

    def capture_with_prime(fn, *, record=True, record_delay=1):
        return SimpleNamespace(
            prime=lambda *args: primed.append(args),
            _call_signature=lambda *a: pytest.fail("must not touch private _call_signature when prime exists"),
        )

    def capture_legacy(fn, *, record=True, record_delay=1):
        return SimpleNamespace(_call_signature=lambda a, k: ("legacy", a))

    obj = object.__new__(triton_attn._ReplayModel)
    object.__setattr__(obj, "_step", lambda *a: None)

    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    monkeypatch.setattr(triton_attn.jt, "capture_step", capture_with_prime, raising=False)
    replay = obj._capture_acl_prefill(None, call_args=("a", "b"))
    assert primed == [("a", "b")]
    assert not hasattr(replay, "_seen")

    # JITTOR_VLLM_USE_CORE_OPS=0 must bypass StepCapture.prime and use legacy _call_signature
    seen_when_disabled = []

    def capture_prime_must_not_run(fn, *, record=True, record_delay=1):
        return SimpleNamespace(
            prime=lambda *args: pytest.fail("prime must not run when JITTOR_VLLM_USE_CORE_OPS=0"),
            _call_signature=lambda a, k: (seen_when_disabled.append(a) or ("disabled", a)),
        )

    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    monkeypatch.setattr(triton_attn.jt, "capture_step", capture_prime_must_not_run, raising=False)
    disabled = obj._capture_acl_prefill(None, call_args=("d",))
    assert disabled._seen == ("disabled", ("d",))
    assert seen_when_disabled == [("d",)]

    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    monkeypatch.setattr(triton_attn.jt, "capture_step", capture_legacy, raising=False)
    legacy = obj._capture_acl_prefill(None, call_args=("c",))
    assert legacy._seen == ("legacy", ("c",))


def test_async_output_delegates_to_core_fetch_async_and_falls_back(monkeypatch):
    calls = []
    ready = [False]

    class FakeHandle:
        def query(self):
            return ready[0]

        def arrays(self):
            ready[0] = True
            return (np.array([[11]], dtype=np.int64), np.array([1], dtype=np.int32))

    def fake_fetch_async(*values, timeout=120.0, sync=False, label="async host fetch"):
        calls.append((values, timeout, sync, label))
        return FakeHandle()

    fake_jt = ModuleType("jittor")
    fake_jt.Var = _FakeVar
    fake_jt.kernels = SimpleNamespace(fetch_async=fake_fetch_async)
    fake_jt.fetch = lambda *a: pytest.fail("fallback jt.fetch must not run for Core Var delegation")

    v0, v1 = _FakeVar((1, 1), "int64"), _FakeVar((1,), "int32")
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    copies = async_output._QueuedHostCopies(v0, v1, timeout=12.5)
    assert len(calls) == 1
    assert calls[0] == ((v0, v1), 12.5, False, "vLLM asynchronous output fetch")
    assert copies.query() is False
    host0 = async_output._HostArray(copies, 0)
    host1 = async_output._HostArray(copies, 1)
    assert host0.tolist() == [[11]]
    assert host1.tolist() == [1]
    assert copies.query() is True

    # Non-Var mock inputs fall back cleanly to jt.fetch
    fallback_calls = []
    fake_jt.fetch = lambda *a: fallback_calls.append(a)
    copies_fb = async_output._QueuedHostCopies(object())
    assert copies_fb._handle is None
    assert len(fallback_calls) == 1

    # Zero/non-positive/non-finite timeout preserves legacy jt.fetch sync-before-deadline path
    for bad_timeout in (0, 0.0, -1.0, float("nan"), float("inf"), None):
        copies_t = async_output._QueuedHostCopies(v0, timeout=bad_timeout)
        assert copies_t._handle is None
    assert len(fallback_calls) == 7

    # Opt-out via JITTOR_VLLM_USE_CORE_OPS=0 also falls back cleanly
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    copies_off = async_output._QueuedHostCopies(v0)
    assert copies_off._handle is None
    assert len(fallback_calls) == 8


def test_batched_moe_align_delegates_to_core_nn(monkeypatch):
    calls = []
    fake_nn = SimpleNamespace(
        moe_batched_align_block_size=lambda counts, max_t, blk: (
            calls.append((counts, max_t, blk)) or ("s_out", "e_out", "n_out")
        )
    )
    monkeypatch.setattr(moe_ops, "_native_cuda", lambda: True)
    monkeypatch.setattr(moe_ops.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(moe_ops, "import_module", lambda name: pytest.fail(f"unexpected fallback {name}"))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    counts = _FakeVar((5,), "int32")
    s_ids = _FakeVar((40,), "int32")
    e_ids = _FakeVar((10,), "int32")
    n_pad = _FakeVar((1,), "int32")
    assert moe_ops.batched_moe_align_block_size(8, 4, counts, s_ids, e_ids, n_pad) is None
    assert calls == [(counts, 8, 4)]
    assert s_ids.copied == ["s_out"]
    assert e_ids.copied == ["e_out"]
    assert n_pad.copied == ["n_out"]


def test_ds_mla_cache_delegates_contiguous_root_and_falls_back_on_view(monkeypatch):
    calls = []
    fake_nn = SimpleNamespace(
        mla_concat=lambda *a, **kw: calls.append(("mla_concat", a, kw)) or "concat_out",
        quantize_and_cache_mla=lambda *a, **kw: calls.append(("qcache_mla", a, kw)),
    )
    monkeypatch.setattr(ds_mla_cache, "_cuda", lambda ts: None)
    monkeypatch.setattr(ds_mla_cache, "_values", lambda *a: None)
    monkeypatch.setattr(ds_mla_cache.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(ds_mla_cache.jt, "sync_all", lambda *a: pytest.fail("unexpected sync"), raising=False)
    monkeypatch.setattr(ds_mla_cache, "import_module", lambda name: pytest.fail(f"unexpected fallback {name}"))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    latent = _FakeVar((4, 512), "bfloat16")
    pe = _FakeVar((4, 64), "bfloat16")
    cache = _FakeVar((2, 8, 656), "uint8")
    slots = _FakeVar((4,), "int64")
    scale = _FakeVar((1,), "float32")
    assert ds_mla_cache.concat_and_cache(latent, pe, cache, slots, "fp8_ds_mla", scale) is None
    assert calls == [("qcache_mla", (latent, pe, cache, slots), {"quant_block_size": 128, "inplace": True})]

    calls.clear()
    q_fused = _FakeVar((4, 2, 192), "bfloat16")
    nope_fused = _FakeVar((4, 2, 128), "bfloat16")
    out_fused = _FakeVar((4, 2, 192), "bfloat16")
    assert ds_mla_cache.fused_insert(q_fused, nope_fused, pe, latent, out_fused, cache, slots, 8) is None
    assert out_fused.copied == ["concat_out"]
    assert calls == [
        ("mla_concat", (nope_fused, pe), {"broadcast_pe": True}),
        ("qcache_mla", (latent, pe, cache, slots), {"quant_block_size": 128, "inplace": True}),
    ]

    calls.clear()
    qn = _FakeVar((4, 2, 512), "bfloat16")
    qp = _FakeVar((4, 2, 64), "bfloat16")
    mqa_q = _FakeVar((4, 2, 576), "bfloat16")
    assert ds_mla_cache.decode_insert(qn, qp, latent, pe, mqa_q, cache, slots, 8) is None
    assert mqa_q.copied == ["concat_out"]
    assert calls == [
        ("mla_concat", (qn, qp), {"broadcast_pe": False}),
        ("qcache_mla", (latent, pe, cache, slots), {"quant_block_size": 128, "inplace": True}),
    ]

    # View cache falls back cleanly to cuda_ds_mla_cache
    fallback = []
    view_cache = _FakeVar((2, 8, 656), "uint8", offset=16, base=cache)
    monkeypatch.setattr(ds_mla_cache.jt, "sync_all", lambda *a: fallback.append(("sync", a)), raising=False)
    monkeypatch.setattr(
        ds_mla_cache, "import_module", lambda name: SimpleNamespace(launch=lambda *a: fallback.append((name, a)))
    )
    assert ds_mla_cache.concat_and_cache(latent, pe, view_cache, slots, "fp8_ds_mla", scale) is None
    assert fallback[0] == ("sync", (True,))
    assert fallback[1][0] == "jittor_vllm.cuda_ds_mla_cache"


def test_indexer_cache_and_gather_delegate_to_core_nn(monkeypatch):
    calls = []
    fake_nn = SimpleNamespace(
        quantize_and_cache_indexer=lambda *a, **kw: calls.append(("qcache_idx", a, kw)),
        paged_indexer_gather=lambda *a, **kw: calls.append(("gather_idx", a, kw)) or ("keys_g", "scales_g"),
    )
    monkeypatch.setattr(jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(
        jt, "capability",
        SimpleNamespace(accelerator=lambda name: SimpleNamespace(enabled=True, evidence={"build_backend": "cuda"})),
        raising=False,
    )
    monkeypatch.setattr(jt, "isfinite", lambda x: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)), raising=False)
    monkeypatch.setattr(jt, "sync_all", lambda *a: pytest.fail("unexpected sync"), raising=False)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(get_device_capability=lambda dev: (8, 9))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(indexer_cache, "import_module", lambda n: pytest.fail(n))
    monkeypatch.setattr(indexer_gather, "import_module", lambda n: pytest.fail(n))

    k = _FakeVar((2, 128), "bfloat16")
    cache = _FakeVar((2, 4, 132), "uint8")
    slots = _FakeVar((2,), "int64")
    slots.values = np.array([0, 3], dtype=np.int64)
    assert indexer_cache.write(k, cache, slots, 128, "ue8m0") is None
    assert calls == [("qcache_idx", (k, cache, slots), {"quant_block_size": 128, "scale_mode": "ue8m0", "inplace": True})]

    calls.clear()
    dst_k = _FakeVar((6, 128), "uint8")
    dst_s = _FakeVar((6, 4), "uint8")
    bt = _FakeVar((2, 2), "int32")
    bt.values = np.array([[0, 1], [1, 0]], dtype=np.int32)
    cu = _FakeVar((3,), "int32")
    cu.values = np.array([0, 2, 4], dtype=np.int32)
    assert indexer_gather.gather(cache, dst_k, dst_s, bt, cu) is None
    assert calls == [("gather_idx", (cache, bt, cu), {"num_tokens": 4, "quant_block_size": 128})]
    assert dst_k.slice_copied == [(slice(None, 4, None), "keys_g")]
    assert dst_s.slice_copied == [(slice(None, 4, None), "scales_g")]


def test_grouped_block_metadata_delegates_to_core_nn(monkeypatch):
    calls = []
    synced = []
    fake_nn = SimpleNamespace(
        paged_block_metadata=lambda *a, **kw: calls.append((a, kw))
    )
    monkeypatch.setattr(grouped_block_metadata.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(grouped_block_metadata.jt, "flags", SimpleNamespace(no_grad=1, auto_graph_replay=0), raising=False)
    monkeypatch.setattr(grouped_block_metadata.jt, "core", SimpleNamespace(graph_capture_active=lambda: False), raising=False)
    monkeypatch.setattr(grouped_block_metadata.jt, "code", lambda *a, **kw: pytest.fail("unexpected local jt.code"), raising=False)
    monkeypatch.setattr(grouped_block_metadata.jt, "sync", lambda outs, a, b: synced.append((outs, a, b)), raising=False)
    monkeypatch.setattr(grouped_block_metadata.torch, "compiler", SimpleNamespace(is_compiling=lambda: False), raising=False)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    src0, src1 = _FakeVar((8, 4), "int32"), _FakeVar((8, 4), "int32")
    dst0, dst1 = _FakeVar((4, 4), "int32"), _FakeVar((4, 4), "int32")
    slots = _FakeVar((2, 8), "int64")
    num_blocks = _FakeVar((2, 8), "int32")
    table = SimpleNamespace(
        num_kv_cache_groups=2,
        _slot_mapping_enabled=[1, 0],
        num_blocks=SimpleNamespace(gpu=num_blocks),
        block_tables=[SimpleNamespace(gpu=src0), SimpleNamespace(gpu=src1)],
        input_block_tables=[dst0, dst1],
        slot_mappings=slots,
        kernel_block_sizes=[16, 32],
    )
    indices = _FakeVar((4,), "int32")
    starts = _FakeVar((5,), "int32")
    positions = _FakeVar((8,), "int64")

    assert grouped_block_metadata.submit_grouped_metadata(table, indices, starts, positions, -1, True) is True
    assert len(calls) == 1
    assert calls[0][0] == (indices, starts, positions, [src0, src1], num_blocks, [16, 32])
    assert calls[0][1] == {
        "dst_block_tables": [dst0, dst1],
        "out_slot_mappings": slots,
        "slot_enabled": [True, False],
        "reuse_rows": True,
        "pad_value": -1,
    }
    assert synced == [([dst0, dst1, slots], False, False)]


def test_flash_attn_paged_lse_delegates_to_core_and_preserves_out_identity(monkeypatch):
    calls = []
    lse_ret = _FakeVar((8, 135), "float32")
    distinct_out_wrapper = _FakeVar((135, 8, 128), "bfloat16")

    def fake_core_lse(*a, **kw):
        calls.append((a, kw))
        return (distinct_out_wrapper, lse_ret) if kw["return_lse"] else distinct_out_wrapper

    monkeypatch.setattr(jt, "nn", SimpleNamespace(paged_attention_lse=fake_core_lse), raising=False)
    monkeypatch.setattr(
        jt, "capability",
        SimpleNamespace(accelerator=lambda name: SimpleNamespace(enabled=True, evidence={"build_backend": "cuda"})),
        raising=False,
    )
    monkeypatch.setattr(flash_attn_paged, "_upstream", lambda: (lambda **kw: pytest.fail("uncapped")))
    monkeypatch.setattr(flash_attn_paged, "_validate_lse_metadata", lambda *a: None)
    monkeypatch.setattr(flash_attn_paged, "_lse_kernel", lambda: pytest.fail("fallback _lse_kernel must not run"))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    q = _FakeVar((135, 8, 128), "bfloat16")
    k = _FakeVar((2048, 16, 2, 128), "bfloat16")
    v = _FakeVar((2048, 16, 2, 128), "bfloat16")
    cu_q = _FakeVar((4,), "int32")
    seq_k = _FakeVar((3,), "int32")
    table = _FakeVar((3, 83), "int32")
    out = _FakeVar((135, 8, 128), "bfloat16")

    res_out, res_lse = flash_attn_paged.attention(
        q, k, v, cu_q, None, 129, 1328, None, True, (-1, -1), None, 50, out, table,
        seqused_k=seq_k, return_softmax_lse=True,
    )
    assert res_out is out
    assert res_lse is lse_ret
    assert calls[0][1]["softcap"] == 50.0
    assert calls[0][1]["layout"] == "nhd"
    assert calls[0][1]["check_bounds"] is False
    assert calls[0][1]["out"] is out

    # When out is None, returns Core's output directly
    res_alloc = flash_attn_paged.attention(
        q, k, v, cu_q, None, 129, 1328, 0.125, False, (-1, -1), None, 50, None, table,
        seqused_k=seq_k, return_softmax_lse=False,
    )
    assert res_alloc is distinct_out_wrapper

    # Non-finite scale preserves local _lse_kernel dispatch instead of early ValueError
    nf_calls = []
    monkeypatch.setattr(flash_attn_paged, "_lse_kernel", lambda: lambda **kw: nf_calls.append(kw))
    monkeypatch.setattr(jt, "sync_all", lambda *a: None, raising=False)
    for bad_scale in (float("inf"), float("-inf"), float("nan")):
        res_nf = flash_attn_paged.attention(
            q, k, v, cu_q, None, 129, 1328, bad_scale, True, (-1, -1), None, 50, out, table,
            seqused_k=seq_k, return_softmax_lse=False,
        )
        assert res_nf is out
    assert len(nf_calls) == 3

    # Opt-out via JITTOR_VLLM_USE_CORE_OPS=0 falls back cleanly to _lse_kernel
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    fb_calls = []
    monkeypatch.setattr(flash_attn_paged, "_lse_kernel", lambda: lambda **kw: fb_calls.append(kw))
    monkeypatch.setattr(jt, "sync_all", lambda *a: None, raising=False)
    res_fb = flash_attn_paged.attention(
        q, k, v, cu_q, None, 129, 1328, 0.125, True, (-1, -1), None, 50, out, table,
        seqused_k=seq_k, return_softmax_lse=False,
    )
    assert res_fb is out
    assert len(fb_calls) == 1 and fb_calls[0]["out"] is out

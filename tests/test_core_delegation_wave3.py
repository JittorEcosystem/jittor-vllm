"""Host contract tests for Wave 3 Jittor Core operator delegation and shared guards."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from jittor_vllm import (
    _guards,
    aten_ops,
    attention_merge,
    layers,
    moe_ops,
    moe_permute,
    packed_clamp,
    qwen35_norm,
    swiglu_oai,
    triton_attn,
)


def _contiguous_strides(shape):
    strides = []
    acc = 1
    for d in reversed(shape):
        strides.append(acc)
        acc *= max(int(d), 1)
    strides.reverse()
    return tuple(strides)


class _FakeTensor:
    """CUDA tensor stub with shared backing buffer, strides, and storage offset."""

    def __init__(self, shape, dtype="bfloat16", ptr=0x10000, device="cuda:0",
                 elem_size=2, data=None, base=None, strides=None,
                 storage_offset=0, backing=None):
        self.shape = tuple(int(d) for d in shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._base_ptr = int(ptr)
        self._storage_offset = int(storage_offset)
        self.device = device
        self.is_cuda = True
        self._elem_size = int(elem_size)
        self._base = base
        self._strides = tuple(int(s) for s in strides) if strides is not None else _contiguous_strides(self.shape)
        if backing is not None:
            self._backing = backing
        else:
            if data is not None:
                arr = np.asarray(data)
                flat_dt = arr.dtype
            else:
                flat_dt = np.int32 if "int" in str(dtype) else np.float32
            span = self._storage_offset + 1
            for dim, st in zip(self.shape, self._strides):
                if dim > 1 and st > 0:
                    span += (dim - 1) * st
            size = max(span, self._storage_offset + self.numel())
            self._backing = np.zeros((size,), dtype=flat_dt)
            if data is not None:
                self._write_view(np.asarray(data))
        self.copied_from = []
        self.filled_with = []

    def _flat_indices(self):
        if self.numel() == 0:
            return np.empty(self.shape, dtype=np.int64)
        idx = np.full(self.shape, self._storage_offset, dtype=np.int64)
        for axis, (dim, st) in enumerate(zip(self.shape, self._strides)):
            grid_shape = [1] * self.ndim
            grid_shape[axis] = dim
            idx = idx + np.arange(dim, dtype=np.int64).reshape(grid_shape) * st
        return idx

    def _read_view(self):
        if self.numel() == 0:
            return np.empty(self.shape, dtype=self._backing.dtype)
        return self._backing[self._flat_indices()]

    def _write_view(self, arr):
        if self.numel() == 0:
            return
        src = np.broadcast_to(np.asarray(arr), self.shape)
        self._backing[self._flat_indices()] = src

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self):
        return self._elem_size

    def data_ptr(self):
        return self._base_ptr + self._storage_offset * self._elem_size

    def storage_offset(self):
        return self._storage_offset

    def is_contiguous(self):
        if self.numel() == 0:
            return True
        expected = 1
        for d, st in zip(reversed(self.shape), reversed(self._strides)):
            if d != 1 and st != expected:
                return False
            expected *= d
        return True

    def stride(self, dim=None):
        return self._strides[dim] if dim is not None else self._strides

    def clone(self):
        return _FakeTensor(
            self.shape, self.dtype, self.data_ptr() + 0x1000, self.device,
            self._elem_size, data=self._read_view().copy(),
        )

    def copy_(self, src):
        self.copied_from.append(src)
        if isinstance(src, _FakeTensor):
            self._write_view(src._read_view())
        else:
            self._write_view(np.asarray(src))
        return self

    def fill_(self, value):
        self.filled_with.append(value)
        self._write_view(np.full(self.shape, value, dtype=self._backing.dtype))
        return self

    def __getitem__(self, slc):
        if not isinstance(slc, slice) or self.ndim != 1:
            raise NotImplementedError("Only 1-D slice views are needed by this stub")
        start, stop, step = slc.indices(self.shape[0])
        length = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)
        return _FakeTensor(
            (length,), self.dtype, self._base_ptr, self.device, self._elem_size,
            base=self, strides=(self._strides[0] * step,),
            storage_offset=self._storage_offset + start * self._strides[0],
            backing=self._backing,
        )

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._read_view()

    def __lt__(self, other):
        return _FakeMask(self._read_view() < other)

    def __ge__(self, other):
        return _FakeMask(self._read_view() >= other)


class _FakeMask:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=bool)

    def __or__(self, other):
        return _FakeMask(self._arr | other._arr)

    def any(self):
        return self

    def item(self):
        return bool(self._arr.any())


def _fake_jt(**nn_ops):
    cap = SimpleNamespace(enabled=True, evidence={"build_backend": "cuda"})
    sync_calls = []
    code_calls = []

    def _code(*args, **kwargs):
        code_calls.append((args, kwargs))
        return ("legacy_code", args, kwargs)

    fake = SimpleNamespace(
        Var=_FakeTensor,
        flags=SimpleNamespace(use_cuda=1, keep_graph=0),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        int32="int32",
        nn=SimpleNamespace(**nn_ops),
        capability=SimpleNamespace(accelerator=lambda name: cap),
        sync_all=lambda sync=False: sync_calls.append(sync),
        sync=lambda vars_, device_sync=False, weak_sync=False: sync_calls.append((vars_, device_sync, weak_sync)),
        code=_code,
        empty=lambda shape, dtype="bfloat16": _FakeTensor(shape, dtype),
    )
    fake._sync_calls = sync_calls
    fake._code_calls = code_calls
    return fake


def test_shared_guard_helpers(monkeypatch):
    assert _guards.is_float_dtype("float32") is True
    assert _guards.is_float_dtype("torch.bfloat16") is True
    assert _guards.is_float_dtype("int32") is False

    fake = _fake_jt(demo_op=lambda x, layout="auto": x, not_callable=123)
    assert _guards.jittor_float_dtype("torch.bfloat16", fake) == "bfloat16"
    assert _guards.jittor_float_dtype("float16", fake) == "float16"
    assert _guards.jittor_float_dtype("float32", fake) == "float32"

    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    assert _guards.core_ops_enabled() is True
    assert _guards.core_nn_op("demo_op", fake) is fake.nn.demo_op
    assert _guards.core_nn_op("not_callable", fake) is None
    assert _guards.core_nn_op("missing", fake) is None
    assert _guards.core_op_accepts(fake.nn.demo_op, "layout") is True
    assert _guards.core_op_accepts(fake.nn.demo_op, "absent") is False
    assert _guards.core_op_accepts(None, "layout") is False

    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    assert _guards.core_ops_enabled() is False
    assert _guards.core_nn_op("demo_op", fake) is None

    class _SubTensor(_FakeTensor):
        @staticmethod
        def custom_query(obj):
            return obj.shape

    class _BareVar(_FakeTensor):
        pass

    fake_torch = SimpleNamespace(Tensor=_SubTensor)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert _guards.compat_tensor_cls(fake) is _SubTensor
    assert _guards.tensor_method_call(_BareVar((2, 3)), "custom_query", fake) == (2, 3)
    assert _guards.tensor_method_call(object(), "custom_query", fake, default=-1) == -1


def test_qwen35_norm_delegates_with_fp32_residual_and_falls_back(monkeypatch):
    calls = []

    def fake_rms(x, weight, eps=1e-6, *, round_before_weight=True, weight_offset=0.0):
        calls.append(("rms", x, weight, eps, round_before_weight, weight_offset))
        return "core_rms"

    def fake_fused(x, residual, weight, eps=1e-6, *, round_before_weight=True,
                   fp32_residual=False, weight_offset=0.0):
        calls.append(("fused", x, residual, weight, eps, round_before_weight,
                      fp32_residual, weight_offset))
        return ("core_norm", "core_res")

    fake = _fake_jt(rms_norm=fake_rms, fused_add_rms_norm=fake_fused)
    monkeypatch.setattr(qwen35_norm, "jt", fake)
    x = _FakeTensor((4, 2560))
    w = _FakeTensor((2560,))
    r = _FakeTensor((4, 2560), ptr=0x20000)

    assert qwen35_norm.fused_norm(x, w, 1e-6) == "core_rms"
    assert qwen35_norm.fused_norm(x, w, 1e-6, residual=r) == ("core_norm", "core_res")
    assert calls == [
        ("rms", x, w, 1e-6, False, 1.0),
        ("fused", x, r, w, 1e-6, False, True, 1.0),
    ]
    assert fake._code_calls == []

    # Missing fp32_residual parameter falls back to jt.code rather than rounding early
    no_fp32_res = _fake_jt(
        fused_add_rms_norm=lambda x, residual, weight, eps=1e-6, *, weight_offset=0.0: "bad"
    )
    monkeypatch.setattr(qwen35_norm, "jt", no_fp32_res)
    res_fallback = qwen35_norm.fused_norm(x, w, 1e-6, residual=r)
    assert res_fallback[0] == "legacy_code"
    assert len(no_fp32_res._code_calls) == 1

    # Kill-switch and legacy Core without weight_offset fall back to jt.code
    monkeypatch.setattr(qwen35_norm, "jt", fake)
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    res = qwen35_norm.fused_norm(x, w, 1e-6)
    assert res[0] == "legacy_code"
    assert len(fake._code_calls) == 1

    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    old_fake = _fake_jt(rms_norm=lambda x, weight, eps=1e-6: "old")
    monkeypatch.setattr(qwen35_norm, "jt", old_fake)
    assert qwen35_norm.fused_norm(x, w, 1e-6)[0] == "legacy_code"


def test_layers_qkv_delegation_honors_vec_qkv_override_and_preserves_qk_path(monkeypatch):
    calls = []

    def fake_qk(*args, **kwargs):
        raise AssertionError("_qk_norm_rope must preserve local FP32-through-rotation kernel")

    def fake_qkv(qkv, qw, kw, pos, cache, hd, qh, kvh, rd=None, is_neox=True,
                 eps=1e-6, *, round_before_weight=False):
        calls.append(("qkv", hd, qh, kvh, rd, is_neox, eps, round_before_weight))
        return ("core_q", "core_k", "core_v")

    fake = _fake_jt(qk_rms_norm_rotary=fake_qk, qkv_split_qk_rms_norm_rotary=fake_qkv)
    monkeypatch.setattr(layers, "jt", fake)
    monkeypatch.setattr(layers, "_native_cuda_active", lambda jt_mod: True)

    pos = _FakeTensor((2,), dtype="int64", elem_size=8)
    q = _FakeTensor((2, 256))
    k = _FakeTensor((2, 128))
    qw = _FakeTensor((128,))
    kw = _FakeTensor((128,))
    cache = _FakeTensor((16, 128))
    qkv = _FakeTensor((2, (2 + 2 * 1) * 128))

    # _qkv_norm_rope delegates by default
    monkeypatch.delenv("JITTOR_VLLM_VEC_QKV", raising=False)
    assert layers._qkv_norm_rope(qkv, qw, kw, pos, cache, 128, 2, 1, 128, True, 1e-6) == ("core_q", "core_k", "core_v")
    assert calls == [("qkv", 128, 2, 1, 128, True, 1e-6, False)]
    assert fake._code_calls == []

    # Explicit JITTOR_VLLM_VEC_QKV=0 bypasses Core and runs local scalar kernel
    monkeypatch.setenv("JITTOR_VLLM_VEC_QKV", "0")
    out_scalar = layers._qkv_norm_rope(qkv, qw, kw, pos, cache, 128, 2, 1, 128, True, 1e-6)
    assert out_scalar[0] == "legacy_code"
    assert len(fake._code_calls) == 1

    # _qk_norm_rope keeps its exact FP32-through-rotation local kernel
    r0, r1 = layers._qk_norm_rope(pos, q, k, qw, kw, cache, 128, 128, True, 1e-6)
    assert r0[0] == "legacy_code" and r1[0] == "legacy_code"
    assert len(fake._code_calls) == 3


def test_activation_and_merge_strided_copy_and_overlap_guard(monkeypatch):
    calls = []
    fake = _fake_jt(
        silu_and_mul_with_clamp=lambda x, limit, alpha=1.0, beta=0.0: (
            calls.append(("clamp", limit, alpha, beta)) or _FakeTensor((2, 4), data=np.ones((2, 4)))
        ),
        swiglu_oai=lambda x, alpha=1.702, limit=7.0: (
            calls.append(("oai", alpha, limit)) or _FakeTensor((2, 4), data=np.full((2, 4), 2.0))
        ),
        merge_attn_states=lambda po, pl, so, sl, *, return_lse=False, prefill_tokens_with_context=None: (
            calls.append(("merge", return_lse, prefill_tokens_with_context))
            or (
                (_FakeTensor((2, 3, 4), data=np.arange(24, dtype=np.float32).reshape(2, 3, 4)),
                 _FakeTensor((3, 2), dtype="float32", elem_size=4, data=np.arange(6, dtype=np.float32).reshape(3, 2) + 10.0))
                if return_lse
                else _FakeTensor((2, 3, 4), data=np.full((2, 3, 4), 5.0))
            )
        ),
    )
    for mod in (packed_clamp, swiglu_oai, attention_merge):
        monkeypatch.setattr(mod, "jt", fake)

    inp = _FakeTensor((2, 8), ptr=0x10000)
    out = _FakeTensor((2, 4), ptr=0x20000)
    packed_clamp.silu_and_mul_with_clamp(out, inp, 7.0, alpha=1.5, beta=0.5)
    assert np.all(out.numpy() == 1.0)

    swiglu_oai.swigluoai_and_mul(out, inp, alpha=1.702, limit=7.0)
    assert np.all(out.numpy() == 2.0)

    # Padded strided output (stride=(18, 6, 1) with 2 sentinel slots per head)
    # and transposed output_lse (stride=(1, 3) with offset=4 and sentinels)
    out_backing = np.full((64,), -999.0, dtype=np.float32)
    mo = _FakeTensor((2, 3, 4), ptr=0x50000, strides=(18, 6, 1), storage_offset=3, backing=out_backing)
    lse_backing = np.full((32,), -777.0, dtype=np.float32)
    ml = _FakeTensor((3, 2), dtype="float32", elem_size=4, ptr=0x80000,
                     strides=(1, 3), storage_offset=4, backing=lse_backing)
    po = _FakeTensor((2, 3, 4), ptr=0x30000, strides=(18, 6, 1))
    so = _FakeTensor((2, 3, 4), ptr=0x40000, strides=(18, 6, 1))
    pl = _FakeTensor((3, 2), dtype="float32", elem_size=4, ptr=0x60000)
    sl = _FakeTensor((3, 2), dtype="float32", elem_size=4, ptr=0x70000)

    attention_merge.merge_attn_states(mo, ml, po, pl, so, sl, prefill_tokens_with_context=1)
    np.testing.assert_array_equal(mo.numpy(), np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    np.testing.assert_array_equal(ml.numpy(), np.arange(6, dtype=np.float32).reshape(3, 2) + 10.0)
    # Sentinels before offset, in inter-head padding, and after span remain untouched
    assert out_backing[0] == -999.0 and out_backing[2] == -999.0
    assert out_backing[3 + 4] == -999.0 and out_backing[3 + 5] == -999.0
    assert out_backing[3 + 18 + 12 + 4] == -999.0
    assert lse_backing[0] == -777.0 and lse_backing[3] == -777.0 and lse_backing[10] == -777.0

    # Overlapping output and output_lse must be refused BEFORE calling core_fn
    calls_before = len(calls)
    ml_overlap = _FakeTensor((3, 2), dtype="float32", elem_size=4,
                             ptr=mo.data_ptr() + 8, strides=(1, 3))
    with pytest.raises(ValueError, match="must not overlap"):
        attention_merge.merge_attn_states(mo, ml_overlap, po, pl, so, sl)
    assert len(calls) == calls_before

    attention_merge.merge_attn_states(mo, None, po, pl, so, sl)
    assert np.all(mo.numpy() == 5.0)
    assert out_backing[3 + 4] == -999.0
    assert fake._sync_calls == []
    assert calls == [
        ("clamp", 7.0, 1.5, 0.5),
        ("oai", 1.702, 7.0),
        ("merge", True, 1),
        ("merge", False, None),
    ]


def test_moe_ops_and_unpermute_delegation(monkeypatch):
    calls = []

    def fake_shuffle(src, d2s):
        calls.append(("shuffle", src.shape, d2s.shape))
        return _FakeTensor((2, 8), data=np.full((2, 8), 9.0))

    def fake_align(topk_ids, num_experts, block_size, *, expert_map=None):
        calls.append(("align", num_experts, block_size, expert_map is not None))
        return (
            _FakeTensor((4,), dtype="int32", elem_size=4, data=np.array([0, 1, 2, 2], dtype=np.int32)),
            _FakeTensor((1,), dtype="int32", elem_size=4, data=np.array([0], dtype=np.int32)),
            _FakeTensor((1,), dtype="int32", elem_size=4, data=np.array([4], dtype=np.int32)),
        )

    def fake_sum(inp, *, topk_ids=None, expert_map=None):
        calls.append(("sum", topk_ids is not None, expert_map is not None))
        return _FakeTensor((2, 8), data=np.full((2, 8), 6.0))

    def fake_unpermute(perm, weights, inv):
        calls.append(("unpermute", perm.shape, weights.shape, inv.shape))
        return _FakeTensor((2, 8), data=np.full((2, 8), 7.0))

    fake = _fake_jt(
        moe_shuffle_rows=fake_shuffle,
        moe_align_block_size=fake_align,
        moe_sum=fake_sum,
        moe_unpermute=fake_unpermute,
    )
    monkeypatch.setattr(moe_ops, "jt", fake)
    monkeypatch.setattr(moe_permute, "jt", fake)

    src = _FakeTensor((3, 8), ptr=0x10000)
    d2s = _FakeTensor((2,), dtype="int32", elem_size=4, ptr=0x20000)
    dst = _FakeTensor((2, 8), ptr=0x30000)
    moe_ops.shuffle_rows(src, d2s, dst)
    assert np.all(dst.numpy() == 9.0)

    # Shared-backing slice test: align writes in place with tail n=2 / -1 and keeps sentinels intact
    s_backing = np.full((12,), 88, dtype=np.int32)
    e_backing = np.full((6,), 88, dtype=np.int32)
    topk_ids = _FakeTensor((1, 2), dtype="int32", elem_size=4, ptr=0x40000)
    s_buf = _FakeTensor((8,), dtype="int32", elem_size=4, ptr=0x50000, storage_offset=2, backing=s_backing)
    e_buf = _FakeTensor((2,), dtype="int32", elem_size=4, ptr=0x60000, storage_offset=2, backing=e_backing)
    n_buf = _FakeTensor((1,), dtype="int32", elem_size=4, ptr=0x70000)
    moe_ops.moe_align_block_size(topk_ids, 2, 4, s_buf, e_buf, n_buf, None)
    np.testing.assert_array_equal(s_buf.numpy(), np.array([0, 1, 2, 2, 2, 2, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(e_buf.numpy(), np.array([0, -1], dtype=np.int32))
    np.testing.assert_array_equal(n_buf.numpy(), np.array([4], dtype=np.int32))
    assert s_backing[0] == 88 and s_backing[1] == 88 and s_backing[10] == 88 and s_backing[11] == 88
    assert e_backing[0] == 88 and e_backing[1] == 88 and e_backing[4] == 88 and e_backing[5] == 88

    m_in = _FakeTensor((2, 2, 8), ptr=0x80000)
    m_out = _FakeTensor((2, 8), ptr=0x90000)
    emap = _FakeTensor((4,), dtype="int32", elem_size=4, ptr=0xa0000)
    tids = _FakeTensor((2, 2), dtype="int32", elem_size=4, ptr=0xb0000)
    moe_ops.moe_sum(m_in, m_out, topk_ids=None, expert_map=emap)
    moe_ops.moe_sum(m_in, m_out, topk_ids=tids, expert_map=emap)
    assert np.all(m_out.numpy() == 6.0)

    perm = _FakeTensor((4, 8), ptr=0xc0000)
    weights = _FakeTensor((2, 2), dtype="float32", elem_size=4, ptr=0xd0000)
    inv = _FakeTensor((4,), dtype="int32", elem_size=4, ptr=0xe0000, data=np.array([0, 1, 2, 3], dtype=np.int32))
    hid = _FakeTensor((2, 8), ptr=0xf0000)
    moe_permute.unpermute(perm, weights, inv, None, 2, hid)
    assert np.all(hid.numpy() == 7.0)
    assert fake._sync_calls == []
    assert calls == [
        ("shuffle", (3, 8), (2,)),
        ("align", 2, 4, False),
        ("sum", False, False),
        ("sum", True, True),
        ("unpermute", (4, 8), (2, 2), (4,)),
    ]


def test_triton_attn_4d_paged_kv_delegation_precision_and_env_guards(monkeypatch):
    calls = []

    def fake_rc(k, v, cache, slots, slots_arg=None, layout="auto"):
        calls.append(("rc", layout, k.shape, cache.shape))
        return cache

    def fake_pa(q, cache, cu, sl, bt, scale=None, causal=True, layout="auto"):
        calls.append(("pa", layout, scale, causal, q.shape, q.dtype))
        return "core_prefill"

    def fake_upd(q, k, v, cache, bt, sl, sm, scale=None, layout="auto", num_segments=8):
        calls.append(("upd", layout, scale, num_segments, q.shape))
        return "core_upd"

    fake = _fake_jt(
        reshape_and_cache=fake_rc,
        paged_attention=fake_pa,
        paged_attention_with_kv_update=fake_upd,
    )
    monkeypatch.setattr(triton_attn, "jt", fake)
    monkeypatch.setattr(triton_attn, "_native_cuda_ready", lambda: True)
    monkeypatch.setattr(triton_attn, "_kv_cache_physical", lambda kv, allow_mirrored=True: (kv, False))
    monkeypatch.setattr(triton_attn, "_CAPTURED_SIDE_EFFECTS", None)
    monkeypatch.setattr(triton_attn, "_CAPTURED_SCATTER_TOKENS", None)
    for var in ("JITTOR_VLLM_ATTN_KEY_WARPS", "JITTOR_VLLM_GQA_DECODE_VEC", "JITTOR_VLLM_ATTN_WARP_TAIL"):
        monkeypatch.delenv(var, raising=False)

    q = _FakeTensor((2, 8, 64))
    k = _FakeTensor((2, 2, 64))
    v = _FakeTensor((2, 2, 64))
    cache = _FakeTensor((4, 2, 16, 128))
    slots = _FakeTensor((2,), dtype="int64", elem_size=8)
    bt = _FakeTensor((2, 4), dtype="int32", elem_size=4)
    sl = _FakeTensor((2,), dtype="int32", elem_size=4)
    cu = _FakeTensor((3,), dtype="int32", elem_size=4)

    assert triton_attn._scatter_kv_cuda_safe(k, v, cache, slots) is True
    assert triton_attn._prefill_attention(q, cache, bt, sl, cu, 0.125) == "core_prefill"
    assert triton_attn._attn_update_inplace(q, k, v, cache, bt, sl, slots, 0.125, is_bshd=False) == "core_upd"
    assert calls == [
        ("rc", "bhsd", (2, 2, 64), (4, 2, 16, 128)),
        ("pa", "bhsd", 0.125, True, (2, 8, 64), "bfloat16"),
        ("upd", "bhsd", 0.125, 8, (2, 8, 64)),
    ]
    assert fake._code_calls == []

    # BF16 head_dim=128 prefill MUST stay on local BF16 tiled kernel (not Core FP32-prob kernel)
    q128_bf16 = _FakeTensor((2, 8, 128), dtype="bfloat16")
    c128_bf16 = _FakeTensor((4, 2, 16, 256), dtype="bfloat16")
    out_bf16 = triton_attn._prefill_attention(q128_bf16, c128_bf16, bt, sl, cu, 0.088)
    assert isinstance(out_bf16, _FakeTensor) and len(fake._code_calls) == 1
    assert "prefill_bf16_tiled" in fake._code_calls[-1][1]["cuda_src"]

    # FP16 head_dim=128 prefill delegates cleanly to Core PR 5
    q128_fp16 = _FakeTensor((2, 8, 128), dtype="float16")
    c128_fp16 = _FakeTensor((4, 2, 16, 256), dtype="float16")
    assert triton_attn._prefill_attention(q128_fp16, c128_fp16, bt, sl, cu, 0.088) == "core_prefill"

    # Invalid JITTOR_VLLM_ATTN_KEY_WARPS still raises ValueError even when Core op exists
    monkeypatch.setenv("JITTOR_VLLM_ATTN_KEY_WARPS", "3")
    with pytest.raises(ValueError, match="JITTOR_VLLM_ATTN_KEY_WARPS"):
        triton_attn._attn_update_inplace(q, k, v, cache, bt, sl, slots, 0.125, is_bshd=False)

    # Explicit local-kernel overrides bypass Core delegation
    for env_key, env_val in (
        ("JITTOR_VLLM_ATTN_KEY_WARPS", "4"),
        ("JITTOR_VLLM_GQA_DECODE_VEC", "0"),
        ("JITTOR_VLLM_ATTN_WARP_TAIL", "0"),
    ):
        for var in ("JITTOR_VLLM_ATTN_KEY_WARPS", "JITTOR_VLLM_GQA_DECODE_VEC", "JITTOR_VLLM_ATTN_WARP_TAIL"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv(env_key, env_val)
        before = len(fake._code_calls)
        res = triton_attn._attn_update_inplace(q, k, v, cache, bt, sl, slots, 0.125, is_bshd=False)
        assert isinstance(res, _FakeTensor) and len(fake._code_calls) == before + 1

    # Under graph capture (keep_graph == 2) or without `layout` parameter, falls back to jt.code
    fake.flags.keep_graph = 2
    before = len(fake._code_calls)
    assert triton_attn._scatter_kv_cuda_safe(k, v, cache, slots) is True
    assert len(fake._code_calls) == before + 1

    fake.flags.keep_graph = 0
    old_fake = _fake_jt(
        reshape_and_cache=lambda k, v, cache, slots: cache,
        paged_attention=lambda q, cache, cu, sl, bt, scale=None: "old_5d_only",
    )
    monkeypatch.setattr(triton_attn, "jt", old_fake)
    assert triton_attn._scatter_kv_cuda_safe(k, v, cache, slots) is True
    assert len(old_fake._code_calls) == 1
    out_pre = triton_attn._prefill_attention(q, cache, bt, sl, cu, 0.125)
    assert isinstance(out_pre, _FakeTensor) and len(old_fake._code_calls) == 2


def test_aten_ops_distinguishes_pinned_dynamic_proxy_from_core_schema():
    defined = []
    impled = []

    class _Lib:
        def __init__(self, ns, kind):
            assert (ns, kind) == ("aten", "FRAGMENT")

        def define(self, schema):
            defined.append(schema)

        def impl(self, name, fn):
            impled.append((name, fn))

    # Pinned 855ffe5-style dynamic proxy: synthesizes any aten.<name>.<overload>,
    # whose __call__(self, *args, **kwargs) raises TypeError on keyword `self=`.
    class _PinnedOverloadProxy:
        def __call__(self, *args, **kwargs):
            return args[0].reshape(args[1])

    class _PinnedPacketProxy:
        def __getattr__(self, overload):
            return _PinnedOverloadProxy()

        def __call__(self, *args, **kwargs):
            return self.__getattr__("default")(*args, **kwargs)

    class _PinnedAtenNamespace:
        def __getattr__(self, name):
            return _PinnedPacketProxy()

    torch_pinned = SimpleNamespace(
        library=SimpleNamespace(Library=_Lib),
        ops=SimpleNamespace(aten=_PinnedAtenNamespace()),
    )
    names_pinned = aten_ops.register(torch_pinned)
    assert names_pinned == (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "reshape.default",
        "reshape",
    )

    # Core PR 3-style dynamic proxy: accepts keyword `self=` and raises ATen schema RuntimeError
    class _CoreOverloadProxy:
        def __call__(_proxy, *args, **kwargs):
            raise RuntimeError(
                "aten::reshape() Expected a value of type 'Tensor' for argument 'self' "
                "but instead found type 'NoneType'."
            )

    class _CorePacketProxy:
        def __getattr__(self, overload):
            return _CoreOverloadProxy()

        def __call__(_proxy, *args, **kwargs):
            return _proxy.__getattr__("default")(*args, **kwargs)

    class _CoreAtenNamespace:
        def __getattr__(self, name):
            return _CorePacketProxy()

    torch_core_pr3 = SimpleNamespace(
        library=SimpleNamespace(Library=_Lib),
        ops=SimpleNamespace(aten=_CoreAtenNamespace()),
    )
    names_core = aten_ops.register(torch_core_pr3)
    assert names_core == (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
    )

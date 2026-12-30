"""Tests for Wave 13 Core delegation paths and pinned-Jittor compatibility fallbacks."""

import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

import jittor as jt
from jittor_vllm import custom_ops, lora_moe_ops, moe_permute, triton_attn


class _NumpyVar(jt.Var):
    """Lightweight jt.Var test double backed by a NumPy array."""

    _next_ptr = 8388608

    def __init__(
        self,
        data,
        dtype=None,
        device="cuda:0",
        *,
        contiguous=True,
        requires_grad=False,
        ptr=None,
        forbid_shape=False,
    ):
        arr = np.asarray(data)
        if dtype is not None:
            dt_str = str(dtype).replace("torch.", "")
            np_dt = {"float32": np.float32, "float16": np.float16, "bfloat16": np.float32,
                     "int32": np.int32, "int64": np.int64, "bool": np.bool_,
                     "int8": np.int8, "float64": np.float64}[dt_str]
            arr = arr.astype(np_dt, copy=True)
            self.dtype = dt_str
        else:
            arr = arr.copy()
            self.dtype = str(arr.dtype)
        self._arr = arr
        self._shape = tuple(arr.shape)
        self.ndim = len(self._shape)
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        self._contiguous = contiguous
        self.requires_grad = requires_grad
        self._forbid_shape = forbid_shape
        self.copies = []
        if ptr is None:
            self.ptr = _NumpyVar._next_ptr
            _NumpyVar._next_ptr += max(65536, arr.size * 8 + 4096)
        else:
            self.ptr = ptr

    @property
    def shape(self):
        if self._forbid_shape:
            raise AssertionError("shape must not be read when Core op is unavailable")
        return self._shape

    @shape.setter
    def shape(self, value):
        self._shape = tuple(value)
        self.ndim = len(self._shape)

    def is_contiguous(self):
        return self._contiguous

    def _storage_is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self.ptr

    def numel(self):
        if self._forbid_shape:
            raise AssertionError("numel must not be read when Core op is unavailable")
        n = 1
        for d in self._shape:
            n *= int(d)
        return n

    def element_size(self):
        return {"float64": 8, "int64": 8, "float32": 4, "int32": 4,
                "float16": 2, "bfloat16": 2, "int8": 1, "bool": 1}[self.dtype]

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _NumpyVar(self._arr.reshape(shape), self.dtype, self.device, ptr=self.ptr)

    def unsqueeze(self, dim):
        return _NumpyVar(np.expand_dims(self._arr, dim), self.dtype, self.device)

    def copy_(self, other):
        arr = other._arr if isinstance(other, _NumpyVar) else np.asarray(other)
        assert arr.shape == self._arr.shape, f"copy_ shape mismatch {arr.shape} vs {self._arr.shape}"
        self._arr[...] = arr
        self.copies.append(arr.copy())
        return self

    def item(self):
        return self._arr.item()

    def any(self, dim=None):
        if dim is None:
            return _NumpyVar(np.array(bool(self._arr.any())), "bool", self.device)
        return _NumpyVar(self._arr.any(axis=dim), "bool", self.device)

    def all(self):
        return _NumpyVar(np.array(bool(self._arr.all())), "bool", self.device)

    def __getitem__(self, item):
        idx = item._arr if isinstance(item, _NumpyVar) else item
        return _NumpyVar(self._arr[idx], self.dtype, self.device)

    def __lt__(self, other):
        rhs = other._arr if isinstance(other, _NumpyVar) else other
        return _NumpyVar(self._arr < rhs, "bool", self.device)

    def __ge__(self, other):
        rhs = other._arr if isinstance(other, _NumpyVar) else other
        return _NumpyVar(self._arr >= rhs, "bool", self.device)

    def __eq__(self, other):
        rhs = other._arr if isinstance(other, _NumpyVar) else other
        return _NumpyVar(self._arr == rhs, "bool", self.device)

    def __ne__(self, other):
        rhs = other._arr if isinstance(other, _NumpyVar) else other
        return _NumpyVar(self._arr != rhs, "bool", self.device)

    def __or__(self, other):
        rhs = other._arr if isinstance(other, _NumpyVar) else other
        return _NumpyVar(self._arr | rhs, "bool", self.device)

    def __and__(self, other):
        rhs = other._arr if isinstance(other, _NumpyVar) else other
        return _NumpyVar(self._arr & rhs, "bool", self.device)


def _fake_torch():
    def arange(n, dtype="int32", device="cuda:0"):
        return _NumpyVar(np.arange(n, dtype=np.int32), dtype, device)

    def full(shape, fill_value, dtype="int32", device="cuda:0"):
        return _NumpyVar(np.full(shape, fill_value, dtype=np.int32), dtype, device)

    def cat(tensors, dim=0):
        return _NumpyVar(
            np.concatenate([t._arr for t in tensors], axis=dim),
            tensors[0].dtype,
            tensors[0].device,
        )

    def where(cond, a, b):
        return _NumpyVar(
            np.where(cond._arr, a._arr, b._arr),
            a.dtype,
            a.device,
        )

    return SimpleNamespace(
        int32="int32",
        arange=arange,
        full=full,
        cat=cat,
        where=where,
    )


# ---------------------------------------------------------------------------
# 1. moe_permute._permute -> jt.nn.moe_permute (Core PR 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_scratch", [False, True])
def test_moe_permute_delegates_to_core_and_populates_outputs(monkeypatch, with_scratch):
    tokens, width, topk, experts = 3, 8, 2, 4
    x_np = np.arange(tokens * width, dtype=np.float32).reshape(tokens, width)
    routes_np = np.array([[2, 0], [1, 2], [0, 3]], dtype=np.int32)
    canon_np = np.arange(tokens * topk, dtype=np.int32).reshape(tokens, topk)

    x = _NumpyVar(x_np, "bfloat16")
    topk_ids = _NumpyVar(routes_np, "int32")
    tok_exp = _NumpyVar(canon_np, "int32")
    perm_out = _NumpyVar(np.full((tokens * topk, width), -1.0, dtype=np.float32), "bfloat16")
    offsets_out = _NumpyVar(np.full((experts + 1,), -1, dtype=np.int64), "int64")
    inv_out = _NumpyVar(np.full((tokens, topk), -1, dtype=np.int32), "int32")
    order_out = _NumpyVar(np.full((tokens * topk,), -1, dtype=np.int32), "int32")

    calls = []

    def fake_core_permute(inp, ids, n_exp, *, stable=True):
        calls.append((inp, ids, n_exp, stable))
        flat = ids._arr.reshape(-1)
        order = np.argsort(flat, kind="stable").astype(np.int32)
        inv = np.argsort(order).astype(np.int32).reshape(tokens, topk)
        offs = np.searchsorted(flat[order], np.arange(n_exp + 1)).astype(np.int64)
        px = inp._arr[order // topk]
        return (
            _NumpyVar(px, "bfloat16"),
            _NumpyVar(offs, "int64"),
            _NumpyVar(inv, "int32"),
            _NumpyVar(order, "int32"),
        )

    monkeypatch.setattr(moe_permute, "supported", lambda: True)
    monkeypatch.setattr(moe_permute, "core_nn_op", lambda name, mod: fake_core_permute if name == "moe_permute" else None)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setattr(moe_permute, "import_module", lambda name: pytest.fail(f"unexpected fallback import {name}"))

    if with_scratch:
        ws = _NumpyVar(np.full((16,), 7, dtype=np.int8), "int8")
        exp_id = _NumpyVar(np.full((tokens, topk), 77, dtype=np.int32), "int32")
        row_id = _NumpyVar(np.full((tokens, topk), 77, dtype=np.int32), "int32")
        for_sort = _NumpyVar(np.full((tokens, topk), 77, dtype=np.int32), "int32")
        res = moe_permute.permute_with_scratch(
            x, topk_ids, tok_exp, None, experts, experts, topk,
            perm_out, offsets_out, inv_out, order_out,
            ws, exp_id, row_id, for_sort,
        )
    else:
        res = moe_permute.permute(
            x, topk_ids, tok_exp, None, experts, experts, topk,
            perm_out, offsets_out, inv_out, order_out,
        )
    assert res is None
    assert len(calls) == 1 and calls[0] == (x, topk_ids, experts, True)

    exp_order = np.argsort(routes_np.reshape(-1), kind="stable").astype(np.int32)
    exp_sorted = routes_np.reshape(-1)[exp_order]
    exp_inv = np.argsort(exp_order).astype(np.int32).reshape(tokens, topk)
    exp_offsets = np.searchsorted(exp_sorted, np.arange(experts + 1)).astype(np.int64)
    np.testing.assert_array_equal(perm_out._arr, x_np[exp_order // topk])
    np.testing.assert_array_equal(offsets_out._arr, exp_offsets)
    np.testing.assert_array_equal(inv_out._arr, exp_inv)
    np.testing.assert_array_equal(order_out._arr, exp_order)
    if with_scratch:
        np.testing.assert_array_equal(exp_id._arr, exp_sorted.reshape(tokens, topk))
        np.testing.assert_array_equal(row_id._arr, exp_order.reshape(tokens, topk))
        np.testing.assert_array_equal(ws._arr, np.full((16,), 7, dtype=np.int8))
        np.testing.assert_array_equal(for_sort._arr, np.full((tokens, topk), 77, dtype=np.int32))


def test_moe_permute_skips_core_when_disabled_or_requires_grad(monkeypatch):
    tokens, width, topk, experts = 2, 8, 2, 4
    x = _NumpyVar(np.ones((tokens, width), dtype=np.float32), "bfloat16", requires_grad=True)
    topk_ids = _NumpyVar(np.array([[0, 1], [2, 3]], dtype=np.int32), "int32")
    tok_exp = _NumpyVar(np.arange(tokens * topk, dtype=np.int32).reshape(tokens, topk), "int32")
    perm_out = _NumpyVar(np.zeros((tokens * topk, width), dtype=np.float32), "bfloat16")
    offsets_out = _NumpyVar(np.zeros((experts + 1,), dtype=np.int64), "int64")
    inv_out = _NumpyVar(np.zeros((tokens, topk), dtype=np.int32), "int32")
    order_out = _NumpyVar(np.zeros((tokens * topk,), dtype=np.int32), "int32")

    torch_stub = _fake_torch()
    fallback_hit = []
    torch_stub.sort = lambda *a, **kw: fallback_hit.append("sort") or (_NumpyVar([0, 1, 2, 3], "int32"), _NumpyVar([0, 1, 2, 3], "int32"))

    def refuse_core(*a, **kw):
        raise AssertionError("core moe_permute must not run when input requires_grad")

    monkeypatch.setattr(moe_permute, "supported", lambda: True)
    monkeypatch.setattr(moe_permute, "core_nn_op", lambda name, mod: refuse_core if name == "moe_permute" else None)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    # Fail at fallback torch.sort call check (after verifying core was bypassed)
    torch_stub.sort = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("reached_fallback"))
    with pytest.raises(RuntimeError, match="reached_fallback"):
        moe_permute.permute(
            x, topk_ids, tok_exp, None, experts, experts, topk,
            perm_out, offsets_out, inv_out, order_out,
        )


# ---------------------------------------------------------------------------
# 2. lora_moe_ops.moe_lora_align_block_size -> jt.nn.moe_grouped_align_block_size (Core PR 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extra_pad", [0, 4])
@pytest.mark.parametrize("zero_tokens", [False, True])
def test_lora_moe_align_delegates_and_preserves_inactive_slots(monkeypatch, extra_pad, zero_tokens):
    rows, topk, experts, block, slots = (0 if zero_tokens else 3), 2, 4, 4, 3
    routes_np = np.zeros((0, topk), dtype=np.int32) if zero_tokens else np.array([[0, 2], [2, 1], [3, -1]], dtype=np.int32)
    lora_map_np = np.zeros((0,), dtype=np.int32) if zero_tokens else np.array([0, 2, 0], dtype=np.int32)
    # Slot 0: enabled=1 and in active[:slots+1] -> ACTIVE
    # Slot 1: enabled=0 and in active[:slots+1] -> INACTIVE (must stay -93)
    # Slot 2: enabled=1 and NOT in active[:slots+1] (only at trailing index slots+1) -> INACTIVE (must stay -93)
    enabled_np = np.array([1, 0, 1, 1], dtype=np.int32)
    active_np = np.array([-1, 0, 1, -1, 2], dtype=np.int32)

    n = rows * topk
    minimum = min(n + experts * (block - 1), n * block)
    capacity = minimum + extra_pad
    blocks = (capacity + block - 1) // block

    topk_ids = _NumpyVar(routes_np, "int32")
    token_lora = _NumpyVar(lora_map_np, "int32")
    sorted_out = _NumpyVar(np.full((slots * capacity,), -93, dtype=np.int32), "int32")
    experts_out = _NumpyVar(np.full((slots * blocks,), -93, dtype=np.int32), "int32")
    totals_out = _NumpyVar(np.full((slots,), -93, dtype=np.int32), "int32")
    enabled = _NumpyVar(enabled_np, "int32")
    lora_ids = _NumpyVar(active_np, "int32")

    calls = []

    def fake_core_grouped(routes, gids, num_e, blk, num_g, *, enabled_groups=None, active_groups=None, expert_map=None):
        calls.append((routes, gids, num_e, blk, num_g, enabled_groups._arr.copy(), active_groups._arr.copy(), expert_map))
        if n == 0:
            return (
                _NumpyVar(np.empty((num_g, 0), dtype=np.int32), "int32"),
                _NumpyVar(np.empty((num_g, 0), dtype=np.int32), "int32"),
                _NumpyVar(np.zeros((num_g,), dtype=np.int32), "int32"),
            )
        min_blk = (minimum + blk - 1) // blk
        s_arr = np.full((num_g, minimum), n, dtype=np.int32)
        e_arr = np.full((num_g, min_blk), -1, dtype=np.int32)
        t_arr = np.zeros((num_g,), dtype=np.int32)
        act_set = set(active_groups._arr.tolist())
        flat = routes._arr.reshape(-1)
        for g in range(num_g):
            if enabled_groups._arr[g] == 0 or g not in act_set:
                continue
            off = 0
            for e in range(num_e):
                ids = [i for i in range(n) if gids._arr[i // topk] == g and flat[i] == e]
                if not ids:
                    continue
                pad = ((len(ids) + blk - 1) // blk) * blk
                s_arr[g, off:off + len(ids)] = ids
                e_arr[g, off // blk:(off + pad) // blk] = e
                off += pad
            t_arr[g] = off
        return _NumpyVar(s_arr, "int32"), _NumpyVar(e_arr, "int32"), _NumpyVar(t_arr, "int32")

    torch_stub = _fake_torch()
    monkeypatch.setattr(lora_moe_ops, "_native_cuda", lambda: True)
    monkeypatch.setattr(lora_moe_ops, "core_nn_op", lambda name, mod: fake_core_grouped if name == "moe_grouped_align_block_size" else None)
    monkeypatch.setattr(lora_moe_ops, "import_module", lambda name: torch_stub if name == "torch" else pytest.fail(f"unexpected fallback {name}"))
    monkeypatch.setattr(lora_moe_ops.jt, "sync_all", lambda *a: pytest.fail("Core path must not call jt.sync_all"), raising=False)

    res = lora_moe_ops.moe_lora_align_block_size(
        topk_ids, token_lora, experts, block, slots, capacity, blocks,
        sorted_out, experts_out, totals_out, enabled, lora_ids, None,
    )
    assert res is None
    assert len(calls) == 1
    assert calls[0][5].tolist() == [1, 0, 1]
    assert calls[0][6].tolist() == [-1, 0, 1, -1]

    s2d = sorted_out._arr.reshape(slots, capacity)
    e2d = experts_out._arr.reshape(slots, blocks)
    # Inactive slots 1 and 2 must remain untouched (-93)
    np.testing.assert_array_equal(s2d[1], np.full((capacity,), -93, dtype=np.int32))
    np.testing.assert_array_equal(s2d[2], np.full((capacity,), -93, dtype=np.int32))
    np.testing.assert_array_equal(e2d[1], np.full((blocks,), -93, dtype=np.int32))
    np.testing.assert_array_equal(e2d[2], np.full((blocks,), -93, dtype=np.int32))
    assert totals_out._arr[1] == -93 and totals_out._arr[2] == -93

    # Active slot 0 must match exact grouped alignment (with padding = n / -1)
    if zero_tokens:
        np.testing.assert_array_equal(s2d[0], np.full((capacity,), 0, dtype=np.int32))
        np.testing.assert_array_equal(e2d[0], np.full((blocks,), -1, dtype=np.int32))
        assert totals_out._arr[0] == 0
    else:
        assert totals_out._arr[0] == 12
        assert s2d[0, 0] == 0 and s2d[0, 4] == 1 and s2d[0, 8] == 4
        assert e2d[0, :3].tolist() == [0, 2, 3]
        assert np.all(s2d[0, 12:] == n)
        assert np.all(e2d[0, 3:] == -1)


def test_lora_moe_align_int64_falls_back_to_cuda_kernel(monkeypatch):
    topk_ids = _NumpyVar(np.array([[0, 2**32]], dtype=np.int64), "int64")
    token_lora = _NumpyVar(np.array([0], dtype=np.int32), "int32")
    sorted_out = _NumpyVar(np.zeros((8,), dtype=np.int32), "int32")
    experts_out = _NumpyVar(np.zeros((2,), dtype=np.int32), "int32")
    totals_out = _NumpyVar(np.zeros((1,), dtype=np.int32), "int32")
    enabled = _NumpyVar(np.array([1], dtype=np.int32), "int32")
    lora_ids = _NumpyVar(np.array([0, -1], dtype=np.int32), "int32")

    calls = []
    monkeypatch.setattr(lora_moe_ops, "_native_cuda", lambda: True)
    monkeypatch.setattr(lora_moe_ops, "core_nn_op", lambda name, mod: (lambda *a, **kw: pytest.fail("int64 must keep C++ int32-truncation fallback")))
    monkeypatch.setattr(lora_moe_ops.jt, "sync_all", lambda *a: calls.append(("sync", a)), raising=False)
    monkeypatch.setattr(lora_moe_ops, "import_module", lambda name: SimpleNamespace(launch=lambda *a: calls.append((name, a))))

    assert lora_moe_ops.moe_lora_align_block_size(
        topk_ids, token_lora, 4, 4, 1, 8, 2,
        sorted_out, experts_out, totals_out, enabled, lora_ids, None,
    ) is None
    assert calls[0] == ("sync", (True,))
    assert calls[1][0] == "jittor_vllm.cuda_lora_moe_alignment"


# ---------------------------------------------------------------------------
# 3. Guard regressions: custom_ops RMSNorm & triton_attn decode keep legacy paths
# ---------------------------------------------------------------------------


def test_custom_ops_rms_norm_and_fused_add_keep_legacy_paths(monkeypatch):
    monkeypatch.setattr(custom_ops.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(custom_ops, "_rms_norm_cuda_supported", lambda *a: False)
    monkeypatch.setattr(custom_ops, "_unweighted_fused_add_cuda_supported", lambda *a: True)

    x = _NumpyVar(np.ones((2, 8), dtype=np.float32), "float32")
    residual = _NumpyVar(np.full((2, 8), 2.0, dtype=np.float32), "float32")
    out = _NumpyVar(np.zeros((2, 8), dtype=np.float32), "float32")

    from jittor_vllm import buffers as buf_mod
    monkeypatch.setattr(buf_mod, "_acl_active", lambda mod: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(ones=lambda n, **kw: _NumpyVar(np.ones((n,), dtype=np.float32), "float32")))

    rms_calls = []
    fused_calls = []
    monkeypatch.setattr(
        custom_ops.jt, "nn",
        SimpleNamespace(
            rms_norm=lambda xv, wv, eps: rms_calls.append((xv, wv, eps)) or _NumpyVar(np.full((2, 8), 3.0, dtype=np.float32), "float32"),
            fused_add_rms_norm=lambda xv, rv, wv, eps: fused_calls.append((xv, rv, wv, eps)) or (
                _NumpyVar(np.full((2, 8), 4.0, dtype=np.float32), "float32"),
                _NumpyVar(np.full((2, 8), 5.0, dtype=np.float32), "float32"),
            ),
            rms_norm_exact=lambda *a, **kw: pytest.fail("custom_ops must keep legacy RMSNorm reduction"),
        ),
        raising=False,
    )

    assert custom_ops._rms_norm(out, x, None, 1e-6) is None
    assert len(rms_calls) == 1
    assert custom_ops._fused_add_rms_norm(x, residual, None, 1e-6) is None
    assert len(fused_calls) == 1


def test_decode_attention_fused_keeps_inline_kernel(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_FUSED_ATTN", raising=False)
    monkeypatch.setattr(triton_attn, "_native_cuda_ready", lambda: True)

    q = _NumpyVar(np.ones((2, 4, 16), dtype=np.float32), "float32")
    cache = _NumpyVar(np.ones((3, 2, 8, 32), dtype=np.float32), "float32")
    seq_lens = _NumpyVar(np.array([2, 1], dtype=np.int32), "int32")
    block_table = _NumpyVar(np.array([[0, 1], [1, 2]], dtype=np.int32), "int32")

    inline_calls = []
    monkeypatch.setattr(triton_attn, "core_nn_op", lambda name, mod: pytest.fail("decode_attention_fused must keep inline post-scale kernel"))
    monkeypatch.setattr(triton_attn.jt, "float16", "float16", raising=False)
    monkeypatch.setattr(triton_attn.jt, "bfloat16", "bfloat16", raising=False)
    monkeypatch.setattr(triton_attn.jt, "float32", "float32", raising=False)
    monkeypatch.setattr(triton_attn.jt, "code", lambda *a, **kw: inline_calls.append((a, kw)) or "inline_out", raising=False)

    assert triton_attn._decode_attention_fused(q, cache, seq_lens, block_table, 2.0) == "inline_out"
    assert len(inline_calls) == 1

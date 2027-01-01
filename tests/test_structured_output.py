"""Storage, lifetime, and Ascend ACL bitmask contracts for vLLM XGrammar."""
import gc
import sys
import types
import weakref

import numpy as np
import pytest

from jittor_vllm import structured_output as so
from jittor_vllm.structured_output import (
    _CPUGrammarBitmask,
    patch_v2_structured_outputs_worker,
    patch_xgrammar_apply,
    patch_xgrammar_backend,
)


class _FakeDevice:
    def __init__(self, spec="cuda:0"):
        self._spec = str(spec)
        self.type = self._spec.split(":", 1)[0]

    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and self._spec == other._spec

    def __str__(self):
        return self._spec


class _FakeTensor:
    """Minimal NumPy-backed tensor enforcing no RightShift and no Var-index slices."""

    def __init__(self, array, device="cuda:0"):
        self.arr = np.asarray(array).copy()
        self.device = device if isinstance(device, _FakeDevice) else _FakeDevice(device)
        self.dtype = self.arr.dtype
        self.shape = self.arr.shape

    def to(self, device):
        return _FakeTensor(self.arr, device)

    def detach(self):
        return self

    def cpu(self):
        return _FakeTensor(self.arr, "cpu")

    def numpy(self):
        return self.arr.copy()

    def tolist(self):
        return self.arr.tolist()

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.arr, axis=dim), self.device)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeTensor(self.arr.reshape(shape), self.device)

    def __and__(self, other):
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(np.bitwise_and(self.arr, rhs), self.device)

    def __rshift__(self, other):
        raise AssertionError("RightShift must not be used on Ascend ACL bitmask path")

    def __ne__(self, other):
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr != rhs, self.device)

    @staticmethod
    def _reject_var_slice(key):
        if isinstance(key, tuple):
            has_slice = any(isinstance(k, slice) for k in key)
            has_seq = any(isinstance(k, (_FakeTensor, np.ndarray, list)) for k in key)
            if has_slice and has_seq:
                raise NotImplementedError("ACL getitem does not support Var slice indices")

    def __getitem__(self, key):
        self._reject_var_slice(key)
        return _FakeTensor(self.arr[key], self.device)

    def __setitem__(self, key, value):
        self._reject_var_slice(key)
        rhs = value.arr if isinstance(value, _FakeTensor) else value
        self.arr[key] = rhs


def _fake_torch_module():
    def from_numpy(arr):
        return _FakeTensor(arr, "cpu")

    def tensor(val, dtype=None, device="cpu"):
        return _FakeTensor(np.asarray(val, dtype=dtype), device)

    def cat(tensors, dim=0):
        dev = tensors[0].device
        return _FakeTensor(np.concatenate([t.arr for t in tensors], axis=dim), dev)

    def where(cond, a, b):
        return _FakeTensor(np.where(cond.arr, a.arr, b.arr), a.device)

    return types.SimpleNamespace(
        int32=np.dtype(np.int32),
        from_numpy=from_numpy,
        tensor=tensor,
        cat=cat,
        where=where,
    )


def _reference_mask(logits_np, bitmask_np, vocab_size=None, indices=None, mask_trailing=False):
    out = logits_np.copy()
    full_v = out.shape[-1]
    masked_width = bitmask_np.shape[-1] * 32
    apply_v = min(full_v, masked_width) if vocab_size is None else vocab_size
    unpacked_v = min(apply_v, masked_width)
    bits = np.unpackbits(
        bitmask_np.view(np.uint8), bitorder="little", axis=-1
    )[..., :unpacked_v].astype(np.bool_)
    if indices is None:
        out[..., :unpacked_v] = np.where(bits, out[..., :unpacked_v], -np.inf)
        if mask_trailing and unpacked_v < full_v:
            out[..., unpacked_v:] = -np.inf
        return out
    for idx in indices:
        r_l = idx + out.shape[0] if idx < 0 else idx
        r_b = idx + bitmask_np.shape[0] if idx < 0 else idx
        out[r_l, ..., :unpacked_v] = np.where(
            bits[r_b], out[r_l, ..., :unpacked_v], -np.inf
        )
        if mask_trailing and unpacked_v < full_v:
            out[r_l, ..., unpacked_v:] = -np.inf
    return out


def test_allocated_rows_keep_writable_numpy_alias_and_independent_owner(monkeypatch):
    class Backend:
        vocab_size = 33

    calls = []

    def shape(rows, vocab):
        calls.append((rows, vocab))
        return rows, 2

    monkeypatch.setitem(sys.modules, 'xgrammar', types.SimpleNamespace(get_bitmask_shape=shape))
    module = types.SimpleNamespace(XgrammarBackend=Backend)
    assert patch_xgrammar_backend(module)
    assert not patch_xgrammar_backend(module)
    mask = Backend().allocate_token_bitmask(3)
    assert calls == [(3, 33)]
    assert mask.dtype == np.int32 and mask.shape == (3, 2)
    assert mask.flags.c_contiguous and mask.flags.writeable
    assert mask.base.flags.owndata
    alias = mask.numpy()
    assert np.shares_memory(mask, alias)
    mask[1:].fill_(np.array(7, dtype=np.int32))
    np.testing.assert_array_equal(alias, [[-1, -1], [7, 7], [7, 7]])
    alias[2, 1] = 19
    assert mask[2, 1] == 19
    second = Backend().allocate_token_bitmask(3)
    assert not np.shares_memory(mask, second)
    np.testing.assert_array_equal(second, np.full((3, 2), -1, np.int32))


def test_dlpack_consumer_pins_owner_until_final_release():
    mask = np.full((2, 2), -1, np.int32).view(_CPUGrammarBitmask)
    owner = mask.base
    owner_ref = weakref.ref(owner)
    pointer = mask.__array_interface__['data'][0]
    consumer = np.from_dlpack(mask)
    assert consumer.__array_interface__['data'][0] == pointer
    mask[1, 0] = 123
    assert consumer[1, 0] == 123
    del owner, mask
    gc.collect()
    assert owner_ref() is not None
    np.testing.assert_array_equal(consumer, [[-1, -1], [123, -1]])
    del consumer
    gc.collect()
    assert owner_ref() is None


def test_xgrammar_acl_patch_delegates_when_non_acl_or_cpu(monkeypatch):
    calls = []

    def orig(logits, bitmask, *, vocab_size=None, indices=None, backend="auto"):
        calls.append((logits.device.type, backend, vocab_size, indices))

    mod = types.SimpleNamespace(apply_token_bitmask_inplace=orig)
    assert patch_xgrammar_apply(mod)
    assert not patch_xgrammar_apply(mod)

    # Non-ACL CUDA delegates verbatim
    monkeypatch.setattr(so, "_acl_active", lambda: False)
    lg = _FakeTensor(np.ones((2, 64), dtype=np.float32), "cuda:0")
    bm = _FakeTensor(np.full((2, 2), -1, dtype=np.int32), "cuda:0")
    mod.apply_token_bitmask_inplace(lg, bm)
    assert calls == [("cuda", "auto", None, None)]

    # ACL active + CPU tensor delegates verbatim
    monkeypatch.setattr(so, "_acl_active", lambda: True)
    lg_cpu = _FakeTensor(np.ones((2, 64), dtype=np.float32), "cpu")
    bm_cpu = _FakeTensor(np.full((2, 2), -1, dtype=np.int32), "cpu")
    mod.apply_token_bitmask_inplace(lg_cpu, bm_cpu)
    assert calls[-1] == ("cpu", "auto", None, None)

    # Explicit cpu backend delegates verbatim
    mod.apply_token_bitmask_inplace(lg, bm, backend="cpu")
    assert calls[-1] == ("cuda", "cpu", None, None)


def test_xgrammar_acl_bitmask_full_subset_reordered_and_edge_cases(monkeypatch):
    monkeypatch.setattr(so, "_acl_active", lambda: True)
    monkeypatch.setattr(so, "_BIT_VALUES_CACHE", {})
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())

    def orig(*args, **kwargs):
        raise AssertionError("upstream kernel must not run on ACL device path")

    mod = types.SimpleNamespace(apply_token_bitmask_inplace=orig)
    assert patch_xgrammar_apply(mod)

    rng = np.random.default_rng(19)
    mask_np = rng.integers(-2**31, 2**31 - 1, size=(4, 4), dtype=np.int32)
    logits_np = rng.standard_normal((4, 100)).astype(np.float32)

    # 1) Full batch, non-multiple-of-32 vocab (100 < 128)
    lg = _FakeTensor(logits_np, "cuda:0")
    bm = _FakeTensor(mask_np, "cuda:0")
    mod.apply_token_bitmask_inplace(lg, bm)
    np.testing.assert_array_equal(lg.arr, _reference_mask(logits_np, mask_np))

    # 2) Reordered subset indices as device Tensor (matching vLLM V1 utils.py)
    lg2 = _FakeTensor(logits_np, "cuda:0")
    idx_tensor = _FakeTensor(np.array([3, 1], dtype=np.int32), "cuda:0")
    mod.apply_token_bitmask_inplace(lg2, bm, indices=idx_tensor)
    np.testing.assert_array_equal(lg2.arr, _reference_mask(logits_np, mask_np, indices=[3, 1]))

    # 3) Explicit smaller vocab_size + negative index
    lg3 = _FakeTensor(logits_np, "cuda:0")
    mod.apply_token_bitmask_inplace(lg3, bm, vocab_size=45, indices=[-1])
    np.testing.assert_array_equal(
        lg3.arr, _reference_mask(logits_np, mask_np, vocab_size=45, indices=[-1])
    )

    # 4) Empty indices is a no-op
    lg4 = _FakeTensor(logits_np, "cuda:0")
    mod.apply_token_bitmask_inplace(lg4, bm, indices=[])
    np.testing.assert_array_equal(lg4.arr, logits_np)

    # 5) Trailing logits beyond bitmask width emit warning and stay unmasked
    short_mask = mask_np[:, :2].copy()  # covers 64 of 100 tokens
    lg5 = _FakeTensor(logits_np, "cuda:0")
    with pytest.warns(UserWarning, match="bitmask covers only 64 tokens"):
        mod.apply_token_bitmask_inplace(lg5, _FakeTensor(short_mask, "cuda:0"))
    np.testing.assert_array_equal(lg5.arr, _reference_mask(logits_np, short_mask))

    # 6) 1D and 3D inputs work when indices=None; indices on 1D raises IndexError
    lg_1d = _FakeTensor(logits_np[0], "cuda:0")
    bm_1d = _FakeTensor(mask_np[0], "cuda:0")
    mod.apply_token_bitmask_inplace(lg_1d, bm_1d)
    np.testing.assert_array_equal(lg_1d.arr, _reference_mask(logits_np[0], mask_np[0]))

    lg_3d_np = logits_np.reshape(2, 2, 100)
    bm_3d_np = mask_np.reshape(2, 2, 4)
    lg_3d = _FakeTensor(lg_3d_np, "cuda:0")
    mod.apply_token_bitmask_inplace(lg_3d, _FakeTensor(bm_3d_np, "cuda:0"))
    np.testing.assert_array_equal(lg_3d.arr, _reference_mask(lg_3d_np, bm_3d_np))

    with pytest.raises(IndexError, match="at least 2D"):
        mod.apply_token_bitmask_inplace(lg_1d, bm_1d, indices=[0])

    # 7) Validation errors match upstream contracts
    with pytest.raises(ValueError, match="same device"):
        mod.apply_token_bitmask_inplace(lg, _FakeTensor(mask_np, "cpu"))
    with pytest.raises(ValueError, match="Unknown backend"):
        mod.apply_token_bitmask_inplace(lg, bm, backend="bogus")
    with pytest.raises(ValueError, match="dtype int32"):
        mod.apply_token_bitmask_inplace(lg, _FakeTensor(mask_np.astype(np.int64), "cuda:0"))
    with pytest.raises(ValueError, match="exceeds bitmask capacity"):
        mod.apply_token_bitmask_inplace(lg5, _FakeTensor(short_mask, "cuda:0"), vocab_size=90)


def test_acl_structured_output_patches_rollback_cleanly():
    from jittor.compat.transaction import InstallTransaction

    def orig_apply(logits, bitmask, *, vocab_size=None, indices=None, backend="auto"):
        return "orig"

    class Worker:
        def apply_grammar_bitmask(self, logits, input_batch, grammar_req_ids, grammar_bitmask):
            return "orig_worker"

    orig_worker_fn = Worker.apply_grammar_bitmask
    xg_mod = types.SimpleNamespace(apply_token_bitmask_inplace=orig_apply)
    v2_mod = types.SimpleNamespace(
        StructuredOutputsWorker=Worker,
        _build_grammar_mapping=lambda *a, **k: [],
    )
    tx = InstallTransaction("rollback-test")
    tx.acquire()
    try:
        assert patch_xgrammar_apply(xg_mod)
        assert not patch_xgrammar_apply(xg_mod)
        assert patch_v2_structured_outputs_worker(v2_mod)
        assert xg_mod.apply_token_bitmask_inplace is not orig_apply
        assert Worker.apply_grammar_bitmask is not orig_worker_fn
        so._BIT_VALUES_CACHE[("sentinel",)] = object()
        tx.rollback()
    finally:
        tx.release()
    assert xg_mod.apply_token_bitmask_inplace is orig_apply
    assert not hasattr(xg_mod, "_jittor_acl_bitmask_patched")
    assert Worker.apply_grammar_bitmask is orig_worker_fn
    assert not hasattr(Worker, "_jittor_acl_bitmask")
    assert not so._BIT_VALUES_CACHE


def test_xgrammar_package_reexport_rolls_back_after_post_arm_import():
    """Simulate importing xgrammar after arming: matcher patches first, then package re-exports it."""
    from jittor.compat.transaction import InstallTransaction

    def orig_apply(logits, bitmask, *, vocab_size=None, indices=None, backend="auto"):
        return "orig"

    matcher_mod = types.SimpleNamespace(apply_token_bitmask_inplace=orig_apply)
    tx = InstallTransaction("post-arm-import-test")
    tx.acquire()
    try:
        # 1) Submodule xgrammar.matcher loads and gets patched first.
        assert patch_xgrammar_apply(matcher_mod)
        assert getattr(matcher_mod.apply_token_bitmask_inplace, "_jittor_acl_bitmask", False)
        # 2) Top-level xgrammar executes `from .matcher import apply_token_bitmask_inplace`,
        #    binding the already-patched wrapper before the package hook fires.
        pkg_mod = types.SimpleNamespace(
            matcher=matcher_mod,
            apply_token_bitmask_inplace=matcher_mod.apply_token_bitmask_inplace,
        )
        # 3) Package hook must still record the slot against orig_apply for rollback.
        assert patch_xgrammar_apply(pkg_mod)
        assert not patch_xgrammar_apply(pkg_mod)
        assert pkg_mod.apply_token_bitmask_inplace is matcher_mod.apply_token_bitmask_inplace
        tx.rollback()
    finally:
        tx.release()

    assert matcher_mod.apply_token_bitmask_inplace is orig_apply
    assert pkg_mod.apply_token_bitmask_inplace is orig_apply
    assert not hasattr(matcher_mod, "_jittor_acl_bitmask_patched")
    assert not hasattr(pkg_mod, "_jittor_acl_bitmask_patched")

    # Re-patching after clean rollback works identically.
    tx2 = InstallTransaction("post-arm-reinstall-test")
    tx2.acquire()
    try:
        assert patch_xgrammar_apply(matcher_mod)
        assert patch_xgrammar_apply(pkg_mod)
        tx2.rollback()
    finally:
        tx2.release()
    assert matcher_mod.apply_token_bitmask_inplace is orig_apply
    assert pkg_mod.apply_token_bitmask_inplace is orig_apply


def test_v2_structured_outputs_worker_acl_matches_triton_semantics(monkeypatch):
    monkeypatch.setattr(so, "_acl_active", lambda: True)
    monkeypatch.setattr(so, "_BIT_VALUES_CACHE", {})
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())

    def build_mapping(req_ids, grammar_req_ids, cu_np, draft_np, bonus, stride):
        mapping = []
        pos_map = {rid: i for i, rid in enumerate(req_ids)}
        for gid in grammar_req_ids:
            ri = pos_map[gid]
            n = int(cu_np[ri + 1] - cu_np[ri]) if draft_np is None else int(draft_np[ri]) + bonus
            mapping.extend(ri * stride + p for p in range(n))
        return mapping

    orig_calls = []

    class Worker:
        def __init__(self, mask_stride=4, num_bonus_tokens=1):
            self.mask_stride = mask_stride
            self.num_bonus_tokens = num_bonus_tokens

        def apply_grammar_bitmask(self, logits, input_batch, grammar_req_ids, grammar_bitmask):
            orig_calls.append(True)

    mod = types.SimpleNamespace(
        StructuredOutputsWorker=Worker,
        _build_grammar_mapping=build_mapping,
    )
    assert patch_v2_structured_outputs_worker(mod)
    assert not patch_v2_structured_outputs_worker(mod)

    rng = np.random.default_rng(29)
    # 3 requests: r0 has 2 active logits (rows 0,1), r1 unstructured (row 2), r2 adaptive spec
    # scheduled 2 draft + 1 bonus = 3 masks, but device cu_num_logits only kept 1 active logit (row 3)!
    logits_np = rng.standard_normal((4, 70)).astype(np.float32)
    mask_np = rng.integers(-2**31, 2**31 - 1, size=(5, 2), dtype=np.int32)  # 64 bits < 70 vocab -> trailing masked!
    batch = types.SimpleNamespace(
        req_ids=["r0", "r1", "r2"],
        cu_num_logits_np=np.array([0, 2, 3, 4], dtype=np.int32),
        num_draft_tokens_per_req=np.array([1, 0, 2], dtype=np.int32),
        cu_num_logits=_FakeTensor(np.array([0, 2, 3, 4], dtype=np.int32), "cuda:0"),
    )

    worker = Worker(mask_stride=4, num_bonus_tokens=1)
    lg = _FakeTensor(logits_np, "cuda:0")
    worker.apply_grammar_bitmask(lg, batch, ["r0", "r2"], mask_np)
    assert not orig_calls

    expected = logits_np.copy()
    # Active rows: (bm 0 -> lg 0), (bm 1 -> lg 1), (bm 2 -> lg 3); bm 3 & bm 4 inactive!
    for bm_i, lg_i in ((0, 0), (1, 1), (2, 3)):
        bits = np.unpackbits(mask_np[bm_i].view(np.uint8), bitorder="little")[:64].astype(np.bool_)
        expected[lg_i, :64] = np.where(bits, expected[lg_i, :64], -np.inf)
        expected[lg_i, 64:] = -np.inf  # Triton masks trailing tokens beyond bitmask_stride
    np.testing.assert_array_equal(lg.arr, expected)

    # Mismatched grammar_bitmask row count fails closed
    with pytest.raises(ValueError, match="row count"):
        worker.apply_grammar_bitmask(lg, batch, ["r0", "r2"], mask_np[:2])

    # Non-ACL falls back to original Triton worker implementation
    monkeypatch.setattr(so, "_acl_active", lambda: False)
    worker.apply_grammar_bitmask(lg, batch, ["r0"], mask_np)
    assert orig_calls == [True]

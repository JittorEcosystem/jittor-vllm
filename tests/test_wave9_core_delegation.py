"""Tests for Wave 9 Core delegation paths and pinned-Jittor compatibility fallbacks."""

from contextlib import nullcontext
from importlib import import_module
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest

from jittor.compat.transaction import (
    InstallTransaction,
    TransactionConflict,
    runtime_hook,
)

from jittor_vllm import (
    _guards,
    buffers,
    custom_ops,
    dsa_decode_topk,
    dsa_prefill_topk,
    layers,
    moe_ops,
    triton_attn,
    vocab_embedding,
)


def test_register_library_fragment_delegates_to_core_register_fragment():
    calls = []

    class OwnedLibrary:
        _transactional_registry = True

    def fake_register_fragment(ns, ops, *, allow_existing=False, conflict_message=None):
        calls.append((ns, tuple(n for n, _, _ in ops), allow_existing, conflict_message))
        return tuple(n for n, _, _ in ops)

    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(_namespaces={}),
        library=SimpleNamespace(Library=OwnedLibrary, register_fragment=fake_register_fragment),
    )
    fn = lambda x: x
    out = _guards.register_library_fragment(
        fake_torch,
        "_demo",
        (("op_a", "op_a(Tensor x) -> Tensor", fn),),
        conflict_message="conflict",
        owner_message="owner",
    )
    assert out == ("op_a",)
    assert calls == [("_demo", ("op_a",), False, "conflict")]

    class UnownedLibrary:
        _transactional_registry = False

    unowned_torch = SimpleNamespace(
        ops=SimpleNamespace(_namespaces={}),
        library=SimpleNamespace(Library=UnownedLibrary, register_fragment=fake_register_fragment),
    )
    with pytest.raises(RuntimeError, match="owner"):
        _guards.register_library_fragment(
            unowned_torch,
            "_demo",
            (("op_a", "op_a(Tensor x) -> Tensor", fn),),
            conflict_message="conflict",
            owner_message="owner",
        )


    # Verify full 14-operator MoE batch (including tuple return schema) delegates cleanly
    moe_calls = []
    meta_calls = []

    def record_meta(name, dispatch, fn):
        meta_calls.append((name, dispatch, fn))

    def moe_register_fragment(ns, ops, *, allow_existing=False, conflict_message=None):
        moe_calls.append((ns, tuple((n, s) for n, s, _ in ops), allow_existing, conflict_message))
        return tuple(n for n, _, _ in ops)

    moe_torch = SimpleNamespace(
        ops=SimpleNamespace(_namespaces={}),
        library=SimpleNamespace(
            Library=OwnedLibrary, register_fragment=moe_register_fragment, impl=record_meta,
        ),
    )
    registered_moe = moe_ops.register(moe_torch)
    assert meta_calls == [("_moe_C::moe_sum", "Meta", moe_ops._moe_sum_meta)]
    assert len(registered_moe) == 14
    assert "grouped_topk" in registered_moe
    assert any(
        name == "grouped_topk" and schema.endswith("-> (Tensor, Tensor)")
        for name, schema in moe_calls[0][1]
    )


def test_patch_compile_only_triton_warmup_delegates_to_core_registry(monkeypatch):
    registered_tokens = {}
    registered_log = []
    unregistered_log = []

    class JITFunction:
        _jittor_bridge = True

        @staticmethod
        def run(self, *args, **kwargs):
            return "bridge"

    JITFunction.run._jittor_orig = lambda self, *a, **k: "orig"

    class TritonWarmupTensor:
        pass

    class TupleWarmupTensor(tuple):
        pass

    for name in ("triton", "triton.runtime", "triton.runtime.jit"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["triton.runtime.jit"].JITFunction = JITFunction

    _UNSET = object()

    def _reg(cls, *, return_token=False):
        token = None
        if cls not in registered_tokens:
            token = object()
            registered_tokens[cls] = token
            registered_log.append(cls)
        return (cls, token) if return_token else cls

    def _unreg(cls, *, token=_UNSET):
        if token is None or cls not in registered_tokens:
            return False
        if token is not _UNSET and registered_tokens[cls] is not token:
            return False
        unregistered_log.append(cls)
        registered_tokens.pop(cls, None)
        return True

    fake_triton_compat = ModuleType("jittor.compat.triton")
    fake_triton_compat.register_compile_only_descriptor = _reg
    fake_triton_compat.unregister_compile_only_descriptor = _unreg
    monkeypatch.setitem(sys.modules, "jittor.compat.triton", fake_triton_compat)

    module = SimpleNamespace(TritonWarmupTensor=TritonWarmupTensor)
    orig_run = JITFunction.run

    # 1. Normal runtime_hook rollback unregisters what it registered
    for _ in range(2):
        with runtime_hook(("wave9-triton-desc", uuid4().hex)) as hook:
            assert buffers.patch_compile_only_triton_warmup(module) is True
            assert JITFunction.run is orig_run
            assert buffers.patch_compile_only_triton_warmup(module) is False
            hook.rollback()
        assert not hasattr(JITFunction, "_jittor_compile_only_descriptors")
        assert TritonWarmupTensor not in registered_tokens

    assert registered_log == [TritonWarmupTensor, TritonWarmupTensor]
    assert unregistered_log == [TritonWarmupTensor, TritonWarmupTensor]

    # 2. Pre-existing external descriptor (including tuple subclass) survives rollback
    for cls in (TritonWarmupTensor, TupleWarmupTensor):
        _reg(cls)
        registered_log.clear()
        unregistered_log.clear()
        mod_cls = SimpleNamespace(TritonWarmupTensor=cls)
        with runtime_hook(("wave9-triton-preexisting", uuid4().hex)) as hook:
            assert buffers.patch_compile_only_triton_warmup(mod_cls) is True
            hook.rollback()
        assert cls in registered_tokens
        assert registered_log == [] and unregistered_log == []
        _unreg(cls)

    # 3. External unregister + re-register with a new owner token survives hook rollback
    registered_log.clear()
    unregistered_log.clear()
    with runtime_hook(("wave9-triton-reregister", uuid4().hex)) as hook:
        assert buffers.patch_compile_only_triton_warmup(module) is True
        assert _unreg(TritonWarmupTensor) is True
        _reg(TritonWarmupTensor)
        hook.rollback()
    assert TritonWarmupTensor in registered_tokens
    _unreg(TritonWarmupTensor)

    # 4. Caught set_attr failure inside hook leaves Core registry untouched
    with runtime_hook(("wave9-triton-setattr-fail", uuid4().hex)):
        with patch.object(buffers, "set_attr", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                buffers.patch_compile_only_triton_warmup(module)
        assert TritonWarmupTensor not in registered_tokens

    # 5. Plain InstallTransaction rollback also unregisters descriptor cleanly
    tx = InstallTransaction("wave9-plain-tx")
    tx.acquire()
    try:
        assert buffers.patch_compile_only_triton_warmup(module) is True
        assert TritonWarmupTensor in registered_tokens
        tx.rollback()
    finally:
        tx.release()
    assert TritonWarmupTensor not in registered_tokens
    assert not hasattr(JITFunction, "_jittor_compile_only_descriptors")

    # 6. External owner pre-registers then withdraws with its own token:
    #    re-installing must detect the missing Core entry and re-register it.
    _, ext_tok = _reg(TritonWarmupTensor, return_token=True)
    with runtime_hook(("wave9-triton-foreign-withdraw", uuid4().hex)) as hook:
        assert buffers.patch_compile_only_triton_warmup(module) is True
        assert buffers.patch_compile_only_triton_warmup(module) is False
        assert _unreg(TritonWarmupTensor, token=ext_tok) is True
        assert TritonWarmupTensor not in registered_tokens
        assert buffers.patch_compile_only_triton_warmup(module) is True
        assert TritonWarmupTensor in registered_tokens
        hook.rollback()
    assert TritonWarmupTensor not in registered_tokens
    assert not hasattr(JITFunction, "_jittor_compile_only_descriptors")

    # 7. Caught register_desc failure inside a committed hook leaves no stale marker
    #    blocking a later hook from registering the descriptor.
    def _boom_reg(cls, *, return_token=False):
        raise RuntimeError("injected-reg-fail")

    with runtime_hook(("wave9-triton-reg-fail", uuid4().hex)) as hook_fail:
        with patch.object(
            fake_triton_compat,
            "register_compile_only_descriptor",
            _boom_reg,
        ):
            with pytest.raises(RuntimeError, match="injected-reg-fail"):
                buffers.patch_compile_only_triton_warmup(module)
        assert not hasattr(JITFunction, "_jittor_compile_only_descriptors")
        assert TritonWarmupTensor not in registered_tokens
    with runtime_hook(("wave9-triton-reg-retry", uuid4().hex)) as hook_retry:
        assert buffers.patch_compile_only_triton_warmup(module) is True
        assert TritonWarmupTensor in registered_tokens
        hook_retry.rollback()
    hook_fail.rollback()
    assert TritonWarmupTensor not in registered_tokens
    assert not hasattr(JITFunction, "_jittor_compile_only_descriptors")


def test_copy_to_gpu_acl_handles_missing_copy_prefix_async(monkeypatch):
    copied = []

    class FakeSlice:
        def copy_(self, src, non_blocking=False):
            copied.append((src, non_blocking))

    class FakeGpu:
        dtype = "int32"

        def _storage_is_contiguous(self):
            return True

        def __getitem__(self, key):
            return FakeSlice()

    class CpuGpuBuffer:
        def __init__(self):
            self.gpu = FakeGpu()
            self._jittor_numpy_mirror = np.array([1, 2, 3], dtype=np.int32)

        def copy_to_gpu(self, n=None):
            raise AssertionError("original copy_to_gpu should not run under ACL")

    mod = SimpleNamespace(CpuGpuBuffer=CpuGpuBuffer)
    fake_jt = ModuleType("jittor")
    fake_jt.array = lambda arr, dtype=None: ("arr", arr.tolist(), dtype)
    fake_kernels = ModuleType("jittor.kernels")
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)
    monkeypatch.setitem(sys.modules, "jittor.kernels", fake_kernels)
    monkeypatch.setattr(buffers, "_acl_active", lambda _jt: True)

    with runtime_hook(("wave9-acl-copy", uuid4().hex)):
        assert buffers.patch_cpu_gpu_buffer(mod) is True
        buf = CpuGpuBuffer()
        res = buf.copy_to_gpu(2)
        assert isinstance(res, FakeSlice)
        assert copied == [(("arr", [1, 2], "int32"), True)]


def test_capture_acl_prefill_uses_record_delay_kwarg_when_supported(monkeypatch):
    calls = []

    def capture_with_delay(fn, *, record=True, record_delay=1):
        calls.append(("with_delay", record, record_delay))
        return SimpleNamespace(_call_signature=lambda a, k: ("sig", a))

    def capture_legacy(fn, *, record=True):
        calls.append(("legacy", record))
        return SimpleNamespace(_record_delay=1, _call_signature=lambda a, k: ("sig", a))

    obj = object.__new__(triton_attn._ReplayModel)
    object.__setattr__(obj, "_step", lambda *a: None)

    monkeypatch.setattr(triton_attn.jt, "capture_step", capture_with_delay, raising=False)
    replay_new = obj._capture_acl_prefill(None, call_args=(1,))
    assert not hasattr(replay_new, "_record_delay")
    assert replay_new._seen == ("sig", (1,))

    monkeypatch.setattr(triton_attn.jt, "capture_step", capture_legacy, raising=False)
    replay_old = obj._capture_acl_prefill(None, call_args=(2,))
    assert replay_old._record_delay == 0
    assert replay_old._seen == ("sig", (2,))
    assert calls == [("with_delay", True, 0), ("legacy", True)]


def test_resolve_cos_sin_cache_and_rotary_inv_freq_core_delegation(monkeypatch):
    emb_ret = SimpleNamespace(
        cos_sin_cache="attr",
        _match_cos_sin_cache_dtype=lambda t: "returned",
    )
    emb_none = SimpleNamespace(
        cos_sin_cache="attr",
        _match_cos_sin_cache_dtype=lambda t: None,
    )
    assert layers._resolve_cos_sin_cache(emb_ret, None) == "returned"
    assert layers._resolve_cos_sin_cache(emb_none, None) == "attr"

    # When attr="rotary_emb" and _match_cos_sin_cache_dtype swaps parent.rotary_emb,
    # fallback must re-read parent.rotary_emb just like the inline two-step form.
    replacement = SimpleNamespace(cos_sin_cache="swapped_cache")
    parent = SimpleNamespace()

    def _swap_and_return_none(_tensor):
        parent.rotary_emb = replacement
        return None

    parent.rotary_emb = SimpleNamespace(
        cos_sin_cache="old_cache",
        _match_cos_sin_cache_dtype=_swap_and_return_none,
    )
    assert layers._resolve_cos_sin_cache(parent, None, "rotary_emb") == "swapped_cache"

    core_calls = []
    legacy_calls = []

    class RotaryEmbedding:
        dtype = "bfloat16"
        rotary_dim = 128

        def forward_native(self, *args):
            return None

        def _compute_inv_freq(self, base):
            return ("original", base)

    class FakeIndices:
        is_cuda = True

        def __truediv__(self, other):
            return SimpleNamespace(shape=(64,))

    fake_torch = SimpleNamespace(
        float="float32",
        arange=lambda *a, **k: FakeIndices(),
    )
    mod = SimpleNamespace(RotaryEmbedding=RotaryEmbedding, torch=fake_torch)

    monkeypatch.setattr(layers, "HAS_KERNEL_FRONTEND", True)
    monkeypatch.setattr(layers, "_native_cuda_active", lambda _jt: True)
    monkeypatch.setattr(layers.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(layers.jt, "array", lambda vals, dtype=None: ("arr", vals, dtype), raising=False)
    monkeypatch.setattr(layers.jt, "float32", "float32", raising=False)
    monkeypatch.setattr(
        layers.jt,
        "code",
        lambda shape, dt, ins, cuda_src=None: legacy_calls.append((shape, ins[1])) or ("legacy", ins[1]),
        raising=False,
    )
    monkeypatch.setattr(
        layers,
        "core_nn_op",
        lambda name, _jt=None: (
            (lambda dim, base=10000.0: core_calls.append((dim, base)) or ("core", dim, base))
            if name == "rotary_inv_freq"
            else None
        ),
    )

    with runtime_hook(("wave9-inv-freq", uuid4().hex)):
        assert layers.patch_rotary_embedding(mod) is True
        emb = RotaryEmbedding()
        assert emb._compute_inv_freq(1_000_000.0) == ("core", 128, 1_000_000.0)
        assert core_calls == [(128, 1_000_000.0)]
        # Out-of-FP32-range bases & odd rotary_dim stay on the legacy kernel path
        assert emb._compute_inv_freq(1e50)[0] == "legacy"
        assert emb._compute_inv_freq(1e-48)[0] == "legacy"
        emb.rotary_dim = 127
        assert emb._compute_inv_freq(10000.0)[0] == "legacy"
        assert len(core_calls) == 1
        assert len(legacy_calls) == 3


def test_custom_ops_gelu_and_repetition_penalty_core_delegation(monkeypatch):
    assigned = []

    class FakeTensor:
        def __init__(self, shape=(2, 8)):
            self.shape = shape

        def assign(self, value):
            assigned.append(value)

    core_calls = []

    def fake_core_nn_op(name, _jt=None):
        if name == "gelu_and_mul":
            def fn(x, approximate="none"):
                core_calls.append(("gelu_and_mul", approximate))
                return ("gelu", approximate)
            return fn
        if name == "apply_repetition_penalty":
            def fn(logits, seen, penalties):
                core_calls.append(("apply_repetition_penalty", seen))
                return ("rep", seen)
            return fn
        return None

    monkeypatch.setattr(custom_ops, "core_nn_op", fake_core_nn_op)
    monkeypatch.setattr(custom_ops.jt, "logical_or", lambda a, b: ("or", a, b), raising=False)

    out = FakeTensor()
    custom_ops._gelu_and_mul(out, FakeTensor())
    custom_ops._gelu_tanh_and_mul(out, FakeTensor())
    custom_ops._apply_repetition_penalties_(out, "p", "o", "pen")

    assert core_calls == [
        ("gelu_and_mul", "none"),
        ("gelu_and_mul", "tanh"),
        ("apply_repetition_penalty", ("or", "p", "o")),
    ]
    assert assigned == [("gelu", "none"), ("gelu", "tanh"), ("rep", ("or", "p", "o"))]


def test_serving_selection_ops_delegate_to_core_pr9(monkeypatch):
    class FakeVar:
        def __init__(self, shape, dtype, ptr, strides=None):
            self.shape = shape
            self.dtype = dtype
            self._ptr = ptr
            self._strides = strides or _contig_strides(shape)
            self.is_cuda = True
            self.device = "cuda:0"
            self.copied = []

        def is_contiguous(self):
            return True

        def stride(self, dim=None):
            return self._strides if dim is None else self._strides[dim]

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def data_ptr(self):
            return self._ptr

        def element_size(self):
            return {"float32": 4, "int32": 4, "int8": 1, "float16": 2, "bfloat16": 2}[self.dtype]

        def copy_(self, value):
            self.copied.append(value)

    def _contig_strides(shape):
        out = []
        acc = 1
        for s in reversed(shape):
            out.append(acc)
            acc *= max(s, 1)
        return tuple(reversed(out))

    # Patch Var + native CUDA checks across all 3 delegated serving selection modules
    for mod in (dsa_decode_topk, dsa_prefill_topk, vocab_embedding):
        monkeypatch.setattr(mod.jt, "Var", FakeVar, raising=False)
        if hasattr(mod, "_native_cuda"):
            monkeypatch.setattr(mod, "_native_cuda", lambda: True)
    monkeypatch.setattr(
        _guards,
        "native_cuda",
        lambda _jt=None: True,
    )

    calls = []

    def fake_core(name, _jt=None):
        def fn(*args, **kwargs):
            calls.append((name, kwargs))
            return ("core", name)
        return fn

    for mod in (dsa_decode_topk, dsa_prefill_topk, vocab_embedding):
        monkeypatch.setattr(mod, "core_nn_op", fake_core)

    # 1. dsa_decode_topk
    logits = FakeVar((2, 16), "float32", 0x1000)
    seq_lens = FakeVar((2,), "int32", 0x2000)
    indices = FakeVar((2, 4), "int32", 0x3000)
    dsa_decode_topk.decode(logits, 1, seq_lens, indices, 2, 16, 1, 4)
    assert indices.copied == [("core", "ragged_topk_indices")]

    # 2. dsa_prefill_topk
    starts = FakeVar((2,), "int32", 0x4000)
    ends = FakeVar((2,), "int32", 0x5000)
    indices2 = FakeVar((2, 4), "int32", 0x6000)
    dsa_prefill_topk.prefill(logits, starts, ends, indices2, 2, 16, 1, 4)
    assert indices2.copied == [("core", "ragged_topk_indices")]

    # 3. vocab_embedding
    out_v = FakeVar((2, 8), "float16", 0x7000)
    ids = FakeVar((2,), "int32", 0x8000)
    weight = FakeVar((16, 8), "float16", 0x9000)
    vocab_embedding.embedding(out_v, ids, weight, 0, 10, 2, 10, 14)
    assert out_v.copied == [("core", "vocab_parallel_embedding")]

    assert [c[0] for c in calls] == [
        "ragged_topk_indices",
        "ragged_topk_indices",
        "vocab_parallel_embedding",
    ]
    assert calls[0][1]["relative_indices"] is True and calls[0][1]["check_bounds"] is True
    assert calls[1][1]["relative_indices"] is True and calls[1][1]["check_bounds"] is True
    assert calls[2][1] == {"vocab_range": (0, 10), "added_range": (10, 14), "padding": 2}

    # 4. Core ValueError messages translate to exact adapter contract without writing output
    def failing_core(name, _jt=None):
        def fn(*args, **kwargs):
            raise ValueError("ragged_topk_indices invalid interval bounds for cols=16")
        return fn

    monkeypatch.setattr(dsa_prefill_topk, "core_nn_op", failing_core)
    monkeypatch.setattr(dsa_decode_topk, "core_nn_op", failing_core)
    out_untouched = FakeVar((2, 4), "int32", 0xA000)
    with pytest.raises(ValueError, match="rowStart"):
        dsa_prefill_topk.prefill(logits, starts, ends, out_untouched, 2, 16, 1, 4)
    assert out_untouched.copied == []
    with pytest.raises(ValueError, match="DSA decode TopK"):
        dsa_decode_topk.decode(logits, 1, seq_lens, out_untouched, 2, 16, 1, 4)
    assert out_untouched.copied == []

    # 5. Inputs exceeding Core CUDA capacity stay on CUDA adapter launcher (no NumPy fallback)
    monkeypatch.setattr(dsa_prefill_topk, "core_nn_op", fake_core)
    monkeypatch.setattr(dsa_decode_topk, "core_nn_op", fake_core)
    fallback_launches = []
    fake_dec_mod = SimpleNamespace(launch=lambda *a: fallback_launches.append("decode"))
    fake_pre_mod = SimpleNamespace(launch=lambda *a: fallback_launches.append("prefill"))
    fake_voc_mod = SimpleNamespace(launch=lambda *a: fallback_launches.append("vocab"))
    monkeypatch.setattr(dsa_decode_topk, "import_module", lambda name: fake_dec_mod)
    monkeypatch.setattr(dsa_prefill_topk, "import_module", lambda name: fake_pre_mod)
    monkeypatch.setattr(vocab_embedding, "import_module", lambda name: fake_voc_mod)
    monkeypatch.setattr(vocab_embedding.jt, "sync_all", lambda *a: None, raising=False)

    big_rows, big_cols, big_k = 32769, 4097, 4096
    big_logits = FakeVar((big_rows, big_cols), "float32", 0x1000000)
    big_lens = FakeVar((big_rows,), "int32", 0x20000000)
    big_starts = FakeVar((big_rows,), "int32", 0x30000000)
    big_ends = FakeVar((big_rows,), "int32", 0x40000000)
    big_idx = FakeVar((big_rows, big_k), "int32", 0x50000000)
    before_calls = len(calls)
    dsa_decode_topk.decode(big_logits, 1, big_lens, big_idx, big_rows, big_cols, 1, big_k)
    dsa_prefill_topk.prefill(big_logits, big_starts, big_ends, big_idx, big_rows, big_cols, 1, big_k)
    vocab_embedding.embedding(
        out_v, ids, weight, (1 << 53) + 1, (1 << 53) + 10, 0, 0, 0
    )
    assert len(calls) == before_calls
    assert fallback_launches == ["decode", "prefill", "vocab"]

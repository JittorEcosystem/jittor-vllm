"""Host regression tests for Wave 14 Jittor master runtime parity fixes."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock
import uuid

from jittor.compat import transaction as tx
from jittor_vllm import buffers, flash_attn, triton_attn


def test_reshape_and_cache_kv_v1_enters_no_grad(monkeypatch):
    events = []
    in_no_grad = [False]

    @contextmanager
    def fake_no_grad():
        in_no_grad[0] = True
        events.append("enter")
        try:
            yield
        finally:
            in_no_grad[0] = False
            events.append("exit")

    def fake_reshape(key, value, kv_cache, slot_mapping, slots=None):
        assert in_no_grad[0] is True
        events.append(("reshape", slots))

    fake_jt = SimpleNamespace(
        no_grad=fake_no_grad,
        nn=SimpleNamespace(reshape_and_cache=fake_reshape),
        sync=lambda vs: events.append(("sync", len(vs))),
    )
    monkeypatch.setattr(flash_attn, "jt", fake_jt)
    flash_attn.reshape_and_cache_kv_v1("k", "v", "cache", "slots", slots=[0, 1])
    assert events == ["enter", ("reshape", [0, 1]), "exit", ("sync", 1)]


def test_attn_update_inplace_enters_no_grad_and_tolerates_missing_keep_graph(monkeypatch):
    class _Var:
        def __init__(self, shape, dtype="float32"):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self._base = None

        def is_contiguous(self):
            return True

    in_no_grad = [False]
    calls = []

    @contextmanager
    def fake_no_grad():
        in_no_grad[0] = True
        try:
            yield
        finally:
            in_no_grad[0] = False

    def fake_core_upd(*args, **kwargs):
        assert in_no_grad[0] is True
        calls.append(kwargs)
        return "core_out"

    # Omit keep_graph on flags to verify safe fallback on minimal stubs.
    fake_jt = SimpleNamespace(
        Var=_Var,
        flags=SimpleNamespace(use_cuda=1, use_acl=0),
        compiler=SimpleNamespace(has_cuda=1, has_acl=0),
        no_grad=fake_no_grad,
        nn=SimpleNamespace(paged_attention_with_kv_update=fake_core_upd),
    )
    monkeypatch.setattr(triton_attn, "jt", fake_jt)
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "1")
    monkeypatch.delenv("JITTOR_VLLM_INPLACE_UPDATE", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ATTN_KEY_WARPS", raising=False)

    q = _Var((2, 4, 8))
    k = _Var((2, 2, 8))
    v = _Var((2, 2, 8))
    cache = _Var((4, 2, 4, 16))
    bt = _Var((2, 4), "int32")
    sl = _Var((2,), "int32")
    slots = _Var((2,), "int64")
    assert triton_attn._attn_update_inplace(q, k, v, cache, bt, sl, slots, 0.25) == "core_out"
    assert calls == [{"scale": 0.25, "layout": "bhsd", "num_segments": 8}]


def test_do_kv_cache_update_short_circuits_inactive_runtime_with_none_inputs(monkeypatch):
    calls = []

    class TritonAttentionImpl:
        attn_type = "decoder"

        def forward(self, *args, **kwargs):
            calls.append("forward")
            return "upstream_fwd"

        def do_kv_cache_update(self, *args, **kwargs):
            calls.append("update")
            return "upstream_upd"

    fake_jt = SimpleNamespace(
        flags=SimpleNamespace(use_cuda=0, use_acl=0, auto_graph_replay=0),
        compiler=SimpleNamespace(has_cuda=0, has_acl=0),
    )
    mod = SimpleNamespace(TritonAttentionImpl=TritonAttentionImpl)
    monkeypatch.setattr(triton_attn, "jt", fake_jt)
    monkeypatch.setattr(triton_attn, "_install_decode_replay", lambda: False)
    with tx.runtime_hook("wave14-attn-guard-" + uuid.uuid4().hex) as hook:
        assert triton_attn.patch_triton_attention_impl(mod) is True
        impl = TritonAttentionImpl()
        assert impl.do_kv_cache_update(None, None, None, None, None) == "upstream_upd"
        assert impl.forward(None, None, None, None, None, SimpleNamespace(causal=True), None) == "upstream_fwd"
        hook.rollback()
    assert calls == ["update", "forward"]


def test_scatter_kv_cuda_safe_enters_no_grad_and_tolerates_missing_keep_graph(monkeypatch):
    class _Var:
        def __init__(self, shape, dtype="float32"):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self._base = None

        def is_contiguous(self):
            return True

    in_no_grad = [False]
    calls = []

    @contextmanager
    def fake_no_grad():
        in_no_grad[0] = True
        try:
            yield
        finally:
            in_no_grad[0] = False

    def fake_core_rc(key, value, kv_cache, slot_mapping, layout="auto"):
        assert in_no_grad[0] is True
        calls.append(layout)

    fake_jt = SimpleNamespace(
        Var=_Var,
        flags=SimpleNamespace(use_cuda=1, use_acl=0),
        compiler=SimpleNamespace(has_cuda=1, has_acl=0),
        no_grad=fake_no_grad,
        nn=SimpleNamespace(reshape_and_cache=fake_core_rc),
        sync=lambda vs, *a: calls.append(("sync", len(vs))),
    )
    monkeypatch.setattr(triton_attn, "jt", fake_jt)
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "1")
    key = _Var((2, 2, 8))
    value = _Var((2, 2, 8))
    cache = _Var((4, 2, 4, 16))
    slots = _Var((2,), "int64")
    assert triton_attn._scatter_kv_cuda_safe(key, value, cache, slots) is True
    assert calls[0] == "bhsd"


def test_acl_active_ignores_non_numeric_magicmock_flags():
    assert buffers._acl_active(MagicMock()) is False
    # On CUDA where capability.accelerator('acl').enabled is False, _acl_active
    # must short-circuit without touching deprecated jt.flags.use_acl.
    class _FlagsTrap:
        @property
        def use_acl(self):
            raise AssertionError("use_acl must not be read when ACL capability is disabled")

    cuda_like = SimpleNamespace(
        capability=SimpleNamespace(
            accelerator=lambda name: SimpleNamespace(enabled=(name == "cuda"))
        ),
        flags=_FlagsTrap(),
    )
    assert buffers._acl_active(cuda_like) is False
    real_like = SimpleNamespace(
        capability=SimpleNamespace(
            accelerator=lambda name: SimpleNamespace(enabled=(name == "acl"))
        ),
        flags=SimpleNamespace(use_acl=1),
    )
    assert buffers._acl_active(real_like) is True

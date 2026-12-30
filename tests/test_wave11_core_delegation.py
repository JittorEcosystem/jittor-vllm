"""Tests for Wave 11 Core delegation paths and pinned-Jittor compatibility fallbacks."""

import math
import sys
from types import ModuleType, SimpleNamespace
import uuid

import numpy as np
import pytest

import jittor as jt
from jittor.compat import transaction as tx
from jittor_vllm import (
    buffers,
    cache_ops,
    kimi_context_concat,
    kimi_decode,
    kimi_prefill,
    mla_query,
)


class _FakeVar(jt.Var):
    _next_ptr = 2097152

    def __init__(
        self,
        shape,
        dtype="bfloat16",
        device="cuda:0",
        *,
        contiguous=True,
        offset=0,
        base=None,
        view=False,
        strides=None,
        ptr=None,
        requires_grad=False,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        self._contiguous = contiguous
        self._offset = offset
        self._base = base
        self._view_flag = view
        self.requires_grad = requires_grad
        self.is_finished = True
        if ptr is None:
            self.ptr = _FakeVar._next_ptr
            _FakeVar._next_ptr += max(1048576, self.numel() * self.element_size() + 65536)
        else:
            self.ptr = ptr
        if strides is None:
            self._strides = tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))
        else:
            self._strides = tuple(strides)
        self.copied = []
        self.slice_copied = []
        self.cloned = 0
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
        return {
            "uint8": 1, "bool": 1, "float16": 2, "bfloat16": 2,
            "int32": 4, "float32": 4, "int64": 8,
        }.get(str(self.dtype).removeprefix("torch."), 4)

    def copy_(self, src):
        self.copied.append(src)
        return self

    def clone(self):
        self.cloned += 1
        return _FakeVar(self.shape, self.dtype, self.device)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return SimpleNamespace(tolist=lambda: self.values)

    def __getitem__(self, key):
        parent = self

        class _Slice:
            def copy_(self, src):
                parent.slice_copied.append((key, src))
                return self

        return _Slice()


def test_cache_ops_delegates_separate_root_caches_and_falls_back_on_views(monkeypatch):
    calls = []
    fake_nn = SimpleNamespace(
        reshape_and_cache_separate=lambda *a, **kw: calls.append((a, kw))
    )
    monkeypatch.setattr(cache_ops, "_native_cuda", lambda: True)
    monkeypatch.setattr(cache_ops.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(cache_ops, "_upstream", lambda: pytest.fail("unexpected upstream fallback"))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    k = _FakeVar((3, 2, 128), "bfloat16")
    v = _FakeVar((3, 2, 128), "bfloat16")
    kc = _FakeVar((2, 16, 2, 128), "bfloat16")
    vc = _FakeVar((2, 16, 2, 128), "bfloat16")
    slots = _FakeVar((3,), "int64")
    scale = _FakeVar((), "float32")

    assert cache_ops.reshape_and_cache_flash(k, v, kc, vc, slots, "auto", scale, scale) is None
    assert calls == [((k, v, kc, vc, slots), {"layout": "nhd", "inplace": True})]

    # Split/view caches fall back cleanly to _upstream()
    fb = []
    monkeypatch.setattr(cache_ops, "_upstream", lambda: lambda *a: fb.append(a))
    kc_view = _FakeVar((2, 16, 2, 128), "bfloat16", base=kc, view=True)
    vc_view = _FakeVar((2, 16, 2, 128), "bfloat16", base=kc, view=True)
    assert cache_ops.reshape_and_cache_flash(k, v, kc_view, vc_view, slots, "auto", scale, scale) is None
    assert len(fb) == 1

    # Opt-out via JITTOR_VLLM_USE_CORE_OPS=0 also falls back cleanly
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    assert cache_ops.reshape_and_cache_flash(k, v, kc, vc, slots, "auto", scale, scale) is None
    assert len(fb) == 2


def test_mla_query_and_kimi_context_concat_delegate_to_core_mla_concat(monkeypatch):
    calls = []
    fake_nn = SimpleNamespace(
        mla_concat=lambda *a, **kw: (calls.append((a, kw)) or ("concat", kw["broadcast_pe"]))
    )
    monkeypatch.setattr(mla_query, "_native_cuda", lambda: True)
    monkeypatch.setattr(mla_query.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(mla_query, "import_module", lambda n: pytest.fail(n))
    monkeypatch.setattr(kimi_context_concat, "_native_cuda", lambda: True)
    monkeypatch.setattr(kimi_context_concat.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(kimi_context_concat, "import_module", lambda n: pytest.fail(n))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    # mla_query exact heads -> q_out.copy_
    qn = _FakeVar((4, 8, 512), "bfloat16")
    qp = _FakeVar((4, 8, 64), "bfloat16")
    qout_exact = _FakeVar((4, 8, 576), "bfloat16")
    assert mla_query.concat_mla_q(qn, qp, qout_exact) is None
    assert calls[-1] == ((qn, qp), {"broadcast_pe": False})
    assert qout_exact.copied == [("concat", False)]

    # mla_query wider q_out heads -> slice copy preserving trailing heads
    qout_wide = _FakeVar((4, 16, 576), "bfloat16")
    assert mla_query.concat_mla_q(qn, qp, qout_wide) is None
    assert qout_wide.slice_copied == [((slice(None), slice(None, 8), slice(None)), ("concat", False))]

    # kimi_context_concat -> broadcast_pe=True
    kn = _FakeVar((3, 4, 128), "bfloat16")
    kp = _FakeVar((3, 64), "bfloat16")
    kout = _FakeVar((3, 4, 192), "bfloat16")
    assert kimi_context_concat.concat(kn, kp, kout) is None
    assert calls[-1] == ((kn, kp), {"broadcast_pe": True})
    assert kout.copied == [("concat", True)]

    # Writable output with requires_grad=True must fall back instead of calling copy_
    fb = []
    monkeypatch.setattr(mla_query, "import_module", lambda n: SimpleNamespace(launch=lambda *a: fb.append(n)))
    monkeypatch.setattr(kimi_context_concat, "import_module", lambda n: SimpleNamespace(launch=lambda *a: fb.append(n)))
    qout_grad = _FakeVar((4, 8, 576), "bfloat16", requires_grad=True)
    assert mla_query.concat_mla_q(qn, qp, qout_grad) is None
    kout_grad = _FakeVar((3, 4, 192), "bfloat16", requires_grad=True)
    assert kimi_context_concat.concat(kn, kp, kout_grad) is None
    assert fb == ["jittor_vllm.cuda_concat_mla_q", "jittor_vllm.cuda_kimi_context_concat"]


def test_kimi_prefill_and_decode_delegate_root_cache_and_fallback_strided(monkeypatch):
    calls = []
    fake_nn = SimpleNamespace(
        mla_concat=lambda *a, **kw: (calls.append(("concat", a, kw)) or "c_out"),
        mla_concat_and_cache=lambda *a, **kw: calls.append(("cache", a, kw)),
    )
    monkeypatch.setattr(kimi_prefill, "_native_cuda", lambda: True)
    monkeypatch.setattr(kimi_prefill.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(kimi_prefill, "import_module", lambda n: pytest.fail(n))
    monkeypatch.setattr(kimi_decode, "_native_cuda", lambda: True)
    monkeypatch.setattr(kimi_decode.jt, "nn", fake_nn, raising=False)
    monkeypatch.setattr(kimi_decode, "import_module", lambda n: pytest.fail(n))
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    # Kimi prefill no-RoPE on root cache
    q = _FakeVar((3, 2, 192), "bfloat16")
    kn = _FakeVar((3, 2, 128), "bfloat16")
    kp = _FakeVar((3, 64), "bfloat16")
    lat = _FakeVar((3, 512), "bfloat16")
    kout = _FakeVar((3, 2, 192), "bfloat16")
    kcache = _FakeVar((3, 8, 576), "bfloat16")
    slots = _FakeVar((3,), "int64")
    slots.values = [0, 3, 9]
    assert kimi_prefill.prefill(q, kn, kp, lat, kout, kcache, slots, 8) is None
    assert kout.copied == ["c_out"]
    assert calls == [
        ("concat", (kn, kp), {"broadcast_pe": True}),
        ("cache", (lat, kp, kcache, slots), {"inplace": True}),
    ]

    # Kimi prefill heads == 0 skips k_out.copy_ but still writes cache
    calls.clear()
    q0 = _FakeVar((3, 0, 192), "bfloat16")
    kn0 = _FakeVar((3, 0, 128), "bfloat16")
    kout0 = _FakeVar((3, 0, 192), "bfloat16")
    assert kimi_prefill.prefill(q0, kn0, kp, lat, kout0, kcache, slots, 8) is None
    assert kout0.copied == []
    assert calls == [("cache", (lat, kp, kcache, slots), {"inplace": True})]

    # Kimi decode no-RoPE and RoPE on root cache
    calls.clear()
    qn = _FakeVar((3, 4, 512), "bfloat16")
    qp = _FakeVar((3, 4, 64), "bfloat16")
    mqa_q = _FakeVar((3, 4, 576), "bfloat16")
    assert kimi_decode.decode_concat_cache(qn, qp, lat, kp, mqa_q, kcache, slots, 8) is None
    assert mqa_q.copied == ["c_out"]
    assert calls == [
        ("concat", (qn, qp), {"broadcast_pe": False}),
        ("cache", (lat, kp, kcache, slots), {"inplace": True}),
    ]

    calls.clear()
    pos = _FakeVar((3,), "int64")
    pos.values = [0, 5, 11]
    table = _FakeVar((32, 64), "float32")
    assert kimi_decode.decode_concat_cache(qn, qp, lat, kp, mqa_q, kcache, slots, 8, pos, table) is None
    assert calls == [
        ("concat", (qn, qp), {
            "broadcast_pe": False, "positions": pos,
            "cos_sin_cache": table, "rotary_interleaved": True,
        }),
        ("cache", (lat, kp, kcache, slots), {
            "positions": pos, "cos_sin_cache": table,
            "rotary_interleaved": True, "inplace": True,
        }),
    ]

    # View cache falls back cleanly to cuda_kimi_decode
    fb = []
    view_cache = _FakeVar((3, 8, 576), "bfloat16", base=kcache, view=True)
    monkeypatch.setattr(
        kimi_decode, "import_module",
        lambda n: SimpleNamespace(
            launch=lambda *a: fb.append((n, "launch")),
            launch_rope=lambda *a: fb.append((n, "launch_rope")),
        ),
    )
    monkeypatch.setattr(
        kimi_prefill, "import_module",
        lambda n: SimpleNamespace(launch=lambda *a: fb.append((n, "launch"))),
    )
    assert kimi_decode.decode_concat_cache(qn, qp, lat, kp, mqa_q, view_cache, slots, 8) is None
    assert fb[-1] == ("jittor_vllm.cuda_kimi_decode", "launch")

    # Writable k_cache or query/key output with requires_grad=True must fall back
    grad_cache = _FakeVar((3, 8, 576), "bfloat16", requires_grad=True)
    grad_mqa_q = _FakeVar((3, 4, 576), "bfloat16", requires_grad=True)
    grad_kout = _FakeVar((3, 2, 192), "bfloat16", requires_grad=True)
    assert kimi_decode.decode_concat_cache(qn, qp, lat, kp, mqa_q, grad_cache, slots, 8) is None
    assert kimi_decode.decode_concat_cache(qn, qp, lat, kp, mqa_q, grad_cache, slots, 8, pos, table) is None
    assert kimi_decode.decode_concat_cache(qn, qp, lat, kp, grad_mqa_q, kcache, slots, 8) is None
    assert kimi_prefill.prefill(q, kn, kp, lat, kout, grad_cache, slots, 8) is None
    assert kimi_prefill.prefill(q, kn, kp, lat, grad_kout, kcache, slots, 8) is None
    assert grad_cache.requires_grad is True
    assert fb[-5:] == [
        ("jittor_vllm.cuda_kimi_decode", "launch"),
        ("jittor_vllm.cuda_kimi_decode", "launch_rope"),
        ("jittor_vllm.cuda_kimi_decode", "launch"),
        ("jittor_vllm.cuda_kimi_prefill", "launch"),
        ("jittor_vllm.cuda_kimi_prefill", "launch"),
    ]


def test_buffers_pending_host_copy_and_single_group_metadata_delegate_to_core(monkeypatch):
    # 1. _PendingHostCopy -> jt.kernels.fetch_async
    f_calls = []
    ready = [False]

    class FakeHandle:
        def query(self):
            return ready[0]

        def arrays(self):
            ready[0] = True
            return (np.array([7, 8], dtype=np.int32),)

    fake_jt = ModuleType("jittor")
    fake_jt.Var = _FakeVar
    fake_jt.kernels = SimpleNamespace(
        fetch_async=lambda *v, **kw: (f_calls.append((v, kw)) or FakeHandle())
    )
    fake_jt.fetch = lambda *a: pytest.fail("unexpected fallback jt.fetch")
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    v = _FakeVar((2,), "int32")
    copy = buffers._PendingHostCopy(v, label="sample", timeout=15.0, sync=True)
    assert f_calls == [((v,), {"timeout": 15.0, "sync": True, "label": "sample"})]
    assert copy.query() is False
    assert copy.tolist() == [7, 8]
    assert copy.query() is True

    # Non-positive timeout falls back to legacy jt.fetch
    fb = []
    fake_jt.fetch = lambda *a: fb.append(a)
    fake_jt.sync_all = lambda *a: None
    c0 = buffers._PendingHostCopy(v, label="sample", timeout=0.0, sync=False)
    assert c0._handle is None and len(fb) == 1

    # 2. Single-group compute_slot_mappings -> jt.nn.paged_block_metadata
    monkeypatch.setenv("JITTOR_VLLM_FUSED_BLOCK_METADATA", "1")
    meta_calls = []
    sync_calls = []
    fake_jt.flags = SimpleNamespace(use_cuda=1)
    fake_jt.compiler = SimpleNamespace(has_cuda=1, has_acl=0)
    fake_jt.nn = SimpleNamespace(
        paged_block_metadata=lambda *a, **kw: meta_calls.append((a, kw))
    )
    fake_jt.code = lambda **kw: pytest.fail("unexpected inline jt.code")
    fake_jt.sync = lambda outs, blocking: sync_calls.append((outs, blocking))

    class BlockTables:
        num_kv_cache_groups = 1
        cp_size = 1
        max_num_batched_tokens = 16
        kernel_block_sizes = (16,)

        def __init__(self):
            self.block_tables = [SimpleNamespace(gpu=_FakeVar((4, 32), "int32"))]
            self.num_blocks = SimpleNamespace(gpu=_FakeVar((4,), "int32"))
            self.input_block_tables = [_FakeVar((4, 32), "int32")]
            self.slot_mappings = _FakeVar((1, 16), "int64")

        def gather_block_tables(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
            pytest.fail("deferred gather must not run eagerly")

        def compute_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
            pytest.fail("fallback compute_slot_mappings must not run")

    class Runner:
        pcp_manager = None

        def __init__(self, table):
            self.block_tables = table

        def prepare_attn(self, idx_m, cu_q, pos_t, num_reqs):
            self.block_tables.gather_block_tables(idx_m, num_reqs)
            return self.block_tables.compute_slot_mappings(idx_m, cu_q, pos_t, num_reqs)

    mod = SimpleNamespace(BlockTables=BlockTables, PAD_SLOT_ID=-1)
    owner = "test_wave11_meta_" + uuid.uuid4().hex
    try:
        with tx.runtime_hook(owner):
            assert buffers.patch_block_table_metadata(mod) is True
            assert buffers.patch_v2_model_runner_block_metadata_scope(SimpleNamespace(GPUModelRunner=Runner)) is True
            bt = BlockTables()
            idx = _FakeVar((2,), "int32")
            cu = _FakeVar((3,), "int32")
            pos = _FakeVar((4,), "int64")
            Runner(bt).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1
        assert meta_calls[0][0] == (idx, cu, pos, [bt.block_tables[0].gpu], bt.num_blocks.gpu, [16])
        assert meta_calls[0][1] == {
            "dst_block_tables": [bt.input_block_tables[0]],
            "out_slot_mappings": bt.slot_mappings,
            "slot_enabled": [True],
            "reuse_rows": False,
            "pad_value": -1,
        }
        assert sync_calls == [([bt.input_block_tables[0], bt.slot_mappings], False)]

        # Padded query_start_loc (> num_reqs + 1) and view outputs must fall back to inline jt.code
        inline_calls = []
        fake_jt.code = lambda **kw: inline_calls.append(kw)
        bt_pad = BlockTables()
        Runner(bt_pad).prepare_attn(idx, _FakeVar((5,), "int32"), pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 1

        bt_view = BlockTables()
        bt_view.slot_mappings = _FakeVar((1, 16), "int64", base=bt.slot_mappings, view=True)
        Runner(bt_view).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 2

        bt_dview = BlockTables()
        bt_dview.input_block_tables = [_FakeVar((4, 32), "int32", base=bt.input_block_tables[0], view=True)]
        Runner(bt_dview).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 3

        # Unsupported position dtype/rank or oversized num_blocks must fall back to inline jt.code
        bt_i16 = BlockTables()
        Runner(bt_i16).prepare_attn(idx, cu, _FakeVar((4,), "int16"), 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 4

        bt_pos2d = BlockTables()
        Runner(bt_pos2d).prepare_attn(idx, cu, _FakeVar((4, 1), "int64"), 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 5

        bt_nb = BlockTables()
        bt_nb.block_tables = [SimpleNamespace(gpu=_FakeVar((2, 32), "int32"))]
        bt_nb.num_blocks = SimpleNamespace(gpu=_FakeVar((1, 4), "int32"))
        Runner(bt_nb).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 6

        # Bare native jt.Var outputs lacking torch shim methods must fall back without AttributeError
        class _BareVar(jt.Var):
            def __init__(self, shape, dtype):
                self.shape = tuple(shape)
                self.dtype = dtype

            def __getitem__(self, key):
                return self

        fake_jt.Var = (jt.Var, _FakeVar, _BareVar)
        bt_bare_dst = BlockTables()
        bt_bare_dst.input_block_tables = [_BareVar((4, 32), "int32")]
        Runner(bt_bare_dst).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 7

        bt_bare_slots = BlockTables()
        bt_bare_slots.slot_mappings = _BareVar((1, 16), "int64")
        Runner(bt_bare_slots).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 8

        # Values exceeding CUDA exact-double integer limit (2**53) must fall back so addresses stay persistent
        bt_big_bs = BlockTables()
        bt_big_bs.kernel_block_sizes = ((1 << 53) + 1,)
        Runner(bt_big_bs).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 9

        mod.PAD_SLOT_ID = (1 << 53) + 1
        bt_big_pad = BlockTables()
        Runner(bt_big_pad).prepare_attn(idx, cu, pos, 2)
        assert len(meta_calls) == 1 and len(inline_calls) == 10
        mod.PAD_SLOT_ID = -1
    finally:
        tx.release_runtime_hooks(owner)

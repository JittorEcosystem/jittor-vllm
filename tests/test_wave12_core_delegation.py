"""Tests for Wave 12 Core delegation paths and pinned-Jittor compatibility fallbacks."""

import math
import sys
from types import ModuleType, SimpleNamespace
import uuid

import pytest

import jittor as jt
from jittor.compat import transaction as tx
from jittor_vllm import buffers, layers


class _FakeVar(jt.Var):
    _next_ptr = 4194304

    def __init__(
        self,
        shape,
        dtype="int32",
        device="cuda:0",
        *,
        contiguous=True,
        offset=0,
        base=None,
        view=False,
        ptr=None,
        requires_grad=False,
        placement_backend=1,
        device_id=0,
        is_finished=True,
        producer_name=None,
        native_ptr_mode=False,
        storage_token=None,
        forbid_data_ptr=False,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = SimpleNamespace(
            type="cuda" if str(device).startswith("cuda") else str(device),
            index=int(str(device).split(":")[1]) if ":" in str(device) else None,
        )
        self.is_cuda = self.device.type == "cuda"
        self.placement_backend = placement_backend
        self.device_id = device_id
        self._contiguous = contiguous
        self._offset = offset
        self._base = base
        self._view_flag = view
        self.requires_grad = requires_grad
        self.is_finished = is_finished
        self._prod_name = producer_name
        self._storage_token = storage_token
        self._forbid_data_ptr = forbid_data_ptr
        if ptr is None:
            self.ptr = _FakeVar._next_ptr
            _FakeVar._next_ptr += max(1048576, self.numel() * self.element_size() + 65536)
        else:
            self.ptr = ptr
        if native_ptr_mode:
            self._mem_ptr_now = self.ptr if is_finished else 0
            self.nbytes = self.numel() * self.element_size()
        self.copied = []

    def is_contiguous(self):
        return self._contiguous

    def _storage_is_contiguous(self):
        return self._contiguous

    def _is_view(self):
        return self._view_flag

    def storage_offset(self):
        return self._offset

    def _storage_offset(self):
        return self._offset

    def _producer_name(self):
        return self._prod_name

    def _saved_storage_version(self):
        if self._storage_token is None:
            return (0, id(self))
        return (0, self._storage_token)

    def data_ptr(self):
        if self._forbid_data_ptr:
            raise AssertionError("data_ptr must not be called when native _mem_ptr_now is available")
        return self.ptr

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return {
            "bool": 1, "uint8": 1, "int8": 1, "int16": 2,
            "float16": 2, "bfloat16": 2, "int32": 4, "float32": 4,
            "int64": 8, "float64": 8,
        }.get(str(self.dtype).removeprefix("torch."), 4)

    def view(self, *shape):
        return self

    def index_copy_(self, dim, idx, val):
        self.copied.append((dim, idx, val))
        return self


def test_apply_indexed_staged_write_delegates_to_core_indexed_write(monkeypatch):
    core_calls = []
    code_calls = []
    fake_jt = ModuleType("jittor")
    fake_jt.Var = _FakeVar
    fake_jt.kernels = SimpleNamespace(
        indexed_write_=lambda dst, idx, val, **kw: core_calls.append((dst, idx, val, kw))
    )
    fake_jt.code = lambda **kw: code_calls.append(kw)

    def _fake_tensor(data, dtype=None, device=None):
        seq = list(data)
        return _FakeVar((len(seq),), dtype=dtype, device="cuda:0")

    fake_torch = ModuleType("torch")
    fake_torch.long = "int64"
    fake_torch.tensor = _fake_tensor
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_NATIVE_STAGED_SCATTER", raising=False)

    def _make_staged(target, contents=None):
        cleared = []
        return SimpleNamespace(
            gpu=target,
            dtype=target.dtype,
            device=target.device,
            _staged_write_indices=[0, 2],
            _staged_write_starts=[1, 0],
            _staged_write_cu_lens=[3, 5],
            _staged_write_contents=[10, 11, 12, 13, 14] if contents is None else contents,
            clear_staged_writes=lambda: cleared.append(True),
            _cleared=cleared,
        )

    dst = _FakeVar((4, 8), dtype="int32")
    staged = _make_staged(dst)
    assert buffers._apply_indexed_staged_write(staged) is True
    assert len(core_calls) == 1
    assert core_calls[0][0] is dst
    assert core_calls[0][3] == {"check_bounds": False}
    assert code_calls == []
    assert staged._cleared == [True]

    # View target falls back to inline jt.code without calling Core indexed_write_
    view_dst = _FakeVar((4, 8), dtype="int32", base=dst, view=True)
    staged_view = _make_staged(view_dst)
    assert buffers._apply_indexed_staged_write(staged_view) is True
    assert len(core_calls) == 1
    assert len(code_calls) == 1

    # Unsupported dtype (e.g. float8_e4m3fn) falls back to inline jt.code
    fp8_dst = _FakeVar((4, 8), dtype="float8_e4m3fn")
    staged_fp8 = _make_staged(fp8_dst)
    assert buffers._apply_indexed_staged_write(staged_fp8) is True
    assert len(core_calls) == 1
    assert len(code_calls) == 2

    # requires_grad target falls back to inline jt.code
    grad_dst = _FakeVar((4, 8), dtype="int32", requires_grad=True)
    staged_grad = _make_staged(grad_dst)
    assert buffers._apply_indexed_staged_write(staged_grad) is True
    assert len(core_calls) == 1
    assert len(code_calls) == 3

    # Opt-out via JITTOR_VLLM_USE_CORE_OPS=0 falls back to inline jt.code
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    staged_optout = _make_staged(dst)
    assert buffers._apply_indexed_staged_write(staged_optout) is True
    assert len(core_calls) == 1
    assert len(code_calls) == 4


def test_decode_metadata_ops_delegate_to_core_and_preserve_guards(monkeypatch):
    gather_calls = []
    pos_calls = []
    suffix_calls = []
    code_calls = []
    sync_calls = []

    fake_jt = ModuleType("jittor")
    fake_jt.Var = _FakeVar
    fake_jt.flags = SimpleNamespace(use_cuda=1, use_acl=0)
    fake_jt.compiler = SimpleNamespace(has_cuda=1, has_acl=0)
    fake_jt.nn = SimpleNamespace(
        ragged_gather_rows=lambda *a, **kw: gather_calls.append((a, kw)),
        ragged_positions=lambda *a, **kw: pos_calls.append((a, kw)),
        ragged_scatter_suffix=lambda *a, **kw: suffix_calls.append((a, kw)),
    )
    fake_jt.code = lambda **kw: code_calls.append(kw)
    fake_jt.sync = lambda outs, blocking: sync_calls.append((outs, blocking))

    created_empty = []

    def _fake_empty(n, dtype=None, device=None):
        v = _FakeVar(
            (int(n),),
            dtype="int64",
            device="cuda:0",
            is_finished=False,
            producer_name="empty",
            native_ptr_mode=True,
            forbid_data_ptr=True,
        )
        created_empty.append(v)
        return v

    fake_torch = ModuleType("torch")
    fake_torch.int64 = "int64"
    fake_torch.empty = _fake_empty

    real_jittor = sys.modules["jittor"]
    real_torch = sys.modules["torch"]
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_NATIVE_METADATA", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_NATIVE_PREFILL_INPUTS", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_FUSED_BLOCK_METADATA", raising=False)

    mod = SimpleNamespace(
        prepare_prefill_inputs=lambda *a, **kw: pytest.fail("unexpected original_prefill"),
        prepare_pos_seq_lens=lambda *a, **kw: pytest.fail("unexpected original_pos"),
        combine_sampled_and_draft_tokens=lambda *a, **kw: pytest.fail("unexpected original_combine"),
        get_num_sampled_and_rejected=lambda *a, **kw: None,
        post_update=lambda *a, **kw: None,
        post_update_num_computed_tokens=lambda *a, **kw: None,
        expand_idx_mapping=lambda *a, **kw: None,
    )

    with tx.runtime_hook("wave12-decode-meta-" + uuid.uuid4().hex) as hook:
        assert buffers.patch_decode_metadata(mod)

        idx = _FakeVar((2,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        qsl = _FakeVar((3,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        all_tok = _FakeVar((4, 16), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        prefill_len = _FakeVar((4,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        num_comp = _FakeVar((4,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        in_ids = _FakeVar((16,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        next_pf = _FakeVar((2, 4), "int32", native_ptr_mode=True, forbid_data_ptr=True)

        # 1. prepare_prefill_inputs -> jt.nn.ragged_gather_rows (no data_ptr call)
        assert mod.prepare_prefill_inputs(
            in_ids, next_pf, idx, qsl, all_tok, prefill_len, num_comp
        ) is None
        assert len(gather_calls) == 1
        assert gather_calls[0][0] == (idx, qsl, all_tok, prefill_len, num_comp)
        assert gather_calls[0][1] == {"out_tokens": in_ids, "out_lookahead": next_pf}
        assert code_calls == []

        # Mismatched next_prefill_tokens.shape[1] != num_states falls back to inline jt.code
        bad_next_pf = _FakeVar((2, 5), "int32", native_ptr_mode=True)
        assert mod.prepare_prefill_inputs(
            in_ids, bad_next_pf, idx, qsl, all_tok, prefill_len, num_comp
        ) is None
        assert len(gather_calls) == 1
        assert len(code_calls) == 1

        # 2. prepare_pos_seq_lens -> jt.nn.ragged_positions (no data_ptr call)
        pos = _FakeVar((16,), "int64", native_ptr_mode=True, forbid_data_ptr=True)
        seq_lens = _FakeVar((4,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        assert mod.prepare_pos_seq_lens(idx, qsl, num_comp, pos, seq_lens) is None
        assert len(pos_calls) == 1
        assert pos_calls[0][0] == (idx, qsl, num_comp)
        assert pos_calls[0][1] == {"out_positions": pos, "out_seq_lens": seq_lens}
        assert len(code_calls) == 1

        # Overlapping pos/seq_lens storage token falls back to inline jt.code
        pos_alias = _FakeVar((16,), "int64", native_ptr_mode=True, storage_token=999)
        seq_alias = _FakeVar((4,), "int32", native_ptr_mode=True, storage_token=999)
        assert mod.prepare_pos_seq_lens(idx, qsl, num_comp, pos_alias, seq_alias) is None
        assert len(pos_calls) == 1
        assert len(code_calls) == 2

        # seq_lens shorter than num_reqs falls back to inline jt.code
        short_seq = _FakeVar((1,), "int32", native_ptr_mode=True)
        assert mod.prepare_pos_seq_lens(idx, qsl, num_comp, pos, short_seq) is None
        assert len(pos_calls) == 1
        assert len(code_calls) == 3

        # 3. combine_sampled_and_draft_tokens -> jt.nn.ragged_scatter_suffix
        last_tok_2d = _FakeVar((4, 1), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        draft = _FakeVar((4, 3), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        cu_logits = _FakeVar((3,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        res1 = mod.combine_sampled_and_draft_tokens(
            in_ids, idx, last_tok_2d, qsl, seq_lens, prefill_len, draft, cu_logits, 5, 1
        )
        assert res1 is created_empty[-1]
        assert len(suffix_calls) == 1
        assert suffix_calls[0][0] == (
            idx, qsl, cu_logits, seq_lens, prefill_len, last_tok_2d, draft
        )
        assert suffix_calls[0][1] == {
            "out_tokens": in_ids,
            "out_suffix_indices": res1,
            "include_first": True,
        }
        assert len(code_calls) == 3
        assert buffers._PENDING_COMBINE[id(idx)] == (idx, in_ids, res1)

        # Second call with same idx_mapping flushes stale pending combine; 1D last_sampled_tokens also delegates
        last_tok_1d = _FakeVar((4,), "int32", native_ptr_mode=True, forbid_data_ptr=True)
        res2 = mod.combine_sampled_and_draft_tokens(
            in_ids, idx, last_tok_1d, qsl, seq_lens, prefill_len, draft, cu_logits, 5, 0
        )
        assert len(suffix_calls) == 2
        assert suffix_calls[1][1]["include_first"] is False
        assert sync_calls == [([in_ids, res1], False)]
        assert buffers._PENDING_COMBINE[id(idx)] == (idx, in_ids, res2)

        # 2D last_sampled_tokens with width > 1 must fall back to inline jt.code
        # (inline indexes state with stride 1 rather than state * width).
        last_tok_wide = _FakeVar((4, 2), "int32", native_ptr_mode=True)
        res3 = mod.combine_sampled_and_draft_tokens(
            in_ids, idx, last_tok_wide, qsl, seq_lens, prefill_len, draft, cu_logits, 5, 1
        )
        assert len(suffix_calls) == 2
        assert len(code_calls) == 4
        assert buffers._pop_pending_combine(idx) == (idx, in_ids, res3)

        # Non-CUDA device on any input falls back to inline jt.code
        cpu_draft = _FakeVar((4, 3), "int32", device="cpu", placement_backend=0, device_id=-1)
        res4 = mod.combine_sampled_and_draft_tokens(
            in_ids, idx, last_tok_1d, qsl, seq_lens, prefill_len, cpu_draft, cu_logits, 5, 1
        )
        assert len(suffix_calls) == 2
        assert len(code_calls) == 5
        assert buffers._pop_pending_combine(idx) == (idx, in_ids, res4)

        # Outputs lacking native _mem_ptr_now must fall back cleanly WITHOUT calling data_ptr()
        no_ptr_ids = _FakeVar((16,), "int32", native_ptr_mode=False, forbid_data_ptr=True)
        no_ptr_next = _FakeVar((2, 4), "int32", native_ptr_mode=False, forbid_data_ptr=True)
        no_ptr_pos = _FakeVar((16,), "int64", native_ptr_mode=False, forbid_data_ptr=True)
        no_ptr_seq = _FakeVar((4,), "int32", native_ptr_mode=False, forbid_data_ptr=True)
        assert mod.prepare_prefill_inputs(
            no_ptr_ids, no_ptr_next, idx, qsl, all_tok, prefill_len, num_comp
        ) is None
        assert mod.prepare_pos_seq_lens(idx, qsl, num_comp, no_ptr_pos, no_ptr_seq) is None
        res5 = mod.combine_sampled_and_draft_tokens(
            no_ptr_ids, idx, last_tok_1d, qsl, seq_lens, prefill_len, draft, cu_logits, 5, 1
        )
        assert buffers._pop_pending_combine(idx) == (idx, no_ptr_ids, res5)
        assert (len(gather_calls), len(pos_calls), len(suffix_calls)) == (1, 1, 2)
        assert len(code_calls) == 8

        # Disabling Core ops must not probe extra dynamic shapes before entering inline kernel
        class _NoShapeVar(_FakeVar):
            @property
            def shape(self):
                if getattr(self, "_forbid_shape", False):
                    raise AssertionError("dynamic shape must not be read when Core delegation is disabled")
                return self._shape_val

            @shape.setter
            def shape(self, val):
                self._shape_val = val

        monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
        lazy_pf = _NoShapeVar((4,), "int32", native_ptr_mode=True)
        lazy_last = _NoShapeVar((4,), "int32", native_ptr_mode=True)
        lazy_pf._forbid_shape = True
        lazy_last._forbid_shape = True
        res6 = mod.combine_sampled_and_draft_tokens(
            in_ids, idx, lazy_last, qsl, seq_lens, lazy_pf, draft, cu_logits, 5, 1
        )
        assert buffers._pop_pending_combine(idx) == (idx, in_ids, res6)
        assert len(code_calls) == 9
        lazy_all = _NoShapeVar((4, 16), "int32", native_ptr_mode=True)
        lazy_all._forbid_shape = True
        assert mod.prepare_prefill_inputs(
            in_ids, next_pf, idx, qsl, lazy_all, lazy_pf, num_comp
        ) is None
        assert len(code_calls) == 10
        monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)

    monkeypatch.setitem(sys.modules, "jittor", real_jittor)
    monkeypatch.setitem(sys.modules, "torch", real_torch)
    hook.rollback()


def test_layers_qk_norm_rope_delegates_to_core_separate_op(monkeypatch):
    core_calls = []
    code_calls = []

    fake_jt = ModuleType("jittor")
    fake_jt.Var = _FakeVar
    fake_jt.bfloat16 = "bfloat16"
    fake_jt.float16 = "float16"
    fake_jt.float32 = "float32"
    fake_jt.flags = SimpleNamespace(use_cuda=1, use_acl=0, no_grad=1)
    fake_jt.compiler = SimpleNamespace(has_cuda=1, has_acl=0)
    fake_jt.nn = SimpleNamespace(
        qk_rms_norm_rotary_separate=lambda *a, **kw: (core_calls.append((a, kw)) or ("cq", "ck"))
    )
    fake_jt.code = lambda *a, **kw: (code_calls.append((a, kw)) or ("legacy", len(code_calls)))

    monkeypatch.setattr(layers, "jt", fake_jt)
    monkeypatch.setattr(layers, "_native_cuda_active", lambda jt_mod: True)
    monkeypatch.delenv("JITTOR_VLLM_USE_CORE_OPS", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_QK_FUSED", raising=False)

    pos = _FakeVar((3,), "int64")
    q = _FakeVar((3, 256), "bfloat16")
    k = _FakeVar((3, 128), "bfloat16")
    qw = _FakeVar((128,), "bfloat16")
    kw = _FakeVar((128,), "bfloat16")
    cache = _FakeVar((32, 128), "float32")

    # Happy path delegates (including mixed BF16 query/weights + FP32 cache)
    assert layers._qk_norm_rope(pos, q, k, qw, kw, cache, 128, 128, True, 1e-6) == ("cq", "ck")
    assert len(core_calls) == 1
    assert core_calls[0] == (
        (q, k, qw, kw, cache, pos),
        {"eps": 1e-6, "rotary_dim": 128, "is_neox_style": True},
    )
    assert code_calls == []

    # Mismatched key dtype falls back to inline jt.code
    k_fp16 = _FakeVar((3, 128), "float16")
    r0, r1 = layers._qk_norm_rope(pos, q, k_fp16, qw, kw, cache, 128, 128, True, 1e-6)
    assert r0[0] == "legacy" and r1[0] == "legacy"
    assert len(core_calls) == 1 and len(code_calls) == 2

    # Negative eps falls back instead of raising ValueError from Core
    r0, r1 = layers._qk_norm_rope(pos, q, k, qw, kw, cache, 128, 128, True, -1e-6)
    assert r0[0] == "legacy" and r1[0] == "legacy"
    assert len(core_calls) == 1 and len(code_calls) == 4

    # Non-matching cache width falls back instead of raising ValueError from Core
    bad_cache = _FakeVar((32, 64), "float32")
    r0, r1 = layers._qk_norm_rope(pos, q, k, qw, kw, bad_cache, 128, 128, True, 1e-6)
    assert r0[0] == "legacy" and r1[0] == "legacy"
    assert len(core_calls) == 1 and len(code_calls) == 6

    # requires_grad with no_grad=0 falls back instead of running differentiable portable path
    fake_jt.flags = SimpleNamespace(use_cuda=1, use_acl=0, no_grad=0)
    q_grad = _FakeVar((3, 256), "bfloat16", requires_grad=True)
    r0, r1 = layers._qk_norm_rope(pos, q_grad, k, qw, kw, cache, 128, 128, True, 1e-6)
    assert r0[0] == "legacy" and r1[0] == "legacy"
    assert len(core_calls) == 1 and len(code_calls) == 8

    # JITTOR_VLLM_USE_CORE_OPS=0 bypasses Core
    fake_jt.flags = SimpleNamespace(use_cuda=1, use_acl=0, no_grad=1)
    monkeypatch.setenv("JITTOR_VLLM_USE_CORE_OPS", "0")
    r0, r1 = layers._qk_norm_rope(pos, q, k, qw, kw, cache, 128, 128, True, 1e-6)
    assert r0[0] == "legacy" and r1[0] == "legacy"
    assert len(core_calls) == 1 and len(code_calls) == 10

    # JITTOR_VLLM_QK_FUSED=0 still returns None
    monkeypatch.setenv("JITTOR_VLLM_QK_FUSED", "0")
    assert layers._qk_norm_rope(pos, q, k, qw, kw, cache, 128, 128, True, 1e-6) is None

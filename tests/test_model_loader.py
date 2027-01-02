import types

from jittor_vllm import model_loader


def test_eager_model_loader_does_not_request_meta_storage():
    calls = []
    module = types.ModuleType("vllm.model_executor.model_loader.utils")
    module.record_metadata_for_reloading = lambda model: calls.append(model)

    assert model_loader.skip_layerwise_reload_metadata(module)
    marker = object()
    assert module.record_metadata_for_reloading(marker) is None
    assert calls == []
    assert not model_loader.skip_layerwise_reload_metadata(module)


# Exact pinned vLLM placeholder; this fixture has no tensor operations.
_STAGE_SOURCE = 'class StageMissingLayer(nn.Module):\n    def __init__(self, stage_name: str, module: nn.Module | None = None) -> None:\n        super().__init__()\n\n        self.stage_name = stage_name\n\n        # Don\'t register this as a child module in order to\n        # avoid missing keys when loading weights\n        self.__dict__["module"] = module\n\n    def __getattr__(self, name: str):\n        return getattr(self.__dict__["module"], name)\n\n    def __call__(self, *args, **kwargs):\n        raise RuntimeError(f"{self} should not be called")\n\n    def extra_repr(self) -> str:\n        return f"stage_name={self.stage_name!r}"\n'


def _stage_fixture(monkeypatch):
    import linecache
    from types import SimpleNamespace
    class Module:
        def __init__(self): pass
    name = 'vllm.model_executor.models.utils'
    filename = __file__ + ':pinned-stage'
    monkeypatch.setitem(linecache.cache, filename,
                        (len(_STAGE_SOURCE), None, _STAGE_SOURCE.splitlines(True), filename))
    namespace = {'nn': SimpleNamespace(Module=Module), '__name__': name}
    exec(compile(_STAGE_SOURCE, filename, 'exec'), namespace)
    module = types.ModuleType(name)
    module.StageMissingLayer = namespace['StageMissingLayer']
    monkeypatch.setattr(model_loader.jt, 'Module', Module, raising=False)
    return module, Module


def test_stage_binding_retains_metadata_and_existing_instances_on_rollback(monkeypatch):
    from uuid import uuid4
    from jittor.compat.transaction import runtime_hook
    module, Module = _stage_fixture(monkeypatch)
    original = module.StageMissingLayer
    original_methods = dict(vars(original))
    delegate = Module()
    delegate.answer = 42
    with runtime_hook(('stage-placeholder', uuid4().hex)) as owner:
        assert model_loader.patch_stage_missing_layer(module)
        candidate = module.StageMissingLayer
        assert not model_loader.patch_stage_missing_layer(module)
        assert module.StageMissingLayer is candidate
        layer = candidate('language_model', delegate)
        assert isinstance(layer, original)
        assert layer.module is delegate and layer.answer == 42
        assert not any(isinstance(value, Module) for value in vars(layer).values())
        assert candidate('empty').module is None
        assert dict(vars(original)) == original_methods
        import pytest
        with pytest.raises(RuntimeError, match='should not be called'):
            layer(None)
        owner.rollback()
    assert module.StageMissingLayer is original
    assert not hasattr(module, model_loader._STAGE_MARKER)
    assert layer.module is delegate and layer.answer == 42
    assert dict(vars(original)) == original_methods


import pytest


@pytest.mark.parametrize('method', ['__init__', '__getattr__', '__call__', 'extra_repr'])
def test_stage_source_drift_fails_before_class_replacement(monkeypatch, method):
    module, _ = _stage_fixture(monkeypatch)
    original = module.StageMissingLayer
    source = model_loader.inspect.getsource
    monkeypatch.setattr(model_loader.inspect, 'getsource',
                        lambda fn: source(fn) + ('# changed' if fn is getattr(original, method) else ''))
    with pytest.raises(RuntimeError, match='source/signature changed'):
        model_loader.patch_stage_missing_layer(module)
    assert module.StageMissingLayer is original
    assert not hasattr(module, model_loader._STAGE_MARKER)


@pytest.mark.parametrize('change', ['signature', 'module'])
def test_stage_identity_and_signature_drift_rejected(monkeypatch, change):
    module, _ = _stage_fixture(monkeypatch)
    original = module.StageMissingLayer
    if change == 'signature':
        def init(self, stage_name, module=None, new_argument=None): pass
        original.__init__ = init
    else:
        original.__module__ = 'another_library'
    with pytest.raises(RuntimeError, match='source/signature changed'):
        model_loader.patch_stage_missing_layer(module)
    assert module.StageMissingLayer is original


def test_stage_foreign_module_implementation_unchanged(monkeypatch):
    module, _ = _stage_fixture(monkeypatch)
    class Foreign: pass
    module.StageMissingLayer = Foreign
    assert not model_loader.patch_stage_missing_layer(module)
    assert module.StageMissingLayer is Foreign


def test_stage_rollback_reports_external_class_replacement(monkeypatch):
    from uuid import uuid4
    from jittor.compat.transaction import runtime_hook, TransactionConflict
    module, _ = _stage_fixture(monkeypatch)
    replacement = object()
    with pytest.raises(TransactionConflict):
        with runtime_hook(('stage-conflict', uuid4().hex)) as owner:
            assert model_loader.patch_stage_missing_layer(module)
            module.StageMissingLayer = replacement
            owner.rollback()
    assert module.StageMissingLayer is replacement


class _FakeShardedTensor:
    """Minimal NumPy-backed tensor implementing permute/reshape/slice/contiguous."""

    def __init__(self, array, *, storage_id=None, dtype=None):
        import numpy as np
        self._arr = np.ascontiguousarray(array)
        self._storage_id = id(self._arr) if storage_id is None else storage_id
        self.shape = self._arr.shape
        self.ndim = self._arr.ndim
        self.dtype = str(self._arr.dtype) if dtype is None else str(dtype)

    def numel(self):
        return int(self._arr.size)

    def permute(self, *dims):
        import numpy as np
        return _FakeShardedTensor(np.transpose(self._arr, dims), dtype=self.dtype)

    def reshape(self, shape):
        return _FakeShardedTensor(self._arr.reshape(shape), dtype=self.dtype)

    def __getitem__(self, item):
        return _FakeShardedTensor(self._arr[item], dtype=self.dtype)

    def contiguous(self):
        import numpy as np
        return _FakeShardedTensor(np.ascontiguousarray(self._arr), dtype=self.dtype)

    def stop_grad(self):
        return self

    def sync(self, wait=False):
        del wait
        return self

    def numpy(self):
        return self._arr


def _pack_fractal_nz_np(weight, *, dtype=None):
    import numpy as np
    n, k = weight.shape
    n_blocks = (n + 15) // 16
    k_blocks = (k + 15) // 16
    padded = np.zeros((n_blocks * 16, k_blocks * 16), dtype=weight.dtype)
    padded[:n, :k] = weight
    blocked = padded.reshape(n_blocks, 16, k_blocks, 16)
    packed = np.ascontiguousarray(np.transpose(blocked, (2, 0, 1, 3)))
    return _FakeShardedTensor(packed, dtype=dtype)


class _FakeShardedModel:
    def __init__(self, state_dict, modules):
        self._state = dict(state_dict)
        self._modules = list(modules)

    def state_dict(self):
        return dict(self._state)

    def named_modules(self):
        return list(self._modules)


def _fake_sharded_loader_module():
    mod = types.ModuleType("vllm.model_executor.model_loader.sharded_state_loader")
    recorded = []

    class ShardedStateLoader:
        @staticmethod
        def save_model(model, path, pattern=None, max_size=None):
            recorded.append({
                "model": model,
                "state": dict(model.state_dict()),
                "path": path,
                "pattern": pattern,
                "max_size": max_size,
            })
            return "SAVED"

    mod.ShardedStateLoader = ShardedStateLoader
    return mod, recorded


def test_unpack_acl_fractal_nz_exact_aligned_and_unaligned():
    import numpy as np
    for dtype in (np.float16, np.float32):
        for n, k in ((16, 16), (32, 48), (19, 35), (64, 17), (1, 1)):
            rng = np.random.default_rng(n * 1000 + k)
            orig = rng.standard_normal((n, k)).astype(dtype)
            packed = _pack_fractal_nz_np(orig)
            unpacked = model_loader._unpack_acl_fractal_nz(packed, n, k)
            assert tuple(unpacked.shape) == (n, k)
            assert np.array_equal(unpacked.numpy(), orig)


def test_unpack_acl_fractal_nz_rejects_invalid_shapes():
    import numpy as np
    packed = _pack_fractal_nz_np(np.zeros((32, 32), dtype=np.float16))
    for bad_n, bad_k in ((0, 32), (True, 32), (48, 32), (32, -1)):
        with pytest.raises(ValueError):
            model_loader._unpack_acl_fractal_nz(packed, bad_n, bad_k)
    with pytest.raises(ValueError):
        model_loader._unpack_acl_fractal_nz(_FakeShardedTensor(np.zeros((32, 32))), 32, 32)


def test_sharded_save_non_packed_model_delegates_verbatim():
    import numpy as np
    from types import SimpleNamespace
    mod, recorded = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)
    w = _FakeShardedTensor(np.ones((4, 4), dtype=np.float32))
    model = _FakeShardedModel({"layer.weight": w}, [("", object()), ("layer", SimpleNamespace(weight=w))])

    assert mod.ShardedStateLoader.save_model(model, "/tmp/out", pattern="p-{rank}", max_size=123) == "SAVED"
    assert len(recorded) == 1
    assert recorded[0]["model"] is model
    assert recorded[0]["pattern"] == "p-{rank}"
    assert recorded[0]["max_size"] == 123

    assert mod.ShardedStateLoader().save_model(model, "/tmp/out2") == "SAVED"
    assert recorded[1]["model"] is model


def test_sharded_save_restores_fractal_nz_bf16_nd_and_lm_head_weights():
    import numpy as np
    from types import SimpleNamespace
    mod, recorded = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)

    rng = np.random.default_rng(42)
    w_nz_orig = rng.standard_normal((19, 35)).astype(np.float16)
    w_nd_orig = rng.standard_normal((32, 16)).astype(np.float16)
    w_lm_orig = rng.standard_normal((48, 32)).astype(np.float16)
    w_norm = _FakeShardedTensor(np.ones((32,), dtype=np.float16))

    shared_nz = _pack_fractal_nz_np(w_nz_orig)
    lin_nz = SimpleNamespace(_acl_unquant_w_nz=shared_nz, _acl_unquant_n=19, _acl_unquant_k=35)
    lin_nz_alias = SimpleNamespace(_acl_unquant_w_nz=shared_nz, _acl_unquant_n=19, _acl_unquant_k=35)
    lin_nd = SimpleNamespace(_acl_unquant_bf16_w_nd=_FakeShardedTensor(w_nd_orig))
    lm_head = SimpleNamespace(_acl_lm_w_nz=_pack_fractal_nz_np(w_lm_orig), _acl_lm_n=48, _acl_lm_k=32)

    model = _FakeShardedModel(
        {
            "model.norm.weight": w_norm,
            "model.layers.0.qkv._acl_unquant_w_nz": shared_nz,
        },
        [
            ("", object()),
            ("model.layers.0.qkv", lin_nz),
            ("model.layers.0.qkv_alias", lin_nz_alias),
            ("model.layers.0.o_proj", lin_nd),
            ("lm_head", lm_head),
        ],
    )

    mod.ShardedStateLoader.save_model(model, "/tmp/shards")
    assert len(recorded) == 1
    st = recorded[0]["state"]
    assert set(st.keys()) == {
        "model.norm.weight",
        "model.layers.0.qkv.weight",
        "model.layers.0.qkv_alias.weight",
        "model.layers.0.o_proj.weight",
        "lm_head.weight",
    }
    assert st["model.layers.0.qkv.weight"] is st["model.layers.0.qkv_alias.weight"]
    assert np.array_equal(st["model.layers.0.qkv.weight"].numpy(), w_nz_orig)
    assert np.array_equal(st["model.layers.0.o_proj.weight"].numpy(), w_nd_orig)
    assert np.array_equal(st["lm_head.weight"].numpy(), w_lm_orig)


def test_sharded_save_fails_closed_for_lossy_or_released_acl_weights():
    import numpy as np
    from types import SimpleNamespace
    mod, _ = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)

    m_i8 = _FakeShardedModel({}, [("lin", SimpleNamespace(_acl_unquant_i8_w_nz=object()))])
    with pytest.raises(RuntimeError, match="ACL INT8"):
        mod.ShardedStateLoader.save_model(m_i8, "/tmp/shards")

    m_fp8 = _FakeShardedModel({}, [("lin", SimpleNamespace(_acl_fp8_mode="w8a16_nz"))])
    with pytest.raises(RuntimeError, match="ACL FP8"):
        mod.ShardedStateLoader.save_model(m_fp8, "/tmp/shards")

    empty = _FakeShardedTensor(np.zeros((0,), dtype=np.uint8))
    m_moe = _FakeShardedModel(
        {"moe.w13_weight": empty, "moe.w2_weight": empty},
        [("moe", SimpleNamespace(_acl_moe_packed=True))],
    )
    with pytest.raises(RuntimeError, match="JITTOR_ACL_MOE_KEEP_RAW_WEIGHTS=1"):
        mod.ShardedStateLoader.save_model(m_moe, "/tmp/shards")

    w13 = _FakeShardedTensor(np.ones((2, 4, 4), dtype=np.float16))
    w2 = _FakeShardedTensor(np.ones((2, 4, 4), dtype=np.float16))
    m_moe_kept = _FakeShardedModel(
        {"moe.w13_weight": w13, "moe.w2_weight": w2},
        [("moe", SimpleNamespace(_acl_moe_packed=True))],
    )
    assert mod.ShardedStateLoader.save_model(m_moe_kept, "/tmp/shards") == "SAVED"


def test_sharded_save_transaction_rollback_and_conflict():
    from uuid import uuid4
    from jittor.compat.transaction import runtime_hook, TransactionConflict
    mod, recorded = _fake_sharded_loader_module()
    orig_desc = mod.ShardedStateLoader.__dict__["save_model"]
    assert isinstance(orig_desc, staticmethod)

    for _ in range(4):
        with runtime_hook(("sharded-save-test", uuid4().hex)) as owner:
            assert model_loader.patch_sharded_state_loader(mod)
            assert not model_loader.patch_sharded_state_loader(mod)
            assert isinstance(mod.ShardedStateLoader.__dict__["save_model"], staticmethod)
            assert mod.ShardedStateLoader.__dict__["save_model"] is not orig_desc
            owner.rollback()
        assert mod.ShardedStateLoader.__dict__["save_model"] is orig_desc
        assert not getattr(mod.ShardedStateLoader, model_loader._SHARDED_SAVE_MARKER, False)
        assert mod.ShardedStateLoader().save_model(_FakeShardedModel({}, []), "/tmp/x") == "SAVED"
    assert len(recorded) == 4

    with pytest.raises(TransactionConflict):
        with runtime_hook(("sharded-save-conflict", uuid4().hex)) as owner:
            assert model_loader.patch_sharded_state_loader(mod)
            mod.ShardedStateLoader.save_model = staticmethod(lambda *a, **kw: "FOREIGN")
            owner.rollback()


class _StructuredFakeModule:
    """Minimal nn.Module-like container with a Mapping _modules dict and cycle support."""

    def __init__(self, *, weights=None):
        self._modules = {}
        self._weights = dict(weights or {})
        self.named_modules_calls = 0
        self.state_dict_calls = []

    def add_child(self, name, child):
        self._modules[name] = child
        setattr(self, name, child)
        return child

    def named_modules(self):
        self.named_modules_calls += 1
        seen = set()

        def _walk(prefix, cur):
            if id(cur) in seen:
                return
            seen.add(id(cur))
            yield prefix, cur
            for k, v in cur._modules.items():
                if v is not None:
                    sub = f"{prefix}.{k}" if prefix else k
                    yield from _walk(sub, v)

        return list(_walk("", self))

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        self.state_dict_calls.append((destination, prefix, keep_vars))
        out = {} if destination is None else destination
        ancestors = set()

        def _collect(cur_prefix, cur):
            if id(cur) in ancestors:
                return
            ancestors.add(id(cur))
            for k, v in cur._weights.items():
                out[f"{cur_prefix}{k}"] = v
            for k, child in cur._modules.items():
                if child is not None:
                    _collect(f"{cur_prefix}{k}.", child)
            ancestors.remove(id(cur))

        _collect(prefix, self)
        return out


def test_sharded_save_shared_module_alias_and_cycle_and_zero_extra_walks():
    import numpy as np
    mod, recorded = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)

    # Non-ACL model must not invoke named_modules() at all on structured modules.
    plain = _StructuredFakeModule()
    plain.add_child("layer", _StructuredFakeModule(weights={"weight": _FakeShardedTensor(np.ones((4, 4), dtype=np.float32))}))
    assert mod.ShardedStateLoader.save_model(plain, "/tmp/plain") == "SAVED"
    assert recorded[-1]["model"] is plain
    assert plain.named_modules_calls == 0

    # Shared module alias (z and a point to the same packed submodule) plus cycle.
    rng = np.random.default_rng(298)
    w_orig = rng.standard_normal((16, 16)).astype(np.float16)
    shared_mod = _StructuredFakeModule()
    shared_mod._acl_unquant_w_nz = _pack_fractal_nz_np(w_orig)
    shared_mod._acl_unquant_n = 16
    shared_mod._acl_unquant_k = 16

    root = _StructuredFakeModule()
    root.add_child("z", shared_mod)
    root.add_child("a", shared_mod)
    root.add_child("self_cycle", root)

    assert mod.ShardedStateLoader.save_model(root, "/tmp/alias") == "SAVED"
    st = recorded[-1]["state"]
    assert set(st.keys()) == {"z.weight", "a.weight"}
    assert st["a.weight"] is st["z.weight"]
    assert np.array_equal(st["a.weight"].numpy(), w_orig)
    assert root.named_modules_calls == 0


def test_sharded_save_proxy_forwards_destination_prefix_and_keep_vars():
    import numpy as np
    mod = types.ModuleType("vllm.model_executor.model_loader.sharded_state_loader")

    class _SpyLoader:
        @staticmethod
        def save_model(model, path, pattern=None, max_size=None):
            return model

    mod.ShardedStateLoader = _SpyLoader
    assert model_loader.patch_sharded_state_loader(mod)

    w_orig = np.arange(16 * 16, dtype=np.float16).reshape(16, 16)
    child = _StructuredFakeModule()
    child._acl_unquant_w_nz = _pack_fractal_nz_np(w_orig)
    child._acl_unquant_n = 16
    child._acl_unquant_k = 16

    root = _StructuredFakeModule()
    root.add_child("proj", child)

    proxy = _SpyLoader.save_model(root, "/tmp/spy")
    assert root.state_dict_calls == []
    dest = {}
    got = proxy.state_dict(destination=dest, prefix="net.", keep_vars=True)
    assert got is dest
    assert list(dest.keys()) == ["net.proj.weight"]
    assert np.array_equal(dest["net.proj.weight"].numpy(), w_orig)
    assert root.state_dict_calls == [(dest, "net.", True)]


def test_acl_fp8_shared_weight_packing_tracks_storage_group_repacks_fresh_and_evicts_cache(monkeypatch):
    from contextlib import nullcontext
    import gc
    import numpy as np
    from jittor_vllm import acl_fp8

    pack_calls = []

    def _fake_pack(w):
        pack_calls.append(w.shape)
        return _pack_fractal_nz_np(w.numpy())

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(acl_fp8.jt, "Var", _FakeShardedTensor, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_fp8, "jtk", types.SimpleNamespace(
        acl_pack_linear_weight=_fake_pack,
        acl_packed_linear=lambda *a, **kw: None,
    ))
    monkeypatch.setattr(acl_fp8, "_maybe_batched_load_gc", lambda *a, **kw: None)
    monkeypatch.setenv("JT_ACL_PACK_BF16_LINEAR", "1")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "off")

    class _LinearMethod:
        def apply(self, *a, **kw):
            return None

    fake_linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = _LinearMethod
    assert acl_fp8.patch_unquantized_linear_nz(fake_linear_mod)

    rng = np.random.default_rng(7)
    w_orig = rng.standard_normal((16, 16)).astype(np.float16)
    shared_w = _FakeShardedTensor(w_orig)

    lin_z = _StructuredFakeModule()
    lin_z.weight = shared_w
    lin_a = _StructuredFakeModule()
    lin_a.weight = shared_w

    method = _LinearMethod()
    method.process_weights_after_loading(lin_z)
    method.process_weights_after_loading(lin_a)
    assert len(pack_calls) == 2
    assert lin_a._acl_weight_storage_group == lin_z._acl_weight_storage_group

    # Verify weakref cache evicts immediately once shared_w is dropped.
    shared_id = id(shared_w)
    del shared_w
    gc.collect()
    assert shared_id not in acl_fp8._ACL_PACKED_WEIGHT_CACHE

    # And sharded save produces one shared unpacked tensor object for both keys.
    mod, recorded = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)
    root = _StructuredFakeModule()
    root.add_child("z", lin_z)
    root.add_child("a", lin_a)
    assert mod.ShardedStateLoader.save_model(root, "/tmp/shared_param") == "SAVED"
    st = recorded[-1]["state"]
    assert set(st.keys()) == {"z.weight", "a.weight"}
    assert st["a.weight"] is st["z.weight"]
    assert np.array_equal(st["a.weight"].numpy(), w_orig)


def test_sharded_save_packed_linear_sharing_live_unpacked_weight():
    import numpy as np
    import weakref
    mod, recorded = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)

    w_orig = np.arange(16 * 16, dtype=np.float16).reshape(16, 16)
    live_embed_w = _FakeShardedTensor(w_orig)

    embed = _StructuredFakeModule(weights={"weight": live_embed_w})
    proj = _StructuredFakeModule()
    proj._acl_unquant_w_nz = _pack_fractal_nz_np(w_orig)
    proj._acl_unquant_n = 16
    proj._acl_unquant_k = 16
    proj._acl_source_weight_ref = weakref.ref(live_embed_w)
    proj._acl_source_weight_version = None

    root = _StructuredFakeModule()
    root.add_child("embed", embed)
    root.add_child("proj", proj)
    assert mod.ShardedStateLoader.save_model(root, "/tmp/tied_live") == "SAVED"
    st = recorded[-1]["state"]
    assert set(st.keys()) == {"embed.weight", "proj.weight"}
    assert st["proj.weight"] is live_embed_w


def test_acl_fp8_mixed_nz_and_bf16_nd_and_storage_view_wrappers_share_alias_group(monkeypatch):
    from contextlib import nullcontext
    import gc
    import numpy as np
    from jittor_vllm import acl_fp8

    class _ViewableFakeTensor(_FakeShardedTensor):
        def __init__(self, array, *, base=None, dtype="bfloat16"):
            super().__init__(array)
            self.dtype = dtype
            self._base_ref = base

        def _storage_view_base_object(self):
            return self._base_ref

        def _storage_is_contiguous(self):
            return True

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(acl_fp8.jt, "Var", _ViewableFakeTensor, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "sync", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(acl_fp8, "jtk", types.SimpleNamespace(
        acl_pack_linear_weight=lambda w: _pack_fractal_nz_np(w.numpy(), dtype=w.dtype),
        acl_packed_linear=lambda *a, **kw: None,
        acl_bf16_matmul_all_reduce=lambda *a, **kw: None,
    ))
    monkeypatch.setattr(acl_fp8, "_maybe_batched_load_gc", lambda *a, **kw: None)
    monkeypatch.setenv("JT_ACL_PACK_BF16_LINEAR", "1")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "off")
    monkeypatch.setenv("JITTOR_VLLM_ACL_MC2", "1")
    monkeypatch.setenv("JITTOR_VLLM_ACL_MC2_MAX_TP", "2")

    class _LinearMethod:
        def apply(self, *a, **kw):
            return None

    fake_linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = _LinearMethod
    assert acl_fp8.patch_unquantized_linear_nz(fake_linear_mod)

    rng = np.random.default_rng(2983)
    w_orig = rng.standard_normal((32, 32)).astype(np.float16)
    base_w = _ViewableFakeTensor(w_orig, dtype="bfloat16")
    alias_w = _ViewableFakeTensor(w_orig, base=base_w, dtype="bfloat16")

    lin_a = _StructuredFakeModule()
    lin_a.weight = base_w
    lin_a.input_is_parallel = lin_a.reduce_results = True
    lin_a.tp_size = 2
    lin_a._acl_disable_mc2 = True  # FRACTAL_NZ

    lin_z = _StructuredFakeModule()
    lin_z.weight = alias_w  # distinct wrapper over same storage root
    lin_z.input_is_parallel = lin_z.reduce_results = True
    lin_z.tp_size = 2
    lin_z._acl_disable_mc2 = False  # MC2 BF16_ND

    method = _LinearMethod()
    method.process_weights_after_loading(lin_a)
    method.process_weights_after_loading(lin_z)
    assert hasattr(lin_a, "_acl_unquant_w_nz")
    assert hasattr(lin_z, "_acl_unquant_bf16_w_nd")
    assert lin_a._acl_weight_storage_group == lin_z._acl_weight_storage_group

    base_id = id(base_w)
    del base_w, alias_w

    mod, recorded = _fake_sharded_loader_module()
    assert model_loader.patch_sharded_state_loader(mod)
    root = _StructuredFakeModule()
    root.add_child("a", lin_a)
    root.add_child("z", lin_z)
    assert mod.ShardedStateLoader.save_model(root, "/tmp/mixed_alias") == "SAVED"
    st = recorded[-1]["state"]
    assert set(st.keys()) == {"a.weight", "z.weight"}
    assert st["a.weight"] is st["z.weight"]
    assert np.array_equal(st["a.weight"].numpy(), w_orig)

    # Once the layer holding the direct BF16_ND view is dropped, the weak cache evicts.
    del root, lin_a, lin_z, st, recorded[:]
    gc.collect()
    assert base_id not in acl_fp8._ACL_PACKED_WEIGHT_CACHE


def test_sharded_save_proxy_core_positional_recurse_false():
    import numpy as np

    class _CoreStyleModule:
        def __init__(self):
            self._modules = {}

        def add_child(self, name, child):
            self._modules[name] = child
            setattr(self, name, child)

        def state_dict(self, to=None, recurse=True, destination=None, prefix="", keep_vars=None):
            del to, keep_vars
            out = {} if destination is None else destination
            if not recurse:
                return out
            return out

    w_orig = np.ones((16, 16), dtype=np.float16)
    child = _StructuredFakeModule()
    child._acl_unquant_w_nz = _pack_fractal_nz_np(w_orig)
    child._acl_unquant_n = 16
    child._acl_unquant_k = 16

    root = _CoreStyleModule()
    root.add_child("proj", child)

    proxy = model_loader._StateDictProxy(root)
    assert list(proxy.state_dict(recurse=False)) == []
    assert list(proxy.state_dict(None, False)) == []
    assert list(proxy.state_dict(None, True)) == ["proj.weight"]


def test_sharded_save_overwrites_stale_destination_and_handles_inference_version_error(monkeypatch):
    from contextlib import nullcontext
    import numpy as np
    from jittor_vllm import acl_fp8

    class _InferenceFakeTensor(_FakeShardedTensor):
        @property
        def _version(self):
            raise RuntimeError("Inference tensors do not track version counter.")

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(acl_fp8.jt, "Var", _InferenceFakeTensor, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_fp8, "jtk", types.SimpleNamespace(
        acl_pack_linear_weight=lambda w: _pack_fractal_nz_np(w.numpy()),
        acl_packed_linear=lambda *a, **kw: None,
    ))
    monkeypatch.setattr(acl_fp8, "_maybe_batched_load_gc", lambda *a, **kw: None)
    monkeypatch.setenv("JT_ACL_PACK_BF16_LINEAR", "1")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "off")

    class _LinearMethod:
        def apply(self, *a, **kw):
            return None

    fake_linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = _LinearMethod
    assert acl_fp8.patch_unquantized_linear_nz(fake_linear_mod)

    w_orig = np.arange(16 * 16, dtype=np.float16).reshape(16, 16) + 1.0
    child = _StructuredFakeModule()
    child.weight = _InferenceFakeTensor(w_orig)
    _LinearMethod().process_weights_after_loading(child)
    assert hasattr(child, "_acl_unquant_w_nz")

    root = _StructuredFakeModule()
    root.add_child("big", child)
    stale_dest = {"p.big.weight": _FakeShardedTensor(np.zeros((16, 16), dtype=np.float16))}
    got = model_loader._StateDictProxy(root).state_dict(destination=stale_dest, prefix="p.")
    assert got is stale_dest
    assert np.array_equal(stale_dest["p.big.weight"].numpy(), w_orig)


def test_sharded_save_general_storage_graph_live_child_reshape_and_strided():
    import numpy as np
    import weakref

    class _StridedFakeTensor(_FakeShardedTensor):
        def __init__(self, flat_buf, shape, stride, offset=0, *, base=None, storage_id=None):
            self._buf = flat_buf
            self._off = int(offset)
            self._stride = tuple(int(s) for s in stride)
            self._base_obj = base
            self._storage_id = id(flat_buf) if storage_id is None else storage_id
            arr = np.lib.stride_tricks.as_strided(
                flat_buf[self._off:],
                shape=tuple(int(d) for d in shape),
                strides=tuple(int(s) * flat_buf.itemsize for s in self._stride),
            )
            self._arr = arr
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.dtype = str(flat_buf.dtype)

        def storage_offset(self):
            return self._off

        def stride(self):
            return self._stride

        def data_ptr(self):
            return int(self._buf.ctypes.data) + self._off * self._buf.itemsize

        def _storage_view_base_object(self):
            return self._base_obj

        def view(self, *shape):
            if shape == (-1,):
                return _StridedFakeTensor(self._buf, (int(self._arr.size),), (1,), self._off, base=self._base_obj or self, storage_id=self._storage_id)
            return _StridedFakeTensor(self._buf, shape, (int(shape[1]), 1), self._off, base=self._base_obj or self, storage_id=self._storage_id)

        def permute(self, *dims):
            out = np.ascontiguousarray(np.transpose(self._arr, dims))
            strides = tuple(s // out.itemsize for s in out.strides)
            return _StridedFakeTensor(out.reshape(-1), out.shape, strides, 0)

        def reshape(self, shape):
            out = np.ascontiguousarray(self._arr.reshape(shape))
            strides = tuple(s // out.itemsize for s in out.strides)
            return _StridedFakeTensor(out.reshape(-1), out.shape, strides, 0)

        def contiguous(self):
            out = np.ascontiguousarray(self._arr)
            strides = tuple(s // out.itemsize for s in out.strides)
            return _StridedFakeTensor(out.reshape(-1), out.shape, strides, 0)

        def as_strided(self, size, stride, storage_offset=0):
            return _StridedFakeTensor(self._buf, size, stride, storage_offset, base=self._base_obj or self, storage_id=self._storage_id)

    def _pack_strided(weight_np):
        packed_np = _pack_fractal_nz_np(weight_np).numpy()
        strides = tuple(s // packed_np.itemsize for s in packed_np.strides)
        return _StridedFakeTensor(packed_np.reshape(-1), packed_np.shape, strides, 0)

    rng = np.random.default_rng(2984)
    flat = np.ascontiguousarray(rng.standard_normal(64 * 32).astype(np.float16))
    big_t = _StridedFakeTensor(flat, (64, 32), (32, 1), 0)
    sub_t = _StridedFakeTensor(flat, (32, 32), (32, 1), 16 * 32, base=big_t)
    reshape_t = _StridedFakeTensor(flat, (32, 64), (64, 1), 0, base=big_t)
    stride2_t = _StridedFakeTensor(flat, (64, 16), (32, 2), 0, base=big_t)

    # 1) Packed parent + live child slice -> child re-anchored onto unpacked parent storage
    big_mod = _StructuredFakeModule()
    big_mod._acl_unquant_w_nz = _pack_strided(big_t.numpy())
    big_mod._acl_unquant_n = 64
    big_mod._acl_unquant_k = 32
    big_mod._acl_weight_storage_group = 9001
    big_mod._acl_source_root_ref = weakref.ref(big_t)
    big_mod._acl_source_view_sig = (0, (64, 32), (32, 1), "float16", None)

    sub_live = _StructuredFakeModule(weights={"weight": sub_t})
    root1 = _StructuredFakeModule()
    root1.add_child("big", big_mod)
    root1.add_child("sub", sub_live)
    st1 = model_loader._StateDictProxy(root1).state_dict()
    assert st1["sub.weight"]._storage_id == st1["big.weight"]._storage_id
    assert np.array_equal(st1["sub.weight"].numpy(), sub_t.numpy())
    assert np.array_equal(st1["big.weight"].numpy(), big_t.numpy())

    # 2) Packed parent + packed reshaped (32,64) + packed non-contiguous stride2 (64,16)
    re_mod = _StructuredFakeModule()
    re_mod._acl_unquant_w_nz = _pack_strided(reshape_t.numpy())
    re_mod._acl_unquant_n = 32
    re_mod._acl_unquant_k = 64
    re_mod._acl_weight_storage_group = 9001
    re_mod._acl_source_view_sig = (0, (32, 64), (64, 1), "float16", None)

    s2_mod = _StructuredFakeModule()
    s2_mod._acl_unquant_w_nz = _pack_strided(stride2_t.numpy())
    s2_mod._acl_unquant_n = 64
    s2_mod._acl_unquant_k = 16
    s2_mod._acl_weight_storage_group = 9001
    s2_mod._acl_source_view_sig = (0, (64, 16), (32, 2), "float16", None)

    root2 = _StructuredFakeModule()
    root2.add_child("big", big_mod)
    root2.add_child("re", re_mod)
    root2.add_child("s2", s2_mod)
    st2 = model_loader._StateDictProxy(root2).state_dict()
    assert st2["re.weight"]._storage_id == st2["big.weight"]._storage_id
    assert st2["s2.weight"]._storage_id == st2["big.weight"]._storage_id
    assert st2["re.weight"].shape == (32, 64)
    assert st2["s2.weight"].shape == (64, 16) and st2["s2.weight"].stride() == (32, 2)
    assert np.array_equal(st2["re.weight"].numpy(), reshape_t.numpy())
    assert np.array_equal(st2["s2.weight"].numpy(), stride2_t.numpy())


def test_acl_fp8_repack_after_inplace_mutation_never_reuses_stale_packed_weight(monkeypatch):
    from contextlib import nullcontext
    import numpy as np
    from jittor_vllm import acl_fp8

    class _InferenceMutableFakeTensor(_FakeShardedTensor):
        @property
        def _version(self):
            raise RuntimeError("Inference tensors do not track version counter.")

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(acl_fp8.jt, "Var", _InferenceMutableFakeTensor, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_fp8, "jtk", types.SimpleNamespace(
        acl_pack_linear_weight=lambda w: _pack_fractal_nz_np(w.numpy()),
        acl_packed_linear=lambda *a, **kw: None,
    ))
    monkeypatch.setattr(acl_fp8, "_maybe_batched_load_gc", lambda *a, **kw: None)
    monkeypatch.setenv("JT_ACL_PACK_BF16_LINEAR", "1")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "off")

    class _LinearMethod:
        def apply(self, *a, **kw):
            return None

    fake_linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = _LinearMethod
    assert acl_fp8.patch_unquantized_linear_nz(fake_linear_mod)

    buf = np.zeros((32, 32), dtype=np.float16)
    w = _InferenceMutableFakeTensor(buf)
    layer = _StructuredFakeModule()
    layer.weight = w
    method = _LinearMethod()
    method.process_weights_after_loading(layer)

    # Mutate the exact same backing array in-place (no version counter!) and repack.
    w._arr.fill(1.0)
    layer.weight = w
    method.process_weights_after_loading(layer)

    root = _StructuredFakeModule()
    root.add_child("proj", layer)
    st = model_loader._StateDictProxy(root).state_dict()
    assert np.array_equal(st["proj.weight"].numpy(), np.ones((32, 32), dtype=np.float16))


def test_sharded_save_version_mismatch_same_bits_unifies_and_diverged_bits_fail_closed():
    import numpy as np

    class _DescStridedTensor(_FakeShardedTensor):
        def __init__(self, flat_buf, shape, stride, offset=0, *, version=0, jt_sid=None, storage_id=None):
            self._buf = flat_buf
            self._off = int(offset)
            self._stride = tuple(int(s) for s in stride)
            self._ver = version
            self._jt_sid = jt_sid
            self._storage_id = id(flat_buf) if storage_id is None else storage_id
            arr = np.lib.stride_tricks.as_strided(
                flat_buf[self._off:],
                shape=tuple(int(d) for d in shape),
                strides=tuple(int(s) * flat_buf.itemsize for s in self._stride),
            )
            self._arr = arr
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.dtype = str(flat_buf.dtype)
            self.device = "cpu"

        @property
        def _version(self):
            return self._ver

        def storage_offset(self):
            return self._off

        def stride(self):
            return self._stride

        def element_size(self):
            return int(self._buf.itemsize)

        def data_ptr(self):
            return int(self._buf.ctypes.data) + self._off * self._buf.itemsize

        def _saved_storage_version(self):
            return [1, self._jt_sid, self._ver] if self._jt_sid is not None else None

        def permute(self, *dims):
            out = np.ascontiguousarray(np.transpose(self._arr, dims))
            strides = tuple(s // out.itemsize for s in out.strides)
            return _DescStridedTensor(out.reshape(-1), out.shape, strides, 0)

        def reshape(self, shape):
            out = np.ascontiguousarray(self._arr.reshape(shape))
            strides = tuple(s // out.itemsize for s in out.strides)
            return _DescStridedTensor(out.reshape(-1), out.shape, strides, 0)

        def contiguous(self):
            out = np.ascontiguousarray(self._arr)
            strides = tuple(s // out.itemsize for s in out.strides)
            return _DescStridedTensor(out.reshape(-1), out.shape, strides, 0)

        def as_strided(self, size, stride, storage_offset=0):
            return _DescStridedTensor(self._buf, size, stride, storage_offset, storage_id=self._storage_id)

    def _pack_desc(arr_np):
        packed_np = _pack_fractal_nz_np(arr_np).numpy()
        strides = tuple(s // packed_np.itemsize for s in packed_np.strides)
        return _DescStridedTensor(packed_np.reshape(-1), packed_np.shape, strides, 0)

    rng = np.random.default_rng(2985)
    flat = np.ascontiguousarray(rng.standard_normal(64 * 32).astype(np.float16))
    big_t = _DescStridedTensor(flat, (64, 32), (32, 1), 0, version=0, jt_sid=777000)
    # Different _version (1 vs 0), NO base pointer, matched via ABA-free Tier 1 jt_sid!
    sub_t = _DescStridedTensor(flat, (32, 32), (32, 1), 16 * 32, version=1, jt_sid=777000)

    big_mod = _StructuredFakeModule()
    big_mod._acl_unquant_w_nz = _pack_desc(big_t.numpy())
    big_mod._acl_unquant_n = 64
    big_mod._acl_unquant_k = 32
    big_mod._acl_source_jt_sid = 777000
    big_mod._acl_source_view_sig = (0, (64, 32), (32, 1), "float16", 0)

    sub_live = _StructuredFakeModule(weights={"weight": sub_t})
    root = _StructuredFakeModule()
    root.add_child("big", big_mod)
    root.add_child("sub", sub_live)
    st = model_loader._StateDictProxy(root).state_dict()
    assert st["sub.weight"]._storage_id == st["big.weight"]._storage_id
    assert np.array_equal(st["sub.weight"].numpy(), sub_t.numpy())

    # 0-D scalar view (shape=(), stride=()) sharing storage via Tier 1 jt_sid is also re-anchored!
    scalar_t = _DescStridedTensor(flat, (), (), 9, version=0, jt_sid=777000)
    root_sc = _StructuredFakeModule()
    root_sc.add_child("big", big_mod)
    root_sc.add_child("aux_mod", _StructuredFakeModule(weights={"weight": scalar_t}))
    st_sc = model_loader._StateDictProxy(root_sc).state_dict()
    assert st_sc["aux_mod.weight"]._storage_id == st_sc["big.weight"]._storage_id
    assert st_sc["aux_mod.weight"].shape == ()
    assert np.array_equal(st_sc["aux_mod.weight"].numpy(), scalar_t.numpy())

    # Distinct Tier 1 jt_sid with identical bytes & same raw address MUST NOT merge (ABA-free)!
    zero_flat = np.zeros(32 * 32, dtype=np.float16)
    a_mod = _StructuredFakeModule()
    a_mod._acl_unquant_w_nz = _pack_desc(zero_flat.reshape(32, 32))
    a_mod._acl_unquant_n = 32
    a_mod._acl_unquant_k = 32
    a_mod._acl_source_jt_sid = 777010
    a_mod._acl_source_view_sig = (0, (32, 32), (32, 1), "float16", 0)
    b_live = _DescStridedTensor(zero_flat, (32, 32), (32, 1), 0, version=0, jt_sid=777011)
    root_aba = _StructuredFakeModule()
    root_aba.add_child("a", a_mod)
    root_aba.add_child("b", _StructuredFakeModule(weights={"weight": b_live}))
    st_aba = model_loader._StateDictProxy(root_aba).state_dict()
    assert st_aba["b.weight"] is b_live
    assert st_aba["a.weight"]._storage_id != st_aba["b.weight"]._storage_id

    # If live child's values genuinely diverged after packing big, fail closed
    # before writing shards rather than silently overwriting or emitting an
    # unreloadable duplicate key.
    flat_div = flat.copy()
    big_mod_div = _StructuredFakeModule()
    big_mod_div._acl_unquant_w_nz = _pack_desc(flat_div.reshape(64, 32))
    big_mod_div._acl_unquant_n = 64
    big_mod_div._acl_unquant_k = 32
    big_mod_div._acl_source_jt_sid = 777001
    big_mod_div._acl_source_view_sig = (0, (64, 32), (32, 1), "float16", 0)

    flat_div[16 * 32:48 * 32] = np.float16(99.0)
    sub_div = _DescStridedTensor(flat_div, (32, 32), (32, 1), 16 * 32, version=1, jt_sid=777001)
    root_div = _StructuredFakeModule()
    root_div.add_child("big", big_mod_div)
    root_div.add_child("sub", _StructuredFakeModule(weights={"weight": sub_div}))
    with pytest.raises(RuntimeError, match="diverged after ACL weight packing"):
        model_loader._StateDictProxy(root_div).state_dict()

    # Partially overlapping contiguous slices (e.g. table[:48] live + table[16:64] packed):
    # editing private non-overlapping rows succeeds, while editing shared rows fails closed.
    flat_ov = flat.copy()
    head_ov = _StructuredFakeModule()
    head_ov._acl_unquant_w_nz = _pack_desc(flat_ov[16 * 32:].reshape(48, 32))
    head_ov._acl_unquant_n = 48
    head_ov._acl_unquant_k = 32
    head_ov._acl_source_jt_sid = 777002
    head_ov._acl_source_view_sig = (16 * 32, (48, 32), (32, 1), "float16", 0)

    flat_ov[:16 * 32] = np.float16(7.0)  # private rows only
    emb_priv = _DescStridedTensor(flat_ov, (48, 32), (32, 1), 0, version=1, jt_sid=777002)
    root_priv = _StructuredFakeModule()
    root_priv.add_child("emb", _StructuredFakeModule(weights={"weight": emb_priv}))
    root_priv.add_child("head", head_ov)
    st_priv = model_loader._StateDictProxy(root_priv).state_dict()
    assert np.array_equal(st_priv["emb.weight"].numpy()[16:], st_priv["head.weight"].numpy()[:32])

    flat_ov[16 * 32:48 * 32] = np.float16(88.0)  # shared overlapping rows diverged
    emb_shared_div = _DescStridedTensor(flat_ov, (48, 32), (32, 1), 0, version=2, jt_sid=777002)
    root_ov_div = _StructuredFakeModule()
    root_ov_div.add_child("emb", _StructuredFakeModule(weights={"weight": emb_shared_div}))
    root_ov_div.add_child("head", head_ov)
    with pytest.raises(RuntimeError, match="overlapping shared storage diverged"):
        model_loader._StateDictProxy(root_ov_div).state_dict()


def test_acl_fp8_tier3_rebind_and_aba_do_not_alias_independent_storages(monkeypatch):
    from contextlib import nullcontext
    import numpy as np
    from jittor_vllm import acl_fp8

    class _RebindableFakeTensor(_FakeShardedTensor):
        def __init__(self, array, ptr):
            super().__init__(array)
            self._ptr = int(ptr)
            self.device = "cpu"

        def data_ptr(self):
            return self._ptr

    monkeypatch.setattr(acl_fp8, "_acl_active", lambda _jt: True)
    monkeypatch.setattr(acl_fp8.jt, "Var", _RebindableFakeTensor, raising=False)
    monkeypatch.setattr(acl_fp8.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(acl_fp8, "jtk", types.SimpleNamespace(
        acl_pack_linear_weight=lambda w: _pack_fractal_nz_np(w.numpy()),
        acl_packed_linear=lambda *a, **kw: None,
    ))
    monkeypatch.setattr(acl_fp8, "_maybe_batched_load_gc", lambda *a, **kw: None)
    monkeypatch.setenv("JT_ACL_PACK_BF16_LINEAR", "1")
    monkeypatch.setenv("JITTOR_ACL_LINEAR_MODE", "off")

    class _LinearMethod:
        def apply(self, *a, **kw):
            return None

    fake_linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = _LinearMethod
    assert acl_fp8.patch_unquantized_linear_nz(fake_linear_mod)

    zeros = np.zeros((32, 32), dtype=np.float16)
    w = _RebindableFakeTensor(zeros, ptr=0x10000)
    lin_a = _StructuredFakeModule()
    lin_a.weight = w
    lin_b = _StructuredFakeModule()

    method = _LinearMethod()
    method.process_weights_after_loading(lin_a)
    # Rebind the exact same wrapper object to a different storage address (simulates w.set_(other)).
    w._ptr = 0x20000
    lin_b.weight = w
    method.process_weights_after_loading(lin_b)
    assert lin_a._acl_weight_storage_group != lin_b._acl_weight_storage_group

    root = _StructuredFakeModule()
    root.add_child("a", lin_a)
    root.add_child("b", lin_b)
    st = model_loader._StateDictProxy(root).state_dict()
    assert st["a.weight"] is not st["b.weight"]
    assert st["a.weight"]._storage_id != st["b.weight"]._storage_id


def test_sharded_save_tier2_live_dev_ptr_and_fail_closed_boundaries(monkeypatch):
    import numpy as np

    # 1) Tier 2 live token with distinct _cdata (e.g. DLPack wrapper) links via live_dev_ptr.
    class _AliveToken:
        def __init__(self, cdata, dev_s, sptr, alive=True):
            self.cdata = cdata
            self.dev_s = dev_s
            self.sptr = sptr
            self._alive = alive

        def is_alive(self):
            return self._alive

    class _FakeStorage:
        def __init__(self, cdata, ptr):
            self._cdata = cdata
            self._ptr = ptr

        def data_ptr(self):
            return self._ptr

        def nbytes(self):
            return 2048

    class _DlpackFakeTensor(_FakeShardedTensor):
        def __init__(self, flat_buf, shape, stride, offset, cdata, ptr, storage_id=None):
            self._buf = flat_buf
            self._off = int(offset)
            self._stride = tuple(int(s) for s in stride)
            self._st = _FakeStorage(cdata, ptr)
            self._storage_id = id(flat_buf) if storage_id is None else storage_id
            arr = np.lib.stride_tricks.as_strided(
                flat_buf[self._off:],
                shape=tuple(int(d) for d in shape),
                strides=tuple(int(s) * flat_buf.itemsize for s in self._stride),
            )
            self._arr = arr
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.dtype = str(flat_buf.dtype)
            self.device = "cpu"

        def untyped_storage(self):
            return self._st

        def storage_offset(self):
            return self._off

        def stride(self):
            return self._stride

        def element_size(self):
            return int(self._buf.itemsize)

        def permute(self, *dims):
            out = np.ascontiguousarray(np.transpose(self._arr, dims))
            strides = tuple(s // out.itemsize for s in out.strides)
            return _DlpackFakeTensor(out.reshape(-1), out.shape, strides, 0, self._st._cdata, int(out.ctypes.data))

        def reshape(self, shape):
            out = np.ascontiguousarray(self._arr.reshape(shape))
            strides = tuple(s // out.itemsize for s in out.strides)
            return _DlpackFakeTensor(out.reshape(-1), out.shape, strides, 0, self._st._cdata, int(out.ctypes.data))

        def contiguous(self):
            out = np.ascontiguousarray(self._arr)
            strides = tuple(s // out.itemsize for s in out.strides)
            return _DlpackFakeTensor(out.reshape(-1), out.shape, strides, 0, self._st._cdata, int(out.ctypes.data))

        def as_strided(self, size, stride, storage_offset=0):
            return _DlpackFakeTensor(
                self._buf, size, stride, storage_offset, self._st._cdata, self._st._ptr, storage_id=self._storage_id
            )

    def _pack_dl(arr_np):
        packed_np = _pack_fractal_nz_np(arr_np).numpy()
        strides = tuple(s // packed_np.itemsize for s in packed_np.strides)
        return _DlpackFakeTensor(packed_np.reshape(-1), packed_np.shape, strides, 0, 9999, int(packed_np.ctypes.data))

    rng = np.random.default_rng(2987)
    flat = np.ascontiguousarray(rng.standard_normal(32 * 32).astype(np.float16))
    shared_ptr = int(flat.ctypes.data)
    big_mod = _StructuredFakeModule()
    big_mod._acl_unquant_w_nz = _pack_dl(flat.reshape(32, 32))
    big_mod._acl_unquant_n = 32
    big_mod._acl_unquant_k = 32
    big_mod._acl_weight_storage_group = 8801
    big_mod._acl_source_storage_token = _AliveToken(cdata=1111, dev_s="cpu", sptr=shared_ptr, alive=True)
    big_mod._acl_source_view_sig = (0, (32, 32), (32, 1), "float16", 0)

    # Distinct _cdata (2222 != 1111), same live data_ptr -> must unify while alive!
    sub_dl = _DlpackFakeTensor(flat, (16, 32), (32, 1), 0, cdata=2222, ptr=shared_ptr)
    root = _StructuredFakeModule()
    root.add_child("big", big_mod)
    root.add_child("sub", _StructuredFakeModule(weights={"weight": sub_dl}))
    st = model_loader._StateDictProxy(root).state_dict()
    assert st["sub.weight"]._storage_id == st["big.weight"]._storage_id
    assert np.array_equal(st["sub.weight"].numpy(), sub_dl.numpy())

    # Once the Tier 2 token is dead (alive=False), it must NOT match a recycled ptr!
    big_mod._acl_source_storage_token = _AliveToken(cdata=1111, dev_s="cpu", sptr=shared_ptr, alive=False)
    st_dead = model_loader._StateDictProxy(root).state_dict()
    assert st_dead["sub.weight"] is sub_dl
    assert st_dead["sub.weight"]._storage_id != st_dead["big.weight"]._storage_id

    # Peer token (borrowed child packed before owning parent) links while peer is alive,
    # and stops linking once peer dies.
    big_mod._acl_source_peer_tokens = (_AliveToken(cdata=2222, dev_s="cpu", sptr=shared_ptr, alive=True),)
    st_peer = model_loader._StateDictProxy(root).state_dict()
    assert st_peer["sub.weight"]._storage_id == st_peer["big.weight"]._storage_id
    big_mod._acl_source_peer_tokens = (_AliveToken(cdata=2222, dev_s="cpu", sptr=shared_ptr, alive=False),)
    st_peer_dead = model_loader._StateDictProxy(root).state_dict()
    assert st_peer_dead["sub.weight"] is sub_dl
    assert st_peer_dead["sub.weight"]._storage_id != st_peer_dead["big.weight"]._storage_id

    # _TorchStorageAliasEntry separates StorageImpl liveness (is_alive -> cdata
    # stays valid across share_memory_/resize_) from allocation pointer validity
    # (live_data_ptr -> returns 0 once data_ptr moves, preventing stale-ptr ABA).
    from jittor_vllm import acl_fp8
    cur_ptr = [0x1000]
    use_cnt = [2]
    freed = []
    entry = acl_fp8._TorchStorageAliasEntry(
        cdata=5555,
        dev_s="cpu",
        sptr=0x1000,
        wptr=77,
        free_fn=lambda p: freed.append(p),
        use_count_fn=lambda p: use_cnt[0],
        upgrade_fn=lambda p: types.SimpleNamespace(data_ptr=lambda: cur_ptr[0]),
    )
    assert entry.is_alive() is True
    assert entry.live_data_ptr() == 0x1000
    cur_ptr[0] = 0x2000  # simulates storage.resize_() / share_memory_() moving allocation
    assert entry.is_alive() is True
    assert entry.live_data_ptr() == 0
    assert freed == []
    use_cnt[0] = 0  # StorageImpl finally released
    assert entry.is_alive() is False
    assert entry.live_data_ptr() == 0
    assert freed == [77]

    # Same StorageImpl whose data_ptr moved keeps ("cdata", cdata) alive on the
    # module's own token, while dropping stale ("live_dev_ptr", ...) so an
    # unrelated tensor reusing the old address cannot collide. Meanwhile a
    # peer token stops emitting keys once the peer's data_ptr moves away.
    class _MovedToken:
        def __init__(self, cdata, dev_s, sptr, alive=True, live_ptr=None):
            self.cdata = cdata
            self.dev_s = dev_s
            self.sptr = sptr
            self._alive = alive
            self._live_ptr = sptr if live_ptr is None else live_ptr

        def is_alive(self):
            return self._alive

        def live_data_ptr(self):
            return self._live_ptr if self._alive else 0

    big_mod._acl_source_storage_token = _MovedToken(
        cdata=1111, dev_s="cpu", sptr=shared_ptr, alive=True, live_ptr=0
    )
    big_mod._acl_source_peer_tokens = ()
    # Same cdata=1111 at moved ptr=0x99990000 -> must STILL unify via ("cdata", 1111).
    sub_moved_same = _DlpackFakeTensor(flat, (16, 32), (32, 1), 0, cdata=1111, ptr=0x99990000)
    root_moved_same = _StructuredFakeModule()
    root_moved_same.add_child("big", big_mod)
    root_moved_same.add_child("sub", _StructuredFakeModule(weights={"weight": sub_moved_same}))
    st_moved_same = model_loader._StateDictProxy(root_moved_same).state_dict()
    assert st_moved_same["sub.weight"]._storage_id == st_moved_same["big.weight"]._storage_id

    # Distinct cdata=3333 reusing old shared_ptr -> must NOT collide (no ABA).
    sub_recycled = _DlpackFakeTensor(flat, (16, 32), (32, 1), 0, cdata=3333, ptr=shared_ptr)
    root_recycled = _StructuredFakeModule()
    root_recycled.add_child("big", big_mod)
    root_recycled.add_child("sub", _StructuredFakeModule(weights={"weight": sub_recycled}))
    st_recycled = model_loader._StateDictProxy(root_recycled).state_dict()
    assert st_recycled["sub.weight"] is sub_recycled
    assert st_recycled["sub.weight"]._storage_id != st_recycled["big.weight"]._storage_id

    # Peer token whose data_ptr moved (share_memory_/resize_) keeps ("cdata", cdata)
    # linked to that exact live StorageImpl while dropping stale ("live_dev_ptr", ...)
    # so recycled addresses under a distinct _cdata cannot collide.
    big_mod._acl_source_storage_token = _MovedToken(
        cdata=9999, dev_s="cpu", sptr=shared_ptr, alive=False, live_ptr=0
    )
    big_mod._acl_source_peer_tokens = (
        _MovedToken(cdata=1111, dev_s="cpu", sptr=shared_ptr, alive=True, live_ptr=0),
    )
    st_peer_moved = model_loader._StateDictProxy(root_moved_same).state_dict()
    assert st_peer_moved["sub.weight"]._storage_id == st_peer_moved["big.weight"]._storage_id
    st_peer_recycled = model_loader._StateDictProxy(root_recycled).state_dict()
    assert st_peer_recycled["sub.weight"] is sub_recycled
    assert st_peer_recycled["sub.weight"]._storage_id != st_peer_recycled["big.weight"]._storage_id

    # copy/deepcopy/pickle of _TorchStorageAliasEntry and ACL group/ref wrappers
    # must fail closed with TypeError rather than duplicating native weak handles
    # or silently corrupting shared-storage topologies across copies.
    import copy as _copy
    import pickle as _pickle
    import weakref as _weakref
    freed_copy = []
    orig_tok = acl_fp8._TorchStorageAliasEntry(
        cdata=8888, dev_s="cpu", sptr=0x4000, wptr=99,
        free_fn=lambda p: freed_copy.append(p),
        use_count_fn=lambda p: 2,
    )
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _copy.copy(orig_tok)
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _copy.deepcopy(orig_tok)
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _pickle.dumps(orig_tok)
    orig_tok.release()
    assert freed_copy == [99]

    sg_a = acl_fp8._AclStorageGroup(501)
    sg_b = acl_fp8._AclStorageGroup(501)
    assert sg_a == sg_b and hash(sg_a) == hash(sg_b)
    assert _copy.copy(sg_a) is sg_a
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _copy.deepcopy(sg_a)
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _pickle.dumps(sg_a)
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _copy.deepcopy(acl_fp8._AclSourceJtSid(77))
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _pickle.dumps(acl_fp8._AclSourceJtSid(77))

    class _Anchor:
        pass

    anchor_obj = _Anchor()
    dref = acl_fp8._AclDetachedRef(_weakref.ref(anchor_obj))
    assert dref() is anchor_obj
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _copy.deepcopy(dref)
    with pytest.raises(TypeError, match="ACL-packed modules"):
        _pickle.dumps(dref)

    # Non-resizable/external weight packed without an already-tracked owner fails closed.
    borrowed_mod = _StructuredFakeModule()
    borrowed_mod._acl_unquant_w_nz = big_mod._acl_unquant_w_nz
    borrowed_mod._acl_unquant_n = 32
    borrowed_mod._acl_unquant_k = 32
    borrowed_mod._acl_source_untracked_borrowed = True
    borrowed_root = _StructuredFakeModule()
    borrowed_root.add_child("sub", borrowed_mod)
    with pytest.raises(RuntimeError, match="non-resizable/external"):
        model_loader._validate_acl_sharded_save(borrowed_root)
    with pytest.raises(RuntimeError, match="non-resizable/external"):
        model_loader._StateDictProxy(borrowed_root).state_dict()

    # Packed source weight carrying deferred conj/neg view flags fails closed.
    neg_src_mod = _StructuredFakeModule()
    neg_src_mod._acl_unquant_w_nz = big_mod._acl_unquant_w_nz
    neg_src_mod._acl_unquant_n = 32
    neg_src_mod._acl_unquant_k = 32
    neg_src_mod._acl_source_unsupported_view = "conjugate/negative view"
    neg_src_root = _StructuredFakeModule()
    neg_src_root.add_child("proj", neg_src_mod)
    with pytest.raises(RuntimeError, match="conjugate/negative"):
        model_loader._validate_acl_sharded_save(neg_src_root)
    with pytest.raises(RuntimeError, match="conjugate/negative"):
        model_loader._StateDictProxy(neg_src_root).state_dict()

    # Owner-first O(1) ptr_cache lookup propagates the owner's weak peer token
    # across shared borrowed _cdata layers without gc.get_objects() scanning,
    # while an earlier discarded untracked_borrowed pack never poisons caches.
    class _FakeWeakStorage:
        def __init__(self, cdata, ptr, resizable):
            self._cdata = cdata
            self._ptr = ptr
            self._resizable = resizable

        def data_ptr(self):
            return self._ptr

        def resizable(self):
            return self._resizable

        def _weak_ref(self):
            return self._cdata

        @classmethod
        def _free_weak_ref(cls, wptr):
            pass

        @classmethod
        def _new_with_weak_ptr(cls, wptr):
            return cls(wptr, shared_ptr, wptr == 7001)

    class _FakeWeakTensor:
        def __init__(self, st):
            self._st = st
            self.device = "cpu"
            self.shape = (32, 32)
            self.dtype = "bfloat16"

        def untyped_storage(self):
            return self._st

    owner_st = _FakeWeakStorage(7001, shared_ptr, True)
    child_st = _FakeWeakStorage(7002, shared_ptr, False)
    fake_c = types.SimpleNamespace(_storage_Use_Count=lambda wp: 2)
    monkeypatch.setitem(acl_fp8.sys.modules, "torch", types.SimpleNamespace(_C=fake_c))
    try:
        # Discarded untracked_borrowed pack must not poison _ACL_TORCH_STORAGE_CACHE
        # for a subsequent owner-first pack of the same borrowed _cdata.
        _, g_fb, t_fb, p_fb, _, _, fb_only = acl_fp8._pack_acl_weight_with_storage_meta(_FakeWeakTensor(child_st), lambda x: x)
        assert fb_only is True
        assert 7002 not in acl_fp8._ACL_TORCH_STORAGE_CACHE
        assert ("cpu", shared_ptr) not in acl_fp8._ACL_TORCH_STORAGE_PTR_CACHE
        assert p_fb == ()
        _, g0, t0, p0, _, _, fb0 = acl_fp8._pack_acl_weight_with_storage_meta(_FakeWeakTensor(owner_st), lambda x: x)
        _, g1, t1, p1, _, _, fb1 = acl_fp8._pack_acl_weight_with_storage_meta(_FakeWeakTensor(child_st), lambda x: x)
        _, g2, t2, p2, _, _, fb2 = acl_fp8._pack_acl_weight_with_storage_meta(_FakeWeakTensor(child_st), lambda x: x)
        assert (fb0, fb1, fb2) == (False, False, False)
        assert g0 == g1 == g2 and g0 != g_fb
        assert p1 == (t0,) and p2 == (t0,)

        # Peer storage_group_id remains in _packed_storage_keys_and_layout even
        # after both weak StorageImpl tokens expire.
        dead_peer = acl_fp8._TorchStorageAliasEntry(
            cdata=7003, dev_s="cpu", sptr=shared_ptr, wptr=7003,
            free_fn=lambda wp: None, use_count_fn=lambda wp: 0,
            storage_group_id=9191,
        )
        dead_own = acl_fp8._TorchStorageAliasEntry(
            cdata=7004, dev_s="cpu", sptr=shared_ptr, wptr=7004,
            free_fn=lambda wp: None, use_count_fn=lambda wp: 0,
            storage_group_id=9192,
        )
        dead_mod = _StructuredFakeModule()
        dead_mod._acl_weight_storage_group = 9192
        dead_mod._acl_source_storage_token = dead_own
        dead_mod._acl_source_peer_tokens = (dead_peer,)
        dead_keys, _ = model_loader._packed_storage_keys_and_layout(
            dead_mod, big_mod._acl_unquant_w_nz, (32, 32)
        )
        assert ("sg", 9191) in dead_keys and ("sg", 9192) in dead_keys
        assert ("cdata", 7003) not in dead_keys and ("cdata", 7004) not in dead_keys
    finally:
        acl_fp8._ACL_TORCH_STORAGE_CACHE.pop(7001, None)
        acl_fp8._ACL_TORCH_STORAGE_CACHE.pop(7002, None)
        acl_fp8._ACL_TORCH_STORAGE_PTR_CACHE.pop(("cpu", shared_ptr), None)

    # _flat_uint8_view / _tensors_bit_equal normalize contiguous 1-element
    # tensors whose stride(-1) != 1 (e.g. w[:1, 0] with shape (1,), stride (32,)).
    class _Strided1ElemFakeTensor:
        def __init__(self, raw_u16, shape, stride, offset=0, dtype="bfloat16"):
            self._buf = raw_u16
            self.shape = tuple(shape)
            self._stride = tuple(stride)
            self._off = int(offset)
            self.dtype = dtype
            self.device = "cpu"

        def is_contiguous(self):
            return model_loader._is_contiguous_stride(self.shape, self._stride)

        def numel(self):
            return int(np.prod(self.shape)) if self.shape else 1

        def contiguous(self):
            return self

        def storage_offset(self):
            return self._off

        def stride(self):
            return self._stride

        def as_strided(self, size, stride, storage_offset):
            return _Strided1ElemFakeTensor(self._buf, size, stride, storage_offset, self.dtype)

        def reshape(self, *shape):
            # Mirror PyTorch: reshape(-1) preserves non-unit stride on 1-elem view.
            return _Strided1ElemFakeTensor(self._buf, (1,), self._stride, self._off, self.dtype)

        def view(self, arg):
            if arg == "uint8":
                if self._stride and self._stride[-1] != 1:
                    raise RuntimeError("self.stride(-1) must be 1 to view as uint8")
                n = int(np.prod(self.shape)) if self.shape else 1
                sub = self._buf[self._off:self._off + n].view(np.uint8)
                return _Strided1ElemFakeTensor(sub, (sub.size,), (1,), 0, "uint8")
            return self

    raw_u16 = np.arange(64, dtype=np.uint16)
    s_a = _Strided1ElemFakeTensor(raw_u16, (1,), (32,), offset=5, dtype="bfloat16")
    s_b = _Strided1ElemFakeTensor(raw_u16.copy(), (1,), (32,), offset=5, dtype="bfloat16")
    s_diff = _Strided1ElemFakeTensor(raw_u16, (1,), (32,), offset=6, dtype="bfloat16")
    fake_u8_torch = types.SimpleNamespace(
        uint8="uint8",
        equal=lambda x, y: bool(np.array_equal(x._buf, y._buf)),
    )
    monkeypatch.setitem(model_loader.sys.modules, "torch", fake_u8_torch)
    assert model_loader._tensors_bit_equal(s_a, s_b) is True
    assert model_loader._tensors_bit_equal(s_a, s_diff) is False
    u8_view = model_loader._flat_uint8_view(s_a, "uint8")
    assert u8_view is not None and u8_view.dtype == "uint8"
    assert np.array_equal(u8_view._buf, raw_u16[5:6].view(np.uint8))

    # Live conjugate/negative view or cross-dtype buffer aliasing an ACL-packed
    # weight must fail closed with an explicit RuntimeError rather than silently
    # emitting an unlinked shard or relying on private PyTorch view ops.
    class _NegLiveView(_DlpackFakeTensor):
        def is_neg(self):
            return True

    neg_live = _NegLiveView(flat, (16, 32), (32, 1), 0, cdata=1111, ptr=shared_ptr)
    root_neg = _StructuredFakeModule()
    root_neg.add_child("big", big_mod)
    root_neg.add_child("neg_view", _StructuredFakeModule(weights={"weight": neg_live}))
    with pytest.raises(RuntimeError, match="conjugate/negative"):
        model_loader._StateDictProxy(root_neg).state_dict()

    f32_flat = np.ascontiguousarray(flat.view(np.float32))
    cross_dt = _DlpackFakeTensor(f32_flat, (8, 32), (32, 1), 0, cdata=1111, ptr=shared_ptr)
    root_xdt = _StructuredFakeModule()
    root_xdt.add_child("big", big_mod)
    root_xdt.add_child("aux", _StructuredFakeModule(weights={"weight": cross_dt}))
    with pytest.raises(RuntimeError, match="mixed dtypes"):
        model_loader._StateDictProxy(root_xdt).state_dict()


def test_eager_layerwise_reload_preserves_params_invalidates_replay_and_rolls_back(monkeypatch):
    from uuid import uuid4
    from jittor.compat.transaction import runtime_hook

    orig_calls = []

    def orig_init(model):
        orig_calls.append(("init", model))

    def orig_fin_proc(model, model_config):
        orig_calls.append(("fin_proc", model, model_config))

    def orig_fin_reload(model, model_config):
        orig_calls.append(("fin_reload", model, model_config))

    lw_mod = types.ModuleType("vllm.model_executor.model_loader.reload.layerwise")
    lw_mod.LAYERWISE_INFO = {}
    lw_mod.initialize_layerwise_reload = orig_init
    lw_mod.finalize_layerwise_processing = orig_fin_proc
    lw_mod.finalize_layerwise_reload = orig_fin_reload
    monkeypatch.setitem(model_loader.sys.modules, lw_mod.__name__, lw_mod)

    pkg_mod = types.ModuleType("vllm.model_executor.model_loader.reload")
    torchao_mod = types.ModuleType("vllm.model_executor.model_loader.reload.torchao_decorator")
    base_loader_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    runner_mod = types.ModuleType("vllm.v1.worker.gpu_model_runner")

    retied = []
    wt_mod = types.ModuleType("vllm.model_executor.model_loader.weight_tying")
    wt_mod.maybe_retie_word_embeddings = lambda m, cfg: retied.append((m, cfg))
    monkeypatch.setitem(model_loader.sys.modules, wt_mod.__name__, wt_mod)

    attn_mod = types.ModuleType("vllm.model_executor.layers.attention")
    attn_mod.is_deferred_attention_layer = lambda layer: bool(getattr(layer, "_is_deferred_attn", False))
    monkeypatch.setitem(model_loader.sys.modules, attn_mod.__name__, attn_mod)

    class _QuantBase:
        pass

    qbase_mod = types.ModuleType("vllm.model_executor.layers.quantization.base_config")
    qbase_mod.QuantizeMethodBase = _QuantBase
    monkeypatch.setitem(model_loader.sys.modules, qbase_mod.__name__, qbase_mod)

    processed = []
    deferred_processed = []

    class _Quant(_QuantBase):
        def process_weights_after_loading(self, layer):
            processed.append(layer.name)

    class _DeferredAttnLayer:
        _is_deferred_attn = True

        def process_weights_after_loading(self, dtype):
            deferred_processed.append(dtype)

    class _Layer:
        def __init__(self, name):
            self.name = name
            self.weight = "live_param"
            self.quant_method = _Quant()
            self._already_called_process_weights_after_loading = True

    class _RawModel:
        def __init__(self):
            self._do_torchao_reload = True
            self.layers = [_Layer("embed"), _Layer("lm_head"), _DeferredAttnLayer()]

        def modules(self):
            return [self, *self.layers]

    class _ReplayModel:
        def __init__(self, model):
            object.__setattr__(self, "_model", model)
            object.__setattr__(self, "dropped", 0)

        def _drop_all(self):
            object.__setattr__(self, "dropped", object.__getattribute__(self, "dropped") + 1)

    sync_calls = []
    monkeypatch.setattr(model_loader.jt, "sync_all", lambda wait=False: sync_calls.append(wait), raising=False)

    # 1) Pre-imported re-export order: bind originals into reload/torchao_decorator/base_loader/runner first, then patch and roll back.
    pkg_mod.initialize_layerwise_reload = orig_init
    pkg_mod.finalize_layerwise_reload = orig_fin_reload
    pkg_mod.finalize_layerwise_processing = orig_fin_proc
    torchao_mod.initialize_layerwise_reload = orig_init
    torchao_mod.finalize_layerwise_reload = orig_fin_reload
    base_loader_mod.finalize_layerwise_processing = orig_fin_proc
    runner_mod.initialize_layerwise_reload = orig_init
    runner_mod.finalize_layerwise_reload = orig_fin_reload
    with runtime_hook(("lw-reload-pre", uuid4().hex)) as owner:
        for mod in (lw_mod, pkg_mod, torchao_mod, base_loader_mod, runner_mod):
            assert model_loader.patch_layerwise_reload(mod) is True
        assert lw_mod.initialize_layerwise_reload is not orig_init
        assert pkg_mod.initialize_layerwise_reload is not orig_init
        assert torchao_mod.initialize_layerwise_reload is not orig_init
        assert base_loader_mod.finalize_layerwise_processing is not orig_fin_proc
        assert runner_mod.initialize_layerwise_reload is not orig_init
        owner.rollback()
    assert lw_mod.initialize_layerwise_reload is orig_init
    assert pkg_mod.initialize_layerwise_reload is orig_init
    assert torchao_mod.initialize_layerwise_reload is orig_init
    assert torchao_mod.finalize_layerwise_reload is orig_fin_reload
    assert base_loader_mod.finalize_layerwise_processing is orig_fin_proc
    assert runner_mod.initialize_layerwise_reload is orig_init

    # 2) Post-imported re-export order: patch layerwise first, then re-export into all downstream importers, then rollback.
    with runtime_hook(("lw-reload-post", uuid4().hex)) as owner:
        assert model_loader.patch_layerwise_reload(lw_mod) is True
        assert model_loader.patch_layerwise_reload(lw_mod) is False
        pkg_mod.initialize_layerwise_reload = lw_mod.initialize_layerwise_reload
        pkg_mod.finalize_layerwise_reload = lw_mod.finalize_layerwise_reload
        pkg_mod.finalize_layerwise_processing = lw_mod.finalize_layerwise_processing
        torchao_mod.initialize_layerwise_reload = lw_mod.initialize_layerwise_reload
        torchao_mod.finalize_layerwise_reload = lw_mod.finalize_layerwise_reload
        base_loader_mod.finalize_layerwise_processing = lw_mod.finalize_layerwise_processing
        runner_mod.initialize_layerwise_reload = lw_mod.initialize_layerwise_reload
        runner_mod.finalize_layerwise_reload = lw_mod.finalize_layerwise_reload
        for mod in (pkg_mod, torchao_mod, base_loader_mod, runner_mod):
            assert model_loader.patch_layerwise_reload(mod) is True

        raw = _RawModel()
        wrapped = _ReplayModel(raw)
        runner_mod.initialize_layerwise_reload(wrapped)
        assert raw._do_torchao_reload is False
        assert raw._jittor_eager_direct_reload is True
        assert raw.layers[0].weight == "live_param"
        assert wrapped.dropped == 1
        assert orig_calls == []

        cfg = types.SimpleNamespace(dtype="float32")
        runner_mod.finalize_layerwise_reload(wrapped, cfg)
        assert not hasattr(raw, "_jittor_eager_direct_reload")
        assert raw._do_torchao_reload is True
        assert retied == [(raw, cfg)]
        assert processed == ["embed", "lm_head"]
        assert deferred_processed == ["float32"]
        assert wrapped.dropped == 2
        assert sync_calls == [True]
        assert orig_calls == []

        # If LAYERWISE_INFO actually has recorded metadata, delegate to original functions.
        raw_meta = _RawModel()
        lw_mod.LAYERWISE_INFO[raw_meta.layers[0]] = types.SimpleNamespace(
            restore_metadata=({"weight": "meta_w"}, {})
        )
        lw_mod.initialize_layerwise_reload(raw_meta)
        lw_mod.finalize_layerwise_reload(raw_meta, types.SimpleNamespace(dtype="float32"))
        assert [c[0] for c in orig_calls] == ["init", "fin_reload"]

        # Fail closed if any layer holds ACL-packed or ACL-cached derived weights without recorded meta metadata.
        for attr in (
            "_acl_unquant_w_nz",
            "_acl_w_nz",
            "_acl_w13_nz",
            "_acl_conv_w_4d",
            "_acl_gdn_params",
            "_acl_conv_w_kh",
            "_acl_fp8_lut",
        ):
            raw_acl = _RawModel()
            setattr(raw_acl.layers[0], attr, object())
            with pytest.raises(NotImplementedError, match="ACL-packed or ACL-cached"):
                lw_mod.initialize_layerwise_reload(raw_acl)

        owner.rollback()

    # Verify rollback restored ALL FIVE modules cleanly (including post-imported re-exports).
    assert lw_mod.initialize_layerwise_reload is orig_init
    assert lw_mod.finalize_layerwise_processing is orig_fin_proc
    assert lw_mod.finalize_layerwise_reload is orig_fin_reload
    assert pkg_mod.initialize_layerwise_reload is orig_init
    assert pkg_mod.finalize_layerwise_reload is orig_fin_reload
    assert pkg_mod.finalize_layerwise_processing is orig_fin_proc
    assert torchao_mod.initialize_layerwise_reload is orig_init
    assert torchao_mod.finalize_layerwise_reload is orig_fin_reload
    assert base_loader_mod.finalize_layerwise_processing is orig_fin_proc
    assert runner_mod.initialize_layerwise_reload is orig_init
    assert runner_mod.finalize_layerwise_reload is orig_fin_reload
    for mod in (lw_mod, pkg_mod, torchao_mod, base_loader_mod, runner_mod):
        assert not hasattr(mod, model_loader._LAYERWISE_RELOAD_MOD_MARKER)
    for mod_name in (
        "vllm.model_executor.model_loader.reload.layerwise",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.torchao_decorator",
        "vllm.model_executor.model_loader.base_loader",
        "vllm.v1.worker.gpu_model_runner",
    ):
        assert model_loader.PATCHES[mod_name] is model_loader.patch_layerwise_reload

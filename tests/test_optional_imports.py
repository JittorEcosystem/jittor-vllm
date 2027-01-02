"""No runtime/compiler fakes: an unavailable optional import must remain unavailable."""

import builtins
import hashlib
import importlib
import importlib.util
import sys
import types

import pytest

from jittor_vllm import bootstrap, optional_imports as optional


# Original minimal test source, not a copied upstream module. The production
# digest is replaced only inside fixture-scoped tests. A separate real-source
# probe checks the unchanged production digest against the official checkout.
FIXTURE_SOURCE = b'''"""Small optional-dependency boundary fixture."""
import hashlib
from vllm.compilation.caching import aot_compile_hash_factors

def flashinfer_autotune_cache_hash(runner):
    """Keep this function's documentation and actual hash computation."""
    factors = aot_compile_hash_factors(runner.vllm_config)
    return hashlib.sha256(str(factors).encode()).hexdigest()

def unrelated():
    return "independent"
'''


@pytest.fixture
def fixture_digest(monkeypatch):
    monkeypatch.setattr(optional, "SOURCE_SHA256", hashlib.sha256(FIXTURE_SOURCE).hexdigest())


@pytest.fixture
def missing_compiler(monkeypatch):
    original = builtins.__import__
    attempts = []

    def checked_import(name, *args, **kwargs):
        if name == "vllm.compilation.caching":
            attempts.append(name)
            raise ModuleNotFoundError("real optional GraphPickler dependency unavailable",
                                      name="torch.fx._graph_pickler")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    return attempts


def test_original_eager_import_fails_and_delayed_consumer_still_fails(
        fixture_digest, missing_compiler):
    with pytest.raises(ModuleNotFoundError) as original:
        exec(compile(FIXTURE_SOURCE, "fixture.py", "exec"), {})
    assert original.value.name == "torch.fx._graph_pickler"
    assert len(missing_compiler) == 1
    namespace = {}
    exec(optional._compile_source(FIXTURE_SOURCE, "fixture.py", "0.29.0"), namespace)
    assert len(missing_compiler) == 1
    assert namespace["unrelated"]() == "independent"
    assert namespace["flashinfer_autotune_cache_hash"].__doc__.startswith("Keep this")
    assert "aot_compile_hash_factors" not in namespace
    with pytest.raises(ModuleNotFoundError) as delayed:
        namespace["flashinfer_autotune_cache_hash"](types.SimpleNamespace(vllm_config=object()))
    assert delayed.value.name == original.value.name
    assert len(missing_compiler) == 2


def test_original_hash_and_argument_identity_preserved(fixture_digest, monkeypatch):
    original_import = builtins.__import__
    calls = []
    config = object()

    def factors(value):
        assert value is config
        calls.append(value)
        return ["source", 7, ("config", True)]

    dependency = types.SimpleNamespace(aot_compile_hash_factors=factors)

    def checked_import(name, *args, **kwargs):
        return dependency if name == "vllm.compilation.caching" else original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    before, after = {}, {}
    exec(compile(FIXTURE_SOURCE, "fixture.py", "exec"), before)
    exec(optional._compile_source(FIXTURE_SOURCE, "fixture.py", "0.29.0"), after)
    runner = types.SimpleNamespace(vllm_config=config)
    assert before["flashinfer_autotune_cache_hash"](runner) == after["flashinfer_autotune_cache_hash"](runner)
    assert calls == [config, config]


@pytest.mark.parametrize("version", ["0.28.0", "0.29.0+local", "0.29.1", None])
def test_unknown_versions_rejected(fixture_digest, version):
    with pytest.raises(optional.UnsupportedOptionalImport, match="requires vLLM 0.29.0"):
        optional._compile_source(FIXTURE_SOURCE, "fixture.py", version)


def test_changed_source_rejected(fixture_digest):
    with pytest.raises(optional.UnsupportedOptionalImport, match="SHA256 changed"):
        optional._compile_source(FIXTURE_SOURCE + b"\n# changed\n", "fixture.py", "0.29.0")


@pytest.mark.parametrize("changed", [
    FIXTURE_SOURCE + b"\nother_consumer = aot_compile_hash_factors\n",
    FIXTURE_SOURCE.replace(b"from vllm.compilation.caching import aot_compile_hash_factors",
                           b"from vllm.compilation.caching import aot_compile_hash_factors as other"),
])
def test_changed_consumer_shape_rejected_even_if_digest_is_updated(monkeypatch, changed):
    monkeypatch.setattr(optional, "SOURCE_SHA256", hashlib.sha256(changed).hexdigest())
    with pytest.raises(optional.UnsupportedOptionalImport, match="shape changed|unexpected consumers"):
        optional._compile_source(changed, "fixture.py", "0.29.0")


@pytest.mark.parametrize("flag", [None, "0", "true"])
def test_disabled_does_not_resolve_or_transform(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv(optional.OPT_IN, raising=False)
    else:
        monkeypatch.setenv(optional.OPT_IN, flag)

    def forbidden(*args):
        raise AssertionError("disabled feature consulted the source loader")

    monkeypatch.setattr(optional.importlib.machinery.PathFinder, "find_spec", forbidden)
    assert optional.find_spec(optional.TARGET_MODULE, []) is None


def test_unrelated_module_is_not_intercepted(monkeypatch):
    monkeypatch.setenv(optional.OPT_IN, "1")
    assert optional.find_spec("vllm.compilation.caching", []) is None


def test_source_loader_is_required(monkeypatch):
    monkeypatch.setenv(optional.OPT_IN, "1")
    with pytest.raises(optional.UnsupportedOptionalImport, match="source loader"):
        optional.find_spec(optional.TARGET_MODULE, [])


def _fixture_spec(tmp_path, monkeypatch):
    source = tmp_path / "flashinfer_autotune_cache.py"
    source.write_bytes(FIXTURE_SOURCE)
    upstream = types.ModuleType("vllm")
    upstream.__version__ = "0.29.0"
    monkeypatch.setitem(sys.modules, "vllm", upstream)
    monkeypatch.setattr(optional.metadata, "version", lambda name: "0.29.0")
    monkeypatch.setenv(optional.OPT_IN, "1")
    return optional.find_spec(optional.TARGET_MODULE, [str(tmp_path)])


def test_bootstrap_selects_original_source_with_guarded_loader(
        tmp_path, monkeypatch, fixture_digest, missing_compiler):
    _fixture_spec(tmp_path, monkeypatch)
    activations = []
    monkeypatch.setattr(bootstrap, "install", lambda: activations.append(True))
    spec = bootstrap._ArmOnFirstImport().find_spec(optional.TARGET_MODULE, [str(tmp_path)])
    assert len(activations) == 1
    assert spec.origin == str(tmp_path / "flashinfer_autotune_cache.py")
    assert isinstance(spec.loader.delegate, optional.importlib.machinery.SourceFileLoader)
    assert spec.loader.get_source(optional.TARGET_MODULE).encode() == FIXTURE_SOURCE
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.unrelated() == "independent"
    assert missing_compiler == []


@pytest.mark.parametrize("distribution,module", [("0.28.0", "0.29.0"), ("0.29.0", "0.28.0")])
def test_loader_rejects_distribution_or_module_mismatch(
        tmp_path, monkeypatch, fixture_digest, distribution, module):
    spec = _fixture_spec(tmp_path, monkeypatch)
    monkeypatch.setattr(optional.metadata, "version", lambda name: distribution)
    monkeypatch.setattr(sys.modules["vllm"], "__version__", module)
    with pytest.raises(optional.UnsupportedOptionalImport, match="module/distribution"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_loader_rejects_missing_distribution(tmp_path, monkeypatch, fixture_digest):
    spec = _fixture_spec(tmp_path, monkeypatch)

    def missing(name):
        raise optional.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(optional.metadata, "version", missing)
    with pytest.raises(optional.UnsupportedOptionalImport, match="metadata is required"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


LOGITS_FIXTURE = b'''from torch._inductor.runtime.triton_helpers import libdevice

def check(value):
    return libdevice.isnan(value)
'''


@pytest.fixture
def logits_digest(monkeypatch):
    monkeypatch.setattr(optional, "LOGITS_SOURCE_SHA256", hashlib.sha256(LOGITS_FIXTURE).hexdigest())


def test_libdevice_uses_public_object_and_preserves_consumer(logits_digest, monkeypatch):
    original_import = builtins.__import__
    value, result = object(), object()
    calls = []

    def isnan(arg):
        assert arg is value
        calls.append(arg)
        return result

    device_library = types.SimpleNamespace(isnan=isnan)
    provider = types.SimpleNamespace(libdevice=device_library)
    imports = []

    def checked_import(name, *args, **kwargs):
        if name in ("torch._inductor.runtime.triton_helpers", "triton.language.extra"):
            imports.append(name)
            return provider
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    before, after = {}, {}
    exec(compile(LOGITS_FIXTURE, "logits.py", "exec"), before)
    exec(optional._compile_logits_source(LOGITS_FIXTURE, "logits.py", "0.29.0"), after)
    assert imports == ["torch._inductor.runtime.triton_helpers", "triton.language.extra"]
    assert before["libdevice"] is after["libdevice"] is device_library
    assert before["check"](value) is after["check"](value) is result
    assert calls == [value, value]
    assert before["check"].__code__.co_code == after["check"].__code__.co_code
    assert before["check"].__code__.co_consts == after["check"].__code__.co_consts


def test_missing_public_libdevice_is_not_hidden(logits_digest, monkeypatch):
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "triton.language.extra":
            raise ModuleNotFoundError("real Triton dependency unavailable", name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    with pytest.raises(ModuleNotFoundError) as error:
        exec(optional._compile_logits_source(LOGITS_FIXTURE, "logits.py", "0.29.0"), {})
    assert error.value.name == "triton.language.extra"


def test_non_acl_still_uses_public_libdevice_even_with_compat_triton_helpers(
        logits_digest, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch._inductor.runtime.triton_helpers",
                        types.ModuleType("torch._inductor.runtime.triton_helpers"))
    monkeypatch.setattr(optional, "_acl_backend_active", lambda: False)
    monkeypatch.setattr(optional.importlib.util, "find_spec", lambda name: None)
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "triton.language.extra":
            raise ModuleNotFoundError("real Triton dependency unavailable", name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    with pytest.raises(ModuleNotFoundError) as error:
        exec(optional._compile_logits_source(LOGITS_FIXTURE, "logits.py", "0.29.0"), {})
    assert error.value.name == "triton.language.extra"


def test_acl_without_triton_reuses_vllm_tldevice_without_opt_in(
        tmp_path, logits_digest, monkeypatch):
    (tmp_path / "logits.py").write_bytes(LOGITS_FIXTURE)
    monkeypatch.delenv(optional.OPT_IN, raising=False)
    fake_jt = types.SimpleNamespace(
        compiler=types.SimpleNamespace(has_acl=True),
        flags=types.SimpleNamespace(use_acl=1),
    )
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)

    def missing_triton_extra(name):
        if name == "triton.language.extra":
            raise ModuleNotFoundError(
                "No module named 'triton.language.extra'; 'triton.language' is not a package",
                name=name,
            )
        return None

    monkeypatch.setattr(optional.importlib.util, "find_spec", missing_triton_extra)
    spec = optional.find_spec(optional.LOGITS_MODULE, [str(tmp_path)])
    assert spec is not None
    assert spec.origin == str(tmp_path / "logits.py")

    placeholder = types.SimpleNamespace(isnan=lambda x: ("tldevice", x))
    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tldevice = placeholder
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)

    before_ns = {}
    fake_helpers = types.ModuleType("torch._inductor.runtime.triton_helpers")
    fake_helpers.libdevice = placeholder
    monkeypatch.setitem(sys.modules, "torch._inductor.runtime.triton_helpers", fake_helpers)
    exec(compile(LOGITS_FIXTURE, "logits.py", "exec"), before_ns)

    after_ns = {}
    exec(optional._compile_logits_source(LOGITS_FIXTURE, "logits.py", "0.29.0"), after_ns)
    assert after_ns["libdevice"] is placeholder
    assert after_ns["check"](42) == ("tldevice", 42)
    assert before_ns["check"].__code__.co_code == after_ns["check"].__code__.co_code
    assert before_ns["check"].__code__.co_consts == after_ns["check"].__code__.co_consts


def test_acl_with_real_triton_extra_still_uses_public_libdevice(logits_digest, monkeypatch):
    monkeypatch.setattr(optional, "_acl_backend_active", lambda: True)
    monkeypatch.setattr(optional.importlib.util, "find_spec", lambda name: object())
    original_import = builtins.__import__
    device_library = object()
    imports = []

    def checked_import(name, *args, **kwargs):
        if name == "triton.language.extra":
            imports.append(name)
            return types.SimpleNamespace(libdevice=device_library)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    namespace = {}
    exec(optional._compile_logits_source(LOGITS_FIXTURE, "logits.py", "0.29.0"), namespace)
    assert imports == ["triton.language.extra"]
    assert namespace["libdevice"] is device_library


@pytest.mark.parametrize("version", ["0.28.0", "0.29.0+local", "0.29.1", None])
def test_logits_unknown_versions_rejected(logits_digest, version):
    with pytest.raises(optional.UnsupportedOptionalImport, match="requires vLLM 0.29.0"):
        optional._compile_logits_source(LOGITS_FIXTURE, "logits.py", version)


def test_logits_changed_source_rejected(logits_digest):
    with pytest.raises(optional.UnsupportedOptionalImport, match="SHA256 changed"):
        optional._compile_logits_source(LOGITS_FIXTURE + b"\n# changed\n", "logits.py", "0.29.0")


CUMEM_ANNOTATION_FIXTURE = b'''from collections.abc import Iterator
import torch

def use_memory_pool_with_allocator() -> Iterator[tuple[torch.cuda.memory.MemPool, torch.cuda.memory.CUDAPluggableAllocator]]:
    return torch.cuda.memory.MemPool()
'''


def test_cumem_defers_one_annotation_without_providing_allocator_types(monkeypatch):
    source = CUMEM_ANNOTATION_FIXTURE
    monkeypatch.setattr(optional, "CUMEM_SOURCE_SHA256", hashlib.sha256(source).hexdigest())
    frontend = types.ModuleType("torch")
    frontend.cuda = types.SimpleNamespace(memory=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", frontend)
    with pytest.raises(AttributeError, match="MemPool"):
        exec(compile(source, "cumem.py", "exec", dont_inherit=True), {})
    namespace = {}
    exec(optional._compile_cumem_source(source, "cumem.py", "0.29.0"), namespace)
    function = namespace["use_memory_pool_with_allocator"]
    assert isinstance(function.__annotations__["return"], str)
    assert not hasattr(frontend.cuda.memory, "MemPool")
    with pytest.raises(AttributeError, match="MemPool"):
        function()


def test_cumem_unknown_source_and_version_rejected():
    with pytest.raises(optional.UnsupportedOptionalImport, match="requires vLLM 0.29.0"):
        optional._compile_cumem_source(CUMEM_ANNOTATION_FIXTURE, "cumem.py", "0.29.1")
    with pytest.raises(optional.UnsupportedOptionalImport, match="SHA256 changed"):
        optional._compile_cumem_source(CUMEM_ANNOTATION_FIXTURE, "cumem.py", "0.29.0")


def test_logits_changed_import_shape_rejected(monkeypatch):
    source = LOGITS_FIXTURE.replace(b"import libdevice", b"import libdevice as other")
    monkeypatch.setattr(optional, "LOGITS_SOURCE_SHA256", hashlib.sha256(source).hexdigest())
    with pytest.raises(optional.UnsupportedOptionalImport, match="shape changed"):
        optional._compile_logits_source(source, "logits.py", "0.29.0")


def test_failed_import_removes_module_without_creating_framework_shims(
        tmp_path, monkeypatch, logits_digest):
    (tmp_path / "logits.py").write_bytes(LOGITS_FIXTURE)
    parts = optional.LOGITS_MODULE.split(".")
    for length in range(1, len(parts)):
        name = ".".join(parts[:length])
        package = types.ModuleType(name)
        package.__path__ = [str(tmp_path)]
        package.__version__ = "0.29.0"
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.delitem(sys.modules, optional.LOGITS_MODULE, raising=False)
    monkeypatch.setattr(optional.metadata, "version", lambda name: "0.29.0")
    monkeypatch.setenv(optional.OPT_IN, "1")
    monkeypatch.setattr(bootstrap, "install", lambda: None)
    finder = bootstrap._ArmOnFirstImport()
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    original_import = builtins.__import__
    previous_framework_modules = {name for name in sys.modules
                                  if name.startswith(("torch._inductor", "torch.fx._graph_pickler"))}

    def checked_import(name, *args, **kwargs):
        if name == "triton.language.extra":
            raise ModuleNotFoundError("public Triton missing", name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module(optional.LOGITS_MODULE)
    assert error.value.name == "triton.language.extra"
    assert optional.LOGITS_MODULE not in sys.modules
    assert previous_framework_modules == {name for name in sys.modules
                                          if name.startswith(("torch._inductor", "torch.fx._graph_pickler"))}
    monkeypatch.delenv(optional.OPT_IN)
    assert optional.find_spec(optional.LOGITS_MODULE, [str(tmp_path)]) is None


GDN_FIXTURE = b"""class QwenGatedDeltaNetAttention:
    @torch.compile(fullgraph=True)
    def prepare_gdn_attention_core_inputs(self, packed, gates, rows):
        return packed[:rows], gates[:rows]
"""


def test_qwen_gdn_keeps_original_layout_helper(monkeypatch):
    monkeypatch.setattr(optional, "GDN_SOURCE_SHA256", hashlib.sha256(GDN_FIXTURE).hexdigest())
    namespace = {}
    exec(optional._compile_gdn_source(GDN_FIXTURE, "gdn.py", "0.29.0"), namespace)
    layer = namespace["QwenGatedDeltaNetAttention"]()
    assert layer.prepare_gdn_attention_core_inputs([7, 9], [1, 2], 1) == ([7], [1])
    with pytest.raises(optional.UnsupportedOptionalImport, match="SHA256"):
        optional._compile_gdn_source(GDN_FIXTURE + b"\n", "gdn.py", "0.29.0")
    with pytest.raises(optional.UnsupportedOptionalImport, match="requires vLLM"):
        optional._compile_gdn_source(GDN_FIXTURE, "gdn.py", "0.29.1")


def test_qwen_gdn_rejects_other_compile_contracts(monkeypatch):
    changed = GDN_FIXTURE.replace(b"fullgraph=True", b"dynamic=True")
    monkeypatch.setattr(optional, "GDN_SOURCE_SHA256", hashlib.sha256(changed).hexdigest())
    with pytest.raises(optional.UnsupportedOptionalImport, match="decorator changed"):
        optional._compile_gdn_source(changed, "gdn.py", "0.29.0")
    monkeypatch.delenv(optional.OPT_IN, raising=False)
    assert optional.find_spec(optional.GDN_MODULE, []) is None


EXTRACT_HIDDEN_STATES_FIXTURE = b'''from vllm.compilation.backends import set_model_tag

def get_model(*, vllm_config, model_config):
    return ("loaded", vllm_config, model_config)

class ExtractHiddenStatesSpeculator:
    def __init__(self, vllm_config, draft_model_config):
        self.vllm_config = vllm_config
        self.draft_model_config = draft_model_config

    def load_draft_model(self, target_model, target_attn_layer_names):
        del target_model, target_attn_layer_names
        with set_model_tag("extract_hidden_states"):
            return get_model(
                vllm_config=self.vllm_config,
                model_config=self.draft_model_config,
            )
'''


def test_extract_hidden_states_skips_model_tag_only_in_eager_non_adaptive(monkeypatch):
    monkeypatch.setattr(
        optional,
        "EXTRACT_HIDDEN_STATES_SOURCE_SHA256",
        hashlib.sha256(EXTRACT_HIDDEN_STATES_FIXTURE).hexdigest(),
    )
    comp_mod = types.ModuleType("vllm.config.compilation")
    comp_mod.CompilationMode = types.SimpleNamespace(NONE=0, PIECEWISE=3)
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", comp_mod)
    original_import = builtins.__import__
    attempts = []

    def checked_import(name, *args, **kwargs):
        if name == "vllm.compilation.backends":
            attempts.append(name)
            raise ModuleNotFoundError("real lazy graph dependency unavailable",
                                      name="torch.fx._lazy_graph_module")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    namespace = {}
    exec(
        optional._compile_extract_hidden_states_source(
            EXTRACT_HIDDEN_STATES_FIXTURE, "extract_hidden_states.py", "0.29.0"
        ),
        namespace,
    )
    assert attempts == []
    assert "set_model_tag" not in namespace
    draft_cfg = object()

    eager_cfg = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(mode=0),
        speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
    )
    spec = namespace["ExtractHiddenStatesSpeculator"](eager_cfg, draft_cfg)
    assert spec.load_draft_model(None, set()) == ("loaded", eager_cfg, draft_cfg)
    assert attempts == []

    compiled_cfg = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(mode=3),
        speculative_config=types.SimpleNamespace(enable_adaptive_verification=False),
    )
    with pytest.raises(ModuleNotFoundError) as err1:
        namespace["ExtractHiddenStatesSpeculator"](compiled_cfg, draft_cfg).load_draft_model(None, set())
    assert err1.value.name == "torch.fx._lazy_graph_module"
    assert len(attempts) == 1

    adaptive_cfg = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(mode=0),
        speculative_config=types.SimpleNamespace(enable_adaptive_verification=True),
    )
    with pytest.raises(ModuleNotFoundError) as err2:
        namespace["ExtractHiddenStatesSpeculator"](adaptive_cfg, draft_cfg).load_draft_model(None, set())
    assert err2.value.name == "torch.fx._lazy_graph_module"
    assert len(attempts) == 2


def test_extract_hidden_states_rejects_drifted_source_version_and_opt_out(monkeypatch):
    with pytest.raises(optional.UnsupportedOptionalImport, match="requires vLLM 0.29.0"):
        optional._compile_extract_hidden_states_source(
            EXTRACT_HIDDEN_STATES_FIXTURE, "extract_hidden_states.py", "0.29.1"
        )
    with pytest.raises(optional.UnsupportedOptionalImport, match="SHA256 changed"):
        optional._compile_extract_hidden_states_source(
            EXTRACT_HIDDEN_STATES_FIXTURE, "extract_hidden_states.py", "0.29.0"
        )
    changed = EXTRACT_HIDDEN_STATES_FIXTURE.replace(b'"extract_hidden_states"', b'"other_tag"')
    monkeypatch.setattr(
        optional,
        "EXTRACT_HIDDEN_STATES_SOURCE_SHA256",
        hashlib.sha256(changed).hexdigest(),
    )
    with pytest.raises(optional.UnsupportedOptionalImport, match="with-block shape changed"):
        optional._compile_extract_hidden_states_source(
            changed, "extract_hidden_states.py", "0.29.0"
        )
    monkeypatch.delenv(optional.OPT_IN, raising=False)
    assert optional.find_spec(optional.EXTRACT_HIDDEN_STATES_MODULE, []) is None

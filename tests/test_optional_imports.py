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


SPARSE_FIXTURE = b'''from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

def _uses_v2_model_runner(runner):
    return runner.v2

def autotune(runner, leader):
    if leader:
        if _uses_v2_model_runner(runner) and runner.max_num_reqs >= 2:
            return run_mixed_prefill_decode_warmup(runner)
        return "original-old-leader"
    else:
        if _uses_v2_model_runner(runner) and runner.max_num_reqs >= 2:
            return run_mixed_prefill_decode_warmup(runner)
        return "original-old-follower"

def deepseek(runner):
    if _uses_v2_model_runner(runner) and runner.max_num_reqs >= 2:
        return run_mixed_prefill_decode_warmup(runner)
    return "original-old-deepseek"
'''


def test_acl_sparse_defers_real_dependency_preserving_each_branch(monkeypatch):
    monkeypatch.setattr(optional, 'SPARSE_WARMUP_SOURCE_SHA256', hashlib.sha256(SPARSE_FIXTURE).hexdigest())
    original_import = builtins.__import__
    calls = []
    def dependency_unavailable(name, *args, **kwargs):
        if name == 'vllm.v1.worker.gpu.warmup':
            calls.append(name)
            raise ModuleNotFoundError('original V2 dependency unavailable', name=name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', dependency_unavailable)
    with pytest.raises(ModuleNotFoundError):
        exec(compile(SPARSE_FIXTURE, 'sparse.py', 'exec'), {})
    calls.clear()
    result = {}
    exec(optional._compile_sparse_warmup_source(SPARSE_FIXTURE, 'sparse.py', '0.29.0'), result)
    old = types.SimpleNamespace(v2=False, max_num_reqs=4)
    assert result['autotune'](old, True) == 'original-old-leader'
    assert result['autotune'](old, False) == 'original-old-follower'
    assert result['deepseek'](old) == 'original-old-deepseek'
    assert calls == []
    for consumer, args in [('autotune', (True,)), ('autotune', (False,)), ('deepseek', ())]:
        with pytest.raises(ModuleNotFoundError, match='original V2 dependency'):
            result[consumer](types.SimpleNamespace(v2=True, max_num_reqs=2), *args)
    assert len(calls) == 3


def test_acl_logits_preserves_original_dependency(logits_digest, monkeypatch):
    original_import = builtins.__import__
    calls = []
    def unavailable(name, *args, **kwargs):
        if name == 'torch._inductor.runtime.triton_helpers':
            calls.append(name)
            raise ModuleNotFoundError('original libdevice is required', name=name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable)
    with pytest.raises(ModuleNotFoundError, match='original libdevice'):
        exec(optional._compile_logits_source(LOGITS_FIXTURE, 'logits.py', '0.29.0',
                                            preserve_import=True), {})
    assert calls == ['torch._inductor.runtime.triton_helpers']


def test_sparse_wrong_source_version_and_consumer_rejected(monkeypatch):
    with pytest.raises(optional.UnsupportedOptionalImport, match='requires'):
        optional._compile_sparse_warmup_source(SPARSE_FIXTURE, 'sparse.py', '0.28.0')
    with pytest.raises(optional.UnsupportedOptionalImport, match='SHA256'):
        optional._compile_sparse_warmup_source(SPARSE_FIXTURE, 'sparse.py', '0.29.0')
    changed = SPARSE_FIXTURE + b'\nextra = run_mixed_prefill_decode_warmup\n'
    monkeypatch.setattr(optional, 'SPARSE_WARMUP_SOURCE_SHA256', hashlib.sha256(changed).hexdigest())
    with pytest.raises(optional.UnsupportedOptionalImport, match='consumers'):
        optional._compile_sparse_warmup_source(changed, 'sparse.py', '0.29.0')


@pytest.mark.parametrize('module', [optional.SPARSE_WARMUP_MODULE, optional.GPU_WORKER_MODULE])
def test_sparse_only_selected_by_explicit_acl_greedy_entry(monkeypatch, module):
    for name in ['JT_BACKEND', 'JITTOR_VLLM_PLATFORM', 'JITTOR_VLLM_ACL_GREEDY_ENGINE']:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(optional.OPT_IN, '1')
    assert optional.find_spec(module, []) is None
    monkeypatch.setenv('JT_BACKEND', 'cuda')
    monkeypatch.setenv('JITTOR_VLLM_ACL_GREEDY_ENGINE', '1')
    assert optional.find_spec(module, []) is None
    monkeypatch.setenv('JT_BACKEND', 'acl')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'acl')
    with pytest.raises(optional.UnsupportedOptionalImport, match='source loader'):
        optional.find_spec(module, [])


WORKER_FIXTURE = b'''from .gpu.warmup import warmup_kernels

class Worker:
    def compile_or_warm_up_model(self):
        if self.use_v2_model_runner:
            warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)
        elif self.is_last_rank:
            self.original_v1_warmup()
'''


def test_worker_defers_v2_and_retains_original_v1_warmup(monkeypatch):
    monkeypatch.setattr(optional, 'GPU_WORKER_SOURCE_SHA256', hashlib.sha256(WORKER_FIXTURE).hexdigest())
    original_import = builtins.__import__
    imports, warmups = [], []
    def unavailable(name, *args, **kwargs):
        if name == 'gpu.warmup':
            imports.append(name)
            raise ModuleNotFoundError("No module named 'torch._inductor.runtime'",
                                      name='torch._inductor.runtime')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable)
    with pytest.raises(ModuleNotFoundError, match='torch._inductor.runtime'):
        exec(compile(WORKER_FIXTURE, 'worker.py', 'exec'), {})
    imports.clear()
    namespace = {}
    exec(optional._compile_gpu_worker_source(WORKER_FIXTURE, 'worker.py', '0.29.0'), namespace)
    worker = namespace['Worker']()
    worker.use_v2_model_runner = False
    worker.is_last_rank = True
    worker.original_v1_warmup = lambda: warmups.append('original V1 branch')
    worker.compile_or_warm_up_model()
    assert warmups == ['original V1 branch'] and imports == []
    worker.use_v2_model_runner = True
    with pytest.raises(ModuleNotFoundError, match='torch._inductor.runtime'):
        worker.compile_or_warm_up_model()
    assert imports == ['gpu.warmup'] and warmups == ['original V1 branch']


def test_worker_rejects_wrong_source_version_or_consumer(monkeypatch):
    with pytest.raises(optional.UnsupportedOptionalImport, match='requires'):
        optional._compile_gpu_worker_source(WORKER_FIXTURE, 'worker.py', '0.28.0')
    with pytest.raises(optional.UnsupportedOptionalImport, match='SHA256'):
        optional._compile_gpu_worker_source(WORKER_FIXTURE, 'worker.py', '0.29.0')
    changed = WORKER_FIXTURE.replace(b'if self.use_v2_model_runner:', b'if True:')
    monkeypatch.setattr(optional, 'GPU_WORKER_SOURCE_SHA256', hashlib.sha256(changed).hexdigest())
    with pytest.raises(optional.UnsupportedOptionalImport, match='V2 consumers'):
        optional._compile_gpu_worker_source(changed, 'worker.py', '0.29.0')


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


_CPU_V1_ENV = {
    optional.OPT_IN: "1", "JITTOR_VLLM_PLATFORM": "cpu", "JT_BACKEND": "cpu",
    "VLLM_USE_V2_MODEL_RUNNER": "0",
}
_CPU_V1_SOURCES = [
    (optional.GPU_WORKER_MODULE, WORKER_FIXTURE, "GPU_WORKER_SOURCE_SHA256"),
    (optional.SPARSE_WARMUP_MODULE, SPARSE_FIXTURE, "SPARSE_WARMUP_SOURCE_SHA256"),
]


def _cpu_v1_spec(tmp_path, monkeypatch, module, source, digest):
    for key, value in _CPU_V1_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("JITTOR_VLLM_ACL_GREEDY_ENGINE", raising=False)
    monkeypatch.setattr(optional, digest, hashlib.sha256(source).hexdigest())
    (tmp_path / (module.rsplit(".", 1)[1] + ".py")).write_bytes(source)
    upstream = types.ModuleType("vllm")
    upstream.__version__ = "0.29.0"
    monkeypatch.setitem(sys.modules, "vllm", upstream)
    monkeypatch.setattr(optional.metadata, "version", lambda name: "0.29.0+cpu")
    return optional.find_spec(module, [str(tmp_path)])


@pytest.mark.parametrize("module,source,digest", _CPU_V1_SOURCES, ids=["worker", "sparse"])
def test_cpu_v1_guarded_loader_defers_only_original_v2_consumers(
        tmp_path, monkeypatch, module, source, digest):
    spec = _cpu_v1_spec(tmp_path, monkeypatch, module, source, digest)
    assert spec is not None
    assert spec.loader.get_source(module).encode() == source
    original_import = builtins.__import__
    imports = []

    def unavailable(name, *args, **kwargs):
        if name in ("gpu.warmup", "vllm.v1.worker.gpu.warmup"):
            imports.append(name)
            raise ModuleNotFoundError("original V2 dependency unavailable", name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    if module == optional.GPU_WORKER_MODULE:
        worker = loaded.Worker()
        worker.use_v2_model_runner, worker.is_last_rank = False, True
        warmups = []
        worker.original_v1_warmup = lambda: warmups.append("original V1")
        worker.compile_or_warm_up_model()
        assert warmups == ["original V1"] and imports == []
        worker.use_v2_model_runner = True
        with pytest.raises(ModuleNotFoundError, match="original V2 dependency"):
            worker.compile_or_warm_up_model()
        assert imports == ["gpu.warmup"] and warmups == ["original V1"]
    else:
        runner = types.SimpleNamespace(v2=False, max_num_reqs=2)
        assert loaded.autotune(runner, True) == "original-old-leader"
        assert loaded.autotune(runner, False) == "original-old-follower"
        assert loaded.deepseek(runner) == "original-old-deepseek"
        assert imports == []
        runner.v2 = True
        for consumer, args in [(loaded.autotune, (True,)),
                               (loaded.autotune, (False,)), (loaded.deepseek, ())]:
            with pytest.raises(ModuleNotFoundError, match="original V2 dependency"):
                consumer(runner, *args)
        assert imports == ["vllm.v1.worker.gpu.warmup"] * 3


@pytest.mark.parametrize("module", [item[0] for item in _CPU_V1_SOURCES])
@pytest.mark.parametrize("key,value", [
    (optional.OPT_IN, None), (optional.OPT_IN, "0"), (optional.OPT_IN, "true"),
    ("VLLM_USE_V2_MODEL_RUNNER", None), ("VLLM_USE_V2_MODEL_RUNNER", "1"),
    ("VLLM_USE_V2_MODEL_RUNNER", "false"),
    ("JT_BACKEND", None), ("JT_BACKEND", "cuda"), ("JT_BACKEND", "acl"),
    ("JITTOR_VLLM_PLATFORM", None), ("JITTOR_VLLM_PLATFORM", "cuda"),
    ("JITTOR_VLLM_PLATFORM", "acl"),
])
def test_cpu_v1_requires_every_explicit_profile_flag(monkeypatch, module, key, value):
    for name, selected in _CPU_V1_ENV.items():
        monkeypatch.setenv(name, selected)
    monkeypatch.delenv("JITTOR_VLLM_ACL_GREEDY_ENGINE", raising=False)
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)

    def forbidden(*args):
        raise AssertionError("non-target CPU profile consulted source loader")

    monkeypatch.setattr(optional.importlib.machinery.PathFinder, "find_spec", forbidden)
    assert optional.find_spec(module, []) is None


@pytest.mark.parametrize("module,source,digest", _CPU_V1_SOURCES, ids=["worker", "sparse"])
@pytest.mark.parametrize("changed", ["source", "module", "distribution"])
def test_cpu_v1_loader_retains_exact_source_and_version_guards(
        tmp_path, monkeypatch, module, source, digest, changed):
    spec = _cpu_v1_spec(tmp_path, monkeypatch, module, source, digest)
    assert spec is not None
    if changed == "source":
        (tmp_path / (module.rsplit(".", 1)[1] + ".py")).write_bytes(source + b"\n# changed\n")
    elif changed == "module":
        monkeypatch.setattr(sys.modules["vllm"], "__version__", "0.29.1")
    else:
        monkeypatch.setattr(optional.metadata, "version", lambda name: "0.29.1+cpu")
    with pytest.raises(optional.UnsupportedOptionalImport, match="SHA256|module/distribution"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

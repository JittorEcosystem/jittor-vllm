"""Host checks for the one opt-in CPU wheel on the private acceptance branch."""
import json
from types import SimpleNamespace
from importlib.machinery import ModuleSpec
import pytest

from jittor_vllm import cpu_wheel


@pytest.mark.parametrize("version", ["0.29.0+cpu.1", "0.29.0+cu130", "0.29.1", "0.29.0+local", None])
def test_cpu_only_rejects_unrelated_versions(monkeypatch, version):
    monkeypatch.setenv("JITTOR_VLLM_CPU_WHEEL", "1")
    monkeypatch.setenv("JT_BACKEND", "cpu")
    assert not cpu_wheel.verified_cpu_wheel(version)


def test_cpu_needs_archive_origin_and_entire_python_tree(tmp_path, monkeypatch):
    root = tmp_path / "vllm"
    root.mkdir()
    init = root / "__init__.py"
    init.write_text("x = 1\n")
    spec = ModuleSpec("vllm", None, origin=str(init.resolve()))

    class Wheel:
        version = "0.29.0+cpu"
        digest = "incorrect"

        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({"archive_info": {"hashes": {"sha256": self.digest}}})

        def locate_file(self, name):
            return tmp_path / name

    dist = Wheel()
    monkeypatch.delitem(cpu_wheel.sys.modules, "vllm", raising=False)
    monkeypatch.setattr(cpu_wheel, "metadata", SimpleNamespace(distribution=lambda name: dist))
    monkeypatch.setattr(cpu_wheel, "machinery", SimpleNamespace(PathFinder=SimpleNamespace(find_spec=lambda *args: spec)))
    monkeypatch.setattr(cpu_wheel, "CPU_PYTHON_SHA256", cpu_wheel._manifest(root.resolve()))

    def matches():
        return cpu_wheel.verified_cpu_wheel(dist.version)
    monkeypatch.delenv("JITTOR_VLLM_CPU_WHEEL", raising=False)
    monkeypatch.setenv("JT_BACKEND", "cpu")
    assert not matches()
    monkeypatch.setenv("JITTOR_VLLM_CPU_WHEEL", "1")
    assert not matches()
    dist.digest = cpu_wheel.CPU_WHEEL_SHA256
    assert matches()
    monkeypatch.setenv("JT_BACKEND", "acl")
    assert not matches()
    monkeypatch.setenv("JT_BACKEND", "cpu")
    spec.origin = str(tmp_path / "shadow.py")
    assert not matches()
    spec.origin = str(init.resolve())
    init.write_text("x = 2\n")
    assert not matches()
    init.write_text("x = 1\n")
    (root / "extra.py").write_text("x = 1\n")
    assert not matches()


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    from jittor_vllm import bootstrap

    package = tmp_path / "vllm"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text("x = 1\n")
    body = package / "body.py"
    body.write_text("y = 2\n")
    dist = SimpleNamespace(version=cpu_wheel.CPU_VERSION, root=tmp_path,
                           digest=cpu_wheel.CPU_WHEEL_SHA256)
    dist.read_text = lambda name: json.dumps({"archive_info": {"hashes": {"sha256": dist.digest}}})
    dist.locate_file = lambda name: dist.root / name
    md = SimpleNamespace(distribution=lambda name: dist, version=lambda name: dist.version)
    monkeypatch.setattr(cpu_wheel, "metadata", md)
    monkeypatch.setattr(bootstrap, "metadata", md)
    monkeypatch.setenv("JITTOR_VLLM_CPU_WHEEL", "1")
    monkeypatch.setenv("JT_BACKEND", "cpu")
    monkeypatch.setattr(cpu_wheel, "CPU_PYTHON_SHA256", cpu_wheel._manifest(package.resolve()))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(cpu_wheel.sys.modules, "vllm", raising=False)
    monkeypatch.setattr(bootstrap, "_installed", False)
    verified = bootstrap._require_supported_version()
    assert verified
    monkeypatch.setattr(bootstrap, "_cpu_wheel", verified)
    monkeypatch.setattr(bootstrap, "_installed", True)
    return bootstrap, dist, package


@pytest.mark.parametrize("fault", [
    "changed", "removed", "added", "archive", "distribution", "backend", "standard",
])
def test_repeated_activation_rechecks_the_active_wheel(candidate, monkeypatch, fault):
    import shutil

    bootstrap, dist, package = candidate
    assert bootstrap._require_supported_version()
    if fault == "changed":
        (package / "body.py").write_text("y = 3\n")
    elif fault == "removed":
        (package / "body.py").unlink()
    elif fault == "added":
        (package / "new.py").write_text("z = 4\n")
    elif fault == "archive":
        dist.digest = "0" * 64
    elif fault == "distribution":
        other = package.parent / "other"
        shutil.copytree(package, other / "vllm")
        dist.root = other
        monkeypatch.syspath_prepend(str(other))
    elif fault == "backend":
        monkeypatch.setenv("JT_BACKEND", "cuda")
    elif fault == "standard":
        dist.version = bootstrap.UPSTREAM_VERSION
    with pytest.raises(RuntimeError):
        bootstrap._require_supported_version()
    with pytest.raises(RuntimeError):
        bootstrap.arm(register_callback=lambda *a: None)


def test_submodule_replacement_is_detected_without_reimporting_vllm(candidate):
    bootstrap, _, package = candidate
    finder = bootstrap._ArmOnFirstImport()
    path = [str(package)]
    assert finder.find_spec("vllm.body", path) is None
    (package / "body.py").write_text("y = 3\n")
    with pytest.raises(RuntimeError):
        finder.find_spec("vllm.body", path)


def test_directory_symlink_cannot_add_unverified_sources(candidate, tmp_path):
    _, dist, package = candidate
    other = tmp_path / "other"
    other.mkdir()
    (other / "shadow.py").write_text("x = 42\n")
    try:
        (package / "other").symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks is unavailable")
    with pytest.raises(RuntimeError):
        cpu_wheel.verified_cpu_wheel(dist.version)


@pytest.mark.parametrize("action", ["rewrite", "replace", "add", "remove"])
def test_tree_drift_during_scan_is_rejected(candidate, monkeypatch, action):
    _, dist, package = candidate
    saved = cpu_wheel._read_source
    init = package / "__init__.py"

    def read_then_change(path, stamp):
        result = saved(path, stamp)
        if path.name == "body.py":
            if action == "replace":
                temporary = package / "next"
                temporary.write_bytes(init.read_bytes())
                temporary.replace(init)
            elif action == "rewrite":
                init.write_text("larger = 1")
            elif action == "add":
                (package / "extra.py").write_text("x = 1")
            elif action == "remove":
                init.unlink()
        return result

    monkeypatch.setattr(cpu_wheel, "_read_source", read_then_change)
    with pytest.raises(RuntimeError, match="changed during verification"):
        cpu_wheel.verified_cpu_wheel(dist.version)


def test_submodule_resolution_checks_only_requested_file(candidate, monkeypatch):
    bootstrap, _, package = candidate
    finder = bootstrap._ArmOnFirstImport()
    path = [str(package)]
    original = cpu_wheel._read_source
    reads = []

    def counted(source, stamp):
        reads.append(source.name)
        return original(source, stamp)

    monkeypatch.setattr(cpu_wheel, "_read_source", counted)
    assert finder.find_spec("vllm.body", path) is None
    assert finder.find_spec("vllm.unsupplied", path) is None
    assert reads == ["body.py"]
    extra = package / "added.py"
    extra.write_text("x = 3")
    with pytest.raises(RuntimeError, match="Unexpected Python"):
        finder.find_spec("vllm.added", path)

@pytest.mark.parametrize("missing", ["_is_avx512_supported", "_is_avx512_bf16_supported"])
def test_cpu_admission_requires_frontend_probes_before_install(candidate, monkeypatch, missing):
    bootstrap, _, _ = candidate
    probes = {"_is_avx512_supported": lambda: False, "_is_avx512_bf16_supported": lambda: False}
    probes[missing] = None
    torch = SimpleNamespace(cpu=SimpleNamespace(**probes))
    monkeypatch.setitem(cpu_wheel.sys.modules, "torch", torch)
    monkeypatch.setattr(bootstrap, "_installed", False)
    before = {k: cpu_wheel.sys.modules.get(k) for k in bootstrap._EXTENSION_MODULES}
    with pytest.raises(RuntimeError, match="materialize_cpu_recipe"):
        bootstrap.install()
    assert not bootstrap._installed
    assert before == {k: cpu_wheel.sys.modules.get(k) for k in bootstrap._EXTENSION_MODULES}


def test_unlisted_source_rejected_even_when_file_finder_cache_misses(candidate, monkeypatch):
    bootstrap, _, package = candidate
    finder = bootstrap._ArmOnFirstImport()
    (package / "added.py").write_text("x = 3")
    original = cpu_wheel.machinery.PathFinder.find_spec

    def stale(name, *args, **kwargs):
        return None if name == "vllm.added" else original(name, *args, **kwargs)

    monkeypatch.setattr(cpu_wheel.machinery.PathFinder, "find_spec", stale)
    with pytest.raises(RuntimeError, match="Unexpected Python"):
        finder.find_spec("vllm.added", [str(package)])

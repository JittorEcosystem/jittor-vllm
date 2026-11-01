"""The independent test harness must not guess a main-repository checkout."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from _support import paths, pytest_policy
from _support.child_process import run_python_child


def test_explicit_source_is_validated_without_distribution_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("JITTOR_COMPAT_SOURCE", str(tmp_path))
    monkeypatch.setattr(paths.metadata, "distribution", lambda name: pytest.fail("unexpected fallback"))
    with pytest.raises(RuntimeError, match="missing module_patcher.py"):
        paths.compat_source()
    for name in ("module_patcher.py", "transaction.py"):
        (tmp_path / name).write_text("")
    assert paths.compat_source() == tmp_path


def test_installed_distribution_path_is_used_without_importing_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("JITTOR_COMPAT_SOURCE", raising=False)
    calls = []
    def distribution(name):
        calls.append(name)
        return SimpleNamespace(locate_file=lambda relative: tmp_path / relative)
    monkeypatch.setattr(paths.metadata, "distribution", distribution)
    package = tmp_path / "jittor/compat"
    package.mkdir(parents=True)
    for name in ("module_patcher.py", "transaction.py"):
        (package / name).write_text("")
    before = set(sys.modules)
    assert paths.compat_source() == package
    assert calls == ["jittor-torch"]
    assert not set(sys.modules) - before


def test_missing_distribution_is_an_error_not_a_skip(monkeypatch):
    monkeypatch.delenv("JITTOR_COMPAT_SOURCE", raising=False)
    def missing(name):
        raise paths.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(paths.metadata, "distribution", missing)
    with pytest.raises(RuntimeError, match="sibling source checkouts are not searched"):
        paths.compat_source()




def test_unclassified_files_fail_the_suite_inventory(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "jittor_vllm_adapters").mkdir()
    (tmp_path / "tests/test_new.py").write_text("def test_new(): pass\n")
    monkeypatch.setattr(pytest_policy, "ROOT", tmp_path)
    monkeypatch.setattr(pytest_policy, "HOST_FILES", frozenset())
    monkeypatch.setattr(pytest_policy, "RUNTIME_FILES", frozenset())
    with pytest.raises(pytest.UsageError, match="unclassified=.*test_new.py"):
        pytest_policy.inventory()


def test_child_imports_this_checkout_without_native_runtime():
    program = (
        "import sys; from pathlib import Path; import jittor_vllm_adapters; "
        "assert Path(jittor_vllm_adapters.__file__).resolve().parents[1] == Path(%r); "
        "assert not {'jittor', 'jittor_core', 'torch'} & sys.modules.keys()"
    ) % str(paths.ROOT)
    result = run_python_child(["-c", program], timeout=10)
    assert result.returncode == 0, result.stderr


def test_child_timeout_reports_failure():
    with pytest.raises(AssertionError, match="did not finish"):
        run_python_child(["-c", "import time; time.sleep(10)"], timeout=0.05)
def _profile_checker():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('profile_checker', root / 'tools/check_compatibility.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


def test_vllm_profile_preserves_historical_scope():
    root, checker = _profile_checker()
    profiles = checker.validate_profiles(root)
    profile = profiles[(root / "profiles/decoder-primitives-0.29.0.json").resolve()]
    assert profile['upstream']['version'] == '0.29.0'
    assert profile['ready_to_run'] is False


def test_vllm_profile_rejects_changed_source(tmp_path):
    import json
    import pytest
    root, checker = _profile_checker()
    matrix = json.loads((root / 'compatibility.json').read_text())
    profile = json.loads((root / 'profiles/decoder-primitives-0.29.0.json').read_text())
    profile['upstream']['commit'] = '0' * 40
    (tmp_path / 'profiles').mkdir()
    (tmp_path / 'profiles/bad.json').write_text(json.dumps(profile))
    with pytest.raises(ValueError, match='version/commit drift'):
        checker.validate_profiles(tmp_path, matrix)


def test_vllm_profile_rejects_unearned_engine_claim(tmp_path):
    import json
    import pytest
    root, checker = _profile_checker()
    matrix = json.loads((root / 'compatibility.json').read_text())
    profile = json.loads((root / 'profiles/decoder-primitives-0.29.0.json').read_text())
    profile['engine_accepted'] = True
    (tmp_path / 'profiles').mkdir()
    (tmp_path / 'profiles/bad.json').write_text(json.dumps(profile))
    with pytest.raises(ValueError, match='cannot grant engine'):
        checker.validate_profiles(tmp_path, matrix)
def test_runtime_recipe_cannot_expand_recorded_device_scope(tmp_path):
    import json
    import pytest
    root, checker = _profile_checker()
    matrix = json.loads((root / "compatibility.json").read_text())
    profile = json.loads((root / "profiles/qwen3-0.6b-cuda-eager.json").read_text())
    (tmp_path / "profiles").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/validation.json").write_text((root / "docs/validation.json").read_text())
    profile["execution"]["tensor_parallel_size"] = 2
    (tmp_path / "profiles/expanded.json").write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="recorded execution"):
        checker.validate_profiles(tmp_path, matrix)


@pytest.fixture
def framework_pin():
    commit = "a" * 40
    archive = "https://codeload.github.com/Jittor/jittor/tar.gz/" + commit
    matrix = {
        "framework_source": {
            "repository": "https://github.com/Jittor/jittor",
            "commit": commit, "version": "2.0.1",
        },
        "framework_prerequisites": {
            "source_commit": commit, "core_version": "2.0.1",
            "frontend_version": "2.0.1",
        },
    }
    project = {"dependencies": [
        "jittor @ " + archive,
        "jittor-torch @ " + archive + "#subdirectory=compat",
        "vllm==0.29.0",
    ]}
    return matrix, project


def test_framework_source_accepts_one_public_immutable_archive(framework_pin):
    _, checker = _profile_checker()
    matrix, project = framework_pin
    checker.validate_framework_source(matrix, project)


@pytest.mark.parametrize("fault", [
    "wrong_repository", "short_sha", "branch_sha", "missing_version",
    "old_version", "prerelease_version", "noncanonical_version",
    "mismatched_frontend_version", "mismatched_core_version", "mismatched_record_sha",
    "wrong_dependency_sha", "branch_dependency", "missing_core", "missing_frontend",
    "wrong_subdirectory", "core_subdirectory", "conditional_core", "duplicate_core",
])
def test_framework_source_rejects_installation_drift(framework_pin, fault):
    _, checker = _profile_checker()
    matrix, project = framework_pin
    source = matrix["framework_source"]
    prerequisites = matrix["framework_prerequisites"]
    dependencies = project["dependencies"]
    if fault == "wrong_repository":
        source["repository"] = "https://github.com/unreviewed/jittor"
    elif fault == "short_sha":
        source["commit"] = "a" * 7
    elif fault == "branch_sha":
        source["commit"] = "2.0-refactor"
    elif fault == "missing_version":
        source.pop("version")
    elif fault == "old_version":
        source["version"] = "2.0.0"
    elif fault == "prerelease_version":
        source["version"] = "2.0.1.dev1"
    elif fault == "noncanonical_version":
        source["version"] = "v2.0.1"
    elif fault == "mismatched_frontend_version":
        prerequisites["frontend_version"] = "2.0.0"
    elif fault == "mismatched_core_version":
        prerequisites["core_version"] = "2.0.0"
    elif fault == "mismatched_record_sha":
        prerequisites["source_commit"] = "b" * 40
    elif fault == "wrong_dependency_sha":
        dependencies[1] = dependencies[1].replace("a" * 40, "b" * 40)
    elif fault == "branch_dependency":
        dependencies[0] = dependencies[0].replace("a" * 40, "2.0-refactor")
    elif fault == "missing_core":
        dependencies.pop(0)
    elif fault == "missing_frontend":
        dependencies.pop(1)
    elif fault == "wrong_subdirectory":
        dependencies[1] = dependencies[1].replace("subdirectory=compat", "subdirectory=adapters")
    elif fault == "core_subdirectory":
        dependencies[0] += "#subdirectory=compat"
    elif fault == "conditional_core":
        dependencies[0] += ' ; python_version < "3.10"'
    elif fault == "duplicate_core":
        dependencies.append(dependencies[0])
    with pytest.raises(ValueError, match="framework"):
        checker.validate_framework_source(matrix, project)


def _artifact_checker():
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("artifact_checker", root / "tools/check_artifacts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_artifact_dependencies_compare_requirements_not_writer_spacing(framework_pin):
    checker = _artifact_checker()
    _, project = framework_pin
    declared = project["dependencies"] + ['numpy; python_version < "3.10"', 'pillow; platform_machine == "extra"']
    metadata = [value.replace(" @ ", "@ ") for value in declared]
    metadata.append('pytest==7.4.4; extra == "test"')
    checker.validate_runtime_dependencies(declared, metadata)


@pytest.mark.parametrize("fault", ["missing", "old_frontend", "different_archive", "conditional", "unexpected"])
def test_artifact_dependencies_reject_missing_or_changed_runtime_requirements(framework_pin, fault):
    checker = _artifact_checker()
    _, project = framework_pin
    declared = project["dependencies"]
    metadata = list(declared)
    if fault == "missing":
        metadata.pop(0)
    elif fault == "old_frontend":
        metadata[1] = "jittor-torch==2.0.0"
    elif fault == "different_archive":
        metadata[0] = metadata[0].replace("a" * 40, "b" * 40)
    elif fault == "conditional":
        metadata[0] += ' ; extra == "test"'
    elif fault == "unexpected":
        metadata.append("unreviewed-package==1.0")
    with pytest.raises(ValueError, match="runtime dependencies differ"):
        checker.validate_runtime_dependencies(declared, metadata)

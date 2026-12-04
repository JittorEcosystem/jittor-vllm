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
    assert calls == ["jittor-compat"]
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
    (tmp_path / "jittor_vllm").mkdir()
    (tmp_path / "tests/test_new.py").write_text("def test_new(): pass\n")
    monkeypatch.setattr(pytest_policy, "ROOT", tmp_path)
    monkeypatch.setattr(pytest_policy, "HOST_FILES", frozenset())
    monkeypatch.setattr(pytest_policy, "RUNTIME_FILES", frozenset())
    with pytest.raises(pytest.UsageError, match="unclassified=.*test_new.py"):
        pytest_policy.inventory()


def test_child_imports_this_checkout_without_native_runtime():
    program = (
        "import sys; from pathlib import Path; import jittor_vllm; "
        "assert Path(jittor_vllm.__file__).resolve().parents[1] == Path(%r); "
        "assert not {'jittor', 'jittor_core', 'torch'} & sys.modules.keys()"
    ) % str(paths.ROOT)
    result = run_python_child(["-c", program], timeout=10)
    assert result.returncode == 0, result.stderr


def test_child_timeout_reports_failure():
    with pytest.raises(AssertionError, match="did not finish"):
        run_python_child(["-c", "import time; time.sleep(10)"], timeout=0.05)
def _compatibility_checker():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('profile_checker', root / 'tools/check_compatibility.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


@pytest.fixture
def framework_pin():
    commit = "a" * 40
    archive = "https://github.com/Jittor/jittor/archive/" + commit + ".tar.gz"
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
        "jittor-compat @ " + archive + "#subdirectory=compat",
        "vllm==0.29.0",
    ]}
    return matrix, project


def test_framework_source_accepts_one_public_immutable_archive(framework_pin):
    _, checker = _compatibility_checker()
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
    _, checker = _compatibility_checker()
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
        metadata[1] = "jittor-compat==2.0.0"
    elif fault == "different_archive":
        metadata[0] = metadata[0].replace("a" * 40, "b" * 40)
    elif fault == "conditional":
        metadata[0] += ' ; extra == "test"'
    elif fault == "unexpected":
        metadata.append("unreviewed-package==1.0")
    with pytest.raises(ValueError, match="runtime dependencies differ"):
        checker.validate_runtime_dependencies(declared, metadata)


def _rms_fork_pin():
    import json
    import tomllib
    root, checker = _compatibility_checker()
    matrix = json.loads((root / 'compatibility.json').read_text())
    project = tomllib.loads((root / 'pyproject.toml').read_text())['project']
    return checker, matrix, project


def test_reviewed_rms_fork_uses_one_exact_public_archive():
    checker, matrix, project = _rms_fork_pin()
    checker.validate_framework_source(matrix, project)
    assert matrix['framework_source']['upstream_merged'] is False
    assert matrix['acl_candidate']['framework_profile']['source_override_allowed'] is False
    assert matrix['standalone_rms_cohort']['production_replacement'] is False


@pytest.mark.parametrize('field,value', [
    ('repository', 'https://github.com/unreviewed/jittor'),
    ('commit', 'aa9d4c42625d0186d1e4a1197219721b94703f35'),
    ('upstream_repository', 'https://github.com/unreviewed/jittor'),
    ('upstream_repository', None),
    ('upstream_merged', True),
    ('upstream_merged', None),
])
def test_rms_fork_does_not_admit_other_source_identities(field, value):
    checker, matrix, project = _rms_fork_pin()
    matrix['framework_source'][field] = value
    with pytest.raises(ValueError, match='framework source'):
        checker.validate_framework_source(matrix, project)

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

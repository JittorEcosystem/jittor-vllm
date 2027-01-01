"""Private CPU materialization must preserve public metadata outside three pins."""

from hashlib import sha256
import json
import subprocess
import tomllib

import pytest

from tools import materialize_cpu_recipe as recipe


def test_private_recipe_preserves_build_and_writes_only_verified_sources(tmp_path, monkeypatch):
    project = recipe.ROOT / "pyproject.toml"
    before = project.read_bytes()
    expected = tomllib.loads(before.decode())
    manifest = json.loads((recipe.ROOT / "support/source-qualification.json").read_bytes())
    matrix = json.loads((recipe.ROOT / "compatibility.json").read_bytes())
    cpu = matrix["adapters"][0]["version_guard"]["private_cpu_wheel"]
    commit = cpu["framework_commit"]
    core = tmp_path / "Core #1"
    core.mkdir()
    wheel = tmp_path / "test+cpu.whl"
    wheel.write_bytes(b"fixture")
    sha = sha256(wheel.read_bytes()).hexdigest()

    def core_uri(repo, pin):
        assert repo == core
        assert pin == commit
        return f"git+{repo.as_uri()}@{pin}"

    checked = recipe._wheel_uri

    def wheel_uri(archive, digest):
        assert archive == wheel
        assert digest == next(c["constants"]["CPU_WHEEL_SHA256"] for c in matrix["source_contracts"]
                              if c["module"] == cpu["source_contract"])
        return checked(archive, sha)

    monkeypatch.setattr(recipe, "_core_uri", core_uri)
    monkeypatch.setattr(recipe, "_wheel_uri", wheel_uri)
    output = tmp_path / "out"
    recipe.materialize(output, core, wheel)
    assert before == project.read_bytes()
    expected["project"]["version"] += "+cpu"
    uri = core_uri(core, commit)
    expected["project"]["dependencies"] = [
        "jittor @ " + uri, "jittor-compat @ " + uri + "#subdirectory=compat",
        f"vllm @ {wheel.as_uri()}#sha256={sha}",
    ]
    assert tomllib.loads((output / "pyproject.toml").read_text(encoding="utf-8")) == expected
    src = output / "jittor_vllm"
    assert {p.relative_to(src).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in src.rglob("*") if p.is_file()} == manifest["current_runtime_sha256"]
    assert {p.name for p in output.iterdir()} == {"jittor_vllm", "README.md", "LICENSE.txt", "pyproject.toml"}


@pytest.mark.parametrize("target", ["existing", "checkout"])
def test_output_never_overwrites_existing_or_public_files(tmp_path, target):
    output = tmp_path if target == "existing" else recipe.ROOT / "private-output"
    with pytest.raises(ValueError, match="outside"):
        recipe.materialize(output, tmp_path, tmp_path)


def test_invalid_sources_are_rejected_without_output(tmp_path):
    wheel = tmp_path / "untrusted.whl"
    wheel.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        recipe._wheel_uri(wheel, "a" * 64)
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="commit"):
        recipe.materialize(out, repo, wheel)
    assert not out.exists()


def test_core_url_uses_immutable_commit_and_escapes_paths(tmp_path):
    repo = tmp_path / "core # with spaces"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-qm", "fixture"], check=True)
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert recipe._core_uri(repo, commit) == f"git+{repo.resolve().as_uri()}@{commit}"
    with pytest.raises(ValueError, match="full commit"):
        recipe._core_uri(repo, "HEAD")


def test_materialized_cpu_recipe_matches_runtime_doctor_contract(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from packaging.requirements import Requirement
    from jittor_vllm import cpu_wheel, runtime

    matrix = json.loads((recipe.ROOT / "compatibility.json").read_bytes())
    cpu = matrix["adapters"][0]["version_guard"]["private_cpu_wheel"]
    commit = cpu["framework_commit"]
    core = tmp_path / "core"
    core.mkdir()
    wheel = tmp_path / "vllm-0.29.0+cpu.whl"
    wheel.write_bytes(b"fixture-cpu-wheel")
    sha = sha256(wheel.read_bytes()).hexdigest()

    monkeypatch.setattr(recipe, "_core_uri", lambda r, pin: f"git+{r.resolve().as_uri()}@{pin}")
    real_wheel_uri = recipe._wheel_uri
    monkeypatch.setattr(recipe, "_wheel_uri", lambda archive, digest: real_wheel_uri(archive, sha))

    output = tmp_path / "recipe-out"
    recipe.materialize(output, core, wheel)
    deps = tomllib.loads((output / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    parsed = {Requirement(d).name: Requirement(d).url for d in deps}

    # Build PEP 610 direct_url.json payloads corresponding to the materialized git+...@commit URLs.
    direct_urls = {}
    for pkg in ("jittor", "jittor-compat"):
        url = parsed[pkg]
        base, frag = (url.split("#", 1) + [""])[:2]
        repo_url, pin = base.removeprefix("git+").rsplit("@", 1)
        payload = {"url": repo_url, "vcs_info": {"vcs": "git", "commit_id": pin}}
        if frag.startswith("subdirectory="):
            payload["subdirectory"] = frag.split("=", 1)[1]
        direct_urls[pkg] = ("ok", payload)

    versions = {
        "jittor": cpu["framework_version"],
        "jittor-compat": cpu["framework_version"],
        "jittor-vllm": matrix["package"]["version"] + "+cpu",
        "vllm": cpu_wheel.CPU_VERSION,
        "transformers": "5.13.0",
    }
    monkeypatch.setattr(runtime.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(runtime, "_direct_url_info", direct_urls.__getitem__)
    monkeypatch.setattr(runtime, "verified_cpu_wheel", lambda v: v == cpu_wheel.CPU_VERSION)
    monkeypatch.setattr(runtime, "_entry_points",
                        lambda: [SimpleNamespace(name="jittor_vllm", value=runtime.ENTRY_POINT)])
    real_find = runtime.importlib.machinery.PathFinder.find_spec
    monkeypatch.setattr(
        runtime.importlib.machinery.PathFinder, "find_spec",
        lambda fullname, *a, **k: SimpleNamespace(origin="/fixture/vllm/__init__.py")
        if fullname == "vllm" else real_find(fullname, *a, **k),
    )
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/fixture/bin/" + name)

    report = runtime.doctor(device="cpu", runtime=False)
    assert report["preflight_ok"] is True, report["issues"]
    assert report["cpu_wheel_active"] is True
    assert report["expected_framework_commit"] == commit


@pytest.mark.parametrize("tamper", ["extra_dep", "bad_entry_point", "bad_script"])
def test_private_recipe_rejects_unexpected_dependencies_or_entry_points(tmp_path, monkeypatch, tamper):
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    pyproject = (recipe.ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tamper == "extra_dep":
        pyproject = pyproject.replace('"vllm==0.29.0",', '"vllm==0.29.0",\n    "jittor>=9",')
    elif tamper == "bad_entry_point":
        pyproject = pyproject.replace('jittor_vllm = "jittor_vllm:register"', 'jittor_vllm = "evil:hook"')
    else:
        pyproject = pyproject.replace('jittor-vllm = "jittor_vllm.cli:main"', 'jittor-vllm = "evil:cli"')
    (fake_root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    matrix = json.loads((recipe.ROOT / "compatibility.json").read_bytes())
    monkeypatch.setattr(recipe, "ROOT", fake_root)
    monkeypatch.setattr(recipe, "_core_uri", lambda r, pin: f"git+{r.resolve().as_uri()}@{pin}")
    monkeypatch.setattr(recipe, "_wheel_uri", lambda archive, digest: f"{archive.resolve().as_uri()}#sha256={digest}")
    with pytest.raises(ValueError, match="Unexpected (dependency list|entry points|console scripts)"):
        recipe._project(matrix, tmp_path, tmp_path / "v.whl")

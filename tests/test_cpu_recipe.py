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

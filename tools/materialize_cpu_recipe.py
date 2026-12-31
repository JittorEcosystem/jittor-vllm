"""Generate an isolated local CPU build using verified, explicitly supplied sources."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def _core_uri(core, commit):
    if not core.is_dir() or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Supply the pinned Core repository and a full commit")
    path = core.resolve()
    result = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(path), "rev-parse", "--verify", commit + "^{commit}"],
        capture_output=True, text=True,
    )
    if result.returncode or result.stdout.strip() != commit:
        raise ValueError("Core repository lacks the pinned CPU commit")
    return f"git+{path.as_uri()}@{commit}"


def _wheel_uri(wheel, digest):
    if wheel.suffix != ".whl" or wheel.is_symlink() or not wheel.is_file():
        raise ValueError("Supply the original CPU wheel")
    with wheel.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("CPU wheel SHA-256 mismatch")
    return f"{wheel.resolve().as_uri()}#sha256={digest}"


def _project(matrix, core, wheel):
    adapter, = (a for a in matrix["adapters"] if a["entry_point"] == "jittor_vllm")
    cpu = adapter["version_guard"]["private_cpu_wheel"]
    contract, = (c["constants"] for c in matrix["source_contracts"] if c["module"] == cpu["source_contract"])
    uri = _core_uri(core, cpu["framework_commit"])
    spec = {
        "jittor": uri,
        "jittor-compat": uri + "#subdirectory=compat",
        "vllm": _wheel_uri(wheel, contract["CPU_WHEEL_SHA256"]),
    }
    # Preserve entry points, optional extras and build settings verbatim.
    source = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    original = tomllib.loads(source)
    project = original["project"]
    version = matrix["package"]["version"]
    if project["version"] != version:
        raise ValueError("Adapter version drift")
    expected_deps = [name + req for name, req in matrix["package"]["requires"].items()]
    actual_deps = project.get("dependencies", [])
    if len(actual_deps) != len(expected_deps) or set(actual_deps) != set(expected_deps):
        raise ValueError("Unexpected dependency list in pyproject.toml")
    expected_entries = {
        "jittor.module_patches": {adapter["entry_point"]: f"{adapter['entry_point']}:register"},
        "vllm.general_plugins": {"jittor_vllm_runtime_guard": "jittor_vllm.worker:bootstrap"},
    }
    if project.get("entry-points") != expected_entries:
        raise ValueError("Unexpected entry points in pyproject.toml")
    if project.get("scripts") != {"jittor-vllm": "jittor_vllm.cli:main"}:
        raise ValueError("Unexpected console scripts in pyproject.toml")
    project["version"] = version + "+cpu"
    source = source.replace(f'version = "{version}"', f'version = "{version}+cpu"')
    for name, url in spec.items():
        old = name + matrix["package"]["requires"][name]
        new = f"{name} @ {url}"
        if project["dependencies"].count(old) != 1:
            raise ValueError(f"Missing or duplicate dependency: {name}")
        project["dependencies"][project["dependencies"].index(old)] = new
        source = source.replace(json.dumps(old), json.dumps(new))
    if tomllib.loads(source) != original:
        raise ValueError("Private dependency substitution failed")
    return source


def materialize(output, core, wheel):
    if output.is_symlink() or output.exists() or output.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new output directory outside this checkout")
    output = output.resolve()
    manifest = json.loads((ROOT / "support/source-qualification.json").read_bytes())
    matrix = (ROOT / "compatibility.json").read_bytes()
    if hashlib.sha256(matrix).hexdigest() != manifest["current_compatibility_sha256"]:
        raise ValueError("Adapter compatibility matrix drift")
    project = _project(json.loads(matrix), core, wheel)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "project"
        package = stage / "jittor_vllm"
        package.mkdir(parents=True)
        for rel, digest in manifest["current_runtime_sha256"].items():
            if not re.fullmatch(r"(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", rel):
                raise ValueError("Unexpected adapter source name")
            path = ROOT / "jittor_vllm" / rel
            if path.is_symlink() or not path.resolve().is_relative_to(ROOT / "jittor_vllm"):
                raise ValueError("Unexpected adapter source path")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Adapter source drift: {rel}")
            target = package / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for name in ("README.md", "LICENSE.txt"):
            (stage / name).write_bytes((ROOT / name).read_bytes())
        (stage / "pyproject.toml").write_text(project, encoding="utf-8", newline="\n")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--vllm-wheel", type=Path, required=True)
    args = parser.parse_args()
    materialize(args.output, args.core, args.vllm_wheel)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Inspect tutorial provenance without importing a runtime or launching training."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXPECTED_REPOSITORY = "https://github.com/verl-project/verl.git"
EXPECTED_REF = "1876b06d0a3e4e71e06230be10af14492ca8a75b"


def git(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def validate_manifest(manifest):
    if manifest["schema_version"] != 1:
        raise ValueError("unsupported manifest schema")
    if manifest["repository"] != EXPECTED_REPOSITORY or manifest["ref"] != EXPECTED_REF:
        raise ValueError("the tutorial requires the reviewed official source identity")
    if manifest["module_version"] != "0.9.1":
        raise ValueError("adapter source version is not 0.9.1")
    paths = set()
    for item in manifest["files"]:
        path = PurePosixPath(item["path"])
        if path.is_absolute() or ".." in path.parts or str(path) in paths:
            raise ValueError("invalid or duplicate manifest path")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("invalid source digest")
        paths.add(str(path))
    required = {
        "LICENSE", "uv.lock", "pyproject.toml", "verl/version/version",
        "verl/utils/tensordict_utils.py", manifest["entrypoint"], manifest["preprocess"],
    }
    if not required.issubset(paths):
        raise ValueError("manifest is missing required source files")
    if manifest["jittor_training"]["status"] != "not_validated":
        raise ValueError("training acceptance requires a new reviewed evidence implementation")


def check_source(manifest, checkout):
    checkout = checkout.resolve(strict=True)
    if Path(git(checkout, "rev-parse", "--show-toplevel")).resolve() != checkout:
        raise ValueError("--checkout must name the upstream repository root")
    if git(checkout, "rev-parse", "HEAD") != EXPECTED_REF:
        raise ValueError("upstream HEAD differs from the reviewed commit")
    remote = git(checkout, "remote", "get-url", "origin")
    if remote not in (EXPECTED_REPOSITORY, EXPECTED_REPOSITORY[:-4],
                      "git@github.com:verl-project/verl.git"):
        raise ValueError("origin is not the official verl repository")
    if git(checkout, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("upstream checkout is dirty or has untracked files")
    for item in manifest["files"]:
        path = checkout / item["path"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or symlinked source: " + item["path"])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"] or len(data) != item["bytes"]:
            raise ValueError("source content changed: " + item["path"])
    if (checkout / "verl/version/version").read_text().strip() != "0.9.1":
        raise ValueError("upstream version changed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true",
                      help="check local provenance structure; not training acceptance")
    mode.add_argument("--checkout", type=Path,
                      help="verify a clean official checkout; never execute its scripts")
    mode.add_argument("--require-training", action="store_true",
                      help="require accepted Jittor GRPO training (currently always fails)")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads((ROOT / "upstream.json").read_text())
        validate_manifest(manifest)
        if args.checkout:
            check_source(manifest, args.checkout)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print("Source check failed: " + str(error), file=sys.stderr)
        return 1
    if args.metadata_only or args.checkout:
        scope = "source identity" if args.checkout else "local metadata structure"
        print("Verified " + scope + "; Jittor end-to-end GRPO: NOT VALIDATED.")
        return 0
    print("Jittor end-to-end GRPO: NOT VALIDATED. No training command is authorized by this check.")
    for missing in manifest["jittor_training"]["missing"]:
        print("- " + missing)
    return 2


if __name__ == "__main__":
    sys.exit(main())

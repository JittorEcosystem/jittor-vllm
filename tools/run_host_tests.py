#!/usr/bin/env python3
"""Run explicitly classified offline contracts without native Jittor bootstrap.

Uses installed jittor-torch files, or an explicit JITTOR_COMPAT_SOURCE override.
Real tensor/device tests and the unported external VERL oracle are reported as
outside this suite, not passed or silently skipped. Additional arguments are
passed to pytest (for example --collect-only or a particular test path).
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _, args = parser.parse_known_args()
    if args[:1] == ["--"]:
        args = args[1:]
    if any(value.startswith("--adapter-suite") for value in args):
        parser.error("this entry point runs host contracts only; use pytest for runtime/oracle suites")
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTHONPATH=os.pathsep.join((str(root), str(root / "tests"))))
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "JITTOR_TORCH_SHIM",
                "REAL_TORCH_SITE", "JITTOR_TORCH_PROJECT_ROOT", "JITTOR_TORCH_RUNTIME_ROOT"):
        env.pop(key, None)
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
               "--adapter-suite", "host"] + (args or ["-q"])
    return subprocess.run(command, cwd=root, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run explicitly selected original tests using their own pytest configuration.

Use a prepared, isolated runtime environment. This runner does not install
requirements, arm a backend, or turn a successful collection into acceptance.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from upstream_inventory import check, SNAPSHOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arguments', nargs=argparse.REMAINDER,
                        help='-- tests/<file>.py [pytest options]')
    args = parser.parse_args().arguments
    if args[:1] == ['--']:
        args = args[1:]
    if not args or not any(a.startswith('tests/') for a in args):
        parser.error('explicit upstream tests/<path> selection required')
    check()
    env = os.environ.copy()
    # Keep backend activation selected by the caller, but not pytest settings
    # or the adapter repository's test-helper paths from another suite.
    for key in ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS', 'PYTHONPATH'):
        env.pop(key, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    command = [sys.executable, '-m', 'pytest', '-c', str(SNAPSHOT / 'pyproject.toml'),
               '--confcutdir', str(SNAPSHOT), '-p', 'no:cacheprovider'] + args
    return subprocess.run(command, cwd=SNAPSHOT, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())

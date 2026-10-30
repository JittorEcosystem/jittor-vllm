"""Share the local policy with tests nested beside adapter implementations."""
import importlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
for path in (root / "tests", root):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_addoption(parser, pluginmanager):
    name = "_support.pytest_policy"
    if not pluginmanager.hasplugin(name):
        pluginmanager.register(importlib.import_module(name), name)

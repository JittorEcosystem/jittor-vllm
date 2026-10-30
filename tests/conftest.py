"""Use only the independent repository's test policy."""
import importlib
from pathlib import Path
import sys

for path in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_addoption(parser, pluginmanager):
    name = "_support.pytest_policy"
    if not pluginmanager.hasplugin(name):
        pluginmanager.register(importlib.import_module(name), name)

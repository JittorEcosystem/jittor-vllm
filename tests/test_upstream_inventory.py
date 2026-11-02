"""Ensure original tests and evidence cannot silently drift."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inventory(tmp_path):
    spec = importlib.util.spec_from_file_location('snapshot_check', ROOT / 'tools/upstream_inventory.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shutil.copytree(ROOT / 'upstream', tmp_path / 'upstream')
    shutil.copytree(ROOT / 'support', tmp_path / 'support')
    shutil.copy(ROOT / 'compatibility.json', tmp_path / 'compatibility.json')
    module.ROOT = tmp_path
    module.UPSTREAM = tmp_path / 'upstream'
    module.SNAPSHOT = module.UPSTREAM / 'vllm'
    return module


def test_original_snapshot(inventory):
    inventory.check()


def test_modified_assertion_rejected(inventory):
    path = next((inventory.SNAPSHOT / 'tests').rglob('test_*.py'))
    path.write_bytes(path.read_bytes() + b'\n# modified assertion\n')
    with pytest.raises(ValueError, match='modified files'):
        inventory.check()


def test_unsupported_promotion_rejected(inventory):
    path = inventory.ROOT / 'support/scope.json'
    data = json.loads(path.read_text())
    data['cases'][0]['status'] = 'supported'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='missing evidence'):
        inventory.check()


def test_catalog_drift_rejected(inventory):
    path = inventory.UPSTREAM / 'catalog.json'
    data = json.loads(path.read_text())
    data['entries'].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='catalog differs'):
        inventory.check()

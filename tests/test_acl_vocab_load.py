"""Offline source/registration contracts; numerical evidence uses real runtime."""
import ast
from pathlib import Path

from jittor_vllm import acl_vocab_load as loader


def test_opt_in_leaves_other_backends_unselected(monkeypatch):
    for backend in ('cpu', 'cuda', 'acl'):
        monkeypatch.setenv('JT_BACKEND', backend)
        monkeypatch.setenv('JITTOR_VLLM_PLATFORM', backend)
        for flag in (None, '0', '1'):
            if flag is None:
                monkeypatch.delenv(loader.FLAG, raising=False)
            else:
                monkeypatch.setenv(loader.FLAG, flag)
            assert loader.selected() is (backend == 'acl' and flag == '1')
    monkeypatch.setenv(loader.FLAG, '1')
    for backend, platform in (('cpu', 'acl'), ('acl', 'cpu'), ('cuda', 'acl')):
        monkeypatch.setenv('JT_BACKEND', backend)
        monkeypatch.setenv('JITTOR_VLLM_PLATFORM', platform)
        assert not loader.selected()


def test_complete_write_has_no_partial_data_store_and_is_registered():
    root = Path(__file__).resolve().parents[1]
    source = (root / 'jittor_vllm/acl_vocab_load.py').read_text()
    tree = ast.parse(source)
    body = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'copy_complete_weight')
    assert not any(isinstance(node, ast.Attribute) and node.attr == 'data' for node in ast.walk(body))
    copies = [node for node in ast.walk(body) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute) and node.func.attr == 'copy_']
    assert len(copies) == 1 and copies[0].func.value.id == 'param'
    assert 'acl_vocab_load.PATCHES' in (root / 'jittor_vllm/bootstrap.py').read_text()

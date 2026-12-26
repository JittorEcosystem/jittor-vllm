"""Offline source/registration contracts; numerical evidence uses real runtime."""
import ast
from pathlib import Path

import pytest

from jittor_vllm import acl_vocab_load as loader


def test_opt_in_leaves_other_backends_unselected(monkeypatch):
    for backend in ('cpu', 'cuda', 'acl'):
        monkeypatch.setenv('JT_BACKEND', backend)
        monkeypatch.setenv('JITTOR_VLLM_PLATFORM', backend)
        monkeypatch.delenv(loader.FLAG, raising=False)
        assert not loader.selected()
    monkeypatch.setenv(loader.FLAG, '1')
    assert loader.selected()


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


def trace_environment(monkeypatch):
    from jittor_vllm import trace_acl_engine as engine
    values = {'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
              engine.FLAG: '1', 'JITTOR_VLLM_TRACE_REPLAY_COMPONENT': '1',
              'VLLM_USE_V2_MODEL_RUNNER': '1', 'VLLM_ENABLE_V1_MULTIPROCESSING': '0',
              'JT_AUTO_GRAPH_REPLAY': '0', 'JITTOR_VLLM_ACL_PHYSICAL_DEVICES': '4',
              'ASCEND_RT_VISIBLE_DEVICES': '4', 'JT_HCCL_LOCAL_RANK': '0'}
    for name in ('JITTOR_VLLM_TRACE_CPU_ENGINE', 'JITTOR_VLLM_ACL_BASIC_ENGINE',
                 'JITTOR_VLLM_ACL_GREEDY_ENGINE', 'JITTOR_VLLM_ACL_POOLING_ENGINE',
                 'JITTOR_VLLM_ACL_PRIVATE_GENERATOR', 'JITTOR_VLLM_ACL_HTTP'):
        values[name] = '0'
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    for name in ('JT_HCCL_WORLD_SIZE', 'JT_HCCL_RANK', 'JT_NCCL_WORLD_SIZE', 'JT_NCCL_RANK'):
        monkeypatch.delenv(name, raising=False)
    return engine


def test_actual_trace_contract_selects_without_greedy(monkeypatch):
    engine = trace_environment(monkeypatch)
    assert engine.require_environment()
    assert loader.selected()


@pytest.mark.parametrize('name', [
    'JITTOR_VLLM_TRACE_CPU_ENGINE', 'JITTOR_VLLM_ACL_BASIC_ENGINE',
    'JITTOR_VLLM_ACL_GREEDY_ENGINE', 'JITTOR_VLLM_ACL_POOLING_ENGINE',
    'JITTOR_VLLM_ACL_PRIVATE_GENERATOR', 'JITTOR_VLLM_ACL_HTTP',
])
def test_trace_mutual_exclusions_are_not_bypassed(monkeypatch, name):
    engine = trace_environment(monkeypatch)
    monkeypatch.setenv(name, '1')
    with pytest.raises(RuntimeError, match='conflicting'):
        engine.require_environment()
    with pytest.raises(RuntimeError, match='conflicting'):
        loader.selected()


@pytest.mark.parametrize('name,value', [
    ('JITTOR_VLLM_TRACE_REPLAY_COMPONENT', '0'),
    ('VLLM_USE_V2_MODEL_RUNNER', '0'),
    ('VLLM_ENABLE_V1_MULTIPROCESSING', '1'),
    ('JT_AUTO_GRAPH_REPLAY', '1'),
    ('JITTOR_VLLM_ACL_PHYSICAL_DEVICES', '4,5'),
    ('JT_HCCL_LOCAL_RANK', '1'),
])
def test_trace_requires_complete_original_environment(monkeypatch, name, value):
    engine = trace_environment(monkeypatch)
    monkeypatch.setenv(name, value)
    with pytest.raises((RuntimeError, ValueError)):
        engine.require_environment()
    with pytest.raises((RuntimeError, ValueError)):
        loader.selected()

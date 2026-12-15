"""Exact source transformation and non-target refusals, without Core loading."""
import ast
from importlib import metadata
from pathlib import Path
import pytest
from jittor_vllm import acl_pooling_meta as api


def original():
    return Path(metadata.distribution('vllm').locate_file('vllm/model_executor/models/utils.py')).read_bytes()


def test_only_two_value_discarding_meta_transfers_change():
    source=original();code=api.transfer_code(source,'original.py')
    assert code is not None
    original_tree=ast.parse(source)
    expected=next(n for n in original_tree.body if isinstance(n,ast.FunctionDef)and n.name=='no_init_weights')
    calls=[n for n in ast.walk(expected)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='to']
    assert len(calls)==2 and all(ast.unparse(n)=="submodule.to('meta')"for n in calls)


@pytest.mark.parametrize('suffix',[b'\n# foreign',b'\nraise RuntimeError()'])
def test_foreign_source_rejected(suffix):
    with pytest.raises(RuntimeError,match='source changed'):api.transfer_code(original()+suffix,'foreign.py')


def test_non_target_path_leaves_foreign_module_untouched(monkeypatch):
    monkeypatch.delenv(api.acl_pooling_engine.FLAG,raising=False)
    assert api.patch(object()) is False

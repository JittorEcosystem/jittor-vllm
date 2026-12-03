import os
from pathlib import Path
import pytest
from jittor_vllm import trace_block_table as api
from jittor_vllm import trace_replay


def original_source():
    from importlib import metadata
    return Path(metadata.distribution('vllm').locate_file('vllm/v1/worker/gpu/block_table.py')).read_bytes()


def test_exact_original_block_source():
    import hashlib
    assert hashlib.sha256(original_source()).hexdigest()==api.SOURCE_SHA256
    assert trace_replay.SOURCES[api.TARGET]==api.SOURCE_SHA256
    api.allocation_source(original_source(),'original.py')


def test_allocation_ast_changes_are_refused():
    changed=original_source().replace(b'self.num_blocks.copy_to_uva()',b'self.other.copy_to_uva()')
    with pytest.raises(RuntimeError,match='publication AST'):api.allocation_source(changed,'changed.py')
    changed=original_source().replace(b'block_table = StagedWriteTensor(',b'block_table = ForeignStorage(')
    with pytest.raises(RuntimeError,match='allocation/publication'):api.allocation_source(changed,'changed.py')


def test_unselected_block_component_does_not_touch_objects(monkeypatch):
    monkeypatch.delenv(trace_replay.FLAG,raising=False)
    assert api.patch(None)is False


@pytest.mark.parametrize('backend,platform',[('cuda','cuda'),('rocm','rocm'),('cpu','acl')])
def test_other_platforms_keep_the_original_policy(monkeypatch,backend,platform):
    monkeypatch.setenv(trace_replay.FLAG,'1');monkeypatch.setenv('JT_BACKEND',backend);monkeypatch.setenv('JITTOR_VLLM_PLATFORM',platform)
    assert api.patch(None)is False

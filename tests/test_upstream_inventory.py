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


def matrix_module():
    spec = importlib.util.spec_from_file_location('support_matrix', ROOT / 'tools/support_matrix.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_refresh_preserves_manual_evidence():
    module = matrix_module()
    scope = {'cases': [{'id': 'manual', 'catalog_refs': ['doc:old'],
                        'status': 'partial', 'evidence': ['historical-result']}]}
    catalog = {'upstream_commit': 'new', 'entries': [
        {'id': 'doc:old', 'kind': 'feature_document', 'source': 'old.md'},
        {'id': 'doc:new', 'kind': 'feature_document', 'source': 'new.md'}]}
    template = {'status': 'unverified', 'evidence': []}
    result = module.refresh(scope, catalog, template)
    assert result['cases'][0] == scope['cases'][0]
    assert len(scope['cases']) == 1  # Caller-owned evidence is not mutated.
    assert result['cases'][1]['status'] == 'unverified'
    assert result['cases'][1]['evidence'] == []
    assert module.refresh(result, catalog, template) == result


def test_refresh_does_not_erase_removed_upstream_case():
    module = matrix_module()
    scope = {'cases': [{'id': 'historical', 'catalog_refs': ['doc:removed'],
                        'status': 'partial', 'evidence': ['old-run']}]}
    catalog = {'upstream_commit': 'new', 'entries': []}
    assert module.refresh(scope, catalog, {}) == scope
    with pytest.raises(ValueError, match='stale catalog reference'):
        module.render(scope, catalog, True)


def test_refresh_rejects_id_collision():
    module = matrix_module()
    scope = {'cases': [{'id': 'doc:new', 'catalog_refs': []}]}
    catalog = {'upstream_commit': 'new', 'entries': [
        {'id': 'doc:new', 'kind': 'feature_document', 'source': 'new.md'}]}
    with pytest.raises(ValueError, match='collides'):
        module.refresh(scope, catalog, {})


def test_runner_rejects_wrong_framework(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    spec = importlib.util.spec_from_file_location('upstream_runner', ROOT / 'tools/run_upstream_tests.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Var:
        pass
    class Tensor(Var):
        pass
    jt = SimpleNamespace(Var=Var)
    candidate = SimpleNamespace(Tensor=Tensor)
    native = SimpleNamespace(Tensor=type('NativeTensor', (), {}))
    module.verify_backend(candidate, 'jittor', jt)
    module.verify_backend(native, 'torch', jt)
    with pytest.raises(RuntimeError, match='different owner'):
        module.verify_backend(native, 'jittor', jt)
    with pytest.raises(RuntimeError, match='different owner'):
        module.verify_backend(candidate, 'torch', jt)


def test_runner_retains_failed_identity_evidence(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    spec = importlib.util.spec_from_file_location('upstream_runner_failure', ROOT / 'tools/run_upstream_tests.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Var:
        pass
    class Tensor(Var):
        pass
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(Tensor=Tensor))
    monkeypatch.setitem(sys.modules, 'jittor', SimpleNamespace(Var=Var))
    evidence = tmp_path / 'failure.json'
    with pytest.raises(RuntimeError, match='different owner'):
        module.execute('torch', 'cpu', evidence, [])
    record = json.loads(evidence.read_text())
    assert record['exit_code'] == 1
    assert record['phase'] == 'import'
    assert record['error_type'] == 'RuntimeError'
    assert record['collected'] == []
    assert record['probe_device'] is None


@pytest.mark.parametrize('fault', ['backend', 'hardware', 'nodes', 'version'])
def test_support_cannot_expand_beyond_device_evidence(inventory, fault):
    scope = json.loads((inventory.ROOT / 'support/scope.json').read_text())
    results = json.loads((inventory.ROOT / 'support/results.json').read_text())
    case = next(c for c in scope['cases'] if c['backends']['cuda']['status'] == 'supported')
    if fault == 'backend':
        case['backends']['ascend'] = dict(case['backends']['cuda'])
    elif fault == 'hardware':
        case['backends']['cuda']['hardware'] = ['unmeasured accelerator']
    elif fault == 'nodes':
        case['test_nodes'].append('tests/unexecuted.py::test_case')
    else:
        case['framework_commit'] = '0' * 40
    with pytest.raises(ValueError):
        inventory.validate_device_claims(scope, results)


def test_model_discovery_excludes_retired():
    module = matrix_module()
    catalog = {'upstream_commit': 'fixed', 'entries': [
        {'id': 'model:new', 'kind': 'model_declaration', 'name': 'NewModel',
         'source': 'registry.py', 'group': '_TEXT_GENERATION_MODELS', 'url': 'https://example.org/source'},
        {'id': 'model:retired', 'kind': 'model_declaration', 'name': 'OldModel',
         'source': 'registry.py', 'group': '_PREVIOUSLY_SUPPORTED_MODELS'}]}
    template = {'backends': {'cuda': {'status': 'unverified'}}, 'limitations': ['Needs real device']}
    result = module.refresh({'cases': []}, catalog, template)
    assert [c['id'] for c in result['cases']] == ['model:new']
    assert result['cases'][0]['backends']['cuda']['status'] == 'unverified'
    for english in (True, False):
        rendered = module.render(result, catalog, english)
        assert 'NewModel' in rendered and 'Needs real device' in rendered
        assert '<details>' in rendered
    result['cases'][0]['evidence'] = ['retained']
    assert module.refresh(result, catalog, template) == result


def test_task_discovery_requires_review_on_source_change():
    module = matrix_module()
    catalog = {'upstream_commit': 'fixed', 'entries': [
        {'id': 'example:new', 'kind': 'example', 'source': 'examples/basic/generate.py'}]}
    result = module.refresh({'cases': []}, catalog, {})
    assert len(result['cases']) == 1
    assert module.refresh(result, catalog, {}) == result
    result['cases'][0]['catalog_refs'] = []
    with pytest.raises(ValueError, match='collides'):
        module.refresh(result, catalog, {})


@pytest.mark.parametrize('english', [False, True])
def test_support_starts_with_tests_and_defines_acceptance(english):
    module = matrix_module()
    rendered = module.render({'cases': []}, {'entries': []}, english)
    first_section = next(line for line in rendered.splitlines() if line.startswith('## '))
    assert first_section == ('## Unit tests and current acceptance' if english else '## 单测与当前验收')
    assert rendered.index('L2') < rendered.index('Model architecture declarations' if english else '模型架构声明')
    assert 'atol' in rendered and 'rtol' in rendered and 'NaN/Inf' in rendered
    assert ('input and parameter gradients' if english else '输入梯度与参数梯度') in rendered
    assert ('not automatically L2' if english else '不自动升级为 L2') in rendered
    evidence = {'runs': {backend+'_'+group: dict(passed=3, failed=1, skipped=2)
                        for backend in ('jittor','torch') for group in ('host','outputs')}}
    summary = '\n'.join(module.acceptance_sections(evidence, english))
    assert '| 3 / 1 / 2 | 3 / 1 / 2 |' in summary

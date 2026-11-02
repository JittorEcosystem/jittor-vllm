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
    next(c for c in data['cases'] if not c['evidence'])['status'] = 'supported'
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
    scope = {'cases': [{'id': 'manual', 'catalog_refs': ['test:old'],
                        'status': 'partial', 'evidence': ['historical-result']}]}
    catalog = {'upstream_commit': 'new', 'entries': [
        {'id': 'test:old', 'kind': 'test_file', 'source': 'tests/test_old.py'},
        {'id': 'test:new', 'kind': 'test_file', 'source': 'tests/test_new.py'}]}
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
    scope = {'cases': [{'id': 'test:new', 'catalog_refs': []}]}
    catalog = {'upstream_commit': 'new', 'entries': [
        {'id': 'test:new', 'kind': 'test_file', 'source': 'tests/test_new.py'}]}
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


def test_support_discovery_excludes_docs_models_and_nonrunnable_examples():
    module = matrix_module()
    catalog = {'upstream_commit': 'fixed', 'entries': [
        {'id': 'model:new', 'kind': 'model_declaration'},
        {'id': 'doc:new', 'kind': 'feature_document'},
        {'id': 'example:helper', 'kind': 'example', 'runnable': False},
        {'id': 'example:run', 'kind': 'example', 'runnable': True,
         'source': 'examples/run.py'},
        {'id': 'test:one', 'kind': 'test_file', 'source': 'tests/test_one.py'}]}
    result = module.refresh({'cases': []}, catalog, {})
    assert [c['id'] for c in result['cases']] == ['example:run', 'test:one']
    assert module.refresh(result, catalog, {}) == result


def test_example_entry_detection(tmp_path):
    spec = importlib.util.spec_from_file_location('entry_check', ROOT / 'tools/upstream_inventory.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SNAPSHOT = tmp_path
    samples = {
        'helper.py': ('def helper():\n    return 1\n', False),
        'placeholder.py': ('# See another script\n', False),
        'config.py': ('CONFIG = dict(model="test")\n', False),
        'top.py': ('outputs = llm.generate(prompts)\n', True),
        'guard.py': ('if __name__ == "__main__":\n    main()\n', True),
        'run.sh': ('#!/bin/sh\npython run.py\n', True),
        'README.md': ('python run.py', False),
    }
    for name, (source, expected) in samples.items():
        (tmp_path / name).write_text(source)
        assert module.runnable_example(name) is expected


def test_task_discovery_requires_review_on_source_change():
    module = matrix_module()
    catalog = {'upstream_commit': 'fixed', 'entries': [
        {'id': 'example:new', 'kind': 'example', 'runnable': True, 'source': 'examples/basic/generate.py'}]}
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
    assert rendered.index('L2') < rendered.index('## Support matrix' if english else '## 支持表')
    assert 'atol' in rendered and 'rtol' in rendered and 'NaN/Inf' in rendered
    assert ('input and parameter gradients' if english else '输入梯度与参数梯度') in rendered
    assert ('not automatically L2' if english else '不自动升级为 L2') in rendered
    evidence = {'runs': {backend+'_'+group: dict(passed=3, failed=1, skipped=2)
                        for backend in ('jittor','torch') for group in ('host','outputs')}}
    summary = '\n'.join(module.acceptance_sections(evidence, english))
    assert '| 3 / 1 / 2 | 3 / 1 / 2 |' in summary


def test_checked_in_scope_contains_only_concrete_targets():
    module = matrix_module()
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    entries = {e['id']: e for e in catalog['entries']}
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    for case in scope['cases']:
        assert case['catalog_refs']
        assert all(module.support_target(entries[r]) for r in case['catalog_refs'])
    covered = {r for c in scope['cases'] for r in c['catalog_refs']}
    assert covered == {e['id'] for e in entries.values() if module.support_target(e)}


@pytest.mark.parametrize('english', [False, True])
def test_tests_are_one_peer_of_examples(english):
    module = matrix_module()
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    rendered = module.render(scope, catalog, english)
    label = '[Unit tests](testing.en.md)' if english else '[单测](testing.md)'
    assert rendered.count('| ' + label + ' |') == 1
    assert '/tests/test_sampling_params.py)' not in rendered
    assert rendered.index(label) < rendered.index('/examples/basic/offline_inference)')
    assert '| ' + label + (' | partial | partial | unverified | unverified |' if english else ' | 部分 | 部分 | 未验证 | 未验证 |') in rendered


def test_selected_passes_do_not_certify_whole_test_suite():
    module = matrix_module()
    cases = [{'backends': {'cpu': {'status': 'supported'}}}]
    assert module.summarize_tests(cases, 'cpu') == 'partial'
    assert module.summarize_tests(cases, 'cuda') == 'unverified'
    assert module.summarize_tests([], 'cpu') == 'unverified'


def test_example_task_groups_preserve_all_variants():
    module = matrix_module()
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    entries = {e['id']: e for e in catalog['entries']}
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    examples = [c for c in scope['cases'] if entries[c['catalog_refs'][0]]['kind'] == 'example']
    groups = dict(module.example_groups(examples, entries))
    assert len(groups['examples/basic/offline_inference']) == 6
    assert len(groups['examples/features/lora']) == 2
    assert sum(map(len, groups.values())) == len(examples)
    assert 'examples/generate/multimodal' in groups
    assert 'examples/ray_serving/elastic_ep' in groups
    assert 'examples/features' not in groups
    assert 'examples/features/tensorize_vllm_model.py' in groups
    rendered = module.render(scope, catalog, False)
    assert rendered.count('| [examples/features/lora](') == 1
    assert '/tree/' in rendered
    assert 'lora_with_quantization_offline.py)' not in rendered

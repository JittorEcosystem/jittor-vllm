"""Ensure original tests and evidence cannot silently drift."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def tool_import_path(monkeypatch):
    # Match Python's import path when invoking tools/support_matrix.py directly.
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))


@pytest.fixture
def inventory(tmp_path):
    spec = importlib.util.spec_from_file_location('snapshot_check', ROOT / 'tools/upstream_inventory.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shutil.copytree(ROOT / 'upstream', tmp_path / 'upstream')
    shutil.copytree(ROOT / 'support', tmp_path / 'support')
    shutil.copy(ROOT / 'compatibility.json', tmp_path / 'compatibility.json')
    shutil.copytree(ROOT / 'jittor_vllm', tmp_path / 'jittor_vllm',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy(ROOT / 'pyproject.toml', tmp_path / 'pyproject.toml')
    module.ROOT = tmp_path
    module.UPSTREAM = tmp_path / 'upstream'
    module.SNAPSHOT = module.UPSTREAM / 'vllm'
    return module


def _candidate_results(inventory):
    """Synthetic positive controls must identify the code actually under test."""
    results = json.loads((inventory.ROOT / 'support/results.json').read_text())
    actual = inventory.adapter_content_manifest()
    sha = inventory.manifest_certificate(actual)
    target = results['adapter_code_commit'] = 'd' * 40
    results['adapter_source_validation'] = dict(
        current_commit=target, sources={target: dict(content_sha256=sha)},
        content_manifests={sha: actual})
    return results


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
    results = _candidate_results(inventory)
    # Make the positive control independent of the number of configurations
    # accepted on today's pin. Mutate exactly one field in each negative case.
    case = copy.deepcopy(next(c for c in scope['cases'] if c.get('test_nodes')
                              and not c.get('official_examples')))
    case.update(adapter_commit=results['adapter_code_commit'],
                framework_commit=results['framework_source_commit'],
                upstream_commit=results['upstream_commit'])
    case['backends'] = {device: {'status': 'unverified'} for device in inventory.BACKENDS}
    case['backends']['cuda'].update(status='partial', run_id='guard-control',
                                    hardware=['RTX 4090'], coverage_complete=False)
    results['runs']['guard-control'] = dict(backend='jittor', hardware_backend='cuda',
        hardware=['RTX 4090'], exit_code=0, collected=list(case['test_nodes']))
    scope = {'cases': [case]}
    inventory.validate_device_claims(scope, results)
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


def test_validation_baseline_tracks_the_installed_pin(inventory):
    path = inventory.ROOT / 'support/results.json'
    results = json.loads(path.read_text())
    results['framework_source_commit'] = '0' * 40
    path.write_text(json.dumps(results))
    with pytest.raises(ValueError, match='default framework pin'):
        inventory.check()


def test_historical_run_cannot_be_promoted_after_pin_change(inventory):
    scope = json.loads((inventory.ROOT / 'support/scope.json').read_text())
    results = json.loads((inventory.ROOT / 'support/results.json').read_text())
    case = next(c for c in scope['cases'] if c['backends']['cuda'].get('previous_baseline'))
    claim = case['backends']['cuda']
    claim.update(status='partial', run_id=claim['previous_baseline']['claim']['run_id'])
    with pytest.raises(ValueError, match='historical execution'):
        inventory.validate_device_claims({'cases': [case]}, results)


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
def test_support_is_a_concise_index_with_linked_acceptance(english):
    module = matrix_module()
    rendered = module.render({'cases': []}, {'entries': []}, english)
    assert '## ' not in rendered
    assert 'L2' not in rendered and 'atol' not in rendered
    suffix = '.en' if english else ''
    assert 'testing'+suffix+'.md#acceptance-criteria' in rendered
    assert 'validation'+suffix+'.md' in rendered
    assert len(rendered.splitlines()) < 15
    criteria = (ROOT / ('docs/testing'+suffix+'.md')).read_text()
    assert 'id="acceptance-criteria"' in criteria
    for required in ('L1', 'L2', 'L3', 'L4', 'atol', 'rtol', 'NaN/Inf'):
        assert required in criteria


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
    assert 'validation'+('.en' if english else '')+'.md#unit-tests' in rendered
    cases = next(t['cases'] for t in validation_inputs()[-1] if t['id'] == 'unit-tests')
    nodes = {n for c in cases if c['backends']['cuda']['status'] in ('partial', 'supported')
             for n in c['test_nodes']}
    row = next(line for line in rendered.splitlines() if line.startswith('| ' + label))
    if nodes:
        assert (f'{len(nodes)} selected nodes' if english else f'{len(nodes)} 个选定节点') in row
    else:
        assert '<br>' not in row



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
    assert len(groups['examples/basic/offline_inference']) == 3
    assert len(groups['examples/features/lora']) == 2
    assert sum(map(len, groups.values())) == len(examples)
    assert 'examples/generate/multimodal' in groups
    assert 'examples/ray_serving/elastic_ep' in groups
    assert 'examples/features' not in groups
    assert 'examples/features/tensorize_vllm_model.py' in groups
    rendered = module.render(scope, catalog, False)
    assert rendered.count('| [LoRA 适配器推理](') == 1
    assert '/tree/' in rendered
    assert 'lora_with_quantization_offline.py)' not in rendered


def unverified_example_task(tasks):
    return next(task for task in tasks[1:] if all(
        case['backends']['cuda']['status'] == 'unverified'
        and not case['backends']['cuda'].get('run_id')
        for case in task['cases']))


def validation_inputs():
    module = matrix_module()
    import validation_report
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    names = json.loads((ROOT / 'support/tasks.json').read_text())
    tasks = validation_report.make_tasks(scope, catalog, names, module.example_groups)
    return module, validation_report, scope, catalog, names, tasks


@pytest.mark.parametrize('english', [False, True])
def test_experimental_projection_has_a_dependency_note_without_a_new_claim(english):
    _, report, _, _, _, tasks = validation_inputs()
    task = next(t for t in tasks if t['id'] == 'examples/basic/offline_inference')
    results = json.loads((ROOT / 'support/results.json').read_text())
    record = results['maintenance_regressions']['qwen35_text_generation']
    record['pending_framework_pr'] = 1234
    link = 'https://github.com/Jittor/jittor/pull/1234'
    text = report.render([task], results, english)
    assert link in text.split('<a id="execution-results">')[0]
    assert record['benchmark']['source']['core_commit'][:9] in text
    assert ('outside the declared pin' if english else '不计入当前依赖的验收范围') in text
    del record['pending_framework_pr']
    baseline = report.render([task], results, english)
    assert link not in baseline
    assert [row for row in text.splitlines() if row.startswith('|')] == [
        row for row in baseline.splitlines() if row.startswith('|')]
    record['pending_framework_pr'] = '1234#invalid'
    with pytest.raises(ValueError, match='Jittor pull request number'):
        report.render([task], results, english)


@pytest.mark.parametrize('english', [False, True])
def test_every_chip_status_links_to_a_real_stable_validation_heading(english):
    import re
    module, report, scope, catalog, _, tasks = validation_inputs()
    results = json.loads((ROOT / 'support/results.json').read_text())
    matrix = module.render(scope, catalog, english)
    ledger = report.render(tasks, results, english)
    anchors = re.findall(r'<a id="([^"]+)"></a>', ledger)
    targets = re.findall(r'validation(?:\.en)?\.md#([^)]+)', '\n'.join(line for line in matrix.splitlines() if line.startswith('|')))
    assert len(anchors) == len(set(anchors))
    assert len(anchors) == len(tasks) + len(results['runs']) + 1
    assert len(targets) == len(module.SUPPORT_DEVICES) * len(tasks)
    assert set(targets) == {report.anchor(task['id']) for task in tasks}
    assert set(targets) <= set(anchors)
    assert 'Partial' not in report.cell(unverified_example_task(tasks), 'cuda', True)
    assert 'Unverified' in report.cell(unverified_example_task(tasks), 'cuda', True)
    assert '[API 服务示例]' in matrix if not english else '[API server]' in matrix


@pytest.mark.parametrize('fault', ['missing', 'extra', 'status', 'long'])
def test_task_metadata_cannot_add_rows_states_or_long_prose(fault):
    module, report, scope, catalog, names, _ = validation_inputs()
    key = next(iter(names))
    if fault == 'missing':names.pop(key)
    elif fault == 'extra':names['invented-task'] = dict(zh='伪造', en='Invented')
    elif fault == 'status':names[key]['status'] = 'supported'
    else:names[key]['zh'] = 'x' * 81
    with pytest.raises(ValueError):report.make_tasks(scope, catalog, names, module.example_groups)


def test_hand_edited_validation_document_fails_existing_ci_check(tmp_path, monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    import upstream_inventory
    module = matrix_module()
    for name in ('support', 'docs'):
        shutil.copytree(ROOT / name, tmp_path / name)
    (tmp_path / 'upstream').mkdir()
    shutil.copy(ROOT / 'upstream/catalog.json', tmp_path / 'upstream/catalog.json')
    module.ROOT = tmp_path
    monkeypatch.setattr(upstream_inventory, 'check', lambda: None)
    monkeypatch.setattr(sys, 'argv', ['support_matrix.py'])
    module.main()
    path = tmp_path / 'docs/validation.md'
    path.write_text(path.read_text() + '\nUnreviewed manually added narrative.\n')
    with pytest.raises(ValueError, match='validation document is stale'):
        module.main()


def test_negative_variants_do_not_reject_a_whole_task():
    import validation_report as report
    cases = [{'backends': {'cuda': {'status': value}}} for value in ('unsupported', 'unverified')]
    assert report.status(cases, 'cuda') == 'unverified'
    assert report.status(cases[:1], 'cuda') == 'unsupported'
    cases[0]['backends']['cuda']['status'] = 'not_applicable'
    assert report.status(cases[:1], 'cuda') == 'not_applicable'


def test_registered_selection_and_failed_execution_are_not_hidden():
    import copy
    _, report, _, _, _, tasks = validation_inputs()
    task = copy.deepcopy(unverified_example_task(tasks))
    case = task['cases'][0]
    case['backends']['cuda']['selection'] = dict(reason='Small model fits available memory',
        target_level='L2', command='run-candidate', reference_command='run-reference')
    task['cases'] = [case]
    results = {'runs': {}}
    text = report.render([task], results, True)
    assert 'Small model fits available memory' in text
    assert 'Unverified' in report.cell(task, 'cuda', True)
    case['backends']['cuda']['run_id'] = 'failed'
    case['limitations'] = ['Model exceeds measured memory budget']
    results['runs']['failed'] = dict(backend='jittor', hardware_backend='cuda', exit_code=1)
    text = report.render([task], results, True)
    assert 'Failed run' in text and 'Model exceeds measured memory budget' in text
    assert 'failed' in text
    assert 'Partially verified' not in text


def test_new_example_pass_cannot_omit_selection_or_evidence():
    import copy
    _, report, _, _, _, tasks = validation_inputs()
    task = copy.deepcopy(unverified_example_task(tasks))
    task['cases'][0]['backends']['cuda']['status'] = 'supported'
    with pytest.raises(ValueError, match='representative selection'):
        report.render([task], {'runs': {}}, True)


@pytest.mark.parametrize('english', [False, True])
def test_readable_evidence_replaces_json_links_and_preserves_counts(english):
    import copy
    import re
    module, report, scope, catalog, _, tasks = validation_inputs()
    results = json.loads((ROOT / 'support/results.json').read_text())
    results = copy.deepcopy(results)
    results['environment'] = {'python': '3.11.14', 'gpu': 'NVIDIA GeForce RTX 4090'}
    results['runs']['torch_host'].update(passed=70, failed=1, skipped=0, exit_code=1)
    text = report.render(tasks, results, english)
    assert '| 70 | 1 | 0 | 1 |' in text
    assert '| 71 | 0 | 0 | 0 |' in text
    assert '| 14 | 0 | 0 | 0 |' in text
    host_run_id = next(
        case['backends']['cpu']['run_id']
        for case in scope['cases']
        if case['id'] == 'official:tests/test_sampling_params.py'
    )
    assert f'#execution-{report.anchor(host_run_id)})' in text
    assert ('Historical execution' if english else '历史执行') in text
    assert 'id="execution-jittor-host"' in text
    assert 'id="execution-torch-host"' in text
    assert results['environment']['python'] in text and 'RTX 4090' in text
    assert results['framework_source_commit'][:7] in text and results['adapter_code_commit'][:7] in text
    assert 'tests/test_sampling_params.py' in text
    assert not re.search(r'\]\([^)]*\.json(?:#[^)]*)?\)', text)
    matrix = module.render(scope, catalog, english)
    assert 'support/results.json)' not in matrix
    page = ROOT / ('docs/testing.en.md' if english else 'docs/testing.md')
    assert not re.search(r'\]\([^)]*\.json(?:#[^)]*)?\)', page.read_text())


def test_device_specific_reason_is_not_hidden_by_task_limits():
    import copy
    _, report, _, _, _, tasks = validation_inputs()
    task = copy.deepcopy(unverified_example_task(tasks))
    task['cases'] = task['cases'][:1]
    case = task['cases'][0]
    case['limitations'] = ['Only a small checkpoint has been considered']
    case['backends']['cuda'] = {'status': 'not_applicable', 'scope': 'This configuration uses a CPU-only client'}
    text = report.render([task], {'runs': {}}, True)
    assert 'Only a small checkpoint has been considered' in text
    assert 'This configuration uses a CPU-only client' in text


def test_reviewed_priority_order_drives_both_pages_and_languages(monkeypatch):
    module, report, scope, catalog, names, tasks = validation_inputs()
    assert [task['id'] for task in tasks] == ['unit-tests', *names]
    assert list(names)[:3] == ['examples/basic/offline_inference', 'examples/basic/online_serving', 'examples/generate/batched_chat_completions_online.py']
    reversed_names = dict(reversed(list(names.items())))
    reordered = report.make_tasks(scope, catalog, reversed_names, module.example_groups)
    assert [task['id'] for task in reordered] == ['unit-tests', *reversed_names]
    assert {t['id']:t for t in reordered} == {t['id']:t for t in tasks}
    results=json.loads((ROOT/'support/results.json').read_text())
    for english in (False, True):
        language='en' if english else 'zh'
        matrix=module.render(scope, catalog, english)
        ledger=report.render(tasks, results, english)
        positions=[matrix.index('| ['+t['title'][language]+']') for t in tasks]
        assert positions==sorted(positions)
        positions=[ledger.index('<a id="'+report.anchor(t['id'])+'"></a>') for t in tasks]
        assert positions==sorted(positions)


@pytest.mark.parametrize('english', [False, True])
def test_public_matrix_omits_cpu_but_keeps_cpu_validation(english):
    module, report, scope, catalog, _, tasks = validation_inputs()
    results=json.loads((ROOT/'support/results.json').read_text())
    matrix=module.render(scope,catalog,english)
    ledger=report.render(tasks,results,english)
    assert module.SUPPORT_DEVICES==('cuda','rocm','ascend')
    assert report.DEVICES==('cpu','cuda','rocm','ascend')
    assert '| CPU |' not in matrix
    assert '| CPU |' in ledger
    expected = 'partial' if report.selected(tasks[0]['cases'], 'cpu') else 'unverified'
    assert report.cell(tasks[0], 'cpu', english).startswith('[' + report.status_label(expected, english) + ']')
    broken=copy.deepcopy(tasks)
    broken[0]['cases'][0]['backends']['cpu']={'status':'supported','run_id':'missing-cpu-evidence'}
    with pytest.raises(ValueError):report.validate_records(broken,results)


def test_cpu_ledger_rows_require_a_record_not_a_placeholder():
    _, report, _, _, _, tasks = validation_inputs()
    task=copy.deepcopy(unverified_example_task(tasks))
    assert not report.registered(task['cases'],'cpu')
    ledger=report.render([task],{'runs':{}},False)
    assert '| CPU |' not in ledger
    task['cases'][0]['backends']['cpu']['selection']={
        'reason':'internal CPU regression', 'target_level':'L1',
        'command':'candidate command', 'reference_command':'reference command'}
    ledger=report.render([task],{'runs':{}},False)
    assert '| CPU |' in ledger and 'internal CPU regression' in ledger


def test_every_runnable_example_has_one_reviewed_semantic_task():
    from example_tasks import TASK_SOURCES, source_tasks
    module, report, scope, catalog, names, tasks = validation_inputs()
    sources = {row['source'] for row in catalog['entries']
               if row['kind'] == 'example' and (row.get('runnable') or row.get('documented_workflow'))}
    owners = source_tasks()
    assert set(owners) == sources
    assert set(TASK_SOURCES) == set(names)
    for task in tasks[1:]:
        target = task['id']
        if target in sources:
            assert '/blob/' in task['url']
        else:
            assert '/tree/' in task['url']
            assert any(source.startswith(target + '/') for source in sources)
    # Introductory pooling examples belong to their actual task, not generation.
    assert owners['examples/basic/offline_inference/embed.py'] == 'examples/pooling/embed'
    assert owners['examples/generate/qwen_1m_offline.py'] == 'examples/features/context_extension'
    assert owners['examples/generate/trace_replay_offline.py'] != owners['examples/generate/batched_chat_completions_online.py']
    assert len({owners[source] for source in sources if source.startswith('examples/deployment/')}) == 4
    assert len({owners[source] for source in sources if source.startswith('examples/disaggregated/lmcache/')}) == 3
    assert owners['examples/pooling/token_classify/forced_alignment_online.py'] != owners['examples/pooling/token_classify/ner_online.py']
    assert owners['examples/ray_serving/batch_llm_inference.py'] != owners['examples/ray_serving/ray_serve_deepseek.py']
    for directory in ('examples/generate/multimodal/', 'examples/features/lora/'):
        assert len({owners[source] for source in sources if source.startswith(directory)}) == 1


def test_new_nested_example_requires_review_instead_of_parent_inheritance():
    module, *_ = validation_inputs()
    entry = {'new': {'source': 'examples/generate/multimodal/new_algorithm/run.py'}}
    with pytest.raises(ValueError, match='Unclassified official example'):
        module.example_groups([{'catalog_refs': ['new']}], entry)


def test_mixed_task_case_cannot_spread_evidence():
    module, *_ = validation_inputs()
    entries = {'a': {'source': 'examples/basic/offline_inference/generate.py'},
               'b': {'source': 'examples/basic/offline_inference/embed.py'}}
    with pytest.raises(ValueError, match='independent tasks'):
        module.example_groups([{'catalog_refs': ['a', 'b']}], entries)


def test_priority_puts_core_before_specialist_tasks():
    _, _, _, _, names, _ = validation_inputs()
    order = list(names)
    assert order[:2] == ['examples/basic/offline_inference', 'examples/basic/online_serving']
    assert order.index('examples/features/speculative_decoding') < order.index('examples/features/profiling')
    assert order.index('examples/features/data_parallel') < order.index('examples/ray_serving/elastic_ep')


def test_documented_configuration_workflows_are_not_lost_without_scripts():
    from example_tasks import DOCUMENTED_TASKS, DOCUMENTED_SOURCES
    module, report, scope, catalog, names, tasks = validation_inputs()
    sources = {entry['source']: entry for entry in catalog['entries']}
    for source in DOCUMENTED_SOURCES:
        assert not sources[source]['runnable']
        assert sources[source]['documented_workflow']
        assert module.support_target(sources[source])
    assert set(DOCUMENTED_TASKS) <= set(names)
    assert all(task['id'] in names for task in tasks[1:])


def test_official_example_claim_requires_original_source_and_all_conditions(inventory):
    import hashlib
    scope = json.loads((inventory.ROOT / 'support/scope.json').read_text())
    results = _candidate_results(inventory)
    case = copy.deepcopy(next(c for c in scope['cases'] if c['id'] ==
        'example:examples/features/logging_configuration.md'))
    source = case['official_examples'][0]
    for key, result_key in (('framework_commit', 'framework_source_commit'),
                            ('adapter_commit', 'adapter_code_commit'),
                            ('upstream_commit', 'upstream_commit')):
        case[key] = results[result_key]
    case['required_conditions'] = ['info', 'silence', 'disabled', 'access_filter']
    case['backends']['cuda'].update(status='supported', run_id='official',
                                   hardware=['RTX 4090'], coverage_complete=True)
    run = dict(backend='jittor', hardware_backend='cuda', hardware=['RTX 4090'],
               exit_code=0, passed=1, failed=0, skipped=0, fallback_count=0,
               device_execution_verified=True, collected=[],
               raw_artifact='private-evidence:official/logging.json',
               raw_sha256='1' * 64, execution_run_id='exec_official_logging',
               source_adapter_commit=case['adapter_commit'], source_framework_commit=case['framework_commit'],
               official_examples=[source],
               official_source_sha256={source: hashlib.sha256(
                   (inventory.SNAPSHOT / source).read_bytes()).hexdigest()},
               passed_conditions=list(case['required_conditions']))
    results['runs']['official'] = run
    inventory.validate_device_claims({'cases': [case]}, results)
    import validation_report
    assert validation_report.status([case], 'cuda') == 'supported'
    for field, bad in [('passed_conditions', ['info']),
                       ('official_examples', []),
                       ('fallback_count', 1),
                       ('official_source_sha256', {source: '0' * 64})]:
        broken = copy.deepcopy(run)
        broken[field] = bad
        results['runs']['official'] = broken
        with pytest.raises(ValueError):
            inventory.validate_device_claims({'cases': [case]}, results)


def test_descriptive_l2_requires_paired_metrics_not_a_tolerance(inventory):
    import hashlib
    scope = json.loads((inventory.ROOT / 'support/scope.json').read_text())
    results = _candidate_results(inventory)
    case = copy.deepcopy(next(c for c in scope['cases'] if c['id'] ==
        'example:examples/deployment/llm_engine_example.py'))
    source = case['official_examples'][0]
    for key, result_key in (('framework_commit', 'framework_source_commit'),
                            ('adapter_commit', 'adapter_code_commit'),
                            ('upstream_commit', 'upstream_commit')):
        case[key] = results[result_key]
    cfg = {'model': 'qwen', 'dtype': 'float32', 'framework_pair_pin': case['framework_commit']}
    case['parameters'] = dict(cfg)
    case['oracle'] = {'run_id': 'native-run'}
    case['backends']['cuda'].update(status='partial', run_id='official', hardware=['RTX 4090'],
                                   coverage_complete=False,
                                   l2_audit={'status': 'descriptive_complete'})
    src_sha = hashlib.sha256((inventory.SNAPSHOT / source).read_bytes()).hexdigest()
    run = dict(backend='jittor', hardware_backend='cuda', hardware=['RTX 4090'],
               probe_device='cuda:0', vllm_version='0.29.0',
               exit_code=0, passed=1, failed=0, skipped=0, fallback_count=0,
               device_execution_verified=True, official_examples=[source],
               raw_artifact='private-evidence:l2/jittor.json',
               raw_sha256='b' * 64, execution_run_id='exec_l2_jittor',
               source_adapter_commit=case['adapter_commit'], source_framework_commit=case['framework_commit'],
               config_identity=dict(cfg),
               official_source_sha256={source: src_sha},
               l2_audit=dict(reference_run_id='native-run', raw_artifact='raw.json',
                             config_identity=dict(cfg), scope='first five positions',
                             raw_sha256='a' * 64, outputs={'raw_logits': dict(dtype='float32',
                             max_abs=0.02, mean_abs=0.003, p99_abs=0.01, rmse=0.004,
                             relative_error={'p99': 0.01}, nonfinite={'native': 0, 'jittor': 0})},
                             discrete={'token_agreement': 1.0}, nonfinite={'count': 0},
                             fallback_count=0, exit_code=0))
    results['runs']['official'] = run
    results['runs']['native-run'] = dict(backend='torch', hardware_backend='cuda', hardware=['RTX 4090'],
                                        probe_device='cuda:0', vllm_version='0.29.0',
                                        exit_code=0, passed=1, failed=0, skipped=0,
                                        device_execution_verified=True,
                                        raw_artifact='private-evidence:l2/native.json',
                                        raw_sha256='c' * 64, execution_run_id='exec_l2_native',
                                        official_examples=[source],
                                        official_source_sha256={source: src_sha},
                                        source_adapter_commit=case['adapter_commit'],
                                        comparison_dependency_framework=case['framework_commit'],
                                        config_identity=dict(cfg))
    inventory.validate_device_claims({'cases': [case]}, results)
    del run['l2_audit']['outputs']['raw_logits']['p99_abs']
    with pytest.raises(ValueError, match='metrics incomplete'):
        inventory.validate_device_claims({'cases': [case]}, results)


def test_full_example_status_requires_all_cases_and_never_promotes_unit_nodes():
    import validation_report as report
    complete = {'id': 'example:one', 'backends': {'cuda': {'status': 'supported',
                                                        'coverage_complete': True}}}
    unverified = {'id': 'example:two', 'backends': {'cuda': {'status': 'unverified'}}}
    assert report.status([complete], 'cuda') == 'supported'
    assert report.status([complete, unverified], 'cuda') == 'partial'
    unit = {'id': 'official:tests/test_one.py', 'backends': {'cuda': {'status': 'supported',
                                                                   'coverage_complete': True}}}
    assert report.status([unit], 'cuda') == 'partial'


def test_missing_checkpoint_execution_keeps_blocked_status():
    _, report, _, _, _, tasks = validation_inputs()
    task = copy.deepcopy(unverified_example_task(tasks))
    task['cases'] = task['cases'][:1]
    case = task['cases'][0]
    case['backends']['cuda'].update(status='blocked', run_id='missing-model',
                                   scope='Checkpoint not present in the offline cache')
    run = dict(backend='jittor', hardware_backend='cuda', exit_code=1,
               passed=0, failed=0, skipped=0,
               outcome='BLOCKED_MISSING_CHECKPOINT_BEFORE_MODEL_EXECUTION')
    text = report.render([task], {'runs': {'missing-model': run}}, True)
    assert 'Blocked' in text
    assert 'Failed run' not in text
    assert 'Checkpoint not present' in text


def test_reviewed_adapter_equivalence_is_bound_to_current_code_and_pins(inventory, monkeypatch):
    baseline, actual, unknown = 'a' * 40, 'b' * 40, 'c' * 40
    certificate = inventory.adapter_content_certificate()
    results = dict(adapter_code_commit=baseline, source_equivalence=dict(
        validated_adapter_commits={baseline: dict(content_sha256=certificate),
                                   actual: dict(content_sha256=certificate)}))
    assert inventory.adapter_commit_matches(actual, results)
    assert not inventory.adapter_commit_matches(unknown, results)
    results['source_equivalence']['validated_adapter_commits'][actual]['content_sha256'] = '0' * 64
    assert not inventory.adapter_commit_matches(actual, results)
    results['source_equivalence']['validated_adapter_commits'][actual]['content_sha256'] = certificate
    monkeypatch.setattr(inventory, 'adapter_content_certificate', lambda: 'f' * 64)
    assert not inventory.adapter_commit_matches(actual, results)
    assert not inventory.adapter_commit_matches(baseline, results)


def test_historical_source_reuse_requires_bounded_current_regression(inventory, monkeypatch):
    target, source = 'a' * 40, 'b' * 40
    current = inventory.adapter_content_manifest()
    previous = copy.deepcopy(current)
    path = 'jittor_vllm/layers.py'
    previous['runtime_files'][path] = '0' * 64
    latest = inventory.manifest_certificate(current)
    earlier = inventory.manifest_certificate(previous)
    case = dict(id='recorded-fp32', adapter_commit=source,
                parameters=dict(dtype='float32'), official_examples=['example.py'])
    regression = dict(source_adapter_commit=target, backend='jittor', hardware_backend='cuda',
                      exit_code=0, failed=0, skipped=0, fallback_count=0,
                      device_execution_verified=True,
                      config_identity=dict(dtype='float32', tp=1, attention_backend='TRITON_ATTN'))
    results = dict(adapter_code_commit=target, runs={'current-official-run': regression},
        adapter_source_validation=dict(current_commit=target,
            sources={target: dict(content_sha256=latest), source: dict(content_sha256=earlier)},
            content_manifests={latest: current, earlier: previous}, reviewed_changes={
                source: dict(target_commit=target, changed_runtime_files=[path], case_reviews={
                    case['id']: dict(scope='cuda-fp32', reason='Reviewed exact FP32 delta',
                                     regression_run_ids=['current-official-run'])})}))
    assert inventory.adapter_record_matches(case, 'cuda', results)
    for mutation in ('unknown-case', 'wrong-dtype', 'missing-review', 'wrong-delta',
                     'failed-regression', 'wrong-run-source', 'wrong-run-dtype', 'tampered-manifest'):
        bad, claim = copy.deepcopy(results), copy.deepcopy(case)
        review = bad['adapter_source_validation']['reviewed_changes'][source]
        if mutation == 'unknown-case': claim['id'] = 'untested'
        elif mutation == 'wrong-dtype': claim['parameters']['dtype'] = 'float16'
        elif mutation == 'missing-review': review['case_reviews'] = {}
        elif mutation == 'wrong-delta': review['changed_runtime_files'] = []
        elif mutation == 'failed-regression': bad['runs']['current-official-run']['exit_code'] = 1
        elif mutation == 'wrong-run-source': bad['runs']['current-official-run']['source_adapter_commit'] = source
        elif mutation == 'wrong-run-dtype': bad['runs']['current-official-run']['config_identity']['dtype'] = 'float16'
        else: bad['adapter_source_validation']['content_manifests'][earlier]['runtime_files'][path] = 'f' * 64
        assert not inventory.adapter_record_matches(claim, 'cuda', bad), mutation
    historical = copy.deepcopy(results)
    historical['adapter_source_validation']['reviewed_changes'][source][
        'case_reviews'][case['id']]['scope'] = 'historical-only'
    claim = copy.deepcopy(case)
    claim['backends'] = {'cuda': dict(status='partial', coverage_complete=False)}
    assert inventory.adapter_record_matches(claim, 'cuda', historical)
    for mutation in ('complete', 'missing-coverage', 'supported', 'wrong-device'):
        bad = copy.deepcopy(claim)
        backend = 'cuda'
        if mutation == 'complete': bad['backends']['cuda']['coverage_complete'] = True
        elif mutation == 'missing-coverage': del bad['backends']['cuda']['coverage_complete']
        elif mutation == 'supported': bad['backends']['cuda']['status'] = 'supported'
        else: backend = 'cpu'
        assert not inventory.adapter_record_matches(bad, backend, historical), mutation
    monkeypatch.setattr(inventory, 'adapter_content_certificate', lambda: 'f' * 64)
    assert not inventory.adapter_record_matches(case, 'cuda', results)
    assert not inventory.adapter_record_matches(claim, 'cuda', historical)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_dtype_bound_source_review_requires_same_dtype_current_regression(inventory, dtype):
    target, source = 'a' * 40, 'b' * 40
    current = inventory.adapter_content_manifest()
    previous = copy.deepcopy(current)
    path = 'jittor_vllm/buffers.py'
    previous['runtime_files'][path] = '0' * 64
    latest, earlier = map(inventory.manifest_certificate, (current, previous))
    case = dict(id='recorded-dtype', adapter_commit=source,
                parameters=dict(dtype=dtype), official_examples=['example.py'])
    regression = dict(source_adapter_commit=target, backend='jittor', hardware_backend='cuda',
                      exit_code=0, failed=0, skipped=0, fallback_count=0,
                      device_execution_verified=True,
                      config_identity=dict(dtype=dtype, tp=1, attention_backend='TRITON_ATTN'))
    results = dict(adapter_code_commit=target, runs={'current': regression},
        adapter_source_validation=dict(current_commit=target,
            sources={target: dict(content_sha256=latest), source: dict(content_sha256=earlier)},
            content_manifests={latest: current, earlier: previous}, reviewed_changes={
                source: dict(target_commit=target, changed_runtime_files=[path], case_reviews={
                    case['id']: dict(scope='cuda-recorded-dtype', dtype=dtype,
                        reason='Exact changed files and recorded dtype reviewed',
                        regression_run_ids=['current'])})}))
    assert inventory.adapter_record_matches(case, 'cuda', results)
    for mutation in ('missing-dtype', 'wrong-case-dtype', 'wrong-run-dtype', 'unsupported-dtype',
                     'wrong-device', 'failed', 'fallback', 'unknown-case', 'wrong-source',
                     'missing-regression', 'wrong-delta', 'tampered-certificate'):
        bad, claim, backend = copy.deepcopy(results), copy.deepcopy(case), 'cuda'
        review = bad['adapter_source_validation']['reviewed_changes'][source]
        bounded = review['case_reviews'][case['id']]
        if mutation == 'missing-dtype': del bounded['dtype']
        elif mutation == 'wrong-case-dtype': claim['parameters']['dtype'] = 'float32'
        elif mutation == 'wrong-run-dtype': bad['runs']['current']['config_identity']['dtype'] = 'float32'
        elif mutation == 'unsupported-dtype':
            bounded['dtype'] = claim['parameters']['dtype'] = 'float64'
            bad['runs']['current']['config_identity']['dtype'] = 'float64'
        elif mutation == 'wrong-device': backend = 'cpu'
        elif mutation == 'failed': bad['runs']['current']['exit_code'] = 1
        elif mutation == 'fallback': bad['runs']['current']['fallback_count'] = 1
        elif mutation == 'unknown-case': claim['id'] = 'unreviewed'
        elif mutation == 'wrong-source': bad['runs']['current']['source_adapter_commit'] = source
        elif mutation == 'missing-regression': bounded['regression_run_ids'] = []
        elif mutation == 'wrong-delta': review['changed_runtime_files'] = []
        else: bad['adapter_source_validation']['content_manifests'][earlier]['runtime_files'][path] = 'f' * 64
        assert not inventory.adapter_record_matches(claim, backend, bad), mutation


def test_commit_name_alone_cannot_certify_adapter(inventory):
    scope = json.loads((inventory.ROOT / 'support/scope.json').read_bytes())
    results = json.loads((inventory.ROOT / 'support/results.json').read_bytes())
    inventory.validate_device_claims(scope, results)
    # Neither a commit name alone nor removal of the manifest can grant credit.
    target = results['adapter_code_commit']
    assert not inventory.adapter_commit_matches(target, dict(adapter_code_commit=target))


@pytest.mark.parametrize('field', ['status', 'qualified_framework_commit',
                                   'qualified_adapter_commit', 'qualified_source_sha256',
                                   'current_runtime_sha256', 'current_compatibility_sha256'])
def test_qualified_manifest_rejects_tampering_or_unreviewed_drift(inventory, field):
    path = inventory.ROOT / 'support/source-qualification.json'
    info = json.loads(path.read_bytes())
    info[field] = {
        'status': 'accepted',
        'qualified_framework_commit': 'f' * 40,
        'qualified_adapter_commit': '0' * 40,
        'current_compatibility_sha256': 'f' * 64,
    }.get(field, {})
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='qualification|qualified|published adapter'):
        inventory.check()


def test_qualified_signed_evidence_rejects_unreviewed_edits(inventory):
    path = inventory.ROOT / 'support/results.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='qualified support input changed'):
        inventory.check()


@pytest.mark.parametrize('mutation', [
    'reuse_historical_receipt',
    'reclassify_historical_native_receipt',
    'historical_l2_reference',
    'unverified_native_reference',
    'stale_framework_pair_pin',
    'mismatched_oracle_run_id',
    'missing_oracle_run_id',
    'mismatched_tp_parameter',
    'mismatched_attention_backend',
    'empty_config_identities',
    'deleted_framework_pair_pin',
    'missing_receipt_fields',
    'duplicate_native_jittor_receipt',
    'mismatched_native_hardware',
    'zero_native_passed',
    'missing_native_failed_key',
    'mismatched_native_vllm_version',
    'missing_native_official_example',
    'mismatched_run_adapter_code_commit',
    'missing_all_steps_output',
    'missing_all_steps_and_nonfinite',
    'contradictory_nonfinite_counts',
    'native_probe_and_param_on_cpu',
    'wrong_vllm_version_both_sides',
    'missing_candidate_exit_code',
    'empty_relative_error',
    'negative_l2_rmse',
    'empty_l2_raw_sha256',
    'one_step_all_steps_shape',
    'flat_nonfinite_hiding_nonzero',
    'mismatched_native_param_dtype',
    'contradictory_fallback_counters',
    'bool_exit_code',
    'string_device_verified',
    'non_numeric_probe_device',
])
def test_device_claims_reject_historical_receipt_and_reference_spoofing(inventory, mutation):
    scope = json.loads((inventory.ROOT / 'support/scope.json').read_bytes())
    results = json.loads((inventory.ROOT / 'support/results.json').read_bytes())
    case = next(c for c in scope['cases'] if c['id'] == 'offline-generation')
    run_id = case['backends']['cuda']['run_id']
    run = results['runs'][run_id]
    ref_id = run['l2_audit']['reference_run_id']
    ref = results['runs'][ref_id]
    old_jittor = results['runs']['r252_jittor_official_generate_fp32_default_on_35d33f752']
    old_native_id = 'r252_native_official_generate_fp32_default_on_35d33f752'
    old_native = results['runs'][old_native_id]

    if mutation == 'reuse_historical_receipt':
        run['raw_artifact'] = old_jittor['raw_artifact']
        run['raw_sha256'] = old_jittor['raw_sha256']
        run['execution_run_id'] = old_jittor['execution_run_id']
    elif mutation == 'reclassify_historical_native_receipt':
        results['baseline_transition']['historical_run_ids'].remove(old_native_id)
        for key in ('raw_artifact', 'raw_sha256', 'execution_run_id'):
            ref[key] = old_native[key]
    elif mutation == 'historical_l2_reference':
        run['l2_audit']['reference_run_id'] = old_native_id
        case['oracle']['run_id'] = old_native_id
        old_cfg = old_native['config_identity']
        run['config_identity'] = copy.deepcopy(old_cfg)
        run['l2_audit']['config_identity'] = copy.deepcopy(old_cfg)
    elif mutation == 'unverified_native_reference':
        ref['device_execution_verified'] = False
    elif mutation == 'stale_framework_pair_pin':
        case['parameters']['framework_pair_pin'] = '855ffe5c36df7d6063613deb0787871221728b45'
    elif mutation == 'mismatched_oracle_run_id':
        case['oracle']['run_id'] = 'other_native_run'
    elif mutation == 'missing_oracle_run_id':
        case['oracle'].pop('run_id', None)
    elif mutation == 'mismatched_tp_parameter':
        case['parameters']['tp'] = 8
    elif mutation == 'mismatched_attention_backend':
        case['parameters']['attention_backend'] = 'FLASH_ATTN'
    elif mutation == 'empty_config_identities':
        case['parameters'] = {}
        run['config_identity'] = {}
        ref['config_identity'] = {}
        run['l2_audit']['config_identity'] = {}
    elif mutation == 'deleted_framework_pair_pin':
        for cfg in (case['parameters'], run['config_identity'], ref['config_identity'], run['l2_audit']['config_identity']):
            cfg.pop('framework_pair_pin', None)
    elif mutation == 'missing_receipt_fields':
        for key in ('raw_artifact', 'raw_sha256', 'execution_run_id'):
            run.pop(key, None)
    elif mutation == 'duplicate_native_jittor_receipt':
        for key in ('raw_artifact', 'raw_sha256', 'execution_run_id'):
            ref[key] = run[key]
    elif mutation == 'mismatched_native_hardware':
        ref['hardware'] = ['NVIDIA H100']
    elif mutation == 'zero_native_passed':
        ref['passed'] = 0
    elif mutation == 'missing_native_failed_key':
        ref.pop('failed', None)
    elif mutation == 'mismatched_native_vllm_version':
        ref['vllm_version'] = '0.30.0'
    elif mutation == 'missing_native_official_example':
        ref['official_examples'] = []
    elif mutation == 'mismatched_run_adapter_code_commit':
        run['adapter_code_commit'] = '0' * 40
    elif mutation == 'missing_all_steps_output':
        run['l2_audit']['outputs'].pop('all_steps', None)
    elif mutation == 'missing_all_steps_and_nonfinite':
        run['l2_audit']['outputs'].pop('all_steps', None)
        run['l2_audit']['nonfinite'].pop('all_steps', None)
    elif mutation == 'contradictory_nonfinite_counts':
        run['l2_audit']['outputs']['all_steps']['nonfinite']['jittor'] = 1
    elif mutation == 'native_probe_and_param_on_cpu':
        ref['probe_device'] = 'cpu'
        ref['evidence']['actual_parameter']['device'] = 'cpu'
    elif mutation == 'wrong_vllm_version_both_sides':
        run['vllm_version'] = '0.28.0'
        ref['vllm_version'] = '0.28.0'
    elif mutation == 'missing_candidate_exit_code':
        run['exit_code'] = None
    elif mutation == 'empty_relative_error':
        next(iter(run['l2_audit']['outputs'].values()))['relative_error'] = {}
    elif mutation == 'negative_l2_rmse':
        next(iter(run['l2_audit']['outputs'].values()))['rmse'] = -1.0
    elif mutation == 'empty_l2_raw_sha256':
        run['l2_audit']['raw_sha256'] = ''
    elif mutation == 'one_step_all_steps_shape':
        run['l2_audit']['outputs']['all_steps']['shape'] = [1, 4, 151936]
        run['l2_audit']['outputs']['all_steps']['elements'] = 607744
    elif mutation == 'flat_nonfinite_hiding_nonzero':
        run['l2_audit']['nonfinite'] = {'native': 0, 'jittor': 0}
        run['l2_audit']['outputs']['all_steps']['nonfinite']['jittor'] = 1
    elif mutation == 'mismatched_native_param_dtype':
        ref['evidence']['actual_parameter']['dtype'] = 'torch.float16'
    elif mutation == 'contradictory_fallback_counters':
        run['fallback_after'] = 1
    elif mutation == 'bool_exit_code':
        run['exit_code'] = False
    elif mutation == 'string_device_verified':
        run['device_execution_verified'] = 'false'
    elif mutation == 'non_numeric_probe_device':
        run['probe_device'] = 'cuda:unknown'

    with pytest.raises(ValueError):
        inventory.validate_device_claims(scope, results)


def test_pending_qualification_cannot_certify_new_device_claims(inventory):
    path = inventory.ROOT / 'support/source-qualification.json'
    info = json.loads(path.read_bytes())
    info['status'] = 'pending'
    info['new_device_claims'] = 1
    info['published_source_sha256'] = {}
    info['base_commit'] = '0' * 40
    info['base_runtime_sha256'] = {}
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='published adapter|pending status'):
        inventory.check()


def test_results_source_identity_rejects_unreviewed_runtime_edit(inventory):
    runtime_file = inventory.ROOT / 'jittor_vllm/runtime.py'
    runtime_file.write_text(runtime_file.read_text() + '\n# unreviewed drift\n')
    with pytest.raises(ValueError, match='unreviewed change|source identity'):
        inventory.check()

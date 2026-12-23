"""Source inheritance never upgrades scope or rewrites historical executions."""
import copy
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import source_inheritance as inheritance


@pytest.fixture
def bound(tmp_path):
    spec = importlib.util.spec_from_file_location('inheritance_inventory', ROOT / 'tools/upstream_inventory.py')
    inventory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inventory)
    inventory.ROOT = tmp_path
    path = 'jittor_vllm/ops.py'
    (tmp_path / 'jittor_vllm').mkdir()
    old = 'def call(out, x):\n    return out.assign(x)\n'
    new = 'def call(out, input):\n    return out.assign(input)\n'
    (tmp_path / path).write_text(old)
    for name in ('pyproject.toml', 'compatibility.json', 'upstream/lock.json'):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{}')
    official = tmp_path / 'upstream/vllm/examples/run.py'
    official.parent.mkdir(parents=True)
    official.write_text('print("original workload")\n')
    before = inventory.adapter_content_manifest()
    (tmp_path / path).write_text(new)
    core, upstream, initial = '1' * 40, '2' * 40, 'a' * 40
    parameters = dict(model='public-model', dtype='float32', tp=1,
                      enforce_eager=True, attention_backend='TRITON_ATTN')
    case = dict(id='original-workflow', adapter_commit=initial, framework_commit=core,
                upstream_commit=upstream, parameters=parameters,
                official_examples=['examples/run.py'], test_nodes=[],
                backends={'cuda': dict(status='supported', run_id='actual-old-run')})
    run = dict(source_adapter_commit=initial, source_framework_commit=core,
               backend='jittor', hardware_backend='cuda', exit_code=0, failed=0,
               skipped=0, fallback_count=0, device_execution_verified=True,
               config_identity=copy.deepcopy(parameters))
    stamp = inheritance.certificate(before)
    results = dict(adapter_code_commit=initial, framework_source_commit=core,
        upstream_commit=upstream, runs={'actual-old-run': run},
        adapter_source_validation=dict(current_commit=initial,
            sources={initial: dict(content_sha256=stamp)},
            content_manifests={stamp: before}, reviewed_changes={}))

    def record(old_text=old, new_text=new, start=initial, target='b' * 40):
        left = copy.deepcopy(before)
        right = copy.deepcopy(before)
        import hashlib
        left['runtime_files'][path] = hashlib.sha256(old_text.encode()).hexdigest()
        right['runtime_files'][path] = hashlib.sha256(new_text.encode()).hexdigest()
        symbols = inheritance.changed_symbols(old_text, new_text)
        value = dict(schema_version=1, from_identity=start, to_identity=target,
            baseline_adapter_code_commit=initial,
            baseline_source_binding_sha256=inheritance.certificate(inheritance.baseline_binding(case, results)),
            case_sha256=inheritance.certificate(case), backend='cuda',
            framework_commit=core, upstream_commit=upstream,
            from_manifest=left, to_manifest=right,
            from_manifest_sha256=inheritance.certificate(left),
            to_manifest_sha256=inheritance.certificate(right),
            files={path: dict(before_source=old_text, changed_symbols=symbols,
                symbol_reviews={s: dict(decision='outside-reviewed-execution-domain',
                                       reason='Exact original positional execution reviewed') for s in symbols})},
            historical_runs=inheritance.evidence_runs(case, 'cuda', results),
            official_sources=inheritance.official_sources(tmp_path, case),
            approval=dict(reviewer='A', decision=inheritance.APPROVAL,
                from_identity=start, to_identity=target,
                scope=copy.deepcopy(dict(case=case['id'], backend='cuda',
                    parameters=parameters, official_examples=case['official_examples'])),
                new_execution=False, performance='NOT_REVALIDATED',
                original_receipt_sha256='3' * 64, proof_sha256='4' * 64,
                evidence_sha256=['5' * 64], independent_checks=['Independent exact scope review']))
        value['approval']['reviewed_payload_sha256'] = inheritance.certificate(
            {k: v for k, v in value.items() if k != 'approval'})
        value['approval']['certificate'] = inheritance.certificate(value['approval'])
        reseal(value)
        return value

    results['scoped_source_inheritance'] = dict(schema_version=1, transitions=[record()])
    return inventory, case, results, tmp_path, record, old, new


def reseal(record):
    record['certificate'] = inheritance.certificate({k: v for k, v in record.items() if k != 'certificate'})


def test_only_reviewed_scope_is_inherited_without_new_execution(bound):
    inventory, case, results, _, _, _, _ = bound
    runs = copy.deepcopy(results['runs'])
    assert not inventory._adapter_record_matches(case, 'cuda', results, inventory.adapter_content_certificate())
    assert inventory.adapter_record_matches(case, 'cuda', results)
    assert results['runs'] == runs
    assert results['adapter_code_commit'] == runs['actual-old-run']['source_adapter_commit']
    assert not inventory.adapter_record_matches(case, 'cpu', results)


@pytest.mark.parametrize('mutation', [
    'container-version', 'boolean-version', 'record-version', 'missing-approval',
    'not-independent', 'wrong-from', 'wrong-to', 'new-execution', 'performance',
    'missing-proof', 'missing-evidence', 'wrong-case', 'different-dtype',
    'different-compile', 'different-model', 'different-coverage', 'different-core',
    'different-upstream', 'historical-failure', 'historical-fallback',
    'relabeled-run', 'historical-Core', 'missing-history', 'baseline-review',
    'incomplete-diff', 'incomplete-symbols', 'tampered-before', 'unreviewed-domain',
    'duplicate-transition', 'unanchored-from', 'altered-reviewed-payload',
    'altered-approval-receipt', 'altered-evidence-hash',
])
def test_unreviewed_or_tampered_inheritance_is_rejected(bound, mutation):
    inventory, case, results, _, _, _, _ = bound
    record = results['scoped_source_inheritance']['transitions'][0]
    if mutation == 'container-version': results['scoped_source_inheritance']['schema_version'] = 2
    elif mutation == 'boolean-version': results['scoped_source_inheritance']['schema_version'] = True
    elif mutation == 'record-version': record['schema_version'] = 2
    elif mutation == 'missing-approval': record['approval'] = {}
    elif mutation == 'not-independent': record['approval']['reviewer'] = 'E'
    elif mutation == 'wrong-from': record['from_identity'] = 'c' * 40
    elif mutation == 'wrong-to': record['to_identity'] = 'c' * 40
    elif mutation == 'new-execution': record['approval']['new_execution'] = True
    elif mutation == 'performance': record['approval']['performance'] = 'PASS'
    elif mutation == 'missing-proof': record['approval'].pop('proof_sha256')
    elif mutation == 'missing-evidence': record['approval']['evidence_sha256'] = []
    elif mutation == 'wrong-case': case['id'] = 'another-workflow'
    elif mutation == 'different-dtype': case['parameters']['dtype'] = 'bfloat16'
    elif mutation == 'different-compile': case['parameters']['enforce_eager'] = False
    elif mutation == 'different-model': case['parameters']['model'] = 'another-model'
    elif mutation == 'different-coverage': case['backends']['cuda']['coverage_complete'] = True
    elif mutation == 'different-core': results['framework_source_commit'] = '9' * 40
    elif mutation == 'different-upstream': results['upstream_commit'] = '9' * 40
    elif mutation == 'historical-failure': results['runs']['actual-old-run']['exit_code'] = 1
    elif mutation == 'historical-fallback': results['runs']['actual-old-run']['fallback_count'] = 1
    elif mutation == 'relabeled-run': results['runs']['actual-old-run']['source_adapter_commit'] = 'b' * 40
    elif mutation == 'historical-Core': results['runs']['actual-old-run']['source_framework_commit'] = '9' * 40
    elif mutation == 'missing-history': results['runs'].clear()
    elif mutation == 'baseline-review': results['adapter_source_validation']['sources']['a' * 40]['content_sha256'] = '9' * 64
    elif mutation == 'incomplete-diff': record['files'].clear()
    elif mutation == 'incomplete-symbols': record['files']['jittor_vllm/ops.py']['symbol_reviews'].clear()
    elif mutation == 'tampered-before': record['files']['jittor_vllm/ops.py']['before_source'] += '\nchanged = True\n'
    elif mutation == 'unreviewed-domain': record['files']['jittor_vllm/ops.py']['symbol_reviews']['call']['decision'] = 'unknown'
    elif mutation == 'duplicate-transition': results['scoped_source_inheritance']['transitions'].append(copy.deepcopy(record))
    elif mutation == 'unanchored-from': record['from_manifest']['runtime_files']['jittor_vllm/ops.py'] = '0' * 64
    elif mutation == 'altered-approval-receipt': record['approval']['original_receipt_sha256'] = '6' * 64
    elif mutation == 'altered-evidence-hash': record['approval']['evidence_sha256'] = ['6' * 64]
    else: record['files']['jittor_vllm/ops.py']['symbol_reviews']['call']['reason'] = 'new unapproved rationale'
    # Recomputing an outer payload hash does not grant an independent review.
    reseal(record)
    assert not inventory.adapter_record_matches(case, 'cuda', results), mutation


@pytest.mark.parametrize('mutation', ['runtime', 'added-runtime', 'non-python', 'pins', 'official-source'])
def test_changed_checkout_is_not_certified_by_old_proof(bound, mutation):
    inventory, case, results, root, _, _, _ = bound
    if mutation == 'runtime': (root / 'jittor_vllm/ops.py').write_text('raise RuntimeError("unreviewed")\n')
    elif mutation == 'added-runtime': (root / 'jittor_vllm/new.py').write_text('unreviewed = True\n')
    elif mutation == 'non-python': (root / 'jittor_vllm/kernel.cu').write_text('unreviewed')
    elif mutation == 'pins': (root / 'compatibility.json').write_text('{"changed": true}')
    else: (root / 'upstream/vllm/examples/run.py').write_text('print("changed input")\n')
    assert not inventory.adapter_record_matches(case, 'cuda', results)


def test_two_reviewed_transitions_must_preserve_the_source_chain(bound):
    inventory, case, results, root, record, old, middle = bound
    new = middle + '\nNEW_UNREACHED_CONSTANT = 1\n'
    (root / 'jittor_vllm/ops.py').write_text(new)
    first = results['scoped_source_inheritance']['transitions'][0]
    second = record(middle, new, 'b' * 40, 'c' * 40)
    results['scoped_source_inheritance']['transitions'].append(second)
    assert inventory.adapter_record_matches(case, 'cuda', results)
    # A review cycle that never reaches the accepted original source is invalid.
    results['scoped_source_inheritance']['transitions'][0] = record(new, middle, 'c' * 40, 'b' * 40)
    assert not inventory.adapter_record_matches(case, 'cuda', results)


def test_ambiguous_python_definitions_cannot_hide_an_unreviewed_change():
    with pytest.raises(ValueError, match='ambiguous definition'):
        inheritance.symbols('def f():\n    return 1\ndef f():\n    return 2\n')


@pytest.mark.parametrize('english,phrase', [(True, 'adds no model execution or performance result'),
                                         (False, '不新增模型执行或性能结果')])
def test_report_labels_inheritance_separately_from_execution(bound, english, phrase):
    _, _, results, _, _, _, _ = bound
    import validation_report
    lines = validation_report.execution_sections(results, english)
    assert phrase in '\n'.join(lines)
    assert len(results['runs']) == 1


def test_unrelated_reviews_and_evidence_do_not_expand_this_scope_or_invalidate_it(bound):
    inventory, case, results, _, _, _, _ = bound
    results['runs']['unrelated-failed-workflow'] = {'exit_code': 1}
    results['adapter_source_validation']['reviewed_changes']['unrelated-source'] = {'unrelated': True}
    results['adapter_source_validation']['interpretation'] = 'An unrelated documentation update'
    assert inventory.adapter_record_matches(case, 'cuda', results)
    case['parameters']['model'] = 'unrelated-model'
    assert not inventory.adapter_record_matches(case, 'cuda', results)


@pytest.mark.parametrize('change', ['new-scope-axis', 'wrong-original-source'])
def test_unsupported_review_scope_is_not_interpreted_as_approval(bound, change):
    inventory, case, results, _, _, _, _ = bound
    record = results['scoped_source_inheritance']['transitions'][0]
    approval = record['approval']
    if change == 'new-scope-axis': approval['scope']['all_models'] = True
    else: approval['scope']['official_source_sha256'] = 'f' * 64
    approval['certificate'] = inheritance.certificate({k: v for k, v in approval.items() if k != 'certificate'})
    reseal(record)
    assert not inventory.adapter_record_matches(case, 'cuda', results)

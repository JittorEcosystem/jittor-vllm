#!/usr/bin/env python3
"""Versioned, case-bound inheritance of reviewed runtime source changes.

This preserves executed run identities. It accepts only an independently reviewed
transition from an already validated source manifest, never a replacement run.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess

SCHEMA_VERSION = 1
APPROVAL = 'APPROVED_EXACT_SCOPE_INHERITANCE_INPUT'


def certificate(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha(value, length=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % length, value) is not None


def _require(condition, message):
    if not condition:
        raise ValueError('source inheritance: ' + message)


def symbols(source):
    """The complete AST surface, including nested definitions and initializers.

    This reuses the incremental planner's definition granularity. Ambiguous
    repeated definitions are refused rather than silently losing a branch.
    """
    result = {}
    initializers = []
    def clean(node):
        node = copy.deepcopy(node)
        for item in ast.walk(node):
            if isinstance(item, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if item.body and isinstance(item.body[0], ast.Expr) and isinstance(item.body[0].value, ast.Constant) and isinstance(item.body[0].value.value, str):
                    item.body = item.body[1:]
        return ast.dump(node, include_attributes=False)
    def walk(body, prefix=''):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                key = prefix + node.name
                _require(key not in result, 'ambiguous definition ' + key)
                result[key] = clean(node)
                walk(node.body, key + '.')
            elif not prefix:
                initializers.append(clean(node))
    walk(ast.parse(source).body)
    result['<module-initializers>'] = '\n'.join(initializers)
    return result


def changed_symbols(before, after):
    left, right = symbols(before), symbols(after)
    return sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))


def baseline_binding(case, results):
    """Only the source identities/manifests and prior review used by this case.

    Adding evidence for an unrelated workflow must not invalidate this one.
    The full runtime manifests and all relevant source-review fields remain bound.
    """
    registry = results['adapter_source_validation']
    source, target = case['adapter_commit'], results['adapter_code_commit']
    identities = {name: registry['sources'][name] for name in sorted({source, target})}
    stamps = {value['content_sha256'] for value in identities.values()}
    review = registry.get('reviewed_changes', {}).get(source, {})
    bounded = review.get('case_reviews', {}).get(case['id'])
    return {'current_commit': registry['current_commit'], 'sources': identities,
            'content_manifests': {stamp: registry['content_manifests'][stamp] for stamp in sorted(stamps)},
            'source_review': {key: review.get(key) for key in ('target_commit', 'changed_runtime_files')},
            'case_review': bounded}


def evidence_runs(case, backend, results):
    """Bind both the original claim and its existing source-review regressions."""
    registry = results['adapter_source_validation']
    review = registry.get('reviewed_changes', {}).get(case['adapter_commit'], {})
    bounded = review.get('case_reviews', {}).get(case['id'], {})
    todo = [case['backends'][backend]['run_id'], *bounded.get('regression_run_ids', [])]
    if case.get('oracle', {}).get('run_id'):
        todo.append(case['oracle']['run_id'])
    found = {}
    while todo:
        name = todo.pop()
        if name in found:
            continue
        run = results.get('runs', {}).get(name)
        _require(isinstance(run, dict), 'missing historical run ' + name)
        _require(run.get('exit_code') == 0 and run.get('failed') == 0
                 and run.get('skipped') == 0 and run.get('device_execution_verified') is True,
                 'historical evidence is not a device PASS: ' + name)
        _require(run.get('backend') in ('jittor', 'torch')
                 and run.get('hardware_backend') == backend, 'historical evidence backend')
        _require(run.get('config_identity') == case.get('parameters', {}), 'historical configuration differs')
        if run['backend'] == 'jittor':
            _require(run.get('fallback_count') == 0, 'historical fallback')
            _require(run.get('source_framework_commit') == results['framework_source_commit'], 'historical Core identity')
        found[name] = certificate(run)
        reference = run.get('l2_audit', {}).get('reference_run_id')
        if reference:
            todo.append(reference)
    return dict(sorted(found.items()))


def _scope_matches(scope, case, backend):
    allowed = {'case', 'backend', 'parameters', 'official_examples', 'test_nodes', 'official_source_sha256'}
    return (isinstance(scope, dict) and set(scope) <= allowed and scope.get('case') == case['id']
            and scope.get('backend') == backend
            and scope.get('parameters') == case.get('parameters', {})
            and scope.get('official_examples', []) == case.get('official_examples', [])
            and scope.get('test_nodes', []) == case.get('test_nodes', []))


def _approved_sources(scope, sources):
    recorded = scope.get('official_source_sha256')
    return (recorded is None or recorded == sources
            or (isinstance(recorded, str) and len(sources) == 1
                and recorded == next(iter(sources.values()))))


def _changed_files(before, after):
    return sorted(p for p in set(before['runtime_files']) | set(after['runtime_files'])
                  if before['runtime_files'].get(p) != after['runtime_files'].get(p))


def _validate_record(record, case, backend, results, current, source):
    _require(type(record.get('schema_version')) is int and record['schema_version'] == SCHEMA_VERSION, 'unsupported transition version')
    _require(record.get('case_sha256') == certificate(case), 'case/configuration/coverage changed')
    _require(record.get('backend') == backend, 'device scope changed')
    _require(_sha(record.get('from_identity'), 40) and _sha(record.get('to_identity'), 40)
             and record['from_identity'] != record['to_identity'], 'invalid endpoints')
    registry = results['adapter_source_validation']
    _require(record.get('baseline_source_binding_sha256') == certificate(baseline_binding(case, results)), 'baseline source review changed')
    _require(record.get('baseline_adapter_code_commit') == results['adapter_code_commit']
             == registry['current_commit'], 'measured baseline changed')
    _require(record.get('framework_commit') == results['framework_source_commit'] == case['framework_commit']
             and record.get('upstream_commit') == results['upstream_commit'] == case['upstream_commit'],
             'Core/compat/upstream identity changed')
    before, after = record['from_manifest'], record['to_manifest']
    _require(certificate(before) == record.get('from_manifest_sha256')
             and certificate(after) == record.get('to_manifest_sha256'), 'manifest certificate')
    _require(after == current and before['pins'] == after['pins'], 'current runtime or pins changed')
    delta = _changed_files(before, after)
    _require(delta and delta == sorted(record['files']), 'incomplete runtime diff coverage')
    for path in delta:
        _require(path.startswith('jittor_vllm/') and '..' not in Path(path).parts
                 and path.endswith('.py'), 'non-Python or unsafe change requires separate qualification')
        item = record['files'][path]
        old_text = item['before_source']
        new_text = source(path) if path in after['runtime_files'] else ''
        _require((hashlib.sha256(old_text.encode()).hexdigest() if path in before['runtime_files'] else None)
                 == before['runtime_files'].get(path), 'baseline source bytes')
        _require((hashlib.sha256(new_text.encode()).hexdigest() if path in after['runtime_files'] else None)
                 == after['runtime_files'].get(path), 'current source bytes')
        changes = changed_symbols(old_text, new_text)
        _require(changes == item['changed_symbols']
                 and set(item['symbol_reviews']) == set(changes), 'incomplete symbol coverage')
        for review in item['symbol_reviews'].values():
            _require(review.get('decision') == 'outside-reviewed-execution-domain'
                     and isinstance(review.get('reason'), str) and bool(review['reason'].strip()),
                     'unresolved semantic domain')
    approval = record['approval']
    _require(approval.get('certificate') == certificate(
        {key: value for key, value in approval.items() if key != 'certificate'}), 'approval projection changed')
    _require(approval.get('reviewer') == 'A' and approval.get('decision') == APPROVAL
             and approval.get('from_identity') == record['from_identity']
             and approval.get('to_identity') == record['to_identity']
             and _scope_matches(approval.get('scope'), case, backend)
             and _approved_sources(approval['scope'], record['official_sources']), 'independent scoped approval')
    _require(approval.get('new_execution') is False and approval.get('performance') == 'NOT_REVALIDATED',
             'inheritance cannot award execution or performance')
    _require(_sha(approval.get('original_receipt_sha256')) and _sha(approval.get('proof_sha256'))
             and approval.get('independent_checks') and approval.get('evidence_sha256')
             and all(_sha(x) for x in approval['evidence_sha256']), 'missing reviewed evidence')
    payload = {key: value for key, value in record.items() if key != 'certificate'}
    _require(record.get('certificate') == certificate(payload), 'transition payload changed')
    _require(record.get('historical_runs') == evidence_runs(case, backend, results), 'historical PASS records changed')
    reviewed = {key: value for key, value in record.items() if key not in ('certificate', 'approval')}
    _require(approval.get('reviewed_payload_sha256') == certificate(reviewed), 'reviewed transition changed')
    return before


def validate_inheritance(case, backend, results, current, root, baseline_match):
    """Return False on incomplete, stale, cyclic, ambiguous or unreviewed input.

    baseline_match is the unchanged pre-inheritance source validation rule. Its
    historical run sources are never rewritten. Every chain must reach it.
    """
    container = results.get('scoped_source_inheritance')
    if (not isinstance(container, dict) or type(container.get('schema_version')) is not int
            or container['schema_version'] != SCHEMA_VERSION):
        return False
    records = container.get('transitions')
    if not isinstance(records, list) or not records:
        return False
    def visit(manifest, seen, source):
        stamp = certificate(manifest)
        if stamp in seen:
            return False
        if baseline_match(stamp):
            return True
        matches = [r for r in records if isinstance(r, dict)
                   and r.get('case_sha256') == certificate(case) and r.get('backend') == backend
                   and r.get('to_manifest_sha256') == stamp]
        if len(matches) != 1:
            return False
        record = matches[0]
        before = _validate_record(record, case, backend, results, manifest, source)
        _require(record['official_sources'] == official_sources(root, case), 'official source changed')
        def earlier(path):
            return record['files'][path]['before_source'] if path in record['files'] else source(path)
        return visit(before, seen | {stamp}, earlier)
    try:
        return visit(current, set(), lambda path: (root / path).read_text())
    except (KeyError, TypeError, ValueError, OSError, SyntaxError):
        return False


def official_sources(root, case):
    names = sorted(set(case.get('official_examples', [])) |
                   {n.split('::', 1)[0] for n in case.get('test_nodes', [])})
    _require(names and all(name.startswith(('examples/', 'tests/'))
             and '..' not in Path(name).parts and '\\' not in name for name in names), 'unsafe official source')
    return {name: file_digest(root / 'upstream/vllm' / name) for name in names}


def git_manifest(root, revision):
    _require(_sha(revision, 40), 'full immutable Git revision required')
    def read(path):
        return subprocess.check_output(['git', '-C', str(root), 'show', revision + ':' + path])
    paths = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', '--name-only',
                                     revision, '--', 'jittor_vllm'], text=True).splitlines()
    files = {p: hashlib.sha256(read(p)).hexdigest() for p in paths}
    pins = {p: hashlib.sha256(read(p)).hexdigest()
            for p in ('pyproject.toml', 'compatibility.json', 'upstream/lock.json')}
    return {'runtime_files': files, 'pins': pins}, read


def prepare(root, cases, changes, approval, approval_path, results, baseline_match):
    """Convert the existing reviewed incremental inputs to one portable record.

    The approval must bind the original proof and every referenced evidence file.
    No private paths, fabricated executions or changed historical runs are emitted.
    """
    _require(len(cases['cases']) == 1, 'prepare one exact reviewed case per transition')
    selected = cases['cases'][0]
    start, target = changes['from_identity'], changes['to_identity']
    _require(approval.get('reviewer') == 'A' and approval.get('decision') == APPROVAL
             and approval.get('from_identity') == start and approval.get('to_identity') == target,
             'approval endpoints')
    _require(selected['dependency_closure']['from_identity'] == start
             and selected['dependency_closure']['to_identity'] == target
             and selected['scope'] == approval['scope'], 'incremental scope endpoints')
    planner_scope = hashlib.sha256(json.dumps(selected['scope'], sort_keys=True).encode()).hexdigest()
    _require(selected['key'] == selected['scope_fingerprint'] == planner_scope, 'incremental scope fingerprint')
    source_proofs = selected['dependency_closure']['proof']
    _require(any(p['sha256'] == approval['proof_sha256'] and file_digest(p['path']) == p['sha256']
                 for p in source_proofs), 'approved source proof missing or changed')
    _require(approval.get('checked_evidence') and all(file_digest(p['path']) == p['sha256']
             for p in approval['checked_evidence']), 'approved historical evidence changed')
    from_manifest, from_read = git_manifest(root, start)
    to_manifest, to_read = git_manifest(root, target)
    case_id, backend = approval['scope']['case'], approval['scope']['backend']
    before_scope = json.loads(from_read('support/scope.json'))
    after_scope = json.loads(to_read('support/scope.json'))
    case = next(c for c in before_scope['cases'] if c['id'] == case_id)
    _require(case == next(c for c in after_scope['cases'] if c['id'] == case_id), 'target case changed')
    _require(_scope_matches(approval['scope'], case, backend), 'approval configuration')
    _require(_approved_sources(approval['scope'], official_sources(root, case)), 'approved original source')
    _require(from_manifest['pins'] == to_manifest['pins']
             and case['framework_commit'] == results['framework_source_commit']
             and case['upstream_commit'] == results['upstream_commit'], 'Core/upstream/pins changed')
    _require(baseline_match(case, backend, results, from_manifest), 'baseline was not accepted')
    delta = _changed_files(from_manifest, to_manifest)
    supplied = changes['changes']
    _require(sorted(x['path'] for x in supplied if x['repo'] == 'adapter') == delta
             and all(x['repo'] == 'adapter' for x in supplied), 'uncovered runtime changes')
    files = {}
    for path in delta:
        old = from_read(path).decode() if path in from_manifest['runtime_files'] else ''
        new = to_read(path).decode() if path in to_manifest['runtime_files'] else ''
        actual = changed_symbols(old, new)
        change = next(x for x in supplied if x['path'] == path)
        _require(change['changed_symbols'] == actual, 'incremental symbol diff changed')
        deps = selected['dependency_closure']['dependencies']
        exclusions = [d.get('reviewed_change_exclusions', {}).get(change['change_id']) for d in deps
                      if d['repo'] == 'adapter' and d['path'] == path]
        _require(len(exclusions) == 1 and exclusions[0] and exclusions[0].get('reason'), 'missing domain proof')
        _require(exclusions[0].get('scope_fingerprint') == selected['scope_fingerprint']
                 and any(p['sha256'] == approval['proof_sha256'] for p in exclusions[0]['proof']),
                 'domain proof outside approved scope')
        files[path] = {'before_source': old, 'changed_symbols': actual,
                       'symbol_reviews': {name: {'decision': 'outside-reviewed-execution-domain',
                           'reason': exclusions[0]['reason']} for name in actual}}
    record = dict(schema_version=SCHEMA_VERSION, from_identity=start, to_identity=target,
        baseline_adapter_code_commit=results['adapter_code_commit'],
        baseline_source_binding_sha256=certificate(baseline_binding(case, results)),
        case_sha256=certificate(case), backend=backend,
        framework_commit=case['framework_commit'], upstream_commit=case['upstream_commit'],
        from_manifest=from_manifest, to_manifest=to_manifest,
        from_manifest_sha256=certificate(from_manifest), to_manifest_sha256=certificate(to_manifest),
        files=files, historical_runs=evidence_runs(case, backend, results),
        official_sources=official_sources(root, case),
        approval={key: copy.deepcopy(approval[key]) for key in
            ('reviewer', 'decision', 'from_identity', 'to_identity', 'scope', 'proof_sha256',
             'independent_checks', 'new_execution', 'performance')})
    record['approval']['original_receipt_sha256'] = file_digest(approval_path)
    record['approval']['evidence_sha256'] = sorted({p['sha256'] for p in approval['checked_evidence']})
    record['approval']['reviewed_payload_sha256'] = certificate(
        {key: value for key, value in record.items() if key != 'approval'})
    record['approval']['certificate'] = certificate(record['approval'])
    record['certificate'] = certificate(record)
    return record


def verify_revision(root, revision, results):
    """Execute the unchanged complete device-claim validator on exact Git bytes.

    This source-only check neither bootstraps Core nor executes a tensor test.
    """
    import tempfile
    import upstream_inventory as inventory
    manifest, read = git_manifest(root, revision)
    scope = json.loads(read('support/scope.json'))
    with tempfile.TemporaryDirectory(prefix='source-inheritance-', dir=None) as folder:
        temporary = Path(folder)
        sources = set()
        for case in scope['cases']:
            if any(claim['status'] in ('supported', 'partial') for claim in case['backends'].values()):
                sources.update(case.get('official_examples', []))
                sources.update(n.split('::', 1)[0] for n in case.get('test_nodes', []))
        names = list(manifest['runtime_files']) + list(manifest['pins'])
        names += ['upstream/vllm/' + name for name in sorted(sources)]
        for name in names:
            path = temporary / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(read(name))
        previous_root = inventory.ROOT
        inventory.ROOT = temporary
        try:
            inventory.validate_device_claims(scope, results)
        finally:
            inventory.ROOT = previous_root
    return {'status': 'PASS', 'revision': revision, 'runtime_files': len(manifest['runtime_files']),
            'validation': 'All current device claims through the unchanged validator',
            'new_tensor_or_device_execution': False}


def main():
    import argparse
    import upstream_inventory as inventory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases')
    parser.add_argument('--changes')
    parser.add_argument('--approval')
    parser.add_argument('--verify-revision', help='Verify proposed results on exact Git runtime bytes')
    parser.add_argument('--results', help='Results JSON for --verify-revision')
    parser.add_argument('--output', required=True, help='Proposed results JSON; historical fields are preserved')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    def read(path):
        return json.loads(Path(path).read_text())
    if args.verify_revision:
        if not args.results:
            parser.error('--verify-revision requires --results')
        report = verify_revision(root, args.verify_revision, read(args.results))
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))
        return
    if not all((args.cases, args.changes, args.approval)):
        parser.error('prepare requires --cases, --changes and --approval')
    results = read(root / 'support/results.json')
    def baseline(case, backend, values, manifest):
        return (inventory._adapter_record_matches(case, backend, values, certificate(manifest))
                or validate_inheritance(case, backend, values, manifest, root,
                    lambda stamp: inventory._adapter_record_matches(case, backend, values, stamp)))
    record = prepare(root, read(args.cases), read(args.changes), read(args.approval),
                     args.approval, results, baseline)
    container = results.setdefault('scoped_source_inheritance', {'schema_version': SCHEMA_VERSION, 'transitions': []})
    _require(type(container['schema_version']) is int and container['schema_version'] == SCHEMA_VERSION,
             'unsupported existing container')
    container['transitions'].append(record)
    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'from': record['from_identity'], 'to': record['to_identity'],
                      'backend': record['backend'], 'case_sha256': record['case_sha256'],
                      'changed_files': sorted(record['files']), 'new_runs': 0,
                      'proposal': args.output}))


if __name__ == '__main__':
    main()

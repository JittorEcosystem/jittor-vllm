#!/usr/bin/env python3
"""Import/check a byte-preserved pinned vLLM snapshot and derive discovery indexes.

No imports from vLLM and no tensor execution. Catalog entries are not support claims.
"""
import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream'
SNAPSHOT = UPSTREAM / 'vllm'
REGISTRY = 'vllm/model_executor/models/registry.py'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected(name):
    return name.startswith(('tests/', 'requirements/', 'examples/', 'docs/features/',
                            'docs/getting_started/')) or name in (
        'LICENSE', 'NOTICE', 'pyproject.toml', REGISTRY)


def runnable_example(source):
    """Static entry-point discovery, never a claim that the workload passed."""
    path = SNAPSHOT / source
    if path.suffix == '.sh':
        lines = [line.strip() for line in path.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]
        return any(re.search(r'(?:^|\s)(?:python3?|vllm|curl|torchrun|docker|ray)\s', line)
                   for line in lines)
    if path.suffix != '.py':
        return False
    tree = ast.parse(path.read_text())
    def executable_nodes(nodes):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            yield node
            yield from executable_nodes(ast.iter_child_nodes(node))

    for node in executable_nodes(tree.body):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            values = [node.test.left, *node.test.comparators]
            if (len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
                    and any(isinstance(v, ast.Name) and v.id == '__name__' for v in values)
                    and any(isinstance(v, ast.Constant) and v.value == '__main__' for v in values)):
                return True
        # Top-level API examples need no __main__ guard. Ignore declarations,
        # imports and configuration-only assignments.
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in {
                    'generate', 'chat', 'encode', 'embed', 'classify', 'score',
                    'create', 'transcribe', 'translate', 'run', 'serve',
                    'post', 'take', 'remote', 'chat_input'}:
                return True
            if isinstance(func, ast.Name) and func.id == 'main':
                return True
    return False


def derive(files, commit):
    base = 'https://github.com/vllm-project/vllm/blob/' + commit + '/'
    entries = []
    for name in sorted(files):
        kind = None
        if name.startswith('docs/features/') and name.endswith('.md'):
            kind = 'feature_document'
        elif name.startswith('examples/') and name.endswith(('.py', '.sh', '.md')):
            kind = 'example'
        elif name.startswith('tests/') and Path(name).name.startswith('test_') and name.endswith('.py'):
            kind = 'test_file'
        if kind:
            entries.append(dict(id=kind + ':' + name, kind=kind, source=name,
                                url=base + name, default_status='unverified'))
            if kind == 'example':
                entries[-1]['runnable'] = runnable_example(name)
                from example_tasks import DOCUMENTED_SOURCES
                if name in DOCUMENTED_SOURCES:
                    entries[-1]['documented_workflow'] = True
    tree = ast.parse((SNAPSHOT / REGISTRY).read_text())
    # Static literal declarations only: do not execute the registry or pretend
    # this enumerates runtime plugins or conditionally registered architectures.
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or not target.id.endswith('_MODELS'):
                continue
            for key in node.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    entries.append(dict(id='model:' + target.id + ':' + key.value,
                                        kind='model_declaration', group=target.id,
                                        name=key.value, source=REGISTRY,
                                        url=base + REGISTRY + '#L' + str(key.lineno),
                                        default_status='unverified'))
    return dict(schema_version=1, upstream_commit=commit,
                interpretation='Discovery inventory, not exhaustive user features, collected pytest nodes, or verified support. Model entries are static literal declarations, not runtime registry enumeration.',
                entries=entries)


BACKENDS = ('cpu', 'cuda', 'rocm', 'ascend')



def adapter_content_manifest():
    files = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
             for p in (ROOT / 'jittor_vllm').rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    pins = {name: digest((ROOT / name).read_bytes()) for name in
            ('pyproject.toml', 'compatibility.json', 'upstream/lock.json')}
    return dict(runtime_files=files, pins=pins)


def manifest_certificate(manifest):
    return digest(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode())


def adapter_content_certificate():
    """Bind explicitly reviewed commit equivalence to current code and pins."""
    return manifest_certificate(adapter_content_manifest())


def adapter_commit_matches(commit, results):
    certified = results.get('source_equivalence', {}).get('validated_adapter_commits', {})
    baseline = results['adapter_code_commit']
    if any(not isinstance(c, str) or not re.fullmatch(r'[0-9a-f]{40}', c)
           or c not in certified for c in (commit, baseline)):
        return False
    current = adapter_content_certificate()
    return all(certified[c].get('content_sha256') == current for c in (commit, baseline))


def adapter_record_matches(case, backend, results):
    """Keep historical identities distinct; admit only reviewed, measured deltas."""
    return _adapter_record_matches(case, backend, results, adapter_content_certificate())


def _adapter_record_matches(case, backend, results, expected_certificate):
    registry = results.get('adapter_source_validation')
    if registry is None:
        return adapter_commit_matches(case['adapter_commit'], results)
    target = results['adapter_code_commit']
    source = case['adapter_commit']
    identities = registry.get('sources', {})
    manifests = registry.get('content_manifests', {})
    if (registry.get('current_commit') != target
            or any(not isinstance(c, str) or not re.fullmatch(r'[0-9a-f]{40}', c)
                   or c not in identities for c in (source, target))):
        return False
    certificates = [identities[c].get('content_sha256') for c in (source, target)]
    if any(not isinstance(c, str) or c not in manifests
           or manifest_certificate(manifests[c]) != c for c in certificates):
        return False
    if certificates[1] != expected_certificate:
        return False
    if certificates[0] == certificates[1]:
        return True
    review = registry.get('reviewed_changes', {}).get(source, {})
    bounded = review.get('case_reviews', {}).get(case['id'], {})
    before, after = (manifests[c] for c in certificates)
    changed = sorted(p for p in set(before['runtime_files']) | set(after['runtime_files'])
                     if before['runtime_files'].get(p) != after['runtime_files'].get(p))
    if (review.get('target_commit') != target or before['pins'] != after['pins']
            or changed != review.get('changed_runtime_files') or not changed
            or not bounded.get('reason') or not bounded.get('regression_run_ids')):
        return False
    recorded_dtype = 'float32'
    if bounded.get('scope') == 'cuda-fp32':
        if backend != 'cuda' or case.get('parameters', {}).get('dtype') != 'float32':
            return False
    elif bounded.get('scope') == 'cuda-recorded-dtype':
        recorded_dtype = bounded.get('dtype')
        if (backend != 'cuda' or recorded_dtype not in {'float16', 'bfloat16'}
                or case.get('parameters', {}).get('dtype') != recorded_dtype):
            return False
    elif bounded.get('scope') == 'historical-only':
        # Preserve actual passing evidence without certifying the changed path.
        claim = case.get('backends', {}).get(backend, {})
        if (backend != 'cuda' or claim.get('status') != 'partial'
                or claim.get('coverage_complete') is not False):
            return False
    elif bounded.get('scope') == 'unchanged-api-contract':
        if case.get('official_examples') or not case.get('test_nodes'):
            return False
    else:
        return False
    for run_id in bounded['regression_run_ids']:
        run = results.get('runs', {}).get(run_id, {})
        config = run.get('config_identity', {})
        if (config.get('dtype') != recorded_dtype or config.get('tp') != 1
                or config.get('attention_backend') != 'TRITON_ATTN'
                or run.get('source_adapter_commit') != target or run.get('backend') != 'jittor'
                or run.get('hardware_backend') != 'cuda' or run.get('exit_code') != 0
                or run.get('failed') != 0 or run.get('skipped') != 0
                or run.get('fallback_count') != 0 or not run.get('device_execution_verified')):
            return False
    return True


# These published inputs and the previous runtime travel together. Changing
# the pending adapter inventory can never certify a new device result.
_HISTORY = 'e725f9d80599b1938a0621cf6bd35a30e8a2caad9c23c5906eb4ddcdd93c2851'


def _published_certificate(info, payloads):
    original = info['published_source_sha256']
    history = [info['base_commit'], info['base_runtime_sha256'], original]
    if (type(info.get('schema_version')) is not int or info['schema_version'] != 1
            or info.get('status') != 'pending' or type(info.get('new_device_claims')) is not int
            or info['new_device_claims'] != 0
            or digest(json.dumps(history, sort_keys=True).encode()) != _HISTORY):
        raise ValueError('published adapter identity or pending status changed')
    for name, sha in original.items():
        if name == 'compatibility.json':
            continue  # The candidate adds a separate, opt-in wheel contract.
        path = ROOT / name
        data = payloads[name] if name in payloads else path.read_bytes()
        if path.is_symlink() or digest(data) != sha:
            raise ValueError('published support input changed: ' + name)

    actual = adapter_content_manifest()
    pending = {'jittor_vllm/' + p: sha for p, sha in info['current_runtime_sha256'].items()}
    if (actual['runtime_files'] != pending
            or actual['pins']['compatibility.json'] != info['current_compatibility_sha256']):
        raise ValueError('unreviewed change to the pending adapter or wheel contract')
    files = {'jittor_vllm/' + p: sha for p, sha in info['base_runtime_sha256'].items()}
    pins = dict(actual['pins'])
    pins['compatibility.json'] = original['compatibility.json']
    return manifest_certificate(dict(runtime_files=files, pins=pins))


_QUALIFIED_SOURCES = (
    'support/scope.json',
    'support/results.json',
    'support/tasks.json',
    'upstream/catalog.json',
)


def _active_certificate(payloads, compatibility, results):
    info = json.loads((ROOT / 'support/source-qualification.json').read_bytes())
    status = info.get('status')
    if status == 'pending':
        return _published_certificate(info, payloads)
    if (type(info.get('schema_version')) is not int or info['schema_version'] != 1
            or status != 'qualified'):
        raise ValueError('published adapter identity or qualification status changed')
    expected_framework = compatibility.get('framework_source', {}).get('commit')
    if (info.get('qualified_framework_commit') != expected_framework
            or info.get('qualified_framework_commit') != results.get('framework_source_commit')):
        raise ValueError('qualified framework commit differs from compatibility pin')
    adapter_commit = info.get('qualified_adapter_commit')
    if (not isinstance(adapter_commit, str) or not re.fullmatch(r'[0-9a-f]{40}', adapter_commit)
            or adapter_commit != results.get('adapter_code_commit')):
        raise ValueError('qualified adapter commit differs from results baseline')
    signed = info.get('qualified_source_sha256')
    if not isinstance(signed, dict) or set(signed) != set(_QUALIFIED_SOURCES):
        raise ValueError('qualified evidence digest manifest is incomplete')
    for name in _QUALIFIED_SOURCES:
        path = ROOT / name
        data = payloads[name] if name in payloads else path.read_bytes()
        if path.is_symlink() or digest(data) != signed[name]:
            raise ValueError('qualified support input changed: ' + name)
    actual = adapter_content_manifest()
    recorded = {'jittor_vllm/' + p: sha for p, sha in info.get('current_runtime_sha256', {}).items()}
    if (actual['runtime_files'] != recorded
            or actual['pins']['compatibility.json'] != info.get('current_compatibility_sha256')):
        raise ValueError('unreviewed change to the qualified adapter or compatibility contract')
    return manifest_certificate(actual)


def validate_device_claims(scope, results):
    """Require new evidence to match the working adapter and all of its pins."""
    _validate_device_claims(scope, results, adapter_content_certificate())


def _is_sha256(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{64}', value))


def _is_nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _is_nonneg_finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _historical_run_ids(scope, results):
    historical = set(results.get('baseline_transition', {}).get('historical_run_ids', ()))
    current_fw = results.get('framework_source_commit')
    for case in scope.get('cases', ()):
        for claim in case.get('backends', {}).values():
            previous = claim.get('previous_baseline')
            if isinstance(previous, dict):
                prev_id = previous.get('claim', {}).get('run_id')
                if _is_nonempty_str(prev_id):
                    historical.add(prev_id)
    for run_id, run in results.get('runs', {}).items():
        if not isinstance(run, dict):
            continue
        run_fw = (run.get('source_framework_commit')
                  or run.get('comparison_dependency_framework')
                  or (run.get('config_identity') or {}).get('framework_pair_pin'))
        if run_fw and current_fw and run_fw != current_fw:
            historical.add(run_id)
    return historical


def _historical_receipt_index(results, historical_runs):
    artifacts, hashes, exec_ids = set(), set(), set()
    for run_id in historical_runs:
        run = results.get('runs', {}).get(run_id)
        if not isinstance(run, dict):
            continue
        for key, bucket in (('raw_artifact', artifacts), ('raw_sha256', hashes),
                            ('execution_run_id', exec_ids)):
            val = run.get(key)
            if _is_nonempty_str(val):
                bucket.add(val)
        l2 = run.get('l2_audit')
        if isinstance(l2, dict):
            for key, bucket in (('raw_artifact', artifacts), ('raw_sha256', hashes)):
                val = l2.get(key)
                if _is_nonempty_str(val):
                    bucket.add(val)
    return artifacts, hashes, exec_ids


def _device_matches_backend(device, backend):
    if not isinstance(device, str) or not device:
        return False
    low = device.lower()
    if backend == 'cpu':
        return low == 'cpu'
    prefixes = {
        'cuda': ('cuda',),
        'ascend': ('npu', 'acl', 'cuda'),
        'rocm': ('rocm', 'cuda'),
    }.get(backend)
    if not prefixes:
        return False
    if low in prefixes:
        return True
    if ':' in low:
        head, idx = low.split(':', 1)
        return head in prefixes and idx.isascii() and idx.isdigit()
    return False


def _norm_dtype(value):
    if not isinstance(value, str) or not value.strip():
        return None
    low = value.strip().lower()
    return low[6:] if low.startswith('torch.') else low


def _validate_run_device(rec, backend, *, required=False, expected_dtype=None):
    probe = rec.get('probe_device')
    if (required or 'probe_device' in rec) and not _device_matches_backend(probe, backend):
        raise ValueError(f'execution probe_device {probe!r} does not match {backend}')
    ev = rec.get('evidence')
    if isinstance(ev, dict) and 'actual_parameter' in ev:
        param = ev.get('actual_parameter')
        dev = param.get('device') if isinstance(param, dict) else None
        if not _device_matches_backend(dev, backend):
            raise ValueError(f'execution parameter device {dev!r} does not match {backend}')
        if expected_dtype is not None and isinstance(param, dict) and 'dtype' in param:
            if _norm_dtype(param.get('dtype')) != _norm_dtype(expected_dtype):
                raise ValueError(
                    f'execution parameter dtype {param.get("dtype")!r} does not match {expected_dtype!r}'
                )


def _is_nonneg_int(value):
    return type(value) is int and value >= 0


def _is_pos_int(value):
    return type(value) is int and value > 0


def _is_exact_zero(value):
    return type(value) is int and value == 0


def _validate_device_claims(scope, results, expected_certificate):
    accepted_versions = set(
        json.loads((ROOT / 'compatibility.json').read_text())['adapters'][0]['version_guard']['accepted_base_versions']
    )
    declared_historical = set(results.get('baseline_transition', {}).get('historical_run_ids', ()))
    historical_runs = declared_historical | _historical_run_ids(scope, results)
    hist_artifacts, hist_hashes, hist_exec_ids = _historical_receipt_index(results, historical_runs)
    for case in scope['cases']:
        devices = case.get('backends', {})
        if set(devices) != set(BACKENDS):
            raise ValueError('every scenario must declare all hardware backends')
        for backend, claim in devices.items():
            if claim.get('status') not in {'unverified', 'supported', 'partial', 'unsupported', 'blocked', 'not_applicable'}:
                raise ValueError('invalid backend status')
            previous = claim.get('previous_baseline')
            if previous:
                original = previous['claim'].get('run_id')
                if original not in declared_historical or original not in results['runs']:
                    raise ValueError('historical baseline lacks its recorded execution')
            if claim['status'] in ('supported', 'partial') and claim.get('run_id') in historical_runs:
                raise ValueError('historical execution cannot establish current-pin acceptance')
            if claim['status'] not in ('supported', 'partial'):
                continue
            run = results['runs'].get(claim.get('run_id'))
            if not run or run.get('backend') != 'jittor' or run.get('hardware_backend') != backend:
                raise ValueError('backend claim does not match execution evidence')
            if (not _is_exact_zero(run.get('exit_code'))
                    or not claim.get('hardware')
                    or not set(claim['hardware']).issubset(run.get('hardware', []))):
                raise ValueError('hardware claim exceeds passing evidence')
            if 'vllm_version' in run and run.get('vllm_version') not in accepted_versions:
                raise ValueError('candidate vllm_version is not an admitted upstream version')
            params = case.get('parameters') or {}
            expected_dtype = params.get('dtype') if isinstance(params, dict) else None
            _validate_run_device(run, backend, required=False, expected_dtype=expected_dtype)
            nodes = set(case.get('test_nodes', []))
            examples = set(case.get('official_examples', []))
            if not (nodes or examples):
                raise ValueError('support claim has no official test or example')
            if nodes and not nodes.issubset(run.get('collected', [])):
                raise ValueError('test nodes exceed recorded execution')
            if (run.get('raw_artifact') in hist_artifacts
                    or run.get('raw_sha256') in hist_hashes
                    or run.get('execution_run_id') in hist_exec_ids):
                raise ValueError('current execution cannot reuse historical receipt or execution identity')
            if 'framework_pair_pin' in params and params['framework_pair_pin'] != case['framework_commit']:
                raise ValueError('case framework_pair_pin differs from claimed framework commit')
            run_cfg = run.get('config_identity')
            if isinstance(run_cfg, dict):
                if 'framework_pair_pin' in run_cfg and run_cfg['framework_pair_pin'] != case['framework_commit']:
                    raise ValueError('run config framework_pair_pin differs from claimed framework commit')
                for shared_key in set(params) & set(run_cfg):
                    if run_cfg[shared_key] != params[shared_key]:
                        raise ValueError('run config_identity differs from case parameters: ' + shared_key)
            if examples:
                if (run.get('source_adapter_commit') != case['adapter_commit']
                        or run.get('source_framework_commit') != case['framework_commit']
                        or (run.get('adapter_code_commit') and run['adapter_code_commit'] != case['adapter_commit'])):
                    raise ValueError('official example run source differs from claimed source')
                if not examples.issubset(run.get('official_examples', [])):
                    raise ValueError('official examples exceed recorded execution')
                hashes = run.get('official_source_sha256', {})
                if any(hashes.get(source) != digest((SNAPSHOT / source).read_bytes()) for source in examples):
                    raise ValueError('official example source hash differs from original')
                if (not _is_pos_int(run.get('passed'))
                        or not _is_exact_zero(run.get('failed'))
                        or not _is_exact_zero(run.get('skipped'))
                        or not _is_exact_zero(run.get('fallback_count'))
                        or run.get('device_execution_verified') is not True):
                    raise ValueError('official example lacks passing assertions, real device or zero fallback')
                if 'fallback_before' in run or 'fallback_after' in run:
                    fb_before, fb_after = run.get('fallback_before'), run.get('fallback_after')
                    if (not _is_nonneg_int(fb_before) or not _is_nonneg_int(fb_after)
                            or fb_after - fb_before != run.get('fallback_count')):
                        raise ValueError('official example fallback_before/fallback_after contradict fallback_count')
                if (not _is_nonempty_str(run.get('raw_artifact'))
                        or not _is_sha256(run.get('raw_sha256'))
                        or not _is_nonempty_str(run.get('execution_run_id'))):
                    raise ValueError('official example execution lacks complete receipt identity')
            if claim.get('coverage_complete'):
                plan = claim.get('selection') or {}
                if plan.get('target_level') in {'L2', 'L3', 'L4'} and claim.get('l2_audit', {}).get('status') != 'descriptive_complete':
                    raise ValueError('whole-task numerical claim lacks descriptive L2 audit')
                required = set(case.get('required_conditions', []))
                if not required or not required.issubset(run.get('passed_conditions', [])):
                    raise ValueError('whole-task coverage exceeds recorded conditions')
            audit = claim.get('l2_audit')
            if audit is not None:
                if audit.get('status') not in {'not_applicable', 'not_evaluated', 'descriptive_complete'}:
                    raise ValueError('invalid L2 audit status')
                if audit['status'] == 'not_applicable' and not audit.get('reason'):
                    raise ValueError('L2 not-applicable requires a reason')
                if audit['status'] == 'descriptive_complete':
                    measured = run.get('l2_audit', {})
                    fields = {'reference_run_id', 'raw_artifact', 'raw_sha256', 'outputs', 'discrete', 'nonfinite', 'fallback_count', 'exit_code', 'config_identity', 'scope'}
                    if (not fields.issubset(measured)
                            or not isinstance(measured['outputs'], dict) or not measured['outputs']
                            or not _is_exact_zero(measured['fallback_count'])
                            or not _is_exact_zero(measured['exit_code'])):
                        raise ValueError('descriptive L2 requires complete paired evidence')
                    if run.get('vllm_version') not in accepted_versions:
                        raise ValueError('descriptive L2 candidate vllm_version is not an admitted upstream version')
                    _validate_run_device(run, backend, required=(backend != 'cpu'), expected_dtype=expected_dtype)
                    if not _is_nonempty_str(measured['raw_artifact']) or not _is_sha256(measured['raw_sha256']):
                        raise ValueError('descriptive L2 requires valid raw artifact and SHA-256 digest')
                    ref_id = measured['reference_run_id']
                    if ref_id in historical_runs:
                        raise ValueError('descriptive L2 reference cannot be a historical execution')
                    oracle_run_id = (case.get('oracle') or {}).get('run_id')
                    if not oracle_run_id or ref_id != oracle_run_id:
                        raise ValueError('descriptive L2 reference must match case oracle run_id')
                    if (measured['raw_artifact'] in hist_artifacts
                            or measured['raw_sha256'] in hist_hashes):
                        raise ValueError('descriptive L2 cannot reuse historical audit artifact')
                    l2_cfg = measured['config_identity']
                    if not isinstance(l2_cfg, dict) or not l2_cfg:
                        raise ValueError('descriptive L2 requires non-empty config_identity')
                    if l2_cfg.get('framework_pair_pin') != case['framework_commit']:
                        raise ValueError('descriptive L2 config framework_pair_pin differs from claimed framework commit')
                    if not isinstance(params, dict) or not params or l2_cfg != params:
                        raise ValueError('descriptive L2 config_identity must exactly match case parameters')
                    reference = results['runs'].get(ref_id)
                    if (not reference or reference.get('backend') != 'torch'
                            or not _is_exact_zero(reference.get('exit_code'))
                            or reference.get('hardware_backend') != backend or reference.get('config_identity') != l2_cfg
                            or run.get('config_identity') != l2_cfg):
                        raise ValueError('descriptive L2 reference identity does not match')
                    if (reference.get('device_execution_verified') is not True
                            or not _is_pos_int(reference.get('passed'))
                            or not _is_exact_zero(reference.get('failed'))
                            or not _is_exact_zero(reference.get('skipped'))):
                        raise ValueError('descriptive L2 reference lacks passing real-device execution')
                    _validate_run_device(reference, backend, required=(backend != 'cpu'), expected_dtype=expected_dtype)
                    if reference.get('vllm_version') != run.get('vllm_version'):
                        raise ValueError('descriptive L2 reference vllm_version differs from candidate')
                    if not reference.get('hardware') or not set(claim['hardware']).issubset(reference['hardware']):
                        raise ValueError('descriptive L2 reference hardware differs from claimed hardware')
                    if (not _is_nonempty_str(reference.get('raw_artifact'))
                            or not _is_sha256(reference.get('raw_sha256'))
                            or not _is_nonempty_str(reference.get('execution_run_id'))):
                        raise ValueError('descriptive L2 reference lacks complete receipt identity')
                    if (reference.get('raw_artifact') in hist_artifacts
                            or reference.get('raw_sha256') in hist_hashes
                            or reference.get('execution_run_id') in hist_exec_ids):
                        raise ValueError('descriptive L2 reference cannot reuse historical receipt')
                    if (reference['raw_artifact'] == run.get('raw_artifact')
                            or reference['raw_sha256'] == run.get('raw_sha256')
                            or reference['execution_run_id'] == run.get('execution_run_id')
                            or measured['raw_artifact'] in (run.get('raw_artifact'), reference['raw_artifact'])
                            or measured['raw_sha256'] in (run.get('raw_sha256'), reference['raw_sha256'])):
                        raise ValueError('descriptive L2 candidate, reference and audit receipts must be independent')
                    if examples:
                        if (reference.get('source_adapter_commit') != case['adapter_commit']
                                or reference.get('comparison_dependency_framework') != case['framework_commit']):
                            raise ValueError('descriptive L2 reference source commits differ from claimed baseline')
                        if not examples.issubset(reference.get('official_examples', [])):
                            raise ValueError('descriptive L2 reference official examples differ from claimed examples')
                        ref_hashes = reference.get('official_source_sha256', {})
                        if any(ref_hashes.get(source) != digest((SNAPSHOT / source).read_bytes()) for source in examples):
                            raise ValueError('descriptive L2 reference official source hash differs from original')
                    if not measured['discrete'] or not measured['nonfinite'] or not measured['scope']:
                        raise ValueError('descriptive L2 missing discrete, nonfinite or coverage evidence')
                    multi_step = _is_pos_int(params.get('max_tokens')) and params['max_tokens'] > 1
                    if multi_step and not {'first_raw', 'all_steps'}.issubset(measured['outputs']):
                        raise ValueError('multi-step descriptive L2 requires both first_raw and all_steps outputs')
                    nf_summary = measured['nonfinite']
                    nested_nf = (
                        isinstance(nf_summary, dict)
                        and bool(nf_summary)
                        and all(isinstance(v, dict) for v in nf_summary.values())
                    )
                    if nested_nf and set(nf_summary) != set(measured['outputs']):
                        raise ValueError('descriptive L2 outputs do not match nonfinite audit coverage')
                    for out_name, output in measured['outputs'].items():
                        if not {'dtype', 'max_abs', 'mean_abs', 'p99_abs', 'rmse', 'relative_error', 'nonfinite'}.issubset(output):
                            raise ValueError('descriptive L2 output metrics incomplete')
                        if expected_dtype is not None and _norm_dtype(output.get('dtype')) != _norm_dtype(expected_dtype):
                            raise ValueError('descriptive L2 output dtype differs from declared dtype')
                        if not all(_is_nonneg_finite(output[m]) for m in ('max_abs', 'mean_abs', 'p99_abs', 'rmse')):
                            raise ValueError('descriptive L2 output error metrics must be finite and non-negative')
                        if 'shape' in output:
                            shape = output['shape']
                            if not isinstance(shape, list) or not shape or not all(_is_pos_int(d) for d in shape):
                                raise ValueError('descriptive L2 output shape invalid')
                            if 'elements' in output and (not _is_pos_int(output['elements']) or math.prod(shape) != output['elements']):
                                raise ValueError('descriptive L2 output elements do not match shape')
                        out_nf = output['nonfinite']
                        if not isinstance(out_nf, dict) or not out_nf or not all(_is_nonneg_int(v) for v in out_nf.values()):
                            raise ValueError('descriptive L2 output nonfinite counts invalid')
                        if nested_nf:
                            if out_nf != nf_summary[out_name]:
                                raise ValueError('descriptive L2 nonfinite counts contradict output metrics')
                        elif isinstance(nf_summary, dict):
                            for k, v in out_nf.items():
                                if k in nf_summary and (not _is_nonneg_int(nf_summary[k]) or nf_summary[k] < v):
                                    raise ValueError('descriptive L2 nonfinite summary contradicts output metrics')
                            if 'count' in nf_summary and (not _is_nonneg_int(nf_summary['count']) or nf_summary['count'] < sum(out_nf.values())):
                                raise ValueError('descriptive L2 nonfinite count contradicts output metrics')
                        rel = output['relative_error']
                        if not isinstance(rel, dict) or not rel or not _is_nonneg_finite(rel.get('p99')):
                            raise ValueError('descriptive L2 relative_error metrics incomplete')
                    if multi_step:
                        all_shape = measured['outputs']['all_steps'].get('shape')
                        first_shape = measured['outputs']['first_raw'].get('shape')
                        if not isinstance(all_shape, list) or len(all_shape) < 2 or all_shape[0] != params['max_tokens']:
                            raise ValueError('multi-step descriptive L2 all_steps shape does not cover max_tokens')
                        if isinstance(first_shape, list) and list(first_shape) != list(all_shape[1:]):
                            raise ValueError('multi-step descriptive L2 first_raw shape does not match all_steps slice')
                        req_count = measured['discrete'].get('requests') if isinstance(measured['discrete'], dict) else None
                        if _is_pos_int(req_count) and all_shape[1] != req_count:
                            raise ValueError('multi-step descriptive L2 all_steps request count does not match discrete requests')
            if (case['framework_commit'] != results['framework_source_commit']
                    or case['upstream_commit'] != results['upstream_commit']
                    or not _adapter_record_matches(case, backend, results, expected_certificate)):
                raise ValueError('support source identity differs from evidence')


def check():
    lock = json.loads((UPSTREAM / 'lock.json').read_text())
    compatibility = json.loads((ROOT / 'compatibility.json').read_text())
    guard = compatibility['adapters'][0]['version_guard']
    if lock['commit'] != guard['upstream_commit'] or lock['version'] not in guard['accepted_base_versions']:
        raise ValueError('snapshot differs from admitted upstream version')
    actual = {p.relative_to(SNAPSHOT).as_posix(): digest(p.read_bytes())
              for p in SNAPSHOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and '.pytest_cache' not in p.parts}
    if actual != lock['files']:
        raise ValueError('upstream snapshot missing/added/modified files; restore original bytes')
    expected = derive(actual, lock['commit'])
    payloads = {name: (ROOT / name).read_bytes() for name in
                ('upstream/catalog.json', 'support/scope.json', 'support/results.json')}
    if json.loads(payloads['upstream/catalog.json']) != expected:
        raise ValueError('catalog differs from snapshot')
    ids = {e['id'] for e in expected['entries']}
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())
    if suites['upstream_commit'] != lock['commit']:
        raise ValueError('test suites use a stale upstream commit')
    for suite in suites['suites'].values():
        if suite['device'] not in ('cpu', 'cuda') or not suite['nodes']:
            raise ValueError('invalid upstream test suite')
        for node in suite['nodes']:
            filename = node.split('::', 1)[0]
            if not filename.startswith('tests/') or filename not in lock['files']:
                raise ValueError('test suite references a missing upstream file')
    scope = json.loads(payloads['support/scope.json'])
    results = json.loads(payloads['support/results.json'])
    if results['framework_source_commit'] != compatibility['framework_source']['commit']:
        raise ValueError('validation baseline differs from the default framework pin')
    allowed = {'unverified', 'supported', 'partial', 'unsupported', 'blocked', 'not_applicable'}
    seen = set()
    for case in scope['cases']:
        if case['id'] in seen or case['status'] not in allowed:
            raise ValueError('duplicate case or invalid status')
        seen.add(case['id'])
        if any(ref not in ids for ref in case['catalog_refs']):
            raise ValueError('unknown catalog reference')
        if case['status'] in {'supported', 'partial'}:
            if not case['evidence'] or not (case.get('test_nodes') or case.get('official_examples')) or not case['environment']:
                raise ValueError('support claim missing evidence, tests or environment')
            if case['upstream_commit'] != lock['commit']:
                raise ValueError('stale support claim after upstream upgrade')
        if case['status'] == 'not_applicable' and not case['limitations']:
            raise ValueError('not-applicable requires explanation')
    _validate_device_claims(scope, results, _active_certificate(payloads, compatibility, results))
    counts = {}
    for entry in expected['entries']:
        counts[entry['kind']] = counts.get(entry['kind'], 0) + 1
    print(json.dumps(dict(snapshot_files=len(actual), catalog=counts,
                          support_cases=len(scope['cases']), tensor_execution=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='First import only; never overwrite an existing snapshot')
    args = parser.parse_args()
    if args.archive:
        if SNAPSHOT.exists():
            parser.error('snapshot already exists; upgrades require an explicit reviewed replacement')
        compatibility = json.loads((ROOT / 'compatibility.json').read_text())
        guard = compatibility['adapters'][0]['version_guard']
        commit = guard['upstream_commit']
        files = {}
        # Validate every selected member before writing any files.
        with tarfile.open(args.archive) as archive:
            pending = []
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if not parts or parts[0] != 'vllm-' + commit:
                    raise ValueError('archive root does not match pinned commit')
                name = '/'.join(parts[1:])
                if not selected(name) or member.isdir():
                    continue
                if not member.isfile() or '..' in parts or name in files:
                    raise ValueError('unsafe or duplicate archive member')
                data = archive.extractfile(member).read()
                files[name] = digest(data)
                pending.append((name, data, member.mode))
        for name, data, mode in pending:
            path = SNAPSHOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o755 if mode & 0o111 else 0o644)
        dump(UPSTREAM / 'lock.json', dict(schema_version=1,
             repository='https://github.com/vllm-project/vllm',
             version=guard['accepted_base_versions'][0], commit=commit,
             archive_sha256=digest(args.archive.read_bytes()),
             selection='All tests, requirements, examples, feature/getting-started docs, root license/config and model registry; no runtime implementation distribution.',
             files=files))
        dump(UPSTREAM / 'catalog.json', derive(files, commit))
    check()


if __name__ == '__main__':
    main()

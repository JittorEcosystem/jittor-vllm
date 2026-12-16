#!/usr/bin/env python3
"""Host-only qualification of the closed, Root-accepted one-pytest pilot.

Never launches a worker, creates authority, imports a framework, or writes a
ledger/SQLite attempt. A pending controller PASS is insufficient. The explicit
Root receipt SHA is a reviewed input, not authority inferred from file contents.
Future scheduler execution profiles require separate reviewed runner wiring.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

GATES = ('original_assertions', 'exact_acl_callsite', 'zero_fallback',
         'device_residency', 'source_identity', 'isolation', 'natural_exit',
         'cache_integrity')
ROOT_GATES = ('original_assertions', 'exact_acl_source', 'zero_fallback',
              'state_isolation', 'source_and_Core_identity', 'natural_exit',
              'cache_integrity', 'owned_processes_absent')
FORBIDDEN = {'torch', 'jittor', 'jittor_core', 'torch_npu', 'vllm'}
PROFILE = dict(executor='9230c67ee0f5e29addaef5336e9689ba8f125419',
               framework='0a23c2410cf3571e15200466b4caf4019f90d8cf',
               adapter='4b942c22fc24666d5c3cbf116950039c77103c10',
               core_sha256='72ff193d47ae566be8dc90739ea304571e6bd058b5cc03308d964de07d98afa3',
               upstream_commit='98dff2a81d747d1dba01a47f939f48c3526d4206',
               v2_lock_sha256='d3e5020cb16c7b2e105e29ba62ff5bb2a60f61bda18b5f193c441f397349b1fe')
PACKET_NAME = 'b1-one-pytest-ten-pilot-20261208-v3'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    return dict(path=str(Path(path).resolve(strict=True)), sha256=digest(path))


def checked(row, expected=None):
    path = Path(row['path'])
    require(path.is_absolute() and path.is_file(), 'missing absolute pinned file')
    if expected is not None:
        require(path == Path(expected), 'pin points at a different input')
    require(digest(path) == row['sha256'], 'pinned bytes differ: ' + str(path))
    return read(path)


def root_contract(accepted, config):
    require(accepted.get('schema') == 'root-qualified-one-pytest-batch-v1'
            and accepted.get('status') == 'ACCEPTED_WITH_NODE_RESULTS',
            'complete Root node acceptance required; pending is not PASS')
    require(accepted.get('Core_builds') == 0 and accepted.get('Core_process_imports') == 1,
            'Root Core budget differs')
    require(accepted.get('physical_device') == accepted.get('logical_ordinal') == 0
            and accepted.get('runtime_mask') == '0', 'Root device differs')
    require(all(accepted.get(k) is True for k in ('natural_exit', 'lock_released',
                'cache_integrity', 'owned_processes_absent')), 'Root safety incomplete')
    rows = accepted.get('nodes', [])
    require([r.get('node') for r in rows] == config['nodes'], 'Root node order differs')
    for row in rows:
        require(row.get('status') in ('PASS', 'FAIL'), 'Root verdict is not terminal')
        if row['status'] == 'PASS':
            require(all(row.get('checks', {}).get(g) is True for g in ROOT_GATES),
                    'Root PASS gates incomplete')
        else:
            require(row.get('failure_class') == 'EVIDENCE_NOT_PRODUCT',
                    'only the reviewed evidence FAIL is qualified by this profile')
    return rows


def terminal(outer, imports):
    require(outer.get('process_exit_code') in (0, 1)
            and imports.get('exit_status') == outer['process_exit_code'],
            'worker/receipt exit mismatch')
    close = outer.get('session_closeout', {})
    require(not outer.get('timed_out') and not outer.get('forced_signals')
            and not outer.get('shared_resource_abort') and not close.get('forced_groups')
            and not close.get('remaining_live_processes'), 'worker terminal safety failed')
    require(imports.get('worker_pid') == outer['process']['pid']
            and imports.get('core_builds') == 0 and imports.get('build_guard') == '1'
            and len(imports.get('native_import_events', [])) == 1,
            'one actual owned Core import required')


def node_checks(row, node, ordinal, config, imports, original, physical_device=0):
    """Reassess actual saved values; never generate computation or identities."""
    require(row.get('node') == node and row.get('collected') == [node], 'node routing differs')
    boundary = row.get('shared_batch_boundary', {})
    require(boundary.get('schema') == 'ONE_PYTEST_NODE_BOUNDARY_V1'
            and boundary.get('node') == node and boundary.get('ordinal') == ordinal
            and boundary.get('worker_pid') == imports['worker_pid']
            and boundary.get('Core_module_id') == imports['native_module_id'],
            'node/Core/PID/ordinal boundary differs')
    witness = row.get('pooler_node_evidence', {}).get('witness')
    if witness is not None:
        require(witness.get('shared_boundary') == boundary
                and witness.get('history_contract') ==
                'SHARED_WORKER_VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1',
                'native witness belongs to a different protocol')
    evidence = row.get('pooler_node_evidence', {})
    exact = bool(original.reports_passed(row, node))
    mapping = row.get('npu_identity', {}).get('sdk_mapping', {})
    identity = (row.get('core_file') == config['Core']['path']
                and row.get('core_sha256') == config['Core']['sha256']
                and row.get('runner_sha256') == config['runner_sha256']
                and row.get('upstream_commit') == PROFILE['upstream_commit'])
    state_before = row.get('shared_worker_state_before', {})
    state_after = row.get('shared_worker_state_after', {})
    checks = dict(original_assertions=exact and row.get('exit_code') == 0
                  and row.get('npu_assertion_evidence_complete') is True,
                  exact_acl_callsite=exact,
                  zero_fallback=all(row.get(k) == 0 for k in ('fallback_before',
                    'fallback_after', 'fallback_after_scope', 'fallback_finally')),
                  device_residency=exact and mapping == dict(user_device=0,
                    logical_device=0, physical_device=physical_device, runtime_masked=True,
                    backend='acl', api_device_type='cuda'),
                  source_identity=identity,
                  isolation=row.get('global_state_clean') is True
                    and state_before == state_after
                    and state_before.get('core_object') == imports['native_module_id'],
                  natural_exit=True, cache_integrity=True)
    entered = (evidence.get('node') == node and evidence.get('calls') == 1
               and len(row.get('reports', [])) == 3
               and any(r.get('when') == 'call' for r in row['reports']))
    return checks, entered


def original_profile(config):
    tools = Path(config['executor']) / 'tools'
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location('qualified_actual_one_pytest_basic', tools/'basic_batch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_sources()
    require(not FORBIDDEN.intersection(sys.modules), 'framework imported by Host verifier')
    return module


def verify(descriptor, root_acceptance_sha):
    require(isinstance(root_acceptance_sha, str) and len(root_acceptance_sha) == 64,
            'explicit independently reviewed Root receipt SHA required')
    d = read(descriptor)
    require(d.get('schema') == 'reviewed-npu-single-pytest-qualification-v1'
            and d.get('qualification_kind') == 'external-executed-single-pytest',
            'closed external single-pytest qualification only; no runner attempt')
    root = Path(d['packet_root'])
    require(root.is_absolute() and root.name == PACKET_NAME, 'unreviewed packet profile')
    accepted_pin = d['root_acceptance']
    require(accepted_pin['sha256'] == root_acceptance_sha, 'unreviewed Root receipt SHA')
    accepted = checked(accepted_pin, root/'prepare/ROOT_TEN_NODE_COMPLETE_ACCEPTANCE_20261208.json')
    require(accepted.get('packet') == str(root), 'Root receipt belongs to another packet')
    config = checked(accepted['config'], root/'RUN_CONFIG.json')
    manifest = checked(accepted['manifest'], root/'RUN_MANIFEST.json')
    checked(accepted['request'], root/'PERMISSION_REQUEST.json')
    source = read(config['source_identity'])
    require(config['executor_commit'] == source['executor_commit'] == PROFILE['executor']
            and source['candidate'] == dict(framework_compat=PROFILE['framework'], adapter=PROFILE['adapter']),
            'candidate/source profile differs')
    require(config['Core']['sha256'] == PROFILE['core_sha256']
            and source['upstream_commit'] == PROFILE['upstream_commit']
            and config['lock_contract_sha256'] == PROFILE['v2_lock_sha256'], 'Core/upstream/V2 differs')
    require(config['physical_devices'] == [0] and config['expected_pci_bus'] == '0000:C1:00.0'
            and config['environment']['ASCEND_RT_VISIBLE_DEVICES'] == '0'
            and config['environment']['ASCEND_DEVICE_ID'] == '0'
            and config['environment']['JT_HCCL_LOCAL_RANK'] == '0'
            and config['environment']['JITTOR_NO_BUILD'] == '1', 'device/build environment differs')
    require(config['Core_builds'] == config['retries'] == 0 and config['Core_imports_max'] == 1,
            'build/import/retry budget differs')
    require(d.get('nodes') == config['nodes'] and len(config['nodes']) == len(set(config['nodes'])) == 10,
            'exact ten original selectors required')
    require(digest(config['Core']['path']) == config['Core']['sha256']
            and digest(config['stamp']['path']) == config['stamp']['sha256'], 'Core/stamp changed')
    # Only this exact historical input can use its own byte-identical frozen
    # snapshot after the live ledger advances. This is not a live-source bypass.
    historical = []
    central = root.parent/'npu-test-coordination-20261118/OFFICIAL_NODE_RESULTS.json'
    cache_roots = [Path(p) for p in config['cache_roots']]
    for row in manifest['files']:
        path = Path(row['path'])
        if any(path.is_relative_to(c) for c in cache_roots):
            continue  # Exact terminal cache proof is separately Root-qualified below.
        if path == central:
            snapshot = root/'LEDGER_SNAPSHOT.json'
            require(digest(snapshot) == row['sha256'], 'historical ledger snapshot differs')
            historical.append(dict(original_path=str(path), frozen_snapshot=pin(snapshot)))
        else:
            require(digest(path) == row['sha256'], 'frozen noncache source changed: '+str(path))
    rows = root_contract(accepted, config)
    raw = checked(accepted['raw_result'], root/'execution/RESULT.json')
    aggregate = checked(accepted['aggregate'], Path(config['batch_evidence']))
    imports = checked(accepted['core_imports'], Path(config['batch_evidence']+'.core-imports.json'))
    outer = raw['worker_process']
    terminal(outer, imports)
    require(imports['actual_loaded_core'] == config['Core']['path']
            and Path(imports['native_import_events'][0]['path']).resolve() == Path(config['Core']['path']).resolve(),
            'actual imported Core differs')
    require(raw['manifest_sha256'] == accepted['manifest']['sha256']
            and raw['request_sha256'] == accepted['request']['sha256']
            and raw['Core_builds'] == 0 and raw['Core_imports'] == 1
            and raw['physical_device'] == 0 and not raw['not_run'], 'actual batch identity incomplete')
    require(aggregate['collected'] == config['nodes']
            and list(aggregate['pooled_nodes']) == config['nodes'], 'actual node order differs')
    require(all(aggregate.get(k) == 0 for k in ('fallback_before','fallback_after',
                'fallback_after_scope','fallback_finally')), 'aggregate fallback changed')
    audit = checked(accepted['cache_closeout'])
    checked(accepted['host_closeout'])
    require(all(audit.get(k) is True for k in ('current_exact_saved_POST',
                'frozen_noncache_inputs_exact','Core_unchanged','stamp_unchanged',
                'all_bound_processes_terminal','own_sessions_empty'))
            and audit.get('V2_lock_holders') == [] and audit.get('missing') == []
            and audit.get('new_Core_files') == 0, 'exact terminal cache/Host audit incomplete')
    post = read(root/'execution/POST_CACHE_OBSERVATION.json')
    require(any(r['path'] == str(root/'execution/POST_CACHE_OBSERVATION.json')
                and r['sha256'] == digest(root/'execution/POST_CACHE_OBSERVATION.json')
                for r in audit['raw_inputs']), 'Root audit does not bind exact saved POST')
    before = {r['path']: r for r in read(config['cache_inventory'])['files']}
    after = {r['path']: r for r in post['files']}
    require(not (set(before)-set(after)) and [after[p] for p in sorted(set(after)-set(before))] == audit['added'],
            'cache additions/missing differ from Root exact audit')
    changes = [dict(before=before[p], after=after[p]) for p in sorted(before) if before[p] != after[p]]
    require(changes == audit['changed'], 'cache mutation differs from Root audit')
    original = original_profile(config)
    evidence_base = [accepted_pin] + [accepted[k] for k in ('config','manifest','request',
                    'raw_result','aggregate','core_imports','cache_closeout','host_closeout')]
    nodes = []
    for ordinal, row in enumerate(rows, 1):
        node = row['node']
        observed = checked(row['receipt'], Path(config['batch_evidence']+'.nodes')/('%03d.json' % ordinal))
        require(observed == aggregate['pooled_nodes'][node], 'per-node saved and aggregate evidence differ')
        checks, entered = node_checks(observed, node, ordinal, config, imports, original)
        if row['status'] == 'PASS':
            require(entered and all(checks.values()), 'Root PASS failed original independent reassessment')
        else:
            require(entered and not checks['original_assertions'], 'evidence FAIL must not be converted to PASS')
        nodes.append(dict(node_id=node, status=row['status'], failure_class=row.get('failure_class'),
                          first_error=observed.get('pooler_node_evidence', {}).get('first_error'),
                          original_exception=observed.get('pooler_node_evidence', {}).get('original_exception'),
                          official_function_entered=entered, extra_compute_used_for_acceptance=False,
                          checks=checks, evidence=[row['receipt']]+evidence_base,
                          timing_seconds={'node_protocol': observed['node_protocol_seconds']}))
    require(not FORBIDDEN.intersection(sys.modules), 'Host verifier imported runtime')
    result = {k: PROFILE[k] for k in ('framework','adapter','upstream_commit','core_sha256','v2_lock_sha256')}
    result.update(schema='qualified-npu-packet-result-v1', physical_device=0,
                  core_builds=0, core_imports=1, core_imports_complete=True,
                  controller_natural_exit=True, safe_to_continue=True, nodes=nodes,
                  qualification_kind='external-executed-single-pytest', runner_attempt_created=False,
                  root_acceptance=accepted_pin, historical_source_inputs=historical,
                  acceptance_scope='Closed actual Root-accepted v3 pilot only; no new execution or ledger update',
                  current_device_safety_not_reused=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--descriptor', type=Path, required=True)
    parser.add_argument('--root-acceptance-sha', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify(args.descriptor, args.root_acceptance_sha)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

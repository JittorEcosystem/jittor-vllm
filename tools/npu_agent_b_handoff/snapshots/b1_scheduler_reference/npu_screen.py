#!/usr/bin/env python3
"""Finite foreground orchestration of reviewed NPU packets; no tensor imports.

Existing packet controllers retain resource admission, V2 locking, continuous
resource monitoring, Core loading, original assertions and ACL qualification.
This tool never converts pytest exit status alone into formal NPU acceptance.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_screen_queue import Store


class ContractError(ValueError):
    pass


class UnresolvedController(ContractError):
    pass


class HostRejection(ContractError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def require(value, message):
    if not value:
        raise ContractError(message)


def pinned(files):
    require(isinstance(files, list) and files, 'Missing immutable input pins')
    for item in files:
        path = Path(item['path'])
        require(path.is_absolute() and path.is_file(), f'Missing pinned file: {path}')
        require(digest(path) == item['sha256'], f'Input changed: {path}')


def validate_worker_isolation(d):
    """Keep the qualified session profile separate from authority to run it.

    A historical pilot proves this cohort's isolation mechanism, not the next
    packet's outcome or permission. Every new packet still passes its own pinned
    controller, verifier, phase, fresh admission and V2 lease.
    """
    mode = d.get('worker_isolation')
    if mode == 'independent-serial':
        return
    require(mode == 'single-pytest-qualified-v1', 'Unknown Worker isolation profile')
    pilot = d.get('shared_session_qualification', {})
    require(pilot.get('sha256') ==
            '5f993702460fe37ca5d6b191bfd384cf602d5b7d562d212e1cac385136aaec69',
            'Unreviewed shared-session qualification')
    pinned([pilot])
    accepted = read(pilot['path'])
    require(accepted.get('schema') == 'root-qualified-one-pytest-batch-v1'
            and accepted.get('status') == 'ACCEPTED_WITH_NODE_RESULTS'
            and accepted.get('Core_builds') == 0
            and accepted.get('Core_process_imports') == 1
            and all(accepted.get(k) is True for k in (
                'natural_exit', 'lock_released', 'cache_integrity',
                'owned_processes_absent')), 'Shared-session pilot safety incomplete')
    # This first profile stays on exactly the actually tested cohort. A new
    # Framework, Core, physical mapping or isolation mechanism needs its own
    # reviewed profile; a descriptor cannot silently generalize this evidence.
    expected = dict(
        framework='0a23c2410cf3571e15200466b4caf4019f90d8cf',
        adapter='4b942c22fc24666d5c3cbf116950039c77103c10',
        upstream_commit='98dff2a81d747d1dba01a47f939f48c3526d4206',
        core_sha256='72ff193d47ae566be8dc90739ea304571e6bd058b5cc03308d964de07d98afa3',
        v2_lock_sha256='d3e5020cb16c7b2e105e29ba62ff5bb2a60f61bda18b5f193c441f397349b1fe',
        max_core_imports=1,
    )
    require(all(type(d.get(k)) is type(v) and d[k] == v
                for k, v in expected.items()),
            'Shared-session candidate/Core/device profile changed')
    require(type(d.get('physical_device')) is int and d['physical_device'] in (0,1,4),
            'Shared-session physical device outside approved same-model 0/1/4 mapping')
    require(1 <= len(d.get('nodes', [])) <= 100,
            'Shared-session node count outside qualified finite bounds')
    pin_paths = {str(Path(p['path']).resolve()) for p in d['pins']}
    require(str(Path(pilot['path']).resolve()) in pin_paths,
            'Shared-session pilot must be an immutable descriptor input')


def validate_descriptor(path):
    d = read(path)
    if d.get('schema') == 'reviewed-generic-screening-packet-v1':
        from npu_screen_generic import validate_descriptor as generic_descriptor
        return generic_descriptor(path)
    require(d.get('schema') == 'reviewed-npu-packet-v1', 'Unknown backend schema')
    require(d.get('qualification_kind') in (None, 'runner-executed',
                'external-executed-legacy-packet'), 'Unknown backend provenance')
    require(d.get('core_builds') == 0, 'This runner never authorizes Core builds')
    require(d.get('retry_count') == 0, 'Automatic retries forbidden')
    validate_worker_isolation(d)
    nodes = d.get('nodes')
    require(isinstance(nodes, list) and nodes and len(nodes) == len(set(nodes)),
            'Packet must contain distinct exact node IDs')
    require(all(isinstance(n, str) and '::' in n for n in nodes), 'Invalid node IDs')
    for key in ('framework', 'adapter', 'upstream_commit', 'core_sha256',
                'v2_lock_sha256', 'shared_admission_sha256'):
        require(isinstance(d.get(key), str) and d[key], f'Missing identity: {key}')
    require(isinstance(d.get('physical_device'), int), 'Device binding required')
    require(0 < d.get('max_seconds', 0) <= 86400, 'Finite packet timeout required')
    require(0 < d.get('max_core_imports', 0) <= len(nodes) + 2, 'Import budget required')
    for step in ('preflight', 'admission', 'execute', 'verify'):
        command = d.get(step)
        require(isinstance(command, list) and command and
                all(isinstance(x, str) and x for x in command), f'Invalid {step} argv')
        require(Path(command[0]).is_absolute() and os.access(command[0], os.X_OK),
                f'{step} executable missing or not executable')
    for key in ('cwd', 'result_file'):
        require(Path(d[key]).is_absolute(), f'{key} must be absolute')
    env = d.get('environment', {})
    require(env.get('JITTOR_NO_BUILD') == '1', 'JITTOR_NO_BUILD=1 required')
    require(all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()),
            'Invalid environment')
    require(not ({'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'LD_PRELOAD',
                  'PYTHONPATH', 'PYTHONHOME'} & set(env)), 'Unreviewed runtime/environment override')
    for key in ('ASCEND_VISIBLE_DEVICES', 'ASCEND_RT_VISIBLE_DEVICES'):
        require(key not in env or env[key] == str(d['physical_device']),
                'Physical device and runtime mask disagree')
    pinned(d['pins'])
    # The packet's source, executable scripts, verifier, Core and stamp must all
    # be pinned. A descriptor is reviewed as a whole, never created from a TSV.
    pin_paths = {str(Path(p['path']).resolve()) for p in d['pins']}
    for step in ('preflight', 'admission', 'execute', 'verify'):
        argv = d[step]
        require(not ({'-c', '-m'} & set(argv[1:])), 'Inline/module command execution is not qualified')
        require(str(Path(argv[0]).resolve()) in pin_paths, f'Unpinned {step} executable')
        for arg in argv[1:]:
            candidate = Path(arg)
            if candidate.is_absolute() and candidate.is_file() and candidate.resolve() != Path(path).resolve():
                require(str(candidate.resolve()) in pin_paths, f'Unpinned {step} file argument: {arg}')
    for key in ('core_file', 'core_stamp', 'verifier_file'):
        require(str(Path(d[key]).resolve()) in pin_paths, f'Unpinned {key}')
    require(digest(d['core_file']) == d['core_sha256'], 'Core identity mismatch')
    return d


def validate_authorization(path, descriptor_path, d):
    a = read(path)
    require(a.get('schema') == 'finite-npu-screening-phase-v1', 'Unknown phase schema')
    require(a.get('user_authority_evidence') and a.get('backend_grant_enforced') is True,
            'Direct user authority and original backend grant enforcement required')
    require(a.get('core_builds') == 0, 'Phase must forbid Core builds')
    require(a['not_before_unix'] <= time.time() < a['expires_unix'], 'Phase expired/not valid')
    require(d['physical_device'] in a['physical_devices'], 'Device outside phase')
    require(digest(descriptor_path) in a['descriptor_sha256'], 'Unapproved packet descriptor')
    require(d['max_core_imports'] <= a['max_core_imports'], 'Import budget exceeded')
    require(d['max_seconds'] <= a['max_seconds'], 'Packet exceeds phase time budget')
    require(a['max_packets'] > 0 and a['max_nodes'] > 0, 'Finite phase budget required')
    pinned(a['authority_pins'])
    return a


def validate_result(path, d, started_ns, process_exit):
    """Consume a *pinned verifier's* receipt, with raw per-node evidence pins.

    A complete verifier receipt is necessary but not sufficient: exact node and
    candidate/Core/device identities and all independently named gates match.
    Noncomputational official tests cannot acquire PASS using extra calculations.
    """
    r = read(path)
    require(Path(path).stat().st_mtime_ns >= started_ns, 'Stale verifier receipt')
    require(r.get('schema') == 'qualified-npu-packet-result-v1', 'Unknown result schema')
    for key in ('framework', 'adapter', 'upstream_commit', 'core_sha256',
                'physical_device', 'v2_lock_sha256'):
        require(r.get(key) == d[key], f'Result identity mismatch: {key}')
    require(r.get('core_builds') == 0, 'Unauthorized Core build')
    require(0 < r.get('core_imports', 0) <= d['max_core_imports'], 'Invalid Core imports')
    rows = r.get('nodes', [])
    require(len(rows) == len(d['nodes']) and
            {n['node_id'] for n in rows} == set(d['nodes']), 'Missing/duplicate result nodes')
    accepted = {}
    gates = ('original_assertions', 'exact_acl_callsite', 'zero_fallback',
             'device_residency', 'source_identity', 'isolation', 'natural_exit',
             'cache_integrity')
    for n in rows:
        status = n.get('status')
        require(status in ('PASS', 'FAIL', 'BLOCKED', 'TIMEOUT', 'SKIP', 'UNKNOWN', 'NOT_RUN'),
                'Unknown node status')
        pinned(n.get('evidence', []))
        if status == 'PASS':
            require(process_exit in (0, 1) and r.get('controller_natural_exit') is True,
                    'Abnormal controller cannot auto-award PASS')
            require(n.get('official_function_entered') is True, 'Function never entered')
            require(n.get('extra_compute_used_for_acceptance') is False, 'Extra compute forbidden')
            require(all(n.get('checks', {}).get(g) is True for g in gates),
                    'Incomplete strict NPU acceptance')
        accepted[n['node_id']] = status
    require(r.get('safe_to_continue') is True, 'Unsafe device/process/cache terminal state')
    return accepted, r


def command(argv, d, folder, name, timeout):
    """The existing backend owns process trees, deadline and safe device cleanup.

    Outer timeout is recorded as unresolved; no PID is blindly killed and no next
    packet is launched until the original controller's terminal state is proven.
    """
    env = dict(os.environ, **d['environment'])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    start = time.monotonic()
    with (folder / (name + '.stdout')).open('wb') as out, (folder / (name + '.stderr')).open('wb') as err:
        p = subprocess.Popen(argv, cwd=d['cwd'], env=env, stdout=out, stderr=err)
        write(folder / (name + '.process.json'), {'pid': p.pid, 'argv': argv,
              'started_ns': time.time_ns(), 'controller_owns_safe_cleanup': True})
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            write(folder / (name + '.timeout.json'), {'pid': p.pid, 'status': 'UNRESOLVED_CONTROLLER',
                  'note': 'No retry or next device packet; recover requires terminal proof'})
            raise UnresolvedController(f'{name} outer deadline: controller {p.pid} not proven terminal')
    value = {'argv': argv, 'exit_code': rc, 'elapsed_seconds': time.monotonic() - start}
    write(folder / (name + '.exit.json'), value)
    return value


@contextlib.contextmanager
def scheduler_lock(state):
    # This only prevents duplicate schedulers. Original V2 hardware lock remains
    # mandatory inside every backend; this file never substitutes for that lock.
    with (state / 'scheduler.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError('Another scheduler owns this state') from error
        yield


def screening_observations(store):
    """Read the stored exclusion snapshot; no claim of full target attribution."""
    latest={}
    assertion_failures={}
    for history in store.db.execute('SELECT * FROM screening_history ORDER BY imported,observation_id'):
        saved=json.loads(history['record']);row=saved['row']
        record=json.loads(row['record'])if row['record']is not None else{}
        failed=[r for r in record.get('reports',[])if r.get('outcome')=='failed']
        first=failed[0]if failed else{}
        exception=first.get('exception')or{}
        latest[history['node_id']]=dict(node_id=history['node_id'],
            status=row['status'],timing_seconds=record.get('seconds','UNKNOWN'),
            failure_class='SCREENING_ASSERTION_NEEDS_REVIEW'if row['status']=='SCREENING_ASSERTION_FAIL'else row['status'],
            first_error=exception.get('message')or first.get('detail')or record.get('error')or'',
            exception_type=exception.get('type_name','UNKNOWN'),
            observation_id=history['observation_id'],source_config=saved['config'],
            receipt_path=history['receipt_path'],receipt_sha256=history['receipt_sha256'],
            formal_pass=False)
        if row['status']=='SCREENING_ASSERTION_FAIL' and record.get('status')=='SCREENING_ASSERTION_FAIL':
            assertion_failures[history['node_id']]=latest[history['node_id']]
    for current in store.db.execute("SELECT node_id FROM nodes WHERE status='SCREENING_FAIL'"):
        node=current['node_id']
        if node in assertion_failures:
            most_recent=latest[node]
            latest[node]=dict(assertion_failures[node],latest_attempt=dict(
                observation_id=most_recent['observation_id'],status=most_recent['status'],
                source_config=most_recent['source_config']))
    return latest


def failure_clusters(failures):
    """Review candidates only: normalization never changes original evidence."""
    groups={}
    for row in failures:
        if row.get('root_cause') in (None,'','UNKNOWN'):
            continue  # Unexecuted inventory blockers are not observed product failures.
        message=str(row.get('root_cause','UNKNOWN')).split('\n',1)[0]
        message=re.sub(r'0x[0-9a-fA-F]+','<address>',message)
        message=re.sub(r'\b[0-9]+\b','<number>',message)
        key=(row.get('module','UNKNOWN'),row.get('failure_class','UNKNOWN'),
             row.get('exception_type','UNKNOWN'),message)
        groups.setdefault(key,[]).append(row)
    return [dict(module=k[0],failure_class=k[1],exception_type=k[2],
                 normalized_message=k[3],affected_nodes=len(v),nodes=v,
                 root_cause_confirmed=False,automatic_product_patch=False)
            for k,v in sorted(groups.items(),key=lambda item:(-len(item[1]),item[0]))]


def report(store, state):
    """Versioned queue reports, separate from immutable historical ledgers."""
    destination = state / 'reports' / str(time.time_ns())
    destination.mkdir(parents=True)
    modules = {}
    failures = []
    latest_observations = {}
    attempts = [dict(r) for r in store.db.execute('SELECT * FROM attempts ORDER BY started')]
    for attempt in attempts:
        evidence = attempt.get('evidence')
        if evidence:
            evidence = json.loads(evidence)
        if isinstance(evidence, str) and Path(evidence).is_file():
            receipt = read(evidence)
            if receipt.get('schema') == 'qualified-npu-packet-result-v1':
                for observation in receipt['nodes']:
                    latest_observations[observation['node_id']] = observation
    for external in store.db.execute('SELECT * FROM external_observations ORDER BY recorded'):
        require(digest(external['receipt_path'])==external['receipt_sha256'],
                'external report evidence changed')
        for observation in read(external['receipt_path'])['nodes']:
            latest_observations[observation['node_id']]=observation
    screening=screening_observations(store)
    for node,observation in screening.items():
        current=store.db.execute('SELECT status FROM nodes WHERE node_id=?',(node,)).fetchone()
        if current and current['status'].startswith('SCREENING_'):
            latest_observations[node]=observation
    with (destination / 'nodes.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['node_id', 'function_id', 'module', 'status', 'estimated_seconds', 'memory_mib',
                         'actual_timing_seconds', 'actual_failure_class', 'actual_first_error'])
        for row in store.db.execute('SELECT * FROM nodes ORDER BY node_id'):
            metadata = json.loads(row['metadata'])
            module = metadata.get('module', 'UNKNOWN')
            counts = modules.setdefault(module, {})
            counts[row['status']] = counts.get(row['status'], 0) + 1
            observation = latest_observations.get(row['node_id'], {})
            writer.writerow([row['node_id'], row['function_id'], module, row['status'],
                             row['estimated_seconds'], row['memory_mib'],
                             json.dumps(observation.get('timing_seconds', 'UNKNOWN')),
                             observation.get('failure_class', 'UNKNOWN'),
                             observation.get('first_error', '')])
            if row['status'] in ('FAIL', 'FORMAL_FAIL', 'EXTERNAL_FAIL', 'SCREENING_FAIL', 'BLOCKED', 'TIMEOUT', 'UNKNOWN') or (row['status']=='SCREENING_ATTEMPTED' and observation.get('status')!='SCREENING_ASSERTIONS_PASS_ACL_WINDOW'):
                failures.append({'node_id': row['node_id'], 'status': row['status'], 'module':module,
                                 'observation_id':observation.get('observation_id'),
                                 'exception_type':observation.get('exception_type','UNKNOWN'),
                                 'source_config':observation.get('source_config'),
                                 'latest_screening_attempt':observation.get('latest_attempt'),
                                 'known_readiness': metadata.get('current_readiness'),
                                 'root_cause': observation.get('first_error', 'UNKNOWN'),
                                 'failure_class': observation.get('failure_class', 'UNKNOWN'),
                                 'applicability_reason': metadata.get('applicability_reason', 'UNKNOWN')})
    write(destination / 'summary.json', store.summary())
    write(destination / 'module-coverage.json', modules)
    write(destination / 'attempts.json', attempts)
    write(destination / 'external-qualifications.json', [dict(r) for r in store.db.execute('SELECT * FROM external_observations ORDER BY recorded')])
    write(destination / 'failure-review-queue.json', failures)
    write(destination / 'failure-clusters.json',failure_clusters(failures))
    write(destination / 'screening-observations.json',screening)
    write(destination / 'screening-history.json',[dict(r)for r in store.db.execute('SELECT * FROM screening_history ORDER BY imported,observation_id')])
    write(destination / 'family-plan.json',store.family_plan(300,50))
    write(destination / 'next-candidates.json', store.candidates(100))
    write(state / 'LATEST_REPORT.json', {'path': str(destination),
          'formal_source_history_preserved': True,
          'unknown_denominators_not_inferred': True,
          'background_service_running': False})
    return str(destination)


def run(store, state, phase_path):
    """Record why the one foreground scheduler invocation actually terminates."""
    started = time.monotonic()
    before = store.summary()
    observation = dict(schema='finite-screening-run-lifecycle-v1',
                       pid=os.getpid(), uid=os.getuid(), started_ns=time.time_ns(),
                       phase_path=str(Path(phase_path).resolve()),
                       phase_sha256=digest(phase_path), status='RUNNING',
                       background_service=False)
    write(state/'RUN_STATUS.json', observation)
    try:
        reason = run_loop(store, state, phase_path)
        observation.update(status='STOPPED', stop_reason=reason)
        return reason
    except BaseException as error:
        observation.update(status='FAILED_CLOSED', error_type=type(error).__name__,
                           error=str(error), stop_reason='EXPLICIT_GUARD_OR_BUDGET_REJECTION')
        raise
    finally:
        after = store.summary()
        observation.update(finished_ns=time.time_ns(),
                           elapsed_seconds=time.monotonic()-started,
                           new_runner_attempts=after['attempts']-before['attempts'],
                           summary=after,
                           process_exit_pending_at_receipt=True)
        write(state/'RUN_STATUS.json', observation)


def prepared_cache_arguments(store, d, phase_sha):
    """Carry only the preceding completed, strictly qualified phase snapshot.

    The controller independently replays this bridge chain and compares every
    current cache byte again under V2; this function never reseals live files.
    """
    contract = d.get('phase_cache_contract')
    if contract is None:
        return []
    policy_pin = contract['policy']
    pinned([policy_pin])
    policy = read(policy_pin['path'])
    require(policy.get('schema') == 'single-pytest-phase-cache-policy-v1'
            and policy['phase_id'] == contract['phase_id'], 'Phase cache policy differs')
    frozen = {p['path']: p['sha256'] for p in d['pins']}
    require(frozen.get(policy_pin['path']) == policy_pin['sha256'], 'Unpinned phase cache policy')
    slots = policy['packets']
    positions = [i for i,p in enumerate(slots) if p['packet_id'] == d['packet_id']]
    require(len(positions) == 1, 'Packet absent/duplicated in phase cache sequence')
    index = positions[0]
    item = slots[index]
    require(item['nodes'] == d['nodes'] and item['packet_root'] == d['packet_root'],
            'Phase cache packet scope differs')
    require(item['predecessor_packet_id'] == contract['expected_predecessor_packet_id'],
            'Phase cache predecessor differs')
    if index == 0:
        require(item['predecessor_packet_id'] is None, 'First cache slot has predecessor')
        return []
    predecessor = slots[index-1]
    require(item['predecessor_packet_id'] == predecessor['packet_id'], 'Nonsequential cache dependency')
    attempts = store.db.execute(
        "SELECT * FROM attempts WHERE packet_id=? AND budget_id=? AND ended IS NOT NULL",
        (predecessor['packet_id'], phase_sha)).fetchall()
    require(len(attempts) == 1 and attempts[0]['status'] in ('PASS','FAIL','BLOCKED'),
            'No unique completed predecessor in this exact phase')
    receipt_path = Path(json.loads(attempts[0]['evidence']))
    receipt = read(receipt_path)
    require(receipt.get('safe_to_continue') is True and receipt.get('controller_natural_exit') is True
            and receipt.get('packet_root') == predecessor['packet_root'], 'Unsafe predecessor receipt')
    bridge_path = Path(predecessor['packet_root'])/'execution/PHASE_CACHE_BRIDGE.json'
    bridge = read(bridge_path)
    require(bridge.get('schema') == 'single-pytest-phase-cache-bridge-v1'
            and bridge['phase_id'] == policy['phase_id']
            and bridge['policy_sha256'] == policy_pin['sha256']
            and bridge['predecessor_packet_id'] == predecessor['packet_id']
            and bridge['producer'] == policy['strict_verifier'], 'Foreign phase cache bridge')
    pinned([bridge['qualification']])
    require(digest(receipt_path) == bridge['qualification']['sha256'],
            'Bridge differs from scheduler accepted predecessor')
    return ['--prepared-cache-bridge', str(bridge_path),
            '--prepared-cache-bridge-sha', digest(bridge_path)]


def run_loop(store, state, phase_path):
    phase = read(phase_path)
    phase_sha = digest(phase_path)
    store.configure_budget(phase_sha, phase['max_packets'], phase['max_seconds'], phase['max_nodes'])
    with scheduler_lock(state):
        require(not (state / 'UNRESOLVED_CONTROLLER.json').exists(),
                'Prior controller has no strict terminal proof; no new device packet')
        while True:
            packet = store.next_packet()
            ordered = phase.get('ordered_packet_ids')
            if packet is not None and ordered is not None:
                require(isinstance(ordered,list) and len(ordered)==len(set(ordered))
                        and len(ordered)<=phase['max_packets'], 'Invalid frozen phase order')
                # A cache transport dependency is a real dependency, not a
                # priority heuristic. No later cache slot may overtake it.
                pending = []
                for packet_id in ordered:
                    row = store.db.execute('SELECT * FROM packets WHERE packet_id=?',(packet_id,)).fetchone()
                    require(row is not None,'Frozen phase packet is not registered')
                    if row['status']=='QUEUED':
                        pending.append(store._packet(row))
                    else:
                        require(row['status'] in ('PASS','FAIL','BLOCKED','TIMEOUT','SKIP','SCREENING_COMPLETED','SCREENING_FAIL'),
                                'Phase predecessor unresolved')
                packet = pending[0] if pending else None
            if packet is None:
                summary = store.summary()
                if summary['stopped']:
                    return 'PERSISTED_STOP_FLAG'
                if summary['unresolved_attempts']:
                    return 'UNRESOLVED_PRIOR_CONTROLLER'
                # Inventory NOT_RUN is not a reviewed executable packet. Do not
                # report completed screening merely because none is registered.
                return 'NO_REGISTERED_EXECUTABLE_PACKET'
            path = packet['descriptor']
            if isinstance(path, dict):
                path = path['path']
            d = validate_descriptor(path)
            require(d.get('qualification_kind') in (None, 'runner-executed', 'runner-screening-generic-v1'),
                    'External or unknown observations cannot execute in the runner')
            require(digest(path) == packet['descriptor_sha'], 'Registered descriptor changed')
            a = validate_authorization(phase_path, path, d)
            generic = d.get('qualification_kind') == 'runner-screening-generic-v1'
            if generic:
                from npu_screen_generic import validate_descriptor as generic_descriptor
                generic_descriptor(path,current_grant=True)
                require(a.get('formal_ledger') is None, 'SCREENING phase cannot publish formal ledger')
                require(not d.get('phase_cache_transport'), 'Generic cache transport stays in original controller')
            cache_arguments = [] if generic else prepared_cache_arguments(store, d, phase_sha)
            # Import reservations are conservative, not inferred from exit code.
            used = read(state / 'import-budget.json') if (state / 'import-budget.json').exists() else {}
            count = used.get(phase_sha, 0) + d['max_core_imports']
            require(count <= a['max_core_imports'], 'Phase Core import budget exhausted')
            owner = f'{os.getuid()}:{os.getpid()}:{time.time_ns()}'
            attempt = store.start_packet(packet['packet_id'], owner, phase_sha, d['max_seconds'])
            folder = state / 'attempts' / str(attempt['attempt_id'])
            folder.mkdir(parents=True, exist_ok=False)
            started_ns = time.time_ns()
            used[phase_sha] = count
            write(state / 'import-budget.json', used)
            store.checkpoint(attempt['attempt_id'], owner, {'folder': str(folder), 'pid': os.getpid(),
                'descriptor_sha256': digest(path), 'phase_sha256': phase_sha})
            attempt_closed = False
            try:
                # No admission result is carried across resume or packet boundaries.
                for step in (('preflight',) if generic else ('preflight', 'admission')):
                    if command(d[step] + (cache_arguments if step == 'preflight' else []), d, folder, step, min(180, d['max_seconds']))['exit_code'] != 0:
                        raise HostRejection(f'{step} rejected packet before device execution')
                pinned(d['pins'])
                validate_authorization(phase_path, path, d)
                if generic:
                    from npu_screen_generic import claim_execution_group
                    write(folder/'generic-execution-group-claim.json',claim_execution_group(d,digest(path)))
                execution = command(d['execute'] + cache_arguments, d, folder, 'execute', d['max_seconds'])
                if generic:
                    from npu_screen_generic import receive
                    receipt=receive(d,started_ns,execution['exit_code'])
                    write(folder/'accepted.json',receipt)
                    store.finish_screening_packet(attempt['attempt_id'],owner,str(folder/'accepted.json'),receipt)
                    attempt_closed=True
                else:
                    verification = command(d['verify'], d, folder, 'verify', 180)
                    require(verification['exit_code'] == 0, 'Strict verifier failed')
                    results, receipt = validate_result(d['result_file'], d, started_ns, execution['exit_code'])
                    write(folder / 'accepted.json', receipt)
                    overall = ('PASS' if all(s == 'PASS' for s in results.values()) else
                               'FAIL' if any(s == 'FAIL' for s in results.values()) else 'BLOCKED')
                    store.finish_packet(attempt['attempt_id'], owner, overall, results,
                                        evidence=str(folder / 'accepted.json'))
                    attempt_closed = True
                if a.get('formal_ledger') is not None:
                    # Publishing never launches or retries a test. The receiver
                    # independently checks phase, exact descriptor, raw pins,
                    # original sources and all device gates before atomically
                    # preserving the old ledger and promoting eligible rows.
                    from npu_screen_ledger import publish
                    publication_descriptor = dict(
                        d, descriptor_path=str(Path(path).resolve()),
                        publication_phase=dict(path=str(Path(phase_path).resolve()),
                                               sha256=phase_sha))
                    publication = publish(str(folder/'accepted.json'),
                                          publication_descriptor,
                                          a['formal_ledger']['path'])
                    write(folder/'formal-publication.json', publication)
                write(state / 'latest-summary.json', store.summary())
                report(store, state)
            except BaseException as error:
                write(folder / 'STOP.json', {'error': repr(error), 'scope': 'PACKET',
                      'status': 'UNKNOWN', 'automatic_retry': False})
                if generic:
                    # Cache/closeout failure must not hide original assertions.
                    # This sidecar is diagnostic only; all acceptance and stop
                    # behavior below remains fail-closed.
                    from npu_screen_unaccepted import preserve
                    try:
                        preserve(d, started_ns, repr(error),
                                 folder / 'UNACCEPTED_RAW_OBSERVATIONS.json')
                    except Exception as diagnostic_error:
                        write(folder / 'RAW_OBSERVATION_EXPORT_ERROR.json',
                              {'error': repr(diagnostic_error), 'formal_pass': False})
                if not attempt_closed:
                    rejected_status = 'BLOCKED' if isinstance(error, HostRejection) else 'UNKNOWN'
                    store.finish_packet(attempt['attempt_id'], owner, rejected_status,
                                        {n: rejected_status for n in d['nodes']}, evidence=str(folder / 'STOP.json'))
                if isinstance(error, UnresolvedController) or isinstance(error, (KeyboardInterrupt, SystemExit)):
                    write(state / 'UNRESOLVED_CONTROLLER.json', {'attempt_id': attempt['attempt_id'],
                          'folder': str(folder), 'error': repr(error), 'automatic_clear': False})
                store.request_stop(reason='Packet requires independently verified terminal/safety review')
                report(store, state)
                # A rejected Host/admission packet does not initialize the NPU.
                # Unresolved controller/unsafe receipt halts this device run.
                raise


def import_external(store, descriptor_path, receipt_path):
    """Requalify real external raw evidence; never launch or invent an attempt."""
    d=validate_descriptor(descriptor_path)
    require(d.get('qualification_kind')=='external-executed-legacy-packet','external descriptor required')
    verifier=Path(d['verifier_file']).resolve()
    require(verifier==Path(__file__).with_name('npu_screen_projector.py').resolve(),'only reviewed Host-only projector verifier may import external results')
    import importlib.util
    spec=importlib.util.spec_from_file_location('strict_external_projector',verifier)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    recomputed=module.verify(descriptor_path)
    require(recomputed==read(receipt_path),'external receipt differs from actual strict reassessment')
    raw=read(d['external_acceptance']['path'])
    actual_exit=read(raw['device_exit']['path'])['exit_code']
    validate_result(receipt_path,d,0,actual_exit)
    return store.import_external(descriptor_path,receipt_path)


def import_single_pytest(store, descriptor_path, receipt_path, root_sha):
    """Import closed, independently Root-accepted mixed node evidence only."""
    from npu_screen_single_pytest import verify
    d=read(descriptor_path)
    require(d.get('qualification_kind')=='external-executed-single-pytest',
            'single-pytest external descriptor required')
    recomputed=verify(descriptor_path,root_sha)
    require(recomputed==read(receipt_path),'receipt differs from original batch reassessment')
    validate_result(receipt_path,d,0,1)
    return store.import_external(descriptor_path,receipt_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state', required=True, type=Path)
    sub = p.add_subparsers(dest='action', required=True)
    imp = sub.add_parser('import')
    imp.add_argument('--inventory', required=True)
    imp.add_argument('--ledger', required=True)
    reg = sub.add_parser('register')
    reg.add_argument('--descriptor', required=True)
    ext = sub.add_parser('import-external')
    ext.add_argument('--descriptor', required=True)
    ext.add_argument('--receipt', required=True)
    single = sub.add_parser('import-single-pytest')
    single.add_argument('--descriptor', required=True)
    single.add_argument('--receipt', required=True)
    single.add_argument('--root-acceptance-sha', required=True)
    history=sub.add_parser('import-screening-history')
    history.add_argument('--manifest',required=True,type=Path)
    history.add_argument('--sha256',required=True)
    retest=sub.add_parser('revalidate')
    retest.add_argument('--node',required=True)
    retest.add_argument('--evidence',required=True,type=Path)
    retest.add_argument('--sha256',required=True)
    families=sub.add_parser('family-plan')
    families.add_argument('--limit',type=int,default=300)
    families.add_argument('--batch-size',type=int,default=50)
    sub.add_parser('plan').add_argument('--limit', type=int, default=100)
    sub.add_parser('status')
    sub.add_parser('report')
    sub.add_parser('stop').add_argument('--reason', default='operator stop')
    sub.add_parser('resume')
    sub.add_parser('recover').add_argument('--reason', required=True)
    sub.add_parser('run').add_argument('--phase', required=True)
    args = p.parse_args(argv)
    args.state.mkdir(parents=True, exist_ok=True)
    store = Store(args.state / 'queue.sqlite3')
    if args.action == 'import':
        result = store.import_inventory(args.inventory, args.ledger)
    elif args.action == 'register':
        d = validate_descriptor(args.descriptor)
        if d.get('qualification_kind')=='runner-screening-generic-v1':
            from npu_screen_generic import validate_descriptor as generic_descriptor
            generic_descriptor(args.descriptor,current_grant=True)
            result=store.register_screening_packet(d,args.descriptor,digest(args.descriptor))
        else:
            require(d.get('qualification_kind') in (None, 'runner-executed'),
                    'Use an external import; never register an already executed packet')
            result = store.register_packet(d['packet_id'], d['nodes'],
                                           {'path': str(Path(args.descriptor).resolve())}, digest(args.descriptor))
    elif args.action == 'import-external':
        with scheduler_lock(args.state):
            result = import_external(store, args.descriptor, args.receipt)
        report(store, args.state)
    elif args.action == 'import-single-pytest':
        with scheduler_lock(args.state):
            result=import_single_pytest(store,args.descriptor,args.receipt,args.root_acceptance_sha)
        report(store,args.state)
    elif args.action == 'import-screening-history':
        with scheduler_lock(args.state):
            result=store.import_screening_history(args.manifest,args.sha256)
        if result['observations_added']:
            report(store,args.state)
    elif args.action == 'revalidate':
        with scheduler_lock(args.state):
            result=store.review_revalidation(args.node,args.evidence,args.sha256)
    elif args.action == 'family-plan':
        result=store.family_plan(args.limit,args.batch_size)
    elif args.action == 'plan':
        result = store.candidates(args.limit)
    elif args.action == 'status':
        result = store.summary()
    elif args.action == 'report':
        result = {'report': report(store, args.state)}
    elif args.action == 'stop':
        result = store.request_stop(args.reason)
    elif args.action == 'resume':
        require(not (args.state / 'UNRESOLVED_CONTROLLER.json').exists(),
                'Unresolved controller cannot be resumed without terminal proof')
        result = store.resume()
    elif args.action == 'recover':
        with scheduler_lock(args.state):
            result = store.recover(reason=args.reason)
            store.request_stop(reason='Recovered UNKNOWN; original backend terminal proof required')
    else:
        run(store, args.state, args.phase)
        result = store.summary()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, sqlite3.Error) as error:
        print(json.dumps({'status': 'BLOCKED', 'error': str(error)}), file=sys.stderr)
        sys.exit(2)

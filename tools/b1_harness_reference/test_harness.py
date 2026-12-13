#!/usr/bin/env python3
"""Persistent official-test scheduler. Raw backend receipts remain authoritative.

This controller never edits upstream tests, framework pins or Support records.
Each configured identity gets a separate queue; historical results stay historical.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
import uuid


STATES = ('PENDING', 'RESERVED', 'RUNNING', 'RAW_PASS', 'STRICT_PASS',
          'FAIL', 'BLOCKED', 'INTERRUPTED')


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    os.replace(str(tmp), str(p))


def proc_identity(pid):
    """PID reuse and PID namespaces must not be mistaken for ownership."""
    try:
        s = Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'birth_ticks': s[19],
                'pid_namespace': os.readlink('/proc/self/ns/pid'),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, IndexError):
        return None


def priority(row, review):
    """Importance plus declared workload and observed per-node cost.

    Unknown duration is not replaced with batch wall time. Explicit file/function
    resource reviews decide execution eligibility independently of this ranking.
    """
    if 'priority' in review:
        return int(review['priority'])
    if row.get('workload_type','').startswith('REAL_MODEL'):
        return 3
    core=row.get('primary_category') in ('01','02','03','07','08','10','17')
    seconds=review.get('observed_node_call_seconds')
    if seconds is not None and float(seconds)>30:
        return 3 if core else 4
    if core:
        return 0 if seconds is not None and float(seconds)<=1 else 1
    return 2 if row.get('workload_type')=='TENSOR_OR_UNIT_ONLY' else 4


def _expansion_epoch_eligible(state, started, ended, activation_epoch, max_seconds):
    """Only post-activation, timely terminal batches can advance the size ladder."""
    if activation_epoch is None or state not in ('STRICT_PASS', 'COMPLETED_MIXED'):
        return False
    if started is None or ended is None or float(started) < float(activation_epoch):
        return False
    return 0 <= float(ended) - float(started) <= float(max_seconds)


def _call_failures_are_safe(receipt):
    """Accept ordinary completed pytest call failures, excluding unsafe CUDA/process faults."""
    failures = [r.get('nodeid') for r in receipt.get('pytest', {}).get('per_node', [])
                if r.get('call') == 'failed']
    if not failures:
        return True
    try:
        evidence_path = Path(receipt['raw']['evidence_path'])
        evidence = json.loads(evidence_path.read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return False
    by_node = {}
    for report in evidence.get('reports', []):
        if report.get('when') == 'call' and report.get('outcome') == 'failed':
            by_node[report.get('nodeid')] = report.get('detail')
    unsafe_markers = (
        'device-side assert', 'illegal memory access', 'cuda error:',
        'out of memory', 'out-of-memory', 'segmentation fault', 'sigsegv',
        'keyboardinterrupt', 'systemexit', 'fatal python error', 'core dumped',
        'context is destroyed', 'context is poisoned', 'launch timeout',
    )
    for node in failures:
        detail = by_node.get(node)
        if not isinstance(detail, str):
            return False
        lowered = detail.lower()
        if any(marker in lowered for marker in unsafe_markers):
            return False
    return True


def _expansion_receipt_safe(receipt, role, plan, identity):
    """A completed role can inform throughput only with full execution gates."""
    if not isinstance(receipt, dict) or receipt.get('role') != role:
        return False, False
    if receipt.get('status') != 'COMPLETE' or receipt.get('source_identity') != identity:
        return False, False
    if receipt.get('source_identity_pass') is not True or receipt.get('core_identity_pass') is not True:
        return False, False
    if receipt.get('owner_exit_code') not in (0, 1) or receipt.get('owner_exit_code') != receipt.get('pytest', {}).get('process_exit_code'):
        return False, False
    if receipt.get('fallback_count') != 0:
        return False, False
    resource = receipt.get('resource', {})
    if (resource.get('continuation_allowed') is not True or
            resource.get('gate_reasons') != [] or
            resource.get('cleanup_pass') is not True or
            resource.get('resource_evidence_status') != 'COMPLETE' or
            resource.get('resource_capture_error')):
        return False, False
    pytest = receipt.get('pytest', {})
    planned = plan.get('ordered_node_ids', [])
    if (pytest.get('runner_phase') != 'complete' or
            pytest.get('process_exit_code') not in (0, 1) or
            pytest.get('collection_errors') or
            receipt.get('planned_node_ids') != planned or
            receipt.get('collected_node_ids') != planned or
            pytest.get('collected_node_ids') != planned):
        return False, False
    results = pytest.get('per_node', [])
    if len(results) != len(planned) or [x.get('nodeid') for x in results] != planned:
        return False, False
    failed_call = False
    for result in results:
        if (result.get('setup') != 'passed' or result.get('teardown') != 'passed' or
                result.get('call') not in ('passed', 'failed') or result.get('wasxfail')):
            return False, False
        failed_call |= result.get('call') == 'failed'
    rc = receipt.get('owner_exit_code')
    if (rc == 0 and failed_call) or (rc == 1 and (not failed_call or receipt.get('ordinary_call_failures_safe') is not True)):
        return False, False
    return True, failed_call


def _expansion_batch_safe(state, native, jittor, plan, identity):
    """Keep mixed test failures distinct from strict PASS while permitting safe sizing."""
    n_ok, n_failed = _expansion_receipt_safe(native, 'native', plan, identity)
    j_ok, j_failed = _expansion_receipt_safe(jittor, 'jittor', plan, identity)
    if not (n_ok and j_ok):
        return False
    if state == 'STRICT_PASS':
        return not n_failed and not j_failed and native.get('owner_exit_code') == 0 and jittor.get('owner_exit_code') == 0
    return state == 'COMPLETED_MIXED' and (n_failed or j_failed)


class Harness:
    def __init__(self, config):
        self.cfg_path = Path(config).resolve()
        self.cfg = json.loads(self.cfg_path.read_text())
        self.root = Path(self.cfg['state_dir']).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = self.cfg['exact_source_identity']
        self.version = digest(self.identity)
        self.db = sqlite3.connect(str(self.root / 'scheduler.sqlite'), timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS tasks(
          task_key TEXT PRIMARY KEY, version TEXT NOT NULL, node TEXT NOT NULL,
          file TEXT NOT NULL, category TEXT, device TEXT NOT NULL,
          priority INTEGER NOT NULL, compatibility_key TEXT NOT NULL,
          state TEXT NOT NULL, reason TEXT, historical TEXT NOT NULL,
          attempts INTEGER NOT NULL DEFAULT 0, batch_id TEXT,
          UNIQUE(version,node,device));
        CREATE TABLE IF NOT EXISTS batches(
          batch_id TEXT PRIMARY KEY, version TEXT NOT NULL, state TEXT NOT NULL,
          plan_path TEXT NOT NULL, started REAL, ended REAL,
          native_receipt TEXT, jittor_receipt TEXT);
        CREATE TABLE IF NOT EXISTS events(
          seq INTEGER PRIMARY KEY AUTOINCREMENT, time REAL NOT NULL,
          kind TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS raw_results(
          batch_id TEXT NOT NULL, role TEXT NOT NULL, node TEXT NOT NULL,
          payload TEXT NOT NULL, PRIMARY KEY(batch_id,role,node));
        CREATE TABLE IF NOT EXISTS imports(
          source TEXT PRIMARY KEY, sha256 TEXT NOT NULL, imported REAL NOT NULL);
        ''')

    def event(self, kind, payload):
        self.db.execute('INSERT INTO events(time,kind,payload) VALUES(?,?,?)',
                        (time.time(), kind, canonical(payload)))

    def import_inventory(self):
        inventory = Path(self.cfg['inventory'])
        matrix_path = Path(self.cfg['historical_matrix'])
        with matrix_path.open() as f:
            matrix = {r['official_node_id']: r for r in csv.DictReader(f)}
        imported = 0
        with self.db, inventory.open() as f:
            for r in csv.DictReader(f):
                node = r['official_node_id']
                hist = matrix.get(node, {})
                # Explicit eligibility is a reviewed execution gate. Inventory
                # collection alone never authorizes a CUDA launch.
                review={}
                for rule in self.cfg.get('eligibility_rules',[]):
                    if node.startswith(rule['node_prefix']):
                        review.update(rule)
                review.update(self.cfg.get('eligibility', {}).get(node, {}))
                device = review.get('device', 'unknown')
                status = 'PENDING' if review.get('approved') is True else 'BLOCKED'
                reason = review.get('reason', 'EXECUTION_APPLICABILITY_NOT_REVIEWED')
                cat = r['primary_category']
                p = priority(r,review)
                if not 0 <= p <= 4:
                    raise ValueError('priority must be 0..4')
                # Proven history is not relabelled as current-version PASS.
                if hist.get('historical_strict_exit0_fallback0_PP') == 'True':
                    status, reason = 'BLOCKED', 'HISTORICAL_STRICT_PASS_AWAIT_VERSION_IMPACT_REVIEW'
                if review.get('rerun_required') is True:
                    status = 'PENDING' if review.get('approved') is True else 'BLOCKED'
                key = digest([self.version, node, device])
                compat = review.get('compatibility_key', r['file'])
                cur = self.db.execute('''INSERT OR IGNORE INTO tasks
                  (task_key,version,node,file,category,device,priority,
                   compatibility_key,state,reason,historical)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                  (key,self.version,node,r['file'],cat,device,p,compat,status,
                   reason,canonical({'inventory':r,'history':hist,'review':review})))
                imported += cur.rowcount
                if status=='PENDING' and review.get('approved') is True:
                    self.db.execute('''UPDATE tasks SET state='PENDING',reason=?,priority=?,
                      compatibility_key=? WHERE task_key=? AND attempts=0 AND state='BLOCKED'
                      AND reason='EXECUTION_APPLICABILITY_NOT_REVIEWED' ''',
                      (reason,p,compat,key))
            for p in (inventory, matrix_path):
                self.db.execute('INSERT OR REPLACE INTO imports VALUES(?,?,?)',
                                (str(p), file_sha(p), time.time()))
            self.event('inventory_import', {'new_tasks': imported, 'version': self.version})
        return imported

    def source_gate(self):
        worktree = Path(self.cfg['adapter_worktree'])
        head = subprocess.check_output(['git','-C',str(worktree),'rev-parse','HEAD'], text=True).strip()
        if head != self.identity['adapter_head']:
            raise RuntimeError('SOURCE_IDENTITY_CHANGED: no automatic cross-version inheritance')
        for p, h in self.identity.get('source_sha256_by_path', {}).items():
            source=Path(p)
            if not source.is_absolute():
                source=worktree/'upstream'/'vllm'/source
            if file_sha(source) != h:
                raise RuntimeError('SOURCE_BYTES_CHANGED: ' + p)
        if not self.cfg.get('backend_receipt_contract'):
            raise RuntimeError('BACKEND_RECEIPT_CONTRACT_NOT_VALIDATED')
        if self.cfg.get('execution_backend_sha256') and file_sha(self.cfg['execution_backend']) != self.cfg['execution_backend_sha256']:
            raise RuntimeError('EXECUTION_BACKEND_CHANGED_AFTER_REVIEW')

    def choose(self, reserve=False):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('''SELECT * FROM tasks WHERE version=? AND
              state IN ('RAW_PASS','PENDING') ORDER BY
              CASE state WHEN 'RAW_PASS' THEN 0 ELSE 1 END,priority,attempts,node LIMIT 1''',
              (self.version,)).fetchone()
            if not row:
                self.db.commit()
                return None
            # Compatible fixture/file/device. Before the opt-in epoch, preserve
            # the original strict-PASS-only sizing rule. After activation, count
            # only safe post-epoch STRICT_PASS or ordinary-call-failure batches;
            # this affects throughput sizing only, never node state or PASS.
            limit = int(self.cfg.get('initial_batch_size', 20))
            expansion_epoch = self.cfg.get('safe_batch_expansion_epoch')
            target_seconds = self.cfg.get('target_batch_seconds', 600)
            if expansion_epoch is None:
                completed = self.db.execute('''SELECT count(DISTINCT b.batch_id) FROM batches b
                  JOIN tasks t ON b.batch_id=t.batch_id WHERE b.version=? AND b.state='STRICT_PASS'
                  AND t.compatibility_key=? AND t.device=?
                  AND (b.ended-b.started)<=?''',
                  (self.version,row['compatibility_key'],row['device'],target_seconds)).fetchone()[0]
            else:
                candidates = self.db.execute('''SELECT DISTINCT b.batch_id,b.state,b.plan_path,
                  b.started,b.ended,b.native_receipt,b.jittor_receipt FROM batches b
                  JOIN tasks t ON b.batch_id=t.batch_id WHERE b.version=?
                  AND b.state IN ('STRICT_PASS','COMPLETED_MIXED')
                  AND t.compatibility_key=? AND t.device=?''',
                  (self.version,row['compatibility_key'],row['device'])).fetchall()
                completed = 0
                for batch in candidates:
                    if not _expansion_epoch_eligible(batch['state'],batch['started'],batch['ended'],
                                                     expansion_epoch,target_seconds):
                        continue
                    try:
                        plan_path = Path(batch['plan_path'])
                        plan = json.loads(plan_path.read_text())
                        if plan.get('batch_id') != batch['batch_id'] or plan.get('exact_source_identity') != self.identity:
                            continue
                        native = self.validate_receipt(batch['native_receipt'],plan,'native')
                        jittor = self.validate_receipt(batch['jittor_receipt'],plan,'jittor')
                        native['ordinary_call_failures_safe'] = _call_failures_are_safe(native)
                        jittor['ordinary_call_failures_safe'] = _call_failures_are_safe(jittor)
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                        continue
                    if _expansion_batch_safe(batch['state'],native,jittor,plan,self.identity):
                        completed += 1
            if completed:
                limit = min(int(self.cfg.get('max_batch_size', 200)), limit * (2 ** min(completed, 5)))
            ladder=self.cfg.get('batch_size_ladder')
            if ladder:
                limit=min(int(self.cfg.get('max_batch_size',1000)),
                          int(ladder[min(completed,len(ladder)-1)]))
            rows = self.db.execute('''SELECT * FROM tasks WHERE version=? AND state=?
              AND compatibility_key=? AND device=? AND priority=?
              ORDER BY attempts,node LIMIT ?''', (self.version,row['state'],
              row['compatibility_key'],row['device'],row['priority'],limit)).fetchall()
            batch_id = 'batch-' + uuid.uuid4().hex
            out = self.root / 'batches' / batch_id
            plan = {'schema':'b1-harness-plan-v1','batch_id':batch_id,
                    'exact_source_identity':self.identity,'backend_device':row['device'],
                    'ordered_node_ids':[r['node'] for r in rows], 'output_dir':str(out),
                    'resource_policy':self.cfg['resource_policy'],
                    'pass_only_revalidation':row['state']=='RAW_PASS',
                    'adapter_worktree':self.cfg['adapter_worktree'],
                    'backend_config':self.cfg.get('backend_config', {})}
            plan['reservation'] = {'task_keys':[r['task_key'] for r in rows],
                                   'version':self.version, 'controller':proc_identity(os.getpid())}
            plan['reservation_sha256'] = digest(plan['reservation'])
            if reserve:
                path = out / 'plan.json'
                write_json(path, plan)
                self.db.execute('INSERT INTO batches VALUES(?,?,?,?,?,?,?,?)',
                                (batch_id,self.version,'RESERVED',str(path),None,None,None,None))
                for r in rows:
                    cur = self.db.execute('''UPDATE tasks SET state='RESERVED',batch_id=?,
                       attempts=attempts+1 WHERE task_key=? AND state=?''',
                       (batch_id,r['task_key'],row['state']))
                    if cur.rowcount != 1:
                        raise RuntimeError('DUPLICATE_RESERVATION')
                self.event('reserved', {'batch_id':batch_id,'count':len(rows)})
            self.db.commit()
            return plan
        except BaseException:
            self.db.rollback()
            raise

    def control(self, action):
        write_json(self.root / 'control.json', {'action':action,'at':time.time()})

    def requested(self):
        p = self.root / 'control.json'
        return json.loads(p.read_text()).get('action') if p.exists() else None

    def recover(self):
        # Lock must be held by caller. Never take ownership of a live backend.
        for p in (self.root / 'batches').glob('*/process.json'):
            x = json.loads(p.read_text())
            if x.get('ended'):
                continue
            recorded = x['identity']
            if recorded.get('pid_namespace') != os.readlink('/proc/self/ns/pid'):
                raise RuntimeError('PROCESS_NAMESPACE_UNVERIFIABLE: ' + str(p))
            if recorded.get('boot_id') != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
                raise RuntimeError('PROCESS_BOOT_OR_HOST_UNVERIFIABLE: ' + str(p))
            if proc_identity(recorded['pid']) == recorded:
                raise RuntimeError('OWNED_BACKEND_STILL_ALIVE: observe existing batch; no duplicate launch')
        pending=[json.loads(Path(r['plan_path']).read_text()) for r in
                 self.db.execute("SELECT * FROM batches WHERE version=? AND state IN ('RUNNING','RESERVED','INTERRUPTED')",
                                 (self.version,))]
        with self.db:
            self.db.execute("UPDATE tasks SET state='INTERRUPTED',reason='CONTROLLER_INTERRUPTED' WHERE version=? AND state IN ('RUNNING','RESERVED')", (self.version,))
            self.db.execute("UPDATE batches SET state='INTERRUPTED' WHERE version=? AND state IN ('RUNNING','RESERVED')", (self.version,))
            self.event('recovery', {'version':self.version})
        return pending

    def validate_receipt(self, p, plan, role):
        x = json.loads(Path(p).read_text())
        if x['batch_id'] != plan['batch_id'] or x['role'] != role:
            raise RuntimeError('RECEIPT_IDENTITY_MISMATCH')
        if x['source_identity'] != self.identity:
            raise RuntimeError('RECEIPT_SOURCE_MISMATCH')
        if x['planned_node_ids'] != plan['ordered_node_ids']:
            raise RuntimeError('RECEIPT_NODE_ORDER_MISMATCH')
        results = x['pytest']['per_node']
        nodes = [r['nodeid'] for r in results]
        if len(nodes) != len(set(nodes)) or set(nodes) != set(plan['ordered_node_ids']):
            raise RuntimeError('RECEIPT_MISSING_OR_DUPLICATE_NODE')
        if any(r.get('call') in ('passed','failed') for r in results):
            for name in ('stdout','stderr','evidence'):
                raw=x['raw']
                path=Path(raw[name+'_path'])
                if not raw.get(name+'_sha256') or file_sha(path) != raw[name+'_sha256']:
                    raise RuntimeError('RAW_EVIDENCE_SHA_MISMATCH:'+name)
        # Keep source receipt verbatim; normalized fields only drive scheduling.
        x['node_results'] = results
        x['owner_exit_code'] = x['launch']['exit_code']
        if x['owner_exit_code'] != x['pytest']['process_exit_code']:
            raise RuntimeError('OWNER_PYTEST_EXIT_MISMATCH')
        x['fallback_count'] = x['fallback']['delta']
        x['resource_gate_pass'] = x['resource']['gate_pass']
        verified=x.get('verified_source_identity') or {}
        x['source_identity_pass'] = (x.get('status')=='COMPLETE' and
                x['pytest'].get('runner_phase')=='complete' and
                set(x.get('collected_node_ids',[]))==set(plan['ordered_node_ids']) and
                len(x.get('collected_node_ids',[]))==len(plan['ordered_node_ids']) and
                all(verified.get(k)==self.identity[k] for k in
                    ('adapter_head','framework_pin','upstream_commit')))
        core = x['core']
        x['core_identity_pass'] = (core['unchanged'] is True and
                                  bool(core['before_sha256']) and
                                  core['before_sha256'] == core['after_sha256'])
        x['cleanup_pass'] = x['resource']['cleanup_pass']
        return x

    @staticmethod
    def node_state(a, b, ra, rb):
        def passed(r):
            return (r.get('status','PASS')=='PASS' and not r.get('wasxfail') and
                    all(r.get(k) == 'passed' for k in ('setup','call','teardown')))
        if a is None or b is None:
            return 'INTERRUPTED', 'MISSING_ROLE_RECEIPT'
        if not passed(a) or not passed(b):
            if any(r.get('call') == 'failed' or r.get('setup') == 'failed' or
                   r.get('teardown') == 'failed' for r in (a,b)):
                return 'FAIL', 'RAW_PYTEST_FAILURE'
            return 'BLOCKED', 'SKIP_OR_NO_COMPLETED_CALL'
        # No inferred zero fallback or inherited resource/identity assertions.
        strict = all(r.get('owner_exit_code') == 0 and
                     r.get('fallback_count') == 0 and
                     r.get('resource_gate_pass') is True and
                     r.get('source_identity_pass') is True and
                     r.get('core_identity_pass') is True and
                     r.get('cleanup_pass') is True for r in (ra,rb))
        return ('STRICT_PASS','OWNER0_FALLBACK0_ALL_GATES') if strict else ('RAW_PASS','STRICT_OWNER_OR_GATE_NOT_MET')

    def execute(self, plan):
        bid = plan['batch_id']
        out = Path(plan['output_dir'])
        with self.db:
            self.db.execute("UPDATE batches SET state='RUNNING',started=? WHERE batch_id=?", (time.time(),bid))
            self.db.execute("UPDATE tasks SET state='RUNNING' WHERE batch_id=?", (bid,))
        receipts = {}
        resource_hold=False
        for role in ('native','jittor'):
            if self.requested() in ('stop','pause'):
                break  # Boundary-safe stop. Already-started pytest is not killed.
            p = out/role/'receipt.json'
            if p.exists():
                # Restart resumes the original batch identity. A completed role
                # is verified and reused, never rerun or registered twice.
                receipts[role]=self.validate_receipt(p,plan,role)
                if receipts[role].get('resource',{}).get('continuation_allowed') is False:
                    resource_hold=True
                    break
                if receipts[role].get('status')=='INFRA_ERROR' and receipts[role]['pytest'].get('runner_phase') in ('import','device_probe'):
                    resource_hold=True
                    self.event('runtime_startup_error_hold',{'batch_id':bid,'role':role,'receipt':str(p)})
                    break
                continue
            argv = [self.cfg.get('python',sys.executable),self.cfg['execution_backend'],
                    '--plan',str(out/'plan.json'),'--role',role]
            with (out/(role+'-controller.log')).open('ab') as log:
                child = subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                pi = {'identity':proc_identity(child.pid),'argv':argv,'started':time.time()}
                write_json(out/'process.json',pi)
                rc = child.wait()
                pi.update(ended=time.time(),returncode=rc)
                write_json(out/'process.json',pi)
            p = out/role/'receipt.json'
            if p.exists():
                receipts[role] = self.validate_receipt(p,plan,role)
                if receipts[role].get('resource',{}).get('continuation_allowed') is False:
                    resource_hold=True
                    break
                if receipts[role].get('status')=='INFRA_ERROR' and receipts[role]['pytest'].get('runner_phase') in ('import','device_probe'):
                    resource_hold=True
                    self.event('runtime_startup_error_hold',{'batch_id':bid,'role':role,'receipt':str(p)})
                    break
            else:
                self.event('missing_receipt',{'batch_id':bid,'role':role,'returncode':rc})
        maps = {role:{r['nodeid']:r for r in rec['node_results']} for role,rec in receipts.items()}
        states = []
        with self.db:
            for node in plan['ordered_node_ids']:
                a,b = (maps.get(role,{}).get(node) for role in ('native','jittor'))
                state, reason = self.node_state(a,b,receipts.get('native',{}),receipts.get('jittor',{}))
                if resource_hold and state in ('INTERRUPTED','RAW_PASS'):
                    state,reason='BLOCKED','RESOURCE_PROFILE_HOLD_REQUIRES_CHANGED_CONDITION'
                if state == 'RAW_PASS' and plan['pass_only_revalidation']:
                    state,reason = 'BLOCKED','PASS_ONLY_REVALIDATION_STRICT_GATE_FAILED'
                if state == 'INTERRUPTED':
                    # Finite isolation: no endless automatic crash retry.
                    reason = 'PROCESS_INTERRUPTED_REQUIRES_RECOVERY_REVIEW'
                states.append(state)
                self.db.execute('UPDATE tasks SET state=?,reason=? WHERE version=? AND node=? AND batch_id=?',
                                (state,reason,self.version,node,bid))
                for role in receipts:
                    value=canonical(maps[role][node])
                    old=self.db.execute('SELECT payload FROM raw_results WHERE batch_id=? AND role=? AND node=?',
                                        (bid,role,node)).fetchone()
                    if old is not None and old[0] != value:
                        raise RuntimeError('CONFLICTING_DUPLICATE_RAW_REGISTRATION')
                    if old is None:
                        self.db.execute('INSERT INTO raw_results VALUES(?,?,?,?)',(bid,role,node,value))
            overall = 'STRICT_PASS' if set(states)=={'STRICT_PASS'} else 'COMPLETED_MIXED'
            self.db.execute('UPDATE batches SET state=?,ended=?,native_receipt=?,jittor_receipt=? WHERE batch_id=?',
                            (overall,time.time(),str(out/'native'/'receipt.json') if 'native' in receipts else None,
                             str(out/'jittor'/'receipt.json') if 'jittor' in receipts else None,bid))
            self.event('batch_finished', {'batch_id':bid,'states':{s:states.count(s) for s in set(states)}})
            if resource_hold:
                self.db.execute("UPDATE tasks SET state='BLOCKED',reason='RESOURCE_PROFILE_HOLD_REQUIRES_CHANGED_CONDITION' WHERE version=? AND device=? AND state IN ('PENDING','RAW_PASS')",
                                (self.version,plan['backend_device']))
                self.event('resource_profile_hold',{'batch_id':bid,'device':plan['backend_device']})
        self.report()

    def run(self, resume=False):
        lock = (self.root/'controller.lock').open('a+')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('CONTROLLER_ALREADY_RUNNING')
        write_json(self.root/'controller.json',{'identity':proc_identity(os.getpid()),
                   'config':str(self.cfg_path),'version':self.version,'started':time.time()})
        self.control('run')
        if resume:
            for plan in self.recover():
                self.source_gate()
                self.execute(plan)
        elif self.db.execute("SELECT count(*) FROM batches WHERE state IN ('RUNNING','RESERVED')").fetchone()[0]:
            raise RuntimeError('INTERRUPTED_QUEUE_REQUIRES_RESUME')
        signal.signal(signal.SIGTERM,lambda *_: self.control('stop'))
        signal.signal(signal.SIGINT,lambda *_: self.control('stop'))
        while self.requested() not in ('stop','pause'):
            self.source_gate()
            if self.cfg.get('inventory_refill_policy'):
                from inventory_refill import refill
                refill(self)
            plan = self.choose(reserve=True)
            if not plan:
                self.event('no_executable_queue', {'version':self.version})
                self.db.commit()
                if self.cfg.get('inventory_refill_policy'):
                    from inventory_refill import wait_for_review_change
                    self.event('WAITING_REVIEWED_INVENTORY_NOT_TESTING', {'seconds': self.cfg.get('inventory_refill_idle_seconds', 30), 'all_tests_completed': False})
                    self.db.commit()
                    if wait_for_review_change(self, self.cfg.get('inventory_refill_idle_seconds', 30)):
                        refreshed = json.loads(self.cfg_path.read_text())
                        if refreshed['exact_source_identity'] != self.identity:
                            raise RuntimeError('SOURCE_IDENTITY_CHANGED_DURING_REFILL_IDLE')
                        self.cfg = refreshed
                        continue
                break
            try:
                self.execute(plan)
            except (ValueError, KeyError, RuntimeError, OSError) as exc:
                # Preserve an invalid/incomplete receipt as infrastructure
                # evidence, quarantine this batch and continue independent work.
                with self.db:
                    self.db.execute("UPDATE tasks SET state='BLOCKED',reason=? WHERE batch_id=? AND state='RUNNING'",
                                    ('BACKEND_RECEIPT_OR_LAUNCH_ERROR: '+repr(exc),plan['batch_id']))
                    self.db.execute("UPDATE batches SET state='BLOCKED',ended=? WHERE batch_id=?",
                                    (time.time(),plan['batch_id']))
                    self.event('batch_infrastructure_error',{'batch_id':plan['batch_id'],'error':repr(exc)})
                self.report()
        self.report()
        write_json(self.root/'controller_stopped.json',{'at':time.time(),'action':self.requested(),
                   'reason':'SAFE_BOUNDARY_OR_NO_EXECUTABLE_QUEUE','version':self.version})

    def report(self):
        counts = {s:0 for s in STATES}
        counts.update({r[0]:r[1] for r in self.db.execute('SELECT state,count(*) FROM tasks WHERE version=? GROUP BY state',(self.version,))})
        raw = self.db.execute('SELECT count(*) FROM raw_results').fetchone()[0]
        batches = self.db.execute('SELECT count(*) FROM batches WHERE version=?',(self.version,)).fetchone()[0]
        result = {'updated':time.time(),'source_identity':self.identity,'scheduler_states':counts,
                  'scheduler_state_counts_are_configuration_tasks_not_unique_nodes':True,
                  'known_unique_official_nodes_in_queue':self.db.execute(
                      'SELECT count(DISTINCT node) FROM tasks WHERE version=?',(self.version,)).fetchone()[0],
                  'recorded_role_node_results':raw,'batches':batches,
                  'raw_rows_not_unique_official_nodes':True,
                  'historical_results_not_relabelled':True,
                  'cuda_acceptance':'NOT_INFERRED_FROM_CPU_OR_INVENTORY'}
        write_json(self.root/'status.json',result)
        return result

    def export(self):
        """Derived views only; never rewrite original audit/append-only receipts."""
        dst=self.root/'reports'
        dst.mkdir(exist_ok=True)
        fields=['official_node_id','file','backend_device','priority','scheduler_state',
                'reason','attempts','batch_id','exact_source_identity_hash']
        def dump(name, rows, header=fields):
            p=dst/name
            tmp=p.with_suffix('.tmp')
            with tmp.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(header);w.writerows(rows)
            os.replace(str(tmp),str(p))
        tasks=list(self.db.execute('SELECT * FROM tasks WHERE version=? ORDER BY priority,node',(self.version,)))
        def values(r):
            return [r['node'],r['file'],r['device'],r['priority'],r['state'],
                    r['reason'],r['attempts'],r['batch_id'],r['version']]
        dump('PRIORITIZED_OFFICIAL_TEST_QUEUE.csv',(values(r) for r in tasks))
        dump('CURRENT_OFFICIAL_NODE_MATRIX.csv',(values(r) for r in tasks))
        dump('PASS_CANDIDATE_QUEUE.csv',(values(r) for r in tasks if r['state']=='RAW_PASS'))
        dump('STRICT_PASS_LEDGER.csv',(values(r) for r in tasks if r['state']=='STRICT_PASS'))
        dump('FAILURE_PENDING_REPAIR_QUEUE.csv',(values(r) for r in tasks if r['state']=='FAIL'))
        failures={}
        calls=set();role_calls=set();file_calls=set();pairs={}
        for r in self.db.execute('''SELECT rr.*,b.version FROM raw_results rr
                                    JOIN batches b USING(batch_id) WHERE b.version=?''',(self.version,)):
            raw=json.loads(r['payload'])
            if raw.get('call') in ('passed','failed'):
                calls.add(r['node']);role_calls.add((r['role'],r['node']))
                file_calls.add(r['node'].split('::')[0])
                pairs.setdefault((r['batch_id'],r['node']),{})[r['role']]=raw
            if raw.get('failed_phase'):
                text=raw.get('short_error','')
                # Keep original message in raw payload; this is a queue key.
                signature=hashlib.sha256(text.encode()).hexdigest()
                failures.setdefault(signature,[]).append({'batch_id':r['batch_id'],
                                                         'role':r['role'],'node':r['node']})
        write_json(dst/'FAILURE_SIGNATURE_GROUPS.json',failures)
        both=sum(1 for r in pairs.values() if len(r)==2)
        pp=sum(1 for r in pairs.values() if len(r)==2 and all(x.get('call')=='passed' for x in r.values()))
        throughput=[]
        for b in self.db.execute('SELECT * FROM batches WHERE version=? ORDER BY started',(self.version,)):
            elapsed=(b['ended']-b['started']) if b['ended'] and b['started'] else None
            rolecall=0;pairmap={}
            for r in self.db.execute('SELECT * FROM raw_results WHERE batch_id=?',(b['batch_id'],)):
                raw=json.loads(r['payload'])
                if raw.get('call') in ('passed','failed'):
                    rolecall+=1;pairmap.setdefault(r['node'],set()).add(r['role'])
            paired=sum(len(x)==2 for x in pairmap.values())
            throughput.append([b['batch_id'],b['state'],elapsed,rolecall,len(pairmap),paired,
                               (len(pairmap)*3600/elapsed) if elapsed else None,
                               (paired*3600/elapsed) if elapsed else None,
                               'NOT_MEASURED_SEPARATELY'])
        dump('BATCH_THROUGHPUT_REPORT.csv',throughput,
             ['batch_id','state','wall_seconds','actual_role_CALLs','unique_nodes_with_CALL',
              'paired_nodes','unique_CALL_per_wall_hour','pairs_per_wall_hour','gpu_busy_seconds'])
        blocked=[]
        missing=self.cfg.get('missing_collection_inventory')
        if missing:
            for r in json.loads(Path(missing).read_text())['files']:
                blocked.append([r.get('source'),r.get('source_sha256'),
                                r.get('collection_status'),'UNKNOWN_NOT_ZERO',
                                canonical(r.get('applicable_failure_scope_references',[]))])
        dump('COLLECTION_BLOCKED_FILES.csv',blocked,
             ['file','source_sha256','collection_status','unknown_parameterized_node_count','raw_refs'])
        status=self.report()
        status.update({'actual_unique_official_nodes_with_CALL':len(calls),
                       'actual_unique_role_node_CALLs':len(role_calls),
                       'files_with_actual_CALL':len(file_calls),
                       'same_batch_pairs_with_both_CALL':both,'same_batch_raw_call_PP':pp,
                       'scope':'THIS_EXACT_VERSION_HARNESS_ONLY; old audit is referenced, not relabelled'})
        write_json(dst/'EXACT_VERSION_COVERAGE.json',status)
        lines=['# Official test Harness progress','',
               'Exact identity: `'+self.version+'`','',
               'This report contains this Harness version only; historical audit results remain separate.','',
               '- Unique official nodes with actual CALL: '+str(len(calls)),
               '- Same-batch pairs with both CALL: '+str(both),
               '- Same-batch raw CALL PP: '+str(pp),
               '- Files with actual CALL: '+str(len(file_calls)),
               '- Strict scheduler PASS: '+str(status['scheduler_states']['STRICT_PASS']),
               '- Missing collection files: '+str(len(blocked))+' (unknown nodes are not zero)',
               '- CUDA acceptance is never inferred from CPU/Host or collection.','']
        (dst/'GLOBAL_COVERAGE_PROGRESS.md').write_text('\n'.join(lines))
        return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(Path(__file__).with_name('harness_config.json')))
    p.add_argument('command',choices=['import','plan','run','resume','status','report','stop','pause'])
    args=p.parse_args()
    h=Harness(args.config)
    if args.command=='import':
        result={'new_tasks':h.import_inventory()}
    elif args.command=='plan':
        result=h.choose()
    elif args.command in ('run','resume'):
        h.run(resume=args.command=='resume');result=h.report()
    elif args.command in ('stop','pause'):
        h.control(args.command);result={'requested':args.command,'semantics':'finish currently running role before stopping'}
    elif args.command=='report':
        result=h.export()
    else:
        result=h.report()
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

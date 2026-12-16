#!/usr/bin/env python3
"""Durable host-only screening queue. This module never executes test commands.

A reservation is an execution ceiling, never an estimated duration. Recovery
charges the full reservation and leaves interrupted nodes UNKNOWN. PASS here is
an executor observation, not a write to the official acceptance ledger.
"""
import argparse
import ast
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import uuid

TERMINAL = frozenset(('PASS', 'FAIL', 'BLOCKED', 'SKIP', 'NOT_APPLICABLE', 'UNKNOWN', 'NOT_RUN', 'TIMEOUT'))


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _positive(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be finite and positive')
    if integer and int(value) != value:
        raise ValueError(name + ' must be an integer')
    return int(value) if integer else float(value)


def _optional_number(value):
    if value in ('', None, 'UNKNOWN', 'unknown'):
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError('invalid inventory numeric hint')
    return result


class Store:
    def __init__(self, path):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS nodes (
          node_id TEXT PRIMARY KEY, function_id TEXT NOT NULL, metadata TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'NOT_RUN', importance REAL NOT NULL DEFAULT 0,
          estimated_seconds REAL, memory_mib REAL);
        CREATE INDEX IF NOT EXISTS nodes_function_status ON nodes(function_id,status);
        CREATE TABLE IF NOT EXISTS formal_functions (function_id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS formal_history (
          digest TEXT PRIMARY KEY, node_id TEXT NOT NULL, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS readiness_reviews (
          node_id TEXT PRIMARY KEY REFERENCES nodes, evidence_path TEXT NOT NULL,
          evidence_sha256 TEXT NOT NULL, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS revalidation_reviews (
          review_sha256 TEXT PRIMARY KEY, node_id TEXT NOT NULL REFERENCES nodes,
          evidence_path TEXT NOT NULL, descriptor_sha256 TEXT NOT NULL,
          record TEXT NOT NULL, consumed INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS packets (
          packet_id TEXT PRIMARY KEY, node_ids TEXT NOT NULL, descriptor TEXT NOT NULL,
          descriptor_sha TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'QUEUED', created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS budgets (
          budget_id TEXT PRIMARY KEY, max_attempts INTEGER NOT NULL,
          max_seconds REAL NOT NULL, max_nodes INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts (
          attempt_id TEXT PRIMARY KEY, packet_id TEXT NOT NULL REFERENCES packets,
          owner TEXT NOT NULL, budget_id TEXT NOT NULL REFERENCES budgets,
          status TEXT NOT NULL, started REAL NOT NULL, ended REAL,
          reserved_seconds REAL NOT NULL, charged_seconds REAL NOT NULL,
          node_count INTEGER NOT NULL, node_results TEXT, evidence TEXT, checkpoint TEXT);
        CREATE TABLE IF NOT EXISTS external_observations (
          observation_id TEXT PRIMARY KEY, packet_id TEXT NOT NULL,
          descriptor_path TEXT NOT NULL, descriptor_sha256 TEXT NOT NULL,
          receipt_path TEXT NOT NULL, receipt_sha256 TEXT NOT NULL,
          recorded REAL NOT NULL, node_results TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS screening_history (
          observation_id TEXT PRIMARY KEY, node_id TEXT NOT NULL REFERENCES nodes,
          receipt_path TEXT NOT NULL, receipt_sha256 TEXT NOT NULL,
          record TEXT NOT NULL, imported REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS screening_history_node ON screening_history(node_id);
        CREATE TABLE IF NOT EXISTS screening_packet_results (
          attempt_id TEXT PRIMARY KEY REFERENCES attempts, receipt_path TEXT NOT NULL,
          receipt_sha256 TEXT NOT NULL, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events (
          sequence INTEGER PRIMARY KEY AUTOINCREMENT, recorded REAL NOT NULL,
          kind TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS control (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT OR IGNORE INTO control VALUES ('stop', 'false');
        ''')

    def close(self):
        self.db.close()

    @contextmanager
    def _write(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
        except BaseException:
            self.db.execute('ROLLBACK')
            raise
        else:
            self.db.execute('COMMIT')

    def _event(self, kind, payload):
        self.db.execute('INSERT INTO events(recorded,kind,payload) VALUES(?,?,?)', (time.time(), kind, _json(payload)))

    def import_inventory(self, tsv, ledger):
        """Deduplicate exact IDs. Imports preserve attempts and local terminal states.

        Only explicit current_NPU_results and historical backend='Jittor ACL'
        enter formal exclusion. Host/CPU collection and PASS never enter it.
        """
        with open(tsv, newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            if 'node_id' not in (reader.fieldnames or []):
                raise ValueError('inventory requires node_id')
            unique = {}
            for item in reader:
                node = item['node_id'].strip()
                if not node or '::' not in node:
                    raise ValueError('empty/invalid exact node_id')
                if node in unique and unique[node] != item:
                    raise ValueError('conflicting duplicate inventory node: ' + node)
                unique[node] = item
        data = json.loads(Path(ledger).read_text())
        current = data.get('current_NPU_results', [])
        history = [r for r in data.get('results', []) if r.get('backend') == 'Jittor ACL']
        formal = history + current
        if not all(isinstance(r, dict) and (r.get('node') or r.get('node_id')) for r in formal):
            raise ValueError('invalid formal result')
        # Any historical accepted PASS is excluded from automatic first screen;
        # current or historical FAIL is also never retried automatically.
        pass_nodes = {r.get('node', r.get('node_id')) for r in formal if r.get('status') == 'PASS'}
        fail_nodes = {r.get('node', r.get('node_id')) for r in formal if r.get('status') == 'FAIL'}
        prepared = []
        for node, item in unique.items():
            function = item.get('selector_base') or node.split('[', 1)[0]
            if function != node.split('[', 1)[0]:
                raise ValueError('selector_base differs from node function')
            prepared.append((node, function, _json(item), _optional_number(item.get('importance')) or 0,
                             _optional_number(item.get('estimated_seconds')), _optional_number(item.get('memory_mib'))))
        with self._write():
            observed = {n for row in self.db.execute('SELECT p.node_ids FROM attempts a JOIN packets p USING(packet_id)') for n in json.loads(row[0])}
            observed.update(n for row in self.db.execute('SELECT node_results FROM external_observations') for n in json.loads(row[0]))
            observed.update(row[0] for row in self.db.execute('SELECT DISTINCT node_id FROM screening_history'))
            reviewed = {row[0] for row in self.db.execute('SELECT node_id FROM readiness_reviews')}
            reviewed.update(row[0] for row in self.db.execute(
                'SELECT DISTINCT node_id FROM revalidation_reviews WHERE consumed=0'))
            for node, function, metadata, importance, estimate, memory in prepared:
                old = self.db.execute('SELECT status,metadata FROM nodes WHERE node_id=?', (node,)).fetchone()
                if old:
                    previous = json.loads(old['metadata'])
                    for key in ('official_test_sha256', 'official_upstream_commit'):
                        if previous.get(key) and json.loads(metadata).get(key) != previous[key]:
                            raise ValueError('source identity changed for existing queue node: ' + node)
                self.db.execute('''INSERT INTO nodes(node_id,function_id,metadata,importance,estimated_seconds,memory_mib)
                  VALUES(?,?,?,?,?,?) ON CONFLICT(node_id) DO UPDATE SET metadata=excluded.metadata,
                  importance=excluded.importance,estimated_seconds=excluded.estimated_seconds,memory_mib=excluded.memory_mib''',
                  (node, function, metadata, importance, estimate, memory))
                if node not in observed and node not in reviewed:
                    category = json.loads(metadata).get('applicability', 'F')
                    initial = {'A':'NOT_RUN','B':'BLOCKED','C':'BLOCKED',
                               'D':'NOT_APPLICABLE','E':'NOT_APPLICABLE','F':'UNKNOWN'}.get(category)
                    if initial is None:
                        raise ValueError('unknown applicability encoding: ' + str(category))
                    self.db.execute('UPDATE nodes SET status=? WHERE node_id=?',(initial,node))
            for record in formal:
                text = _json(record)
                self.db.execute('INSERT OR IGNORE INTO formal_functions VALUES(?)',
                                (record.get('node', record.get('node_id')).split('[', 1)[0],))
                self.db.execute('INSERT OR IGNORE INTO formal_history VALUES(?,?,?)',
                                (hashlib.sha256(text.encode()).hexdigest(), record.get('node', record.get('node_id')), text))
            for status, members in [('FORMAL_FAIL', fail_nodes - pass_nodes), ('FORMAL_PASS', pass_nodes)]:
                for node in members:
                    old = self.db.execute('SELECT status FROM nodes WHERE node_id=?', (node,)).fetchone()
                    if old and old['status'] == 'RUNNING':
                        raise ValueError('cannot import formal update over a running node')
                    if status == 'FORMAL_FAIL' and old and old['status'] == 'RETEST_READY':
                        pending = self.db.execute('''SELECT 1 FROM revalidation_reviews
                          WHERE node_id=? AND consumed=0 ORDER BY created DESC LIMIT 1''',(node,)).fetchone()
                        if pending:
                            continue
                    self.db.execute('UPDATE nodes SET status=? WHERE node_id=?', (status, node))
            self._event('IMPORT', {'unique_nodes': len(unique), 'tsv': str(tsv), 'ledger': str(ledger),
                                   'tsv_sha256': hashlib.sha256(Path(tsv).read_bytes()).hexdigest(),
                                   'ledger_sha256': hashlib.sha256(Path(ledger).read_bytes()).hexdigest()})
        return self.summary()

    def candidates(self, limit=100):
        _positive(limit, 'limit', integer=True)
        return self._ranked_nodes(limit=int(limit))

    def _ranked_nodes(self, limit=None, node_ids=None):
        # Exact function indices keep full inventory ranking bounded. Unknown
        # estimates stay NULL; finite runtime ceilings come only from claims.
        where = "n.status IN ('NOT_RUN','RETEST_READY')"
        args = []
        if node_ids is not None:
            if not node_ids:
                return []
            where += ' AND n.node_id IN (' + ','.join('?' for _ in node_ids) + ')'
            args.extend(node_ids)
        query = """SELECT n.*,
          EXISTS(SELECT 1 FROM nodes p WHERE p.function_id=n.function_id AND p.status NOT IN ('NOT_RUN','RETEST_READY')) OR
          EXISTS(SELECT 1 FROM formal_functions h WHERE h.function_id=n.function_id)
          AS function_seen FROM nodes n WHERE """ + where + """
          ORDER BY function_seen ASC, importance DESC, estimated_seconds IS NULL ASC,
          estimated_seconds ASC, memory_mib IS NULL ASC, memory_mib ASC, node_id ASC"""
        if limit is not None:
            query += ' LIMIT ?'
            args.append(limit)
        result = []
        for row in self.db.execute(query, args):
            item = dict(row)
            item['metadata'] = json.loads(item['metadata'])
            item['new_function'] = not bool(item.pop('function_seen'))
            result.append(item)
        return result

    def review_readiness(self, node_id, evidence_path, evidence_sha256):
        """Explicit source-bound Host review, not NPU acceptance or retry.

        Only never-attempted nodes may become eligible. The pinned review must
        retain original assertions and establish its exact candidate/source
        contract; the scheduler still validates the complete packet separately.
        """
        path=Path(evidence_path)
        if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=evidence_sha256:
            raise ValueError('readiness receipt pin mismatch')
        review=json.loads(path.read_text())
        with self._write():
            row=self.db.execute('SELECT * FROM nodes WHERE node_id=?',(node_id,)).fetchone()
            if not row or row['status'] not in ('NOT_RUN','UNKNOWN','BLOCKED','NOT_APPLICABLE'):
                raise ValueError('readiness cannot override observed/formal node')
            observed={n for r in self.db.execute('SELECT p.node_ids FROM attempts a JOIN packets p USING(packet_id)') for n in json.loads(r[0])}
            observed.update(r[0] for r in self.db.execute('SELECT DISTINCT node_id FROM screening_history'))
            if node_id in observed:
                raise ValueError('readiness cannot authorize automatic retry')
            metadata=json.loads(row['metadata'])
            expected={'schema':'reviewed-npu-node-readiness-v1','node_id':node_id,
                      'official_test_sha256':metadata.get('official_test_sha256'),
                      'official_upstream_commit':metadata.get('official_upstream_commit'),
                      'original_contract_unchanged':True,'candidate_qualified':True}
            if not all(type(review.get(k)) is type(v) and review.get(k)==v for k,v in expected.items()):
                raise ValueError('readiness exact source/candidate contract mismatch')
            if not metadata.get('official_test_sha256') or not metadata.get('official_upstream_commit') or not review.get('reason') or not review.get('pins'):
                raise ValueError('readiness requires original source/version/reason/pins')
            source_found=False
            for pin in review['pins']:
                p=Path(pin['path'])
                if not p.is_absolute() or hashlib.sha256(p.read_bytes()).hexdigest()!=pin['sha256']:
                    raise ValueError('readiness input pin mismatch')
                if pin['sha256']==metadata['official_test_sha256']:
                    source_found=True
            if not source_found:
                raise ValueError('readiness must pin actual original test bytes')
            self.db.execute('INSERT OR REPLACE INTO readiness_reviews VALUES(?,?,?,?)',
                            (node_id,str(path),evidence_sha256,_json(review)))
            self.db.execute("UPDATE nodes SET status='NOT_RUN' WHERE node_id=?",(node_id,))
            self._event('READINESS_REVIEW',{'node_id':node_id,'path':str(path),'sha256':evidence_sha256})
        return {'node_id':node_id,'status':'NOT_RUN','ready_for_packet_review_only':True}

    @staticmethod
    def _sha256(value, name):
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(name+' must be lowercase SHA256')

    @staticmethod
    def _revalidation_sha(value, name):
        if not isinstance(value,str) or len(value)!=40 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(name+' must be a lowercase 40-character commit SHA')

    def _pending_revalidation(self, node_id, descriptor_sha, descriptor=None):
        row=self.db.execute('''SELECT * FROM revalidation_reviews WHERE node_id=? AND consumed=0
          ORDER BY created DESC LIMIT 1''',(node_id,)).fetchone()
        if not row:
            raise ValueError('RETEST_READY node lacks an unused revalidation review')
        if row['descriptor_sha256'] != descriptor_sha:
            raise ValueError('revalidation frozen descriptor SHA mismatch')
        if descriptor is not None:
            # The production runner stores a path wrapper in the queue. Resolve
            # that path and verify the bytes against the reviewed digest before
            # consulting any descriptor fields. Wrapper-supplied fields are
            # deliberately ignored; they are not part of the frozen artifact.
            if isinstance(descriptor, dict) and isinstance(descriptor.get('path'), str):
                descriptor_path=Path(descriptor['path'])
                if not descriptor_path.is_absolute() or not descriptor_path.is_file():
                    raise ValueError('revalidation descriptor path must be an absolute existing file')
                descriptor_bytes=descriptor_path.read_bytes()
                if hashlib.sha256(descriptor_bytes).hexdigest()!=descriptor_sha:
                    raise ValueError('revalidation descriptor file SHA mismatch')
                try:
                    resolved=json.loads(descriptor_bytes)
                except (UnicodeDecodeError,json.JSONDecodeError) as exc:
                    raise ValueError('revalidation descriptor file is not valid JSON') from exc
            else:
                # Direct-object callers are supported only when the supplied
                # SHA is the digest of the canonical object itself.
                resolved=descriptor
                if hashlib.sha256(_json(resolved).encode()).hexdigest()!=descriptor_sha:
                    raise ValueError('revalidation descriptor object SHA mismatch')
            if not isinstance(resolved,dict) or resolved.get('nodes') != [node_id]:
                raise ValueError('revalidated descriptor must contain only the reviewed exact node')
            if resolved.get('executor_sha') != json.loads(row['record'])['executor_sha']:
                raise ValueError('revalidation executor SHA differs from frozen descriptor')
        path=Path(row['evidence_path'])
        if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['review_sha256']:
            raise ValueError('revalidation review evidence changed')
        if _json(json.loads(path.read_text())) != row['record']:
            raise ValueError('revalidation review record changed')
        return row

    def review_revalidation(self, node_id, evidence_path, evidence_sha256):
        """Authorize one explicit repaired retry of one previously failed node.

        The receipt binds the original source, a recorded old failure, repair
        file pins, the new executor commit and exactly one frozen descriptor.
        It cannot override any PASS or any prior local/formal node result other
        than FAIL, FORMAL_FAIL, EXTERNAL_FAIL or imported SCREENING_FAIL.
        """
        path=Path(evidence_path)
        if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=evidence_sha256:
            raise ValueError('revalidation receipt pin mismatch')
        review=json.loads(path.read_text())
        with self._write():
            row=self.db.execute('SELECT * FROM nodes WHERE node_id=?',(node_id,)).fetchone()
            if not row or row['status'] not in ('FAIL','FORMAL_FAIL','EXTERNAL_FAIL','SCREENING_FAIL'):
                raise ValueError('revalidation only accepts a currently failed node; PASS is never retryable')
            metadata=json.loads(row['metadata'])
            if not metadata.get('official_test_sha256') or not metadata.get('official_upstream_commit'):
                raise ValueError('revalidation requires exact original source and upstream commit')
            expected={'schema':'reviewed-npu-revalidation-v1','node_id':node_id,
                      'official_test_sha256':metadata.get('official_test_sha256'),
                      'official_upstream_commit':metadata.get('official_upstream_commit')}
            if not all(type(review.get(k)) is type(v) and review.get(k)==v for k,v in expected.items()):
                raise ValueError('revalidation exact node/source/upstream identity mismatch')
            self._sha256(review.get('descriptor_sha256'),'descriptor_sha256')
            self._revalidation_sha(review.get('executor_sha'),'executor_sha')
            if not review.get('repair_summary') or not isinstance(review.get('repair_summary'),str):
                raise ValueError('revalidation repair summary required')
            source_pin=review.get('source_pin')
            if not isinstance(source_pin,dict) or source_pin.get('sha256')!=metadata.get('official_test_sha256'):
                raise ValueError('revalidation must pin exact original test source')
            repair_pins=review.get('repair_file_pins')
            if not isinstance(repair_pins,list) or not repair_pins:
                raise ValueError('revalidation repair file pins required')
            pins=[source_pin,*repair_pins]
            for pin in pins:
                p=Path(pin.get('path',''))
                if not p.is_absolute() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=pin.get('sha256'):
                    raise ValueError('revalidation input pin mismatch')
            prior=review.get('prior_failure')
            if not isinstance(prior,dict) or len(set(prior) & {'record_sha256','raw_pin','screening_observation_id'}) != 1:
                raise ValueError('revalidation must bind exactly one recorded old failure')
            if 'record_sha256' in prior:
                digest=prior['record_sha256']; self._sha256(digest,'prior failure record_sha256')
                failed=self.db.execute('SELECT record FROM formal_history WHERE digest=? AND node_id=?',(digest,node_id)).fetchone()
                failed_record=json.loads(failed['record']) if failed else {}
                if (not failed or failed_record.get('status')!='FAIL' or
                        failed_record.get('backend') not in (None,'Jittor ACL')):
                    raise ValueError('prior formal failure record not found')
            elif 'screening_observation_id' in prior:
                observation=prior['screening_observation_id']
                self._sha256(observation,'prior screening_observation_id')
                old=self.db.execute('SELECT record FROM screening_history WHERE observation_id=? AND node_id=?',(observation,node_id)).fetchone()
                if not old or json.loads(old['record'])['row']['status']!='SCREENING_ASSERTION_FAIL':
                    raise ValueError('prior screening failure record not found')
            else:
                pin=prior['raw_pin']; p=Path(pin.get('path',''))
                if not p.is_absolute() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=pin.get('sha256'):
                    raise ValueError('prior raw failure pin mismatch')
                raw=json.loads(p.read_text())
                failed_record=raw
                if raw.get('node_id',raw.get('node'))!=node_id and isinstance(raw.get('nodes'),list):
                    failed_record=next((item for item in raw['nodes']
                                        if item.get('node_id',item.get('node'))==node_id),{})
                if failed_record.get('node_id',failed_record.get('node'))!=node_id or failed_record.get('status') not in ('FAIL','FORMAL_FAIL','EXTERNAL_FAIL'):
                    raise ValueError('prior raw failure does not identify this failed node')
            if self.db.execute('SELECT 1 FROM revalidation_reviews WHERE review_sha256=?',(evidence_sha256,)).fetchone():
                raise ValueError('revalidation receipt already used; issue a new repair review')
            record=_json(review)
            self.db.execute('INSERT INTO revalidation_reviews VALUES(?,?,?,?,?,?,?)',
                            (evidence_sha256,node_id,str(path),review['descriptor_sha256'],record,0,time.time()))
            self.db.execute("UPDATE nodes SET status='RETEST_READY' WHERE node_id=?",(node_id,))
            self._event('REVALIDATION_REVIEW',{'node_id':node_id,'evidence_sha256':evidence_sha256,
                                               'descriptor_sha256':review['descriptor_sha256'],
                                               'prior_failure':prior,'executor_sha':review['executor_sha']})
        return {'node_id':node_id,'status':'RETEST_READY','descriptor_sha256':review['descriptor_sha256'],
                'ready_for_exact_revalidated_descriptor_only':True}

    def review_resource_abort(self, evidence_path, evidence_sha256):
        """Release unexecuted nodes after a strictly proven resource abort.

        Old attempt/packet/GO/budgets remain untouched. This is not a product
        retry review, acceptance, fresh grant, or stop-flag reset.
        """
        def checked(item):
            p=Path(item.get('path',''))
            if not p.is_absolute() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item.get('sha256'):
                raise ValueError('resource-abort evidence pin mismatch')
            return p
        path=checked(dict(path=str(evidence_path),sha256=evidence_sha256))
        proof=json.loads(path.read_text())
        if (proof.get('schema')!='resource-aborted-before-pytest-terminal-proof-v1' or
            proof.get('status')!='PASS_SAFETY_ONLY_ORIGINAL_ABORT_PRESERVED' or
            any(proof.get(k)is not True for k in ('controller_terminal','owned_processes_absent','resource_lock_released',
                'pytest_session_directory_absent','Core_unchanged','stamp_unchanged','Core_import_reservation_must_remain_consumed')) or
            proof.get('official_tests_entered')is not False or proof.get('original_test_result')!='NOT_RUN' or
            proof.get('automatic_retry')is not False):
            raise ValueError('resource-abort terminal/scope proof incomplete')
        if Path(proof.get('queue_path','')).resolve()!=Path(self.path).resolve():
            raise ValueError('resource-abort names another queue')
        pins={str(checked(item)):item['sha256']for item in proof.get('pins',[])}
        config_path=checked(proof['config']);raw_path=checked(proof['raw_result']);dpath=checked(proof['descriptor'])
        if any(str(x)not in pins for x in (config_path,raw_path,dpath)):
            raise ValueError('resource-abort primary source not included in pinned proof')
        c=json.loads(config_path.read_text());raw=json.loads(raw_path.read_text());d=json.loads(dpath.read_text())
        root=Path(proof['packet_root']);worker=raw.get('worker_process',{})
        if (str(root)!=d.get('packet_root') or root/'RUN_CONFIG.json'!=config_path or
            raw_path!=root/'execution/RESULT.json' or dpath!=root/'SCREENING_DESCRIPTOR.json' or
            raw.get('schema')!='ONE_PYTEST_ACTUAL_BATCH_RESULT_V1' or
            raw.get('status')!='FAIL_RUNTIME_OR_EVIDENCE' or raw.get('nodes')!=[] or
            worker.get('shared_resource_abort',{}).get('type')!='SharedResourceConflict' or
            worker.get('timed_out')is not False or worker.get('normal_exit')is not False or
            worker.get('process_exit_code')!=-15 or
            worker.get('forced_signals')!=['SIGTERM_OWN_PROCESS_GROUP_SHARED_RESOURCE_ABORT']):
            raise ValueError('not an original empty-node shared-resource abort')
        evidence=Path(c['batch_evidence']);directory=Path(str(evidence)+'.nodes')
        if evidence.exists() or directory.exists():
            raise ValueError('pytest evidence exists; cannot restore NOT_RUN')
        rejected=root/'QUALIFIED_RESULT.json'
        if rejected.exists():
            if str(rejected)not in pins:raise ValueError('original rejection not pinned')
            result=json.loads(rejected.read_text())
            if (result.get('schema')!='rejected-shared-packet-verification-v1' or
                result.get('status')!='REJECTED_HOST_CONTRACT' or result.get('safe_to_continue')is not False or
                result.get('product_failure_inferred')is not False or 'nodes'in result):
                raise ValueError('accepted or ambiguous verification result exists')
        for row in [proof.get('next_baseline'),c.get('Core'),c.get('stamp')]:checked(row)
        source=Path(c['executor'])/'tools/run_upstream_tests.py';session=Path(c['executor'])/'tools/single_pytest_batch.py'
        if str(source)not in pins or str(session)not in pins:
            raise ValueError('exact before-pytest directory source proof missing')
        text=source.read_text()
        if not (text.index('batch = BatchSession(batch_nodes, evidence)')<text.index('try:status = int(pytest.main(arguments, plugins=[Evidence()]))') and
                'self.directory.mkdir(parents=True, exist_ok=False)'in session.read_text()):
            raise ValueError('absence no longer proves original pytest was not entered')
        for who in [worker.get('process',{}),*worker.get('observed_session_identities',[])]:
            pid=who.get('pid')
            if who.get('uid')!=os.getuid() or type(pid)is not int or (Path('/proc')/str(pid)).exists():
                raise ValueError('resource-aborted own process is not absent')
        with self._write():
            attempt=self.db.execute('SELECT * FROM attempts WHERE attempt_id=?',(proof['attempt_id'],)).fetchone()
            if not attempt or attempt['status']!='UNKNOWN' or not self._terminal_proof(json.loads(attempt['checkpoint']or'{}')):
                raise ValueError('resource-abort requires existing strict terminal checkpoint')
            terminal=json.loads(attempt['checkpoint'])['terminal_proof']
            if terminal['evidence_path']!=str(path) or terminal['evidence_sha256']!=evidence_sha256:
                raise ValueError('resource-abort checkpoint/proof differs')
            packet=self.db.execute('SELECT * FROM packets WHERE packet_id=?',(attempt['packet_id'],)).fetchone()
            nodes=json.loads(packet['node_ids'])
            if packet['status']!='UNKNOWN' or packet['descriptor_sha']!=proof['descriptor']['sha256'] or d['nodes']!=nodes or c['nodes']!=nodes:
                raise ValueError('resource-abort registered exact scope differs')
            if self._unresolved():raise ValueError('another unsafe unresolved attempt exists')
            for node in nodes:
                status=self.db.execute('SELECT status FROM nodes WHERE node_id=?',(node,)).fetchone()[0]
                history=self.db.execute('SELECT 1 FROM formal_history WHERE node_id=?',(node,)).fetchone()
                if status!='UNKNOWN' or history:raise ValueError('resource-abort cannot override any official observation')
                for other in self.db.execute('SELECT a.attempt_id,p.node_ids FROM attempts a JOIN packets p USING(packet_id) WHERE a.attempt_id!=?',(attempt['attempt_id'],)):
                    if node in json.loads(other['node_ids']):raise ValueError('prior attempted node requires separate review')
            self.db.executemany("UPDATE nodes SET status='NOT_RUN' WHERE node_id=?",[(n,)for n in nodes])
            self.db.execute("UPDATE packets SET status='BLOCKED' WHERE packet_id=?",(packet['packet_id'],))
            self._event('RESOURCE_ABORT_REVIEW',dict(attempt_id=attempt['attempt_id'],proof_path=str(path),proof_sha256=evidence_sha256,
                nodes=nodes,old_attempt_preserved=True,old_GO_consumed=True,import_reservations_preserved=True,
                automatic_retry=False,stop_flag_cleared=False))
        return dict(status='UNEXECUTED_RESOURCE_ABORT_REVIEWED',nodes_restored_to_NOT_RUN=len(nodes),
                    old_attempt_preserved=True,budgets_reset=False,automatic_retry=False,stop_flag_cleared=False)

    def configure_budget(self, budget_id, max_attempts, max_seconds, max_nodes):
        values = (str(budget_id), _positive(max_attempts, 'max_attempts', True),
                  _positive(max_seconds, 'max_seconds'), _positive(max_nodes, 'max_nodes', True))
        if not budget_id:
            raise ValueError('budget_id required')
        with self._write():
            old = self.db.execute('SELECT * FROM budgets WHERE budget_id=?', (budget_id,)).fetchone()
            if old and tuple(old) != values:
                raise ValueError('existing budget is immutable; use a distinct reviewed phase')
            self.db.execute('INSERT OR IGNORE INTO budgets VALUES(?,?,?,?)', values)
            self._event('BUDGET', dict(zip(('budget_id','max_attempts','max_seconds','max_nodes'), values)))
        return dict(self.db.execute('SELECT * FROM budgets WHERE budget_id=?', (budget_id,)).fetchone())

    def register_packet(self, packet_id, node_ids, descriptor, descriptor_sha):
        if not packet_id or not node_ids or len(node_ids) != len(set(node_ids)):
            raise ValueError('packet requires nonempty unique node_ids')
        if not isinstance(descriptor,dict):
            raise ValueError('packet descriptor must be an object')
        if len(descriptor_sha) != 64 or any(c not in '0123456789abcdef' for c in descriptor_sha):
            raise ValueError('descriptor_sha must be lowercase SHA256')
        packed = _json(list(node_ids)); desc = _json(descriptor)
        with self._write():
            old = self.db.execute('SELECT * FROM packets WHERE packet_id=?', (packet_id,)).fetchone()
            if old:
                if (old['node_ids'],old['descriptor'],old['descriptor_sha']) != (packed,desc,descriptor_sha):
                    raise ValueError('packet identity immutable')
                return self._packet(old)
            for node in node_ids:
                row = self.db.execute('SELECT status FROM nodes WHERE node_id=?', (node,)).fetchone()
                if not row or row['status'] not in ('NOT_RUN','RETEST_READY'):
                    raise ValueError('node absent/already observed; no automatic retry: ' + node)
                if row['status']=='RETEST_READY':
                    if len(node_ids)!=1:
                        raise ValueError('revalidated FAIL must be registered as a single-node packet')
                    self._pending_revalidation(node,descriptor_sha,descriptor)
            occupied = {n for p in self.db.execute("SELECT node_ids FROM packets WHERE status IN ('QUEUED','RUNNING')") for n in json.loads(p[0])}
            if occupied.intersection(node_ids):
                raise ValueError('node already assigned to queued/running packet')
            self.db.execute('INSERT INTO packets VALUES(?,?,?,?,?,?)', (packet_id,packed,desc,descriptor_sha,'QUEUED',time.time()))
            self._event('REGISTER_PACKET', {'packet_id': packet_id, 'node_ids': node_ids, 'descriptor_sha': descriptor_sha})
        return self._packet(self.db.execute('SELECT * FROM packets WHERE packet_id=?', (packet_id,)).fetchone())

    @staticmethod
    def _packet(row):
        item = dict(row)
        item['node_ids'] = json.loads(item['node_ids'])
        item['descriptor'] = json.loads(item['descriptor'])
        return item

    @staticmethod
    def _terminal_proof(data):
        proof = data.get('terminal_proof') if isinstance(data, dict) else None
        if not isinstance(proof, dict):
            return False
        if any(proof.get(key) is not True for key in
               ('controller_terminal', 'owned_processes_absent', 'resource_lock_released')):
            return False
        digest = proof.get('evidence_sha256', '')
        path = proof.get('evidence_path', '')
        if not isinstance(digest, str) or len(digest) != 64 or not isinstance(path, str) or not Path(path).is_absolute():
            return False
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        except OSError:
            return False

    def _unresolved(self):
        rows = self.db.execute("SELECT attempt_id,status,checkpoint FROM attempts WHERE status IN ('RUNNING','UNKNOWN')")
        return [row['attempt_id'] for row in rows if row['status'] == 'RUNNING' or
                not self._terminal_proof(json.loads(row['checkpoint'] or '{}'))]

    def next_packet(self):
        if json.loads(self.db.execute("SELECT value FROM control WHERE key='stop'").fetchone()[0]):
            return None
        if self._unresolved():
            return None
        packets = [self._packet(row) for row in self.db.execute("SELECT * FROM packets WHERE status='QUEUED'")]
        ids = sorted({n for packet in packets for n in packet['node_ids']})
        # Only registered packet members are considered here; this does not
        # materialize every inventory row each time the runner asks for work.
        ranked = {x['node_id']: i for i, x in enumerate(self._ranked_nodes(node_ids=ids))}
        for packet in packets:
            if packet['descriptor'].get('mode') == 'runner-screening-generic-v1':
                for node in packet['node_ids']:
                    if self._generic_unattempted(node):
                        ranked.setdefault(node,len(ranked))
        eligible = [p for p in packets if all(n in ranked for n in p['node_ids'])]
        return min(eligible, key=lambda p:(min(ranked[n] for n in p['node_ids']),p['created'],p['packet_id'])) if eligible else None

    def start_packet(self, packet_id, owner, budget_id, max_seconds):
        reservation = _positive(max_seconds, 'max_seconds')
        if not owner:
            raise ValueError('owner required')
        with self._write():
            if json.loads(self.db.execute("SELECT value FROM control WHERE key='stop'").fetchone()[0]):
                raise ValueError('queue stopped')
            if self._unresolved():
                raise ValueError('unsafe inflight attempt requires terminal-proof checkpoint')
            row = self.db.execute('SELECT * FROM packets WHERE packet_id=?', (packet_id,)).fetchone()
            if not row or row['status'] != 'QUEUED':
                raise ValueError('packet not claimable')
            packet = self._packet(row)
            for node in packet['node_ids']:
                node_status=self.db.execute('SELECT status FROM nodes WHERE node_id=?', (node,)).fetchone()[0]
                if node_status=='RETEST_READY':
                    if len(packet['node_ids'])!=1:
                        raise ValueError('revalidated FAIL must remain a single-node packet')
                    review=self._pending_revalidation(node,row['descriptor_sha'],packet['descriptor'])
                    self.db.execute('UPDATE revalidation_reviews SET consumed=1 WHERE review_sha256=?',(review['review_sha256'],))
                elif node_status!='NOT_RUN' and not (packet['descriptor'].get('mode')=='runner-screening-generic-v1' and self._generic_unattempted(node)):
                    raise ValueError('packet contains observed node')
            budget = self.db.execute('SELECT * FROM budgets WHERE budget_id=?', (budget_id,)).fetchone()
            if not budget:
                raise ValueError('explicit finite budget required')
            used = self.db.execute('SELECT count(*),coalesce(sum(charged_seconds),0),coalesce(sum(node_count),0) FROM attempts WHERE budget_id=?',(budget_id,)).fetchone()
            if used[0]+1 > budget['max_attempts'] or used[1]+reservation > budget['max_seconds'] or used[2]+len(packet['node_ids']) > budget['max_nodes']:
                raise ValueError('phase budget exhausted')
            attempt = uuid.uuid4().hex; now = time.time()
            self.db.execute('INSERT INTO attempts(attempt_id,packet_id,owner,budget_id,status,started,reserved_seconds,charged_seconds,node_count) VALUES(?,?,?,?,?,?,?,?,?)',
                            (attempt,packet_id,owner,budget_id,'RUNNING',now,reservation,reservation,len(packet['node_ids'])))
            self.db.execute("UPDATE packets SET status='RUNNING' WHERE packet_id=?",(packet_id,))
            self.db.executemany("UPDATE nodes SET status='RUNNING' WHERE node_id=?",[(n,) for n in packet['node_ids']])
            self._event('START',{'attempt_id':attempt,'packet_id':packet_id,'owner':owner,'reserved_seconds':reservation})
        return dict(packet,attempt_id=attempt,owner=owner,budget_id=budget_id,reserved_seconds=reservation,started=now,status='RUNNING')

    def _owned(self, attempt_id, owner):
        row = self.db.execute('SELECT * FROM attempts WHERE attempt_id=?',(attempt_id,)).fetchone()
        if not row or row['status'] != 'RUNNING' or row['owner'] != owner:
            raise ValueError('attempt absent, terminal, or owned by another executor')
        return row

    def checkpoint(self, attempt_id, owner, data):
        text = _json(data)
        with self._write():
            row = self.db.execute('SELECT * FROM attempts WHERE attempt_id=?',(attempt_id,)).fetchone()
            if not row or row['owner'] != owner or row['status'] not in ('RUNNING','UNKNOWN'):
                raise ValueError('attempt absent, terminal, or owned by another executor')
            if row['status'] == 'UNKNOWN' and not self._terminal_proof(data):
                raise ValueError('UNKNOWN requires verified terminal-proof checkpoint')
            self.db.execute('UPDATE attempts SET checkpoint=? WHERE attempt_id=?',(text,attempt_id))
            self._event('CHECKPOINT',{'attempt_id':attempt_id,'data':data})
        return {'attempt_id':attempt_id,'checkpoint':data}

    def _generic_unattempted(self, node):
        row=self.db.execute('SELECT status FROM nodes WHERE node_id=?',(node,)).fetchone()
        if not row or row['status'] not in ('NOT_RUN','UNKNOWN','BLOCKED'):return False
        if self.db.execute('SELECT 1 FROM formal_history WHERE node_id=?',(node,)).fetchone():return False
        if self.db.execute('SELECT 1 FROM screening_history WHERE node_id=?',(node,)).fetchone():return False
        for r in self.db.execute('SELECT p.node_ids FROM attempts a JOIN packets p USING(packet_id)'):
            if node in json.loads(r[0]):return False
        for r in self.db.execute('SELECT node_results FROM external_observations'):
            if node in json.loads(r[0]):return False
        return True

    def register_screening_packet(self, d, descriptor_path, descriptor_sha):
        """Source-qualified generic eligibility never edits inventory applicability."""
        config=json.loads(Path(d['config']['path']).read_text())
        source_pins={r['path']:r['sha256'] for r in config['source_pins']}
        wrapper=dict(path=str(Path(descriptor_path).resolve()),mode='runner-screening-generic-v1')
        with self._write():
            old=self.db.execute('SELECT * FROM packets WHERE packet_id=?',(d['packet_id'],)).fetchone()
            if old:
                if old['descriptor_sha']!=descriptor_sha or json.loads(old['descriptor'])!=wrapper:
                    raise ValueError('generic packet identity immutable')
                return self._packet(old)
            occupied={n for r in self.db.execute("SELECT node_ids FROM packets WHERE status IN ('QUEUED','RUNNING')")for n in json.loads(r[0])}
            for node in d['nodes']:
                row=self.db.execute('SELECT * FROM nodes WHERE node_id=?',(node,)).fetchone()
                if not row:raise ValueError('generic node missing from inventory')
                metadata=json.loads(row['metadata'])
                source=str((Path(config['snapshot'])/node.split('::')[0]).resolve())
                if (metadata.get('official_test_sha256')!=source_pins.get(source) or
                    metadata.get('official_upstream_commit')!=d['upstream_commit']):
                    raise ValueError('generic inventory/source identity differs')
                if node in occupied:raise ValueError('node assigned to existing packet')
                if row['status']=='RETEST_READY':
                    if len(d['nodes'])!=1:raise ValueError('reviewed retry must remain single-node')
                    self._pending_revalidation(node,descriptor_sha,wrapper)
                elif not self._generic_unattempted(node):
                    raise ValueError('generic node already attempted/formal/ineligible; explicit repair review required')
            self.db.execute('INSERT INTO packets VALUES(?,?,?,?,?,?)',(d['packet_id'],_json(d['nodes']),_json(wrapper),descriptor_sha,'QUEUED',time.time()))
            self._event('REGISTER_GENERIC_SCREENING',dict(packet_id=d['packet_id'],formal_pass=False,inventory_classification_unchanged=True))
        return self._packet(self.db.execute('SELECT * FROM packets WHERE packet_id=?',(d['packet_id'],)).fetchone())

    def finish_screening_packet(self, attempt_id, owner, receipt_path, receipt):
        """Independent SCREENING ledger; no formal PASS/FAIL publication."""
        if receipt.get('schema')!='generic-screening-packet-result-v1' or receipt.get('formal_pass')is not False or receipt.get('safe_to_continue')is not True:
            raise ValueError('unsafe or foreign SCREENING receipt')
        with self._write():
            a=self._owned(attempt_id,owner)
            packet=self.db.execute('SELECT * FROM packets WHERE packet_id=?',(a['packet_id'],)).fetchone()
            if json.loads(packet['descriptor']).get('mode')!='runner-screening-generic-v1':raise ValueError('strict packet cannot consume SCREENING')
            nodes=json.loads(packet['node_ids']);rows=receipt['raw_rows']
            if len(rows)!=len(nodes) or {r['node']for r in rows}!=set(nodes):raise ValueError('SCREENING node scope differs')
            results={r['node']:('SCREENING_FAIL'if r['status']=='SCREENING_ASSERTION_FAIL'else'SCREENING_ATTEMPTED')for r in rows}
            overall='SCREENING_FAIL'if 'SCREENING_FAIL'in results.values()else'SCREENING_COMPLETED'
            now=time.time();elapsed=max(0.,now-a['started'])
            receipt_sha=hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest()
            self.db.execute('INSERT INTO screening_packet_results VALUES(?,?,?,?)',(attempt_id,str(receipt_path),receipt_sha,_json(receipt)))
            self.db.execute('UPDATE attempts SET status=?,ended=?,charged_seconds=?,node_results=?,evidence=? WHERE attempt_id=?',(overall,now,elapsed,_json(results),_json(str(receipt_path)),attempt_id))
            self.db.execute('UPDATE packets SET status=? WHERE packet_id=?',(overall,a['packet_id']))
            self.db.executemany('UPDATE nodes SET status=? WHERE node_id=?',[(v,n)for n,v in results.items()])
            rows_sha=hashlib.sha256(_json(rows).encode()).hexdigest()
            for row in rows:
                record=dict(config=receipt['config'],candidate=dict(framework_compat=receipt['framework'],adapter=receipt['adapter']),Core=dict(sha256=receipt['core_sha256']),rows_sha256=rows_sha,row=row,runner_attempt_id=attempt_id)
                observation=hashlib.sha256(_json(record).encode()).hexdigest()
                self.db.execute('INSERT INTO screening_history VALUES(?,?,?,?,?,?)',(observation,row['node'],str(receipt_path),receipt_sha,_json(record),now))
            self._event('FINISH_GENERIC_SCREENING',dict(attempt_id=attempt_id,status=overall,node_results=results,formal_pass=False,elapsed_seconds=elapsed))
        return dict(status=overall,formal_pass=False,actual_core_import_events=receipt['actual_core_import_events'],core_import_reservations=receipt['core_import_reservations'])

    def finish_packet(self, attempt_id, owner, status, node_results, evidence=None):
        if status not in TERMINAL - {'NOT_RUN'} or not isinstance(node_results,dict) or any(s not in TERMINAL for s in node_results.values()):
            raise ValueError('invalid terminal status/results')
        if ('PASS' in node_results.values() or status == 'PASS') and not evidence:
            raise ValueError('PASS observation requires executor evidence')
        with self._write():
            row = self._owned(attempt_id,owner)
            nodes = json.loads(self.db.execute('SELECT node_ids FROM packets WHERE packet_id=?',(row['packet_id'],)).fetchone()[0])
            if set(nodes) != set(node_results):
                raise ValueError('must account for every exact node')
            if status == 'PASS' and any(s != 'PASS' for s in node_results.values()):
                raise ValueError('packet PASS requires every node PASS')
            now = time.time(); elapsed=max(0.,now-row['started'])
            # A timeout cannot create extra budget. Actual overrun is recorded
            # at its real size and prevents further claims where cap is exceeded.
            charge = row['reserved_seconds'] if status == 'UNKNOWN' else elapsed
            self.db.execute('UPDATE attempts SET status=?,ended=?,charged_seconds=?,node_results=?,evidence=? WHERE attempt_id=?',
                            (status,now,charge,_json(node_results),_json(evidence),attempt_id))
            self.db.execute('UPDATE packets SET status=? WHERE packet_id=?',(status,row['packet_id']))
            self.db.executemany('UPDATE nodes SET status=? WHERE node_id=?',[(s,n) for n,s in node_results.items()])
            self._event('FINISH',{'attempt_id':attempt_id,'status':status,'node_results':node_results,'elapsed_seconds':elapsed,'budget_overrun':elapsed>row['reserved_seconds']})
        return {'attempt_id':attempt_id,'status':status,'elapsed_seconds':elapsed,'budget_overrun':elapsed>row['reserved_seconds']}

    def recover(self, owner=None, reason='interrupted'):
        """Explicit caller declaration of lost executor; never kill or poll it."""
        with self._write():
            rows = self.db.execute("SELECT * FROM attempts WHERE status='RUNNING'" + (' AND owner=?' if owner is not None else ''), (() if owner is None else (owner,))).fetchall()
            for row in rows:
                nodes=json.loads(self.db.execute('SELECT node_ids FROM packets WHERE packet_id=?',(row['packet_id'],)).fetchone()[0])
                result={n:'UNKNOWN' for n in nodes}
                checkpoint = json.loads(row['checkpoint'] or '{}')
                if not isinstance(checkpoint, dict):
                    checkpoint = {'previous_checkpoint': checkpoint}
                checkpoint.pop('terminal_proof', None)
                checkpoint['unknown_resolution_required'] = True
                self.db.execute("UPDATE attempts SET status='UNKNOWN',ended=?,node_results=?,checkpoint=? WHERE attempt_id=?",(time.time(),_json(result),_json(checkpoint),row['attempt_id']))
                self.db.execute("UPDATE packets SET status='UNKNOWN' WHERE packet_id=?",(row['packet_id'],))
                self.db.executemany("UPDATE nodes SET status='UNKNOWN' WHERE node_id=?",[(n,) for n in nodes])
                self._event('RECOVER_UNKNOWN',{'attempt_id':row['attempt_id'],'reason':reason,'reservation_retained':True})
        return {'recovered_unknown':len(rows),'automatic_retry':False}

    def import_external(self, descriptor_path, receipt_path):
        """Persist independently qualified legacy observations, never attempts.

        The runner must independently recompute its pinned strict verifier
        first. This storage boundary additionally checks provenance, every gate
        and every evidence pin and cannot clear an unresolved live attempt.
        """
        descriptor_path=Path(descriptor_path).resolve();receipt_path=Path(receipt_path).resolve()
        descriptor=json.loads(descriptor_path.read_text());receipt=json.loads(receipt_path.read_text())
        kind=descriptor.get('qualification_kind')
        if kind not in ('external-executed-legacy-packet','external-executed-single-pytest') or receipt.get('qualification_kind')!=kind or receipt.get('runner_attempt_created')is not False:
            raise ValueError('external provenance missing; cannot manufacture runner attempts')
        nodes=descriptor['nodes'];results=receipt.get('nodes',[])
        if len(results)!=len(nodes) or {r['node_id']for r in results}!=set(nodes):
            raise ValueError('external exact node set differs')
        if receipt.get('safe_to_continue')is not True or receipt.get('controller_natural_exit')is not True:
            raise ValueError('external terminal safety incomplete')
        for key in ('framework','adapter','upstream_commit','core_sha256','physical_device','v2_lock_sha256'):
            if descriptor.get(key)!=receipt.get(key):raise ValueError('external candidate identity differs')
        gates=('original_assertions','exact_acl_callsite','zero_fallback','device_residency','source_identity','isolation','natural_exit','cache_integrity')
        for row in results:
            if row.get('official_function_entered')is not True or row.get('extra_compute_used_for_acceptance')is not False:
                raise ValueError('external original function provenance incomplete')
            if row.get('status')=='PASS':
                if not all(row.get('checks',{}).get(k)is True for k in gates):
                    raise ValueError('external strict PASS gates incomplete')
            elif not (kind=='external-executed-single-pytest' and row.get('status')=='FAIL'
                      and row.get('failure_class')=='EVIDENCE_NOT_PRODUCT'
                      and row.get('checks',{}).get('original_assertions')is False):
                raise ValueError('unqualified external failure classification')
            if not row.get('evidence'):raise ValueError('external raw evidence absent')
            for pin in row['evidence']:
                p=Path(pin['path'])
                if not p.is_absolute()or hashlib.sha256(p.read_bytes()).hexdigest()!=pin['sha256']:raise ValueError('external raw evidence pin differs')
        ds=hashlib.sha256(descriptor_path.read_bytes()).hexdigest();rs=hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        observation=hashlib.sha256((ds+rs).encode()).hexdigest()
        with self._write():
            if self._unresolved():raise ValueError('unsafe inflight attempt cannot be cleared by external import')
            if self.db.execute('SELECT 1 FROM external_observations WHERE observation_id=?',(observation,)).fetchone():
                return {'observation_id':observation,'already_imported':True,'runner_attempt_created':False}
            for node in nodes:
                if not self.db.execute('SELECT 1 FROM nodes WHERE node_id=?',(node,)).fetchone():raise ValueError('external node absent from imported inventory')
            self.db.execute('INSERT INTO external_observations VALUES(?,?,?,?,?,?,?,?)',
                            (observation,descriptor['packet_id'],str(descriptor_path),ds,str(receipt_path),rs,time.time(),_json({r['node_id']:r['status']for r in results})))
            for row in results:
                status='EXTERNAL_PASS' if row['status']=='PASS' else 'EXTERNAL_FAIL'
                self.db.execute("UPDATE nodes SET status=? WHERE node_id=? AND status NOT IN ('FORMAL_PASS','FORMAL_FAIL')",(status,row['node_id']))
            self._event('EXTERNAL_QUALIFICATION_IMPORT',{'observation_id':observation,'packet_id':descriptor['packet_id'],'receipt_sha256':rs,'runner_attempt_created':False})
        return {'observation_id':observation,'external_nodes':len(nodes),'runner_attempt_created':False,'already_imported':False}

    def import_screening_history(self, manifest_path, manifest_sha):
        """Exclusion/review only; never acceptance, runner attempt or retry authority."""
        from npu_screen_history import verify_manifest, canonical
        manifest_path=Path(manifest_path)
        manifest=verify_manifest(manifest_path,manifest_sha)
        added=0
        with self._write():
            if self._unresolved():
                raise ValueError('unsafe inflight attempt cannot be changed by screening history')
            for phase in manifest['phases']:
                source_pins={p['path']:p['sha256'] for p in phase['source_pins']}
                for raw in phase['rows']:
                    node=raw['node'];old=self.db.execute('SELECT * FROM nodes WHERE node_id=?',(node,)).fetchone()
                    if old is None:
                        raise ValueError('generic history node absent from inventory: '+node)
                    metadata=json.loads(old['metadata'])
                    source=str(Path(phase['snapshot'])/node.split('::')[0])
                    source_sha=source_pins.get(source)
                    if (not isinstance(source_sha,str) or len(source_sha)!=64 or
                            any(c not in '0123456789abcdef'for c in source_sha) or
                            metadata.get('official_upstream_commit')!=phase['upstream_commit'] or
                            metadata.get('official_test_sha256')!=source_sha):
                        raise ValueError('generic history original source/upstream differs')
                    if old['status']=='RUNNING':
                        raise ValueError('cannot import screening history over running node')
                    record=dict(config=phase['config'],database=phase['database'],candidate=phase['candidate'],
                                Core=phase['Core'],rows_sha256=phase['rows_sha256'],row=raw)
                    observation=hashlib.sha256(canonical(record).encode()).hexdigest()
                    if self.db.execute('SELECT 1 FROM screening_history WHERE observation_id=?',(observation,)).fetchone():
                        continue
                    self.db.execute('INSERT INTO screening_history VALUES(?,?,?,?,?,?)',
                        (observation,node,str(manifest_path),manifest_sha,_json(record),time.time()))
                    if old['status'] in ('NOT_RUN','UNKNOWN','BLOCKED','NOT_APPLICABLE','SCREENING_ATTEMPTED','SCREENING_FAIL'):
                        status='SCREENING_FAIL' if raw['status']=='SCREENING_ASSERTION_FAIL' else 'SCREENING_ATTEMPTED'
                        # A later incomplete attempt never erases a recorded assertion failure.
                        if old['status']=='SCREENING_FAIL':status='SCREENING_FAIL'
                        self.db.execute('UPDATE nodes SET status=? WHERE node_id=?',(status,node))
                    added+=1
            self._event('SCREENING_HISTORY_IMPORT',dict(path=str(manifest_path),sha256=manifest_sha,
                        observations_added=added,formal_pass=False,runner_attempts_created=False))
        return dict(observations_added=added,formal_pass=False,runner_attempts_created=False,
                    unique_attempted_nodes=self.db.execute('SELECT count(DISTINCT node_id) FROM screening_history').fetchone()[0])

    def family_plan(self, limit=100, batch_size=50):
        """Group planning hints only; reviewed packets remain the execution boundary."""
        _positive(batch_size,'batch_size',True)
        if batch_size>1000:raise ValueError('finite planning batch size required')
        groups={}
        for row in self.candidates(limit):
            family=row['metadata'].get('module') or row['node_id'].split('::')[0]
            groups.setdefault(family,[]).append(row)
        return dict(schema='screening-family-plan-v1',execution_qualified=False,
                    batches=[dict(family=family,nodes=[r['node_id']for r in rows[i:i+batch_size]],
                                  new_functions=sorted({r['function_id']for r in rows[i:i+batch_size]if r['new_function']}),
                                  qualification='NEEDS_REVIEWED_COMPATIBLE_PACKET_AND_VALID_AUTHORITY')
                             for family,rows in groups.items()for i in range(0,len(rows),batch_size)])

    def request_stop(self, reason=''):
        with self._write():
            self.db.execute("UPDATE control SET value='true' WHERE key='stop'")
            self._event('STOP',{'reason':reason})
        return {'stopped':True,'running_attempts_terminated':False}

    def _reviewed_resource_abort_node(self, attempt_id, node):
        rows=self.db.execute("SELECT payload FROM events WHERE kind='RESOURCE_ABORT_REVIEW'").fetchall()
        for row in rows:
            record=json.loads(row[0])
            if record.get('attempt_id')!=attempt_id or node not in record.get('nodes',[]):continue
            path=Path(record.get('proof_path',''))
            if not path.is_absolute() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=record.get('proof_sha256'):
                raise ValueError('reviewed prior resource-abort proof changed')
            proof=json.loads(path.read_text())
            if (proof.get('schema')!='resource-aborted-before-pytest-terminal-proof-v1' or
                proof.get('status')!='PASS_SAFETY_ONLY_ORIGINAL_ABORT_PRESERVED' or
                Path(proof.get('queue_path','')).resolve()!=Path(self.path).resolve() or
                proof.get('attempt_id')!=attempt_id or proof.get('official_tests_entered')is not False or
                proof.get('original_test_result')!='NOT_RUN' or proof.get('original_resource_abort_preserved')is not True):
                raise ValueError('reviewed prior resource-abort proof scope changed')
            prior=self.db.execute('SELECT * FROM attempts WHERE attempt_id=?',(attempt_id,)).fetchone()
            if not prior or prior['status']!='UNKNOWN' or not self._terminal_proof(json.loads(prior['checkpoint']or'{}')):
                raise ValueError('reviewed prior resource-abort lost strict terminal proof')
            terminal=json.loads(prior['checkpoint'])['terminal_proof']
            if terminal['evidence_path']!=str(path) or terminal['evidence_sha256']!=record['proof_sha256']:
                raise ValueError('reviewed prior resource-abort checkpoint differs')
            return True
        return False

    def supersede_unexecuted_phase(self, phase_path, proof_path, proof_sha):
        """Release only pinned, terminal, pre-execute Host-rejected occupancy.

        This never requeues an old packet, clears stop, consumes a new review,
        forgives an attempt/import reservation, or awards hardware acceptance.
        """
        def reject(message):
            raise ValueError('unexecuted phase supersession: '+message)
        def checked(item):
            if not isinstance(item,dict):reject('missing evidence pin')
            p=Path(item.get('path',''))
            if not p.is_absolute() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item.get('sha256'):
                reject('evidence pin changed: '+str(p))
            return p
        def read(path):return json.loads(Path(path).read_text())
        def absent_or_reused(who):
            pid=who.get('pid');uid=who.get('uid');start=who.get('start_ticks')
            if type(pid)is not int or pid<=0 or uid!=os.getuid():reject('owner process identity incomplete')
            try:
                root=Path('/proc')/str(pid);fields=(root/'stat').read_text().rsplit(')',1)[1].split()
                if type(start)is not int:reject('existing PID lacks original start identity')
                if root.stat().st_uid==uid and int(fields[19])==start and fields[0]!='Z':reject('owner process remains live')
            except(FileNotFoundError,ProcessLookupError):pass
        phase_path=Path(phase_path).resolve();phase_sha=hashlib.sha256(phase_path.read_bytes()).hexdigest()
        proof_path=checked(dict(path=str(Path(proof_path).resolve()),sha256=proof_sha));proof=read(proof_path)
        if proof.get('schema')!='unexecuted-npu-phase-supersession-proof-v1':reject('unknown proof schema')
        if checked(proof.get('phase'))!=phase_path or proof['phase']['sha256']!=phase_sha:reject('foreign phase proof')
        if Path(proof.get('queue_path','')).resolve()!=Path(self.path).resolve():reject('proof names another queue')
        if type(proof.get('original_core_imports'))is not int or proof['original_core_imports']!=0 or proof.get('execute_step_called')is not False:
            reject('original Core/execute status is not zero')
        lifecycle=read(checked(proof.get('lifecycle')))
        if lifecycle.get('schema')!='unexecuted-npu-phase-lifecycle-v1' or lifecycle.get('phase_sha256')!=phase_sha:
            reject('foreign lifecycle proof')
        if type(lifecycle.get('original_core_imports'))is not int or lifecycle['original_core_imports']!=0 or lifecycle.get('execute_step_called')is not False:
            reject('lifecycle contains hardware execution')
        phase=read(phase_path);ids=phase.get('ordered_packet_ids')
        if phase.get('schema')!='finite-npu-screening-phase-v1' or not isinstance(ids,list) or not ids or len(ids)!=len(set(ids)):
            reject('exact ordered phase packets required')
        records=proof.get('packets',[])
        if not isinstance(records,list) or [r.get('packet_id')for r in records]!=ids:reject('proof must account for every phase packet in order')
        owners=lifecycle.get('owners',[])
        if not isinstance(owners,list):reject('owner terminal evidence missing')
        owner_map={r.get('attempt_id'):r for r in owners}
        if len(owner_map)!=len(owners):reject('duplicate owner lifecycle')
        restored={};blocked=[];expected_attempts=set()
        with self._write():
            if self._unresolved():reject('RUNNING/UNKNOWN unresolved attempt exists')
            rows=self.db.execute('SELECT * FROM packets').fetchall()
            by_id={r['packet_id']:r for r in rows}
            phase_descriptors=phase.get('descriptor_sha256',[])
            if len(phase_descriptors)!=len(ids) or len(set(phase_descriptors))!=len(ids):reject('phase descriptor scope is ambiguous')
            bound=[]
            for record in records:
                packet_id=record['packet_id'];row=by_id.get(packet_id)
                if row is None or row['status']not in ('QUEUED','BLOCKED'):reject('packet is not unexecuted queued/Host-blocked')
                packet=self._packet(row);dpath=checked(record.get('descriptor'));d=read(dpath)
                if row['descriptor_sha']!=record['descriptor']['sha256'] or row['descriptor_sha']not in phase_descriptors:
                    reject('phase/registered descriptor SHA differs')
                bound.append(row['descriptor_sha'])
                registered=packet['descriptor']
                if (isinstance(registered,str) and Path(registered).resolve()!=dpath.resolve()) or (isinstance(registered,dict) and registered!={'path':str(dpath)} and registered!=d):
                    reject('registered descriptor source differs')
                if d.get('packet_id')!=packet_id or d.get('nodes')!=packet['node_ids']:reject('descriptor exact node scope differs')
                root=Path(d.get('packet_root',d.get('legacy_packet_root','')))
                if not root.is_absolute() or not root.is_dir():reject('packet root missing')
                if (root/'ROOT_GO.json').exists() or (root/'once-intent.json').exists():reject('backend execution marker exists')
                execution=root/'execution'
                if not execution.is_dir() or any(execution.iterdir()):reject('backend execution directory is not empty')
                attempts=self.db.execute('SELECT * FROM attempts WHERE packet_id=?',(packet_id,)).fetchall()
                if row['status']=='QUEUED':
                    if attempts or record.get('attempt_id')is not None or record.get('host_files'):reject('queued packet has execution/attempt evidence')
                else:
                    if len(attempts)!=1:reject('Host-blocked packet lacks one exact attempt')
                    attempt=attempts[0];aid=attempt['attempt_id'];expected_attempts.add(aid)
                    if attempt['budget_id']!=phase_sha or attempt['status']!='BLOCKED' or attempt['ended']is None or record.get('attempt_id')!=aid:
                        reject('attempt is not terminal Host rejection in this phase')
                    terminal=owner_map.get(aid,{})
                    if terminal.get('owner')!=attempt['owner'] or terminal.get('terminal')is not True or type(terminal.get('exit_code'))is not int:
                        reject('original scheduler terminal proof incomplete')
                    who=terminal.get('process',{});parts=attempt['owner'].split(':')
                    if len(parts)!=3 or parts[0]!=str(who.get('uid')) or parts[1]!=str(who.get('pid')):reject('owner PID/UID differs')
                    absent_or_reused(who)
                    checkpoint=json.loads(attempt['checkpoint']or'{}');folder=Path(checkpoint.get('folder',''))
                    if not folder.is_absolute() or checkpoint.get('pid')!=who['pid'] or checkpoint.get('phase_sha256')!=phase_sha or checkpoint.get('descriptor_sha256')!=row['descriptor_sha']:
                        reject('attempt checkpoint identity differs')
                    if any(folder.glob('execute.*')) or any(folder.glob('verify.*')) or (folder/'accepted.json').exists():reject('runner execute/acceptance marker exists')
                    evidence={str(checked(p)):p for p in record.get('host_files',[])}
                    actual={str(p)for p in folder.rglob('*')if p.is_file()}
                    if set(evidence)!=actual:reject('Host file pin coverage incomplete')
                    required=['STOP.json']+[step+suffix for step in ('preflight','admission')for suffix in ('.process.json','.exit.json','.stdout','.stderr')]
                    if any(str(folder/name)not in evidence for name in required):reject('original Host stage evidence missing')
                    stop_path=Path(json.loads(attempt['evidence']or'null'))
                    if stop_path!=folder/'STOP.json':reject('attempt evidence is not original STOP')
                    stop=read(stop_path)
                    try:
                        expr=ast.parse(stop['error'],mode='eval').body
                        host_rejection=(isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id=='HostRejection'
                            and len(expr.args)==1 and not expr.keywords and isinstance(expr.args[0],ast.Constant)
                            and expr.args[0].value=='admission rejected packet before device execution')
                    except(SyntaxError,KeyError,TypeError):host_rejection=False
                    if not host_rejection or stop.get('scope')!='PACKET' or stop.get('automatic_retry')is not False:reject('STOP is not original admission HostRejection')
                    for step in ('preflight','admission'):
                        proc=read(folder/(step+'.process.json'));end=read(folder/(step+'.exit.json'))
                        if proc.get('argv')!=end.get('argv') or end.get('argv')!=d.get(step):reject('Host stage command differs')
                        if type(end.get('exit_code'))is not int or (step=='preflight' and end['exit_code']!=0)or(step=='admission' and end['exit_code']==0):reject('Host stage exit status differs')
                        pid=proc.get('pid')
                        if type(pid)is not int or pid<=0 or (Path('/proc')/str(pid)).exists():reject('Host stage process is not absent')
                for node in packet['node_ids']:
                    history=[json.loads(r[0])for r in self.db.execute('SELECT record FROM formal_history WHERE node_id=?',(node,))]
                    statuses={r.get('status')for r in history}
                    if not {'PASS','FAIL'}&statuses:
                        if any(node in json.loads(r[0])for r in self.db.execute('SELECT node_results FROM external_observations')):reject('unaccepted historical device observation cannot become NOT_RUN')
                        other=self.db.execute('SELECT a.attempt_id,p.node_ids FROM attempts a JOIN packets p USING(packet_id) WHERE a.packet_id!=?',(packet_id,)).fetchall()
                        if any(node in json.loads(r['node_ids']) and not self._reviewed_resource_abort_node(r['attempt_id'],node)for r in other):
                            reject('another unreviewed historical attempt cannot become NOT_RUN')
                    restored[node]='FORMAL_PASS'if'PASS'in statuses else'FORMAL_FAIL'if'FAIL'in statuses else'NOT_RUN'
                blocked.append(packet_id)
            if set(bound)!=set(phase_descriptors) or set(owner_map)!=expected_attempts:reject('phase/lifecycle scope incomplete')
            for packet_id in blocked:self.db.execute("UPDATE packets SET status='BLOCKED' WHERE packet_id=?",(packet_id,))
            self.db.executemany('UPDATE nodes SET status=? WHERE node_id=?',[(status,node)for node,status in restored.items()])
            self._event('SUPERSEDE_UNEXECUTED_PHASE',dict(phase_path=str(phase_path),phase_sha256=phase_sha,
                proof_path=str(proof_path),proof_sha256=proof_sha,blocked_packets=blocked,restored_nodes=restored,
                attempts_preserved=True,reviews_preserved=True,import_reservations_preserved=True,stop_flag_preserved=True))
        return dict(status='SUPERSEDED_UNEXECUTED_PHASE',blocked_packets=blocked,restored_nodes=restored,
                    automatic_retry=False,stop_flag_cleared=False,budgets_reset=False)

    def retire_unstarted_packets(self, packet_ids, proof_path, proof_sha):
        """Release queued occupancy after independently proven safe phase stop.

        Previously executed nodes and all attempt/review budgets stay intact.
        """
        proof=Path(proof_path)
        if not proof.is_absolute() or hashlib.sha256(proof.read_bytes()).hexdigest()!=proof_sha:
            raise ValueError('terminal proof pin differs')
        value=json.loads(proof.read_text())
        if not self._terminal_proof(dict(terminal_proof=dict(
                controller_terminal=value.get('controller_terminal'),
                owned_processes_absent=value.get('owned_processes_absent'),
                resource_lock_released=value.get('resource_lock_released'),
                evidence_path=str(proof),evidence_sha256=proof_sha))):
            raise ValueError('complete safe terminal proof required')
        if not packet_ids or len(set(packet_ids))!=len(packet_ids):
            raise ValueError('distinct queued packet IDs required')
        with self._write():
            for packet_id in packet_ids:
                row=self.db.execute('SELECT * FROM packets WHERE packet_id=?',(packet_id,)).fetchone()
                if row is None or row['status']!='QUEUED' or self.db.execute('SELECT 1 FROM attempts WHERE packet_id=?',(packet_id,)).fetchone():
                    raise ValueError('only never-attempted queued packets may retire')
                packet=self._packet(row);descriptor=packet['descriptor']
                if not isinstance(descriptor,dict) or set(descriptor)!={'path'}:
                    raise ValueError('exact descriptor path required')
                path=Path(descriptor['path'])
                if hashlib.sha256(path.read_bytes()).hexdigest()!=row['descriptor_sha']:
                    raise ValueError('queued descriptor changed')
                d=json.loads(path.read_text());root=Path(d['packet_root'])
                if (root/'ROOT_GO.json').exists() or not (root/'execution').is_dir() or any((root/'execution').iterdir()):
                    raise ValueError('queued packet has device execution markers')
                if d['nodes']!=packet['node_ids']:
                    raise ValueError('queued node scope changed')
                if any(self.db.execute('SELECT status FROM nodes WHERE node_id=?',(node,)).fetchone()[0]!='NOT_RUN'for node in packet['node_ids']):
                    raise ValueError('retirement cannot reset an observed node')
            for packet_id in packet_ids:
                self.db.execute("UPDATE packets SET status='BLOCKED' WHERE packet_id=?",(packet_id,))
            self._event('RETIRE_UNSTARTED_PACKETS',dict(packet_ids=packet_ids,proof_path=str(proof),proof_sha256=proof_sha,
                node_states_unchanged=True,budgets_unchanged=True,automatic_retry=False))
        return dict(retired=packet_ids,node_states_unchanged=True,budgets_unchanged=True)

    def resume(self):
        with self._write():
            self.db.execute("UPDATE control SET value='false' WHERE key='stop'")
            self._event('RESUME',{'unknown_requeued':False})
        return {'stopped':False,'unknown_requeued':False}

    def summary(self):
        return {'nodes':dict(self.db.execute('SELECT status,count(*) FROM nodes GROUP BY status')),
                'packets':dict(self.db.execute('SELECT status,count(*) FROM packets GROUP BY status')),
                'unresolved_attempts':self._unresolved(),
                'attempts':self.db.execute('SELECT count(*) FROM attempts').fetchone()[0],
                'external_observations':self.db.execute('SELECT count(*) FROM external_observations').fetchone()[0],
                'screening_history':dict(observations=self.db.execute('SELECT count(*) FROM screening_history').fetchone()[0],
                    unique_nodes=self.db.execute('SELECT count(DISTINCT node_id) FROM screening_history').fetchone()[0],
                    formal_pass_promotions=0),
                'stopped':json.loads(self.db.execute("SELECT value FROM control WHERE key='stop'").fetchone()[0]),
                'budgets':[dict(x) for x in self.db.execute('''SELECT b.*,count(a.attempt_id) AS used_attempts,
                  coalesce(sum(a.charged_seconds),0) AS charged_seconds,coalesce(sum(a.node_count),0) AS used_nodes
                  FROM budgets b LEFT JOIN attempts a USING(budget_id) GROUP BY b.budget_id''')]}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--db',required=True)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('import');p.add_argument('--inventory',required=True);p.add_argument('--ledger',required=True)
    p=sub.add_parser('review');p.add_argument('--node',required=True);p.add_argument('--evidence',required=True);p.add_argument('--sha256',required=True)
    p=sub.add_parser('revalidate');p.add_argument('--node',required=True);p.add_argument('--evidence',required=True);p.add_argument('--sha256',required=True)
    sub.add_parser('summary');p=sub.add_parser('candidates');p.add_argument('--limit',type=int,default=100)
    p=sub.add_parser('budget');p.add_argument('--id',required=True);p.add_argument('--max-attempts',type=int,required=True);p.add_argument('--max-seconds',type=float,required=True);p.add_argument('--max-nodes',type=int,required=True)
    p=sub.add_parser('register');p.add_argument('--id',required=True);p.add_argument('--node',action='append',required=True);p.add_argument('--descriptor',required=True)
    sub.add_parser('next');p=sub.add_parser('start');p.add_argument('--packet',required=True);p.add_argument('--owner',required=True);p.add_argument('--budget',required=True);p.add_argument('--max-seconds',type=float,required=True)
    p=sub.add_parser('finish');p.add_argument('--attempt',required=True);p.add_argument('--owner',required=True);p.add_argument('--status',required=True);p.add_argument('--results',required=True);p.add_argument('--evidence')
    p=sub.add_parser('checkpoint');p.add_argument('--attempt',required=True);p.add_argument('--owner',required=True);p.add_argument('--data',required=True)
    p=sub.add_parser('stop');p.add_argument('--reason',default='');sub.add_parser('resume')
    p=sub.add_parser('recover');p.add_argument('--owner');p.add_argument('--reason',default='interrupted')
    args=parser.parse_args(argv);store=Store(args.db)
    try:
        if args.action=='import':result=store.import_inventory(args.inventory,args.ledger)
        elif args.action=='review':result=store.review_readiness(args.node,args.evidence,args.sha256)
        elif args.action=='revalidate':result=store.review_revalidation(args.node,args.evidence,args.sha256)
        elif args.action=='summary':result=store.summary()
        elif args.action=='candidates':result=store.candidates(args.limit)
        elif args.action=='budget':result=store.configure_budget(args.id,args.max_attempts,args.max_seconds,args.max_nodes)
        elif args.action=='register':
            payload=Path(args.descriptor).read_bytes();result=store.register_packet(args.id,args.node,json.loads(payload),hashlib.sha256(payload).hexdigest())
        elif args.action=='next':result=store.next_packet()
        elif args.action=='start':result=store.start_packet(args.packet,args.owner,args.budget,args.max_seconds)
        elif args.action=='finish':result=store.finish_packet(args.attempt,args.owner,args.status,json.loads(Path(args.results).read_text()),args.evidence)
        elif args.action=='checkpoint':result=store.checkpoint(args.attempt,args.owner,json.loads(args.data))
        elif args.action=='stop':result=store.request_stop(args.reason)
        elif args.action=='resume':result=store.resume()
        else:result=store.recover(args.owner,args.reason)
        print(_json(result));return 0
    except (ValueError,sqlite3.Error,OSError,json.JSONDecodeError) as exc:
        print(_json({'error':str(exc)}));return 2
    finally:store.close()


if __name__=='__main__':
    raise SystemExit(main())

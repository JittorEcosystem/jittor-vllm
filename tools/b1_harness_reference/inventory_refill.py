"""Bounded, reviewed Inventory refill; no GPU launch or receipt interpretation.

Called under the existing controller ownership lock, immediately before choose().
UNKNOWN is never execution approval; DEFERRED is never a pytest FAIL. A changed
Framework/Adapter identity requires a distinct policy and scheduler version.
"""
import collections
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verified_json(ref):
    path = Path(ref['path'])
    if file_sha(path) != ref['sha256']:
        raise ValueError('REFILL_EVIDENCE_HASH_MISMATCH: ' + str(path))
    return json.loads(path.read_text())


def actual_calls(value):
    """Only explicit completed CALL reports, not a mentioned node or collection."""
    found = set()
    if isinstance(value, dict):
        node = value.get('nodeid', value.get('node'))
        phase = value.get('when', value.get('phase'))
        outcome = value.get('outcome', value.get('status'))
        if (isinstance(node, str) and node.startswith('tests/') and '::' in node
                and phase == 'call' and outcome in ('passed', 'failed')):
            found.add(node)
        for item in value.values():
            found.update(actual_calls(item))
    elif isinstance(value, list):
        for item in value:
            found.update(actual_calls(item))
    return found


def recorded_ids(value):
    # Conservative historical de-dup only; a mention is NOT an actual CALL.
    if isinstance(value, str):
        return {value} if value.startswith('tests/') and '::' in value and '\n' not in value else set()
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.update(recorded_ids(key))
            found.update(recorded_ids(item))
    elif isinstance(value, list):
        for item in value:
            found.update(recorded_ids(item))
    return found


def load_history(refs):
    calls, mentions, seen = set(), set(), {}
    pending = list(refs)
    while pending:
        ref = pending.pop()
        path = str(Path(ref['path']).resolve())
        if path in seen:
            if seen[path]['sha256'] != ref['sha256']:
                raise ValueError('REFILL_HISTORY_CONFLICT')
            continue
        value = verified_json(ref)
        seen[path] = ref
        calls.update(actual_calls(value))
        mentions.update(recorded_ids(value))
        for path_key, hash_key in (('parent_delta', 'parent_delta_sha256'), ('parent_index', 'parent_sha256')):
            if value.get(path_key):
                pending.append({'path': value[path_key], 'sha256': value[hash_key]})
    return calls, mentions, list(seen.values())


def match(rule, node):
    # Explicit lists OR a reviewed bounded regular expression; never glob all.
    return (node in rule.get('node_ids', []) or
            bool(rule.get('node_regex') and re.fullmatch(rule['node_regex'], node)))


def validate_policy(policy, cfg):
    if policy.get('schema') != 'b1-reviewed-inventory-refill-v1':
        raise ValueError('REFILL_POLICY_SCHEMA')
    if policy['exact_source_identity'] != cfg['exact_source_identity']:
        raise ValueError('REFILL_SOURCE_IDENTITY_CHANGED')
    for rule in policy.get('rules', []):
        if rule.get('decision') not in ('APPROVED', 'DEFERRED'):
            raise ValueError('REFILL_RULE_DECISION')
        if not rule.get('reason') or not rule.get('evidence'):
            raise ValueError('REFILL_UNREVIEWED_RULE')
        for ref in rule['evidence']:
            verified_json(ref)
        if rule['decision'] == 'APPROVED':
            if (not rule.get('source_sha256_by_path') or not rule.get('device')
                    or not rule.get('compatibility_key') or
                    not 0 <= int(rule.get('priority', -1)) <= 4):
                raise ValueError('REFILL_APPROVAL_INCOMPLETE')
            maximum = int(cfg['resource_policy']['max_own_MiB'])
            if not 0 < int(rule.get('reviewed_max_own_MiB', 0)) <= maximum:
                raise ValueError('REFILL_RESOURCE_BOUND_NOT_REVIEWED')
    return policy


def resolve_source(cfg, path):
    path = Path(path)
    return path if path.is_absolute() else Path(cfg['adapter_worktree']) / 'upstream' / 'vllm' / path


def rule_source_ok(rule, cfg, cache):
    for path, expected in rule.get('source_sha256_by_path', {}).items():
        if path not in cache:
            try:
                cache[path] = file_sha(resolve_source(cfg, path))
            except OSError:
                cache[path] = None
        if cache[path] != expected:
            return False
    return True


def classify(row, history, current, rules, cfg, cache, historical_mentions=None):
    node = row['official_node_id']
    if node in history:
        return 'HISTORICAL_CALL', 'ACTUAL_CALL_ALREADY_OBSERVED_NO_AUTOMATIC_RERUN', None
    if node in (historical_mentions or set()):
        return 'HISTORICAL_RECORDED_ID', 'HISTORICAL_ID_RECORDED_REQUIRES_REVIEW_NOT_A_CALL_CLAIM', None
    # A terminal scheduler result remains terminal, including failed candidates.
    if any(r['attempts'] > 0 or r['state'] in ('STRICT_PASS', 'FAIL', 'RUNNING', 'RESERVED', 'RAW_PASS', 'PENDING', 'INTERRUPTED') for r in current):
        return 'CURRENT_TRACKED', 'CURRENT_TASK_OR_ATTEMPT_PRESERVED', None
    if any(r['state'] == 'BLOCKED' and not (r.get('reason') or '').startswith(('EXECUTION_APPLICABILITY_NOT_REVIEWED', 'REFILL_')) for r in current):
        return 'DEFERRED', 'EXISTING_EXPLICIT_BLOCK_PRESERVED', None
    applicable = [r for r in rules if match(r, node)]
    blocked = [r for r in applicable if r['decision'] == 'DEFERRED']
    if blocked:
        return 'DEFERRED', blocked[0]['reason'], blocked[0]
    approved = [r for r in applicable if r['decision'] == 'APPROVED']
    if len(approved) != 1:
        return 'REVIEW_REQUIRED', ('CONFLICTING_APPROVAL_RULES' if approved else 'NO_REVIEWED_BOUNDED_EXECUTION_DOMAIN'), None
    rule = approved[0]
    source_map = rule['source_sha256_by_path']
    if source_map.get(row['file']) != row['source_sha256'] or not rule_source_ok(rule, cfg, cache):
        return 'REVIEW_REQUIRED', 'REVIEWED_SOURCE_BYTES_CHANGED', None
    if row.get('upstream') != cfg['exact_source_identity']['upstream_commit']:
        return 'REVIEW_REQUIRED', 'INVENTORY_UPSTREAM_IDENTITY_CHANGED', None
    return 'ELIGIBLE', rule['reason'], rule


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


def refill(h):
    """Return complete screening summary; mutate only zero-attempt BLOCKED tasks.

    Existing controller source_gate() is still mandatory. This helper does not
    substitute static resource estimates for actual backend GPU admission.
    """
    policy_path = h.cfg.get('inventory_refill_policy')
    if not policy_path:
        return {'status': 'REFILL_NOT_CONFIGURED', 'added': 0}
    pending = h.db.execute("SELECT count(*) FROM tasks WHERE version=? AND state IN ('PENDING','RAW_PASS')", (h.version,)).fetchone()[0]
    policy = validate_policy(json.loads(Path(policy_path).read_text()), h.cfg)
    if pending >= int(policy.get('low_water_nodes', 100)):
        return {'status': 'RESERVE_ABOVE_LOW_WATER', 'added': 0, 'pending': pending}
    root = h.root / 'inventory_refill'
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'scanner.lock').open('a+') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = set()
        with open(h.cfg['historical_matrix']) as stream:
            for r in csv.DictReader(stream):
                if int(r.get('actual_CALL_instances') or 0) > 0:
                    history.add(r['official_node_id'])
        # The full PART52 chain is a required frozen evidence input. Caller
        # supplies all refs, not just newest delta or a Run ID.
        refs = policy.get('history_chain', [])
        if not refs and policy.get('require_history_chain', True):
            raise ValueError('REFILL_FULL_HISTORY_CHAIN_REQUIRED')
        chain_calls, history_mentions, verified_refs = load_history(refs)
        history.update(chain_calls)
        for r in h.db.execute('SELECT node,payload FROM raw_results'):
            payload = json.loads(r['payload'])
            if payload.get('call') in ('passed', 'failed'):
                history.add(r['node'])
        current = collections.defaultdict(list)
        for r in h.db.execute('SELECT * FROM tasks WHERE version=?', (h.version,)):
            current[r['node']].append(dict(r))
        cache, records, chosen = {}, [], []
        with open(h.cfg['inventory']) as stream:
            for row in csv.DictReader(stream):
                state, reason, rule = classify(row, history, current[row['official_node_id']], policy.get('rules', []), h.cfg, cache, history_mentions)
                record = {'node': row['official_node_id'], 'file': row['file'], 'classification': state, 'reason': reason, 'source_sha256': row['source_sha256']}
                if rule:
                    record['rule_id'] = rule['rule_id']
                records.append(record)
                if state == 'ELIGIBLE':
                    chosen.append((int(rule['priority']), row['official_node_id'], row, rule))
        target = max(int(policy.get('target_reserve_nodes', 500)) - pending, 0)
        added = 0
        h.db.execute('BEGIN IMMEDIATE')
        try:
            for _, node, row, rule in sorted(chosen)[:target]:
                existing = [dict(r) for r in h.db.execute('SELECT * FROM tasks WHERE version=? AND node=?', (h.version, node))]
                # Recheck within the write transaction; an intervening actual
                # attempt or explicit reviewed block is never overwritten.
                if any(r['attempts'] or r['state'] != 'BLOCKED' or not (r.get('reason') or '').startswith(('EXECUTION_APPLICABILITY_NOT_REVIEWED','REFILL_')) for r in existing):
                    continue
                device = rule['device']
                key = digest([h.version, node, device])
                historical = canonical({'inventory': row, 'review': rule, 'refill_policy_sha256': file_sha(policy_path), 'not_actual_execution': True})
                if existing:
                    # No raw result/attempt references exist for this row.
                    if len(existing) != 1:
                        continue
                    h.db.execute('UPDATE tasks SET task_key=?,device=?,priority=?,compatibility_key=?,state=?,reason=?,historical=? WHERE task_key=? AND attempts=0 AND state=?', (key, device, rule['priority'], rule['compatibility_key'], 'PENDING', rule['reason'], historical, existing[0]['task_key'], 'BLOCKED'))
                else:
                    h.db.execute('INSERT INTO tasks(task_key,version,node,file,category,device,priority,compatibility_key,state,reason,historical) VALUES(?,?,?,?,?,?,?,?,?,?,?)', (key,h.version,node,row['file'],row.get('primary_category'),device,rule['priority'],rule['compatibility_key'],'PENDING',rule['reason'],historical))
                added += 1
            h.event('inventory_refill', {'added': added, 'policy_sha256': file_sha(policy_path), 'screened': len(records)})
            h.db.commit()
        except BaseException:
            h.db.rollback()
            raise
        temp = root / ('screening.jsonl.tmp-' + str(os.getpid()))
        with temp.open('w') as stream:
            for record in records:
                stream.write(canonical(record) + '\n')
        os.replace(temp, root / 'screening.jsonl')
        counts = dict(collections.Counter(r['classification'] for r in records))
        files = collections.defaultdict(collections.Counter)
        for record in records:
            files[record['file']][record['classification']] += 1
        summary = {'status': 'REFILL_SCREENED_ALL_COLLECTED_INVENTORY', 'version': h.version, 'policy_sha256': file_sha(policy_path), 'inventory_sha256': file_sha(h.cfg['inventory']), 'matrix_sha256': file_sha(h.cfg['historical_matrix']), 'history_refs': verified_refs, 'screened_nodes': len(records), 'screened_files': len(files), 'counts': counts, 'file_counts': {k:dict(v) for k,v in sorted(files.items())}, 'added': added, 'pending_before': pending, 'unknown_is_not_inapplicable': True, 'missing_collection_queue': h.cfg.get('missing_collection_inventory'), 'all_legal_tests_completed': False, 'resume_condition': 'new reviewed domain/history/pin/source/resource evidence; no automatic cross-source regression'}
        atomic_json(root / 'summary.json', summary)
        return summary


def wait_for_review_change(h, seconds=30):
    """One bounded idle wait; stop/pause observable, never claim tests running."""
    seconds = min(max(float(seconds), 0), 60)
    paths = [Path(h.cfg_path), Path(h.cfg['inventory_refill_policy'])]
    initial = [file_sha(p) for p in paths]
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if h.requested() in ('stop', 'pause'):
            return False
        time.sleep(min(2, max(0, deadline - time.monotonic())))
        if [file_sha(p) for p in paths] != initial:
            return True
    return False

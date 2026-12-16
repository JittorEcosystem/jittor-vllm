#!/usr/bin/env python3
"""Host adapter for reviewed generic SCREENING packets, never formal acceptance.

This is not a pytest runtime. Actual resource admission, V2, cache auditing and
worker execution remain in the exact pinned original generic controller.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

KIND = 'runner-screening-generic-v1'
SCHEMA = 'reviewed-generic-screening-packet-v1'
RESULT = 'generic-screening-packet-result-v1'


def require(ok, message):
    if not ok:
        raise ValueError('generic SCREENING: ' + message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pin(path):
    return dict(path=str(Path(path).absolute()), sha256=sha(path))


def check_pins(rows):
    require(isinstance(rows, list) and rows, 'missing pins')
    for row in rows:
        p = Path(row['path'])
        require(p.is_absolute() and p.is_file() and sha(p) == row['sha256'], 'pin changed: ' + str(p))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def prelaunch_wait_policy(config, config_path):
    """Bind finite resource waiting; never interpret it as device admission."""
    if 'prelaunch_wait' not in config:
        return None
    policy = config['prelaunch_wait']
    require(type(policy) is dict and set(policy) == {
        'schema', 'poll_interval_seconds', 'max_wait_seconds', 'b2_priority_receipt'},
        'prelaunch wait fields differ')
    require(policy['schema'] == 'PRELAUNCH_FINITE_RESOURCE_WAIT_V1' and
            type(policy['poll_interval_seconds']) is int and
            policy['poll_interval_seconds'] == 120,
            'prelaunch wait schema/poll differs')
    require(type(policy['max_wait_seconds']) is int and
            0 < policy['max_wait_seconds'] <= min(1800, config['device_seconds']),
            'prelaunch wait exceeds finite budget')
    require(type(policy['b2_priority_receipt']) is str, 'B2 priority path type differs')
    receipt = Path(policy['b2_priority_receipt'])
    root = Path(config_path).absolute().parent.parent
    require(receipt.is_absolute() and receipt.parent == root and
            receipt.resolve(strict=False) == receipt and not receipt.is_symlink(),
            'B2 priority receipt must stay in exact phase directory')
    if receipt.exists():
        require(receipt.is_file() and receipt.stat().st_uid == os.getuid(),
                'B2 priority receipt owner/type differs')
    return policy


def runtime_directory(config_path, config):
    """Keep legacy layout or the exact phase-local, source-pinned runtime."""
    root = Path(config_path).absolute().parent.parent
    isolated = root / 'runtime'
    if (isolated / 'host_check_entry.py').is_file():
        require(not (root / 'host_check_entry.py').exists(), 'ambiguous runtime layout')
        frozen = {p['path']: p['sha256'] for p in config['pins']}
        for name in ('host_check_entry.py', 'screening_controller.py',
                     'screening_worker.py', 'screening_common.py'):
            source = isolated / name
            require(frozen.get(str(source)) == sha(source), 'isolated runtime not config-pinned: ' + name)
        return isolated
    return root


def validate_descriptor(path, *, current_grant=False):
    d = read(path)
    require(d.get('schema') == SCHEMA and d.get('qualification_kind') == KIND, 'descriptor mode differs')
    require(d.get('formal_pass') is False and d.get('core_builds') == 0 and d.get('retry_count') == 0, 'scope changed')
    require(d.get('resource_admission') == 'DEFERRED_TO_PINNED_GENERIC_RUN_V2_AND_CLASSIFIED_GUARD', 'resource admission must remain in actual run')
    check_pins(d['pins'])
    frozen = {p['path']: p['sha256'] for p in d['pins']}
    for key in ('config', 'request', 'grant', 'entry', 'controller', 'worker', 'python', 'bridge'):
        p = d[key]
        require(frozen.get(p['path']) == p['sha256'], 'primary pin omitted: ' + key)
    require(d['bridge'] == pin(__file__), 'bridge source changed')
    c, request, grant = (read(d[k]['path']) for k in ('config', 'request', 'grant'))
    require(c.get('schema') == 'GENERIC_NPU_SCREENING_CONFIG_V1', 'config schema')
    require(c['Core_builds'] == 0 and c['retries'] == 0 and c['environment']['JITTOR_NO_BUILD'] == '1', 'build/retry forbidden')
    require(all(isinstance(k,str) and isinstance(v,str) for k,v in c['environment'].items()), 'environment must contain strings only')
    require(len(c['nodes']) == len(set(c['nodes'])) and c['nodes'], 'distinct nodes required')
    require(type(c['max_batches']) is int and 0 < c['max_batches'] <= 100 and type(c['max_core_imports']) is int and 0 < c['max_core_imports'] <= 100, 'invalid finite import/batch budget')
    require(0 < c['worker_seconds'] < c['device_seconds'] <= 3600 and c['Core_imports_max'] == c['max_core_imports'], 'finite time/import aliases differ')
    require(c['max_nodes'] >= len(c['nodes']) and c['physical_devices'] == [d['physical_device']], 'node/device scope')
    expected_request = dict(schema='GENERIC_NPU_SCREENING_REQUEST_V1',config_sha256=d['config']['sha256'],core_builds=0,max_nodes=c['max_nodes'],max_batches=c['max_batches'],max_core_imports=c['max_core_imports'],auxiliary_new_imports=0,device_seconds=c['device_seconds'],worker_seconds=c['worker_seconds'],nodes=c['nodes'],physical_devices=c['physical_devices'],formal_pass=False,needs_root_actual_admission=True,source_only_actual_collection='DEFERRED_TO_REAL_WORKER_BUDGET_NOT_HOST_PASS',runtime_jit_contract=c['runtime_jit_contract'],current_f2b_compiler_lease=True,no_old_go_reuse=True)
    wait_policy = prelaunch_wait_policy(c, d['config']['path'])
    if wait_policy is not None:
        expected_request['prelaunch_wait'] = wait_policy
    require(canonical(request) == canonical(expected_request), 'Request/config scope differs')
    expected_grant = dict(schema='GENERIC_NPU_SCREENING_GRANT_V1',config_sha256=d['config']['sha256'],request_sha256=d['request']['sha256'],execution_authorized=True,Core_builds=0,max_nodes=c['max_nodes'],max_batches=c['max_batches'],max_core_imports=c['max_core_imports'],physical_devices=c['physical_devices'],device_seconds=c['device_seconds'])
    require(canonical({k:grant.get(k) for k in expected_grant}) == canonical(expected_grant), 'grant binding differs')
    authority=grant.get('user_authority_evidence')
    require(isinstance(authority,dict), 'authority pin missing')
    check_pins([authority])
    require(frozen.get(authority['path'])==authority['sha256'], 'authority not frozen')
    group=execution_group(authority)
    require(d.get('execution_group')==group, 'cross-device group binding differs')
    require(grant.get('variant_mutually_exclusive')is True and grant.get('stage_total_selected_variants')==1, 'finite one-variant grant required')
    require(d.get('packet_id')==c['phase_id'] and d.get('shared_admission_sha256')==hashlib.sha256(canonical(c['classified_shared_admission']).encode()).hexdigest(), 'phase/resource identity differs')
    variants=variant_configs(d['config']['path'],authority)
    require(d.get('variant_configs')==variants, 'sibling device variant list changed')
    for variant in variants:
        require(frozen.get(variant['path'])==variant['sha256'], 'variant config not frozen')
    if current_grant:
        require(not any(Path(read(v['path'])['output']).exists() for v in variants), 'existing variant output requires external-consumption review; no automatic adoption')
        require(not Path(group['claim_path']).exists(), 'execution group already consumed')
        require(grant['not_before'] <= time.time() < grant['expires'], 'grant expired/not valid')
        require(not Path(c['output']).exists(), 'existing output cannot be adopted or automatically replayed')
    for key, value in dict(nodes=c['nodes'],executor_sha=c['executor_commit'],framework=c['candidate']['framework_compat'],adapter=c['candidate']['adapter'],upstream_commit=c['upstream_commit'],core_sha256=c['Core']['sha256'],core_file=c['Core']['path'],core_stamp=c['stamp']['path'],v2_lock_sha256=c['lock_contract_sha256'],max_seconds=c['device_seconds'],max_core_imports=c['max_core_imports'],cwd=str(Path(d['entry']['path']).parent),environment=c['environment']).items():
        require(canonical(d.get(key)) == canonical(value), 'descriptor/config identity differs: ' + key)
    expected_sources = {str((Path(c['snapshot'])/n.split('::')[0]).resolve()) for n in c['nodes']}
    require(expected_sources == {p['path'] for p in c['source_pins']}, 'official source coverage differs')
    for p in [*c['pins'], *c['source_pins'], c['Core'], c['stamp'], c['lock_binding'], c['baseline'], c['cache_receipt'], c['runtime_jit_contract']]:
        require(frozen.get(p['path']) == p['sha256'], 'config dependency omitted: ' + p['path'])
    for name in ('screening_controller.py', 'screening_worker.py', 'screening_common.py'):
        require(str(Path(d['entry']['path']).parent/name) in frozen, 'original generic implementation unpinned')
    require(Path(d['entry']['path']).parent == runtime_directory(d['config']['path'], c), 'runtime layout differs')
    if wait_policy is not None:
        helper = Path(d['entry']['path']).parent / 'prelaunch_wait.py'
        require(frozen.get(str(helper)) == sha(helper), 'prelaunch wait implementation unpinned')
    require(d['controller']['path'] == str(Path(d['entry']['path']).parent/'screening_controller.py') and d['worker']['path'] == str(Path(d['entry']['path']).parent/'screening_worker.py'), 'controller/worker path differs')
    require(os.access(d['python']['path'], os.X_OK) and Path(d['python']['path']).resolve() == Path(c['python']).resolve(), 'controller Python differs')
    base = [d['python']['path'],'-I','-S','-B',d['entry']['path'],'--config',d['config']['path'],'--grant',d['grant']['path']]
    require(d['preflight'] == base+['check'] and d['execute'] == base+['run'], 'only exact existing entry allowed')
    return d


def variant_configs(config_path,authority):
    """Freeze sibling variants; legacy external consumption must not evade claims."""
    paths=[]
    for candidate in sorted(Path(config_path).parent.parent.glob('*/CONFIG.json')):
        grant=candidate.parent/'ROOT_GO.json'
        if grant.is_file() and read(grant).get('user_authority_evidence')==authority:
            paths.append(pin(candidate))
    require(str(Path(config_path).absolute())in{p['path']for p in paths}, 'own canonical variant absent')
    return paths


def execution_group(authority):
    path=Path(authority['path'])
    require(path.is_absolute() and path.resolve(strict=True)==path and not path.is_symlink() and path.stat().st_uid==os.getuid(), 'authority must be canonical and self-owned')
    parent=path.parent
    require(parent.resolve(strict=True)==parent and not parent.is_symlink() and parent.stat().st_uid==os.getuid(), 'authority directory must be canonical and self-owned')
    return dict(id=authority['sha256'],claim_path=str(Path(authority['path']).parent/('SQL_SCREENING_CLAIM_'+authority['sha256']+'.json')))


def claim_execution_group(d, descriptor_sha):
    """Permanent O_EXCL claim across SQL databases and physical variants.

    Host preflight rejection does not claim. Once claimed, a crash or execution
    rejection conservatively retains the group. No automatic deletion/retry;
    another run needs a reviewed new authority.
    """
    path=Path(d['execution_group']['claim_path'])
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w')as stream:
        json.dump(dict(schema='generic-screening-execution-group-claim-v1',group=d['execution_group'],descriptor_sha256=descriptor_sha,pid=os.getpid(),uid=os.getuid(),claimed=time.time(),automatic_retry=False),stream)
        stream.flush();os.fsync(stream.fileno())
    directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(directory)
    finally:os.close(directory)
    return pin(path)


def build_descriptor(config, grant, output):
    """Prepare a Host-only draft. Does not register, authorize, or execute it."""
    c = read(config); root = runtime_directory(config, c)
    entry = root/'host_check_entry.py'
    rows = [*c['pins'],*c['source_pins'],c['Core'],c['stamp'],c['lock_binding'],c['baseline'],c['cache_receipt'],c['runtime_jit_contract']]
    rows += [read(grant)['user_authority_evidence']]
    rows += [pin(p) for p in [config,Path(config).parent/'REQUEST.json',grant,entry,c['python'],__file__,root/'screening_controller.py',root/'screening_worker.py',root/'screening_common.py']]
    pins = {}
    for p in rows:
        require(p['path'] not in pins or pins[p['path']]['sha256'] == p['sha256'], 'conflicting input pin')
        pins[p['path']] = p
    d = dict(schema=SCHEMA,qualification_kind=KIND,packet_id=c['phase_id'],formal_pass=False,core_builds=0,retry_count=0,nodes=c['nodes'],executor_sha=c['executor_commit'],framework=c['candidate']['framework_compat'],adapter=c['candidate']['adapter'],upstream_commit=c['upstream_commit'],core_sha256=c['Core']['sha256'],core_file=c['Core']['path'],core_stamp=c['stamp']['path'],v2_lock_sha256=c['lock_contract_sha256'],shared_admission_sha256=hashlib.sha256(canonical(c['classified_shared_admission']).encode()).hexdigest(),physical_device=c['physical_devices'][0],max_seconds=c['device_seconds'],max_core_imports=c['max_core_imports'],cwd=str(root),environment=c['environment'],config=pin(config),request=pin(Path(config).parent/'REQUEST.json'),grant=pin(grant),entry=pin(entry),controller=pin(root/'screening_controller.py'),worker=pin(root/'screening_worker.py'),python=pin(c['python']),bridge=pin(__file__),pins=list(pins.values()),resource_admission='DEFERRED_TO_PINNED_GENERIC_RUN_V2_AND_CLASSIFIED_GUARD')
    d['execution_group']=execution_group(read(grant)['user_authority_evidence'])
    d['variant_configs']=variant_configs(config,read(grant)['user_authority_evidence'])
    for row in d['variant_configs']:pins[row['path']]=row
    d['pins']=list(pins.values())
    base = [d['python']['path'],'-I','-S','-B',str(entry),'--config',str(Path(config).absolute()),'--grant',str(Path(grant).absolute())]
    d.update(preflight=base+['check'],execute=base+['run'])
    output = Path(output)
    with output.open('x') as stream:
        json.dump(d, stream, indent=2);stream.write('\n')
    validate_descriptor(output)
    return dict(descriptor=pin(output),status='HOST_REGISTER_PLAN_ONLY',formal_pass=False,resource_admission='NOT_CHECKED',backend_execution='NOT_RUN',grant_current=read(grant)['not_before']<=time.time()<read(grant)['expires'])


def receive(d, started_ns, process_exit):
    """Re-read raw terminal evidence without importing original Runtime modules."""
    root=Path(read(d['config']['path'])['output']); c=read(d['config']['path'])
    state_path=root/'state.json'; state=read(state_path)
    require(process_exit==0 and state_path.stat().st_mtime_ns>=started_ns, 'controller not naturally successful or stale state')
    terminal = state.get('status') == 'STOPPED' or (
        state.get('status') == 'QUEUE_EXHAUSTED' and state.get('stop_reason') == 'QUEUE_EXHAUSTED')
    require(not(root/'SAFETY_STOP.json').exists() and terminal and state.get('nodes_remaining')==[] and state.get('controller_fd_closed')is True, 'incomplete/unsafe controller terminal state')
    require(state.get('config_sha256')==d['config']['sha256'] and state.get('grant_sha256')==d['grant']['sha256'] and state.get('Core_builds')==0, 'state identity/build differs')
    require(state.get('last_cache',{}).get('safe')is True, 'cache terminal proof unsafe')
    check_pins([state['last_cache']])
    con=sqlite3.connect((root/'screening.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        con.execute('PRAGMA query_only=ON');con.execute('BEGIN')
        rows=[dict(zip(('node','status','batch','record','started','ended'),r)) for r in con.execute('SELECT node,status,batch,record,started,ended FROM attempts ORDER BY rowid')]
    finally:con.close()
    require(len(rows)==len(d['nodes']) and {r['node'] for r in rows}==set(d['nodes']), 'missing/duplicate official nodes')
    imports=0; receipts=[]; evidence=[pin(state_path),state['last_cache']]; bynode={}
    for batch in sorted({r['batch'] for r in rows}):
        folder=Path(batch)/'execution'
        require(folder.parent.parent==root and folder.parent.name.startswith('batch-'), 'foreign batch path')
        raw=read(folder/'result.json'); proc=read(folder/'PROCESS_TERMINAL.json')
        require((folder/'result.json').stat().st_mtime_ns>=started_ns, 'stale raw worker evidence')
        require(proc['process_exit_code']==0 and proc['timed_out']is False and not proc['forced_signals'] and not proc.get('shared_resource_abort') and not proc['session_closeout']['forced_groups'] and not proc['session_closeout']['remaining_live_processes'], 'worker did not safely exit naturally')
        require(raw['worker_pid']==proc['process']['pid'] and proc['process']['uid']==c['uid'], 'worker owner/identity differs')
        require(raw.get('collection_contract_validated')is True and raw['requested']==raw['collected'] and not raw['collection_errors'] and not raw['collection_skips'], 'collection incomplete')
        events=raw['native_import_events'];require(len(events)==1 and Path(events[0]['path']).resolve()==Path(d['core_file']).resolve(), 'actual Core import differs')
        imports+=len(events)
        require(not raw['unsafe'] and raw['fallback_final']==0, 'unsafe/fallback worker')
        require(set(raw['nodes'])==set(raw['requested']) and not set(bynode).intersection(raw['nodes']), 'raw nodes overlap/differ')
        bynode.update(raw['nodes'])
        evidence.extend(pin(folder/name)for name in ('result.json','PROCESS_TERMINAL.json','CACHE_DELTA.json','POST_CACHE_OBSERVATION.json'))
    require(0<imports<=d['max_core_imports'] and imports==len({r['batch']for r in rows}) and state['batches']==imports and state['Core_imports']==imports, 'import reservation/actual event count differs')
    require(set(bynode)==set(d['nodes']), 'raw packet coverage differs')
    allowed={'SCREENING_ASSERTIONS_PASS_ACL_WINDOW','SCREENING_ASSERTIONS_PASS_NO_TARGET_PROOF','SCREENING_ASSERTION_FAIL','SCREENING_SKIP','SCREENING_UNKNOWN'}
    for row in rows:
        record=json.loads(row['record']);require(row['ended']is not None and row['status']in allowed and record==bynode[row['node']] and record.get('status')==row['status'] and record.get('formal_pass')is False, 'database/raw report differs')
        require(record.get('safe_to_continue')is True, 'node safety unknown/false')
        require(record.get('fallback_before')==0 and record.get('fallback_after')==0, 'node fallback proof missing')
        receipts.append(dict(node_id=row['node'],status=row['status'],original_report=record))
    return dict(schema=RESULT,formal_pass=False,safe_to_continue=True,controller_natural_exit=True,config=d['config'],request=d['request'],grant=d['grant'],framework=d['framework'],adapter=d['adapter'],upstream_commit=d['upstream_commit'],core_sha256=d['core_sha256'],physical_device=d['physical_device'],v2_lock_sha256=d['v2_lock_sha256'],core_builds=0,core_import_reservations=state['Core_imports'],actual_core_import_events=imports,acl_proof='LEXICAL_WINDOW_NOT_EXACT_TARGET_ATTRIBUTION',nodes=receipts,raw_rows=rows,evidence=evidence)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--grant',required=True);p.add_argument('--output',required=True)
    a=p.parse_args(); print(json.dumps(build_descriptor(a.config,a.grant,a.output),indent=2))


if __name__=='__main__':main()

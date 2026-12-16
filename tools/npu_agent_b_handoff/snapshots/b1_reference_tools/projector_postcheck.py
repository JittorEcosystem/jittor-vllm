"""Post-batch read-only own PID/session/lock/Core/cache verification; no SDK."""
from pathlib import Path
import hashlib,importlib.util,json,os,socket
HERE=Path(__file__).resolve().parents[2]
OUTPUT=HERE/'execution'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(n,v):
    with (OUTPUT/n).open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False);f.write('\n')
assert socket.gethostname()=='cscg-hw00' and os.getuid()==10028 and os.readlink('/proc/self/ns/pid')=='pid:[4026531836]'
c=read(HERE/'RUN_CONFIG.json');spec=importlib.util.spec_from_file_location('frozen_readonly_host',c['admission_helpers']);host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host)
launch=read(OUTPUT/'DEVICE_EXECUTOR_LAUNCH.json');identities=[launch['supervisor'],launch['controller']];sessions=[]
for path in sorted((OUTPUT/'future-run/nodes').glob('*/pooler-controller.process.json')):
    receipt=read(path);identities.append(receipt['process']);sessions.append(receipt['process']['pid'])
for path in sorted((OUTPUT/'future-run/nodes').glob('*/pooler.json.launch.json')):
    receipt=read(path);identities.append(receipt['test_process']);sessions.append(receipt['test_process']['pid'])
observed=[]
for expected in identities:
    try:
        actual=host.identity(expected['pid']);state='SAME_PROCESS_STILL_PRESENT' if all(actual[k]==v for k,v in expected.items() if k in actual) else 'PID_REUSED_ORIGINAL_TERMINAL'
    except FileNotFoundError:actual=None;state='ABSENT'
    observed.append(dict(expected=expected,observed=actual,state=state))
session_rows=[dict(session_id=pid,remaining=host.live_session(pid)) for pid in sessions]
lock=c['kernel_lock'];actual_lock=host.lock_fields(os.lstat(lock['path']))
holders=[line for line in Path('/proc/locks').read_text().splitlines() if any(t.endswith(':'+str(lock['ino'])) for t in line.split())]
actual={}
for root in c['cache_roots']:
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():actual[str(p)]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
post={r['path']:r for r in read(OUTPUT/'future-run/POST_CACHE_OBSERVATION.json')['files']}
before={r['path']:r for r in read(OUTPUT/'EFFECTIVE_CACHE_BASELINE.json')['files']}
assert actual==post,'current cache differs from saved post'
missing=sorted(set(before)-set(actual));added=[actual[p] for p in sorted(set(actual)-set(before))]
changed=[dict(path=p,before=before[p]['sha256'],after=actual[p]['sha256']) for p in before.keys()&actual.keys() if before[p]['sha256']!=actual[p]['sha256']]
different=[dict(path=r['path'],before=r['sha256'],after=sha(r['path'])) for r in read(HERE/'RUN_MANIFEST.json')['files'] if sha(r['path'])!=r['sha256']]
# Reuse the independently audited guard; the new request pre-approves only
# the exact reverse Python-alias transition. No broad probe.json exception.
policy=read(HERE/'PROBE_REFRESH_POLICY.json')
assert sha(policy['guard_path'])==policy['guard_sha256']
spec=importlib.util.spec_from_file_location('audited_exact_probe_refresh',policy['guard_path'])
probe_guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe_guard)
probe_before=Path(policy['before_snapshot']).read_bytes()
probe_expected=Path(policy['after_snapshot']).read_bytes()
probe_current=Path(policy['probe_path']).read_bytes()
if policy.get('unchanged_probe_only'):
    assert probe_guard.digest(probe_current)==policy['before_sha256'],'probe must remain exact current B alias'
    probe_proof=dict(status='UNCHANGED_EXACT_CURRENT_B_ALIAS_SHA')
    allowed_changed={policy['lock_path']}
else:
    probe_proof=probe_guard.validate_probe_transition(probe_before,probe_expected,policy)
    if probe_guard.digest(probe_current)==policy['before_sha256']:
        probe_proof=dict(status='UNCHANGED_EXACT_BEFORE_SHA')
    else:
        probe_proof=probe_guard.validate_recorded_changes(changed,probe_before,probe_current,policy)
    allowed_changed={policy['lock_path'],policy['probe_path']}
core_same=sha(c['core_file'])==c['core_sha256'];stamp_same=sha(c['core_stamp'])==read(HERE/'CORE_REUSE_AUDIT.json')['stamp_sha256']
result=dict(host='cscg-hw00',uid=10028,pid_namespace=os.readlink('/proc/self/ns/pid'),processes=observed,sessions=session_rows,
    all_bound_processes_terminal=all(r['state']!='SAME_PROCESS_STILL_PRESENT' for r in observed),
    own_sessions_empty=not any(r['remaining'] for r in session_rows),lock_identity_same=actual_lock=={k:v for k,v in lock.items() if k!='path'},
    lock_holders=holders,probe_cache_transition=probe_proof,core_unchanged=core_same,stamp_unchanged=stamp_same,device_calls=0,signals_sent=0,opaque_service_fds='UNKNOWN')
write('HOST_RUNTIME_CLOSEOUT.json',result)
write('POST_RUN_IDENTITY_AND_CACHE.json',dict(manifest_content_changes=different,cache_before=len(before),cache_post=len(actual),
    cache_added=added,cache_missing=missing,cache_changed=changed,current_equals_saved_post=True,
    core_sha256=sha(c['core_file']),stamp_sha256=sha(c['core_stamp']),core_unchanged=core_same,stamp_unchanged=stamp_same,automatically_resealed=False))
assert result['all_bound_processes_terminal'] and result['own_sessions_empty'] and result['lock_identity_same'] and not holders
assert core_same and stamp_same and not missing
assert len(different)<=2 and all(r['path'] in allowed_changed for r in different)
assert len(changed)<=2 and all(r['path'] in allowed_changed for r in changed)
print(json.dumps(dict(status='PASS_READONLY_BATCH_CLOSEOUT',terminal_processes=len(identities),cache_before=len(before),cache_post=len(actual),device_calls=0)))

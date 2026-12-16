"""Only a named successful native predecessor may advance the initial cache."""
from pathlib import Path
import hashlib
import json

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def validate_transition(initial,post,roots):
    before={r['path']:r for r in initial};after={r['path']:r for r in post}
    assert len(before)==len(initial) and len(after)==len(post) and before.keys()<=after.keys(),'missing/duplicate cache'
    for p in before:
        if not p.endswith('/jittor.lock'):assert before[p]==after[p],'pre-existing cache changed'
    added=[r for p,r in after.items() if p not in before]
    assert len(added)<=512 and sum(r['bytes'] for r in added)<=512*1024**2,'cache delta budget'
    for r in added:
        p=Path(r['path']);assert p.is_absolute() and any(p.is_relative_to(Path(root)) for root in roots),'cache escape'
        assert 'jittor_core' not in p.name and 'build_stamp' not in p.name,'new Core/stamp forbidden'
    return post

def resolve(config,initial):
    current={str(p):dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for root in config['cache_roots'] for p in Path(root).rglob('*') if p.is_file()}
    baseline={r['path']:r for r in initial}
    if current==baseline:return initial
    permit=config.get('approved_native_predecessor');assert permit,'unapproved cache change'
    stage=Path(permit['stage'])
    assert sha(stage/'RUN_MANIFEST.json')==permit['manifest_sha256'] and sha(stage/'PERMISSION_REQUEST.json')==permit['request_sha256'],'predecessor identity'
    grant=read(stage/'ROOT_GO.json');result=read(stage/'future-run/RESULT.json')
    assert grant.get('execution_authorized') is True and grant.get('once') is True and grant.get('manifest_sha256')==permit['manifest_sha256'] and grant.get('native_workers')==1,'predecessor grant'
    assert result['status']=='PASS_NATIVE_DATAVIEW_ONLY' and result['native_workers']==1 and result['Core_builds']==0 and result['Core_unchanged'] and result['stamp_unchanged'],'successful unchanged native predecessor required'
    assert read(stage/'DEVICE_EXECUTOR_EXIT.json')['exit_code']==0,'predecessor outer natural exit'
    process=result['worker_process']
    assert process['process_exit_code']==0 and not process['timed_out'] and not process['forced_signals'] and not process['session_closeout']['remaining_live_processes'] and not process['session_closeout']['forced_groups'],'predecessor natural closeout'
    from native_dataview import validate_result
    native=read(stage/'future-run/native.json');validate_result(native)
    cfg=read(stage/'RUN_CONFIG.json')
    assert native['entry_file']==cfg['runner'] and native['entry_sha256']==sha(cfg['runner']) and native['pid']==process['process']['pid'],'predecessor actual worker'
    assert native['native_identity']['core_file']==config['core_file'] and native['native_identity']['core_sha256']==config['core_sha256'] and native['native_identity']['source_current'] is True,'predecessor actual Core'
    assert not read(stage/'future-run/LOCK_CLOSEOUT.json')['proc_locks_after_fd_close'],'predecessor lock release'
    assert sha(config['core_file'])==config['core_sha256'] and sha(config['core_stamp'])==permit['stamp_sha256'],'Core identity'
    post=validate_transition(initial,read(stage/'future-run/POST_CACHE_OBSERVATION.json')['files'],config['cache_roots'])
    assert current=={r['path']:r for r in post},'cache differs from exact native post'
    return post

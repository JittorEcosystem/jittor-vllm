#!/usr/bin/env python3
"""Finite supervised Native original-node runner; no detached services."""
import argparse
import json
import os
from pathlib import Path
import signal
import re
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from native_common import HERE,LOCK,GUARD,LIFECYCLE,NATIVE,load,read,write,process,sha,require,guard_config,validate_config,validate_grant,qualify_plugin

from native_safety import AuthorizationStop,running_authority,complete_log_audit

def validate_resume_checkpoint(root):
    root=Path(root)
    require(not(root/'EXECUTION_CONSUMED.json').exists(),'Single execution already consumed; no retry')
    state=root/'state.json'
    require(not state.exists()or read(state).get('status')in('BLOCKED_RESOURCE','STOPPED_BEFORE_RUNTIME'),'In-flight/safety checkpoint requires independent review')
    require(not(root/'STOP').exists(),'User stop request retained')

def cleanup_own_session(child,identity,grace=30):
    if child is None:return {'forced_cleanup':False,'signals':[]}
    known={child.pid:identity};sent=[];natural=child.poll()is not None and child.returncode>=0
    def members():
        result=[]
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                q=process(int(p.name))
                state=(p/'stat').read_text().rsplit(')',1)[1].split()[0]
                if q['session']!=child.pid or state=='Z':continue
                require(q['uid']==os.getuid(),'Foreign UID in worker session; refuse signals')
                if q['pid']in known:require(q==known[q['pid']],'Own worker PID reused')
                else:known[q['pid']]=q
                result.append(q)
            except(FileNotFoundError,ProcessLookupError):pass
        return result
    for sig in(signal.SIGTERM,signal.SIGKILL):
        deadline=time.monotonic()+grace;signalled=set()
        while True:
            alive=members();child.poll()
            if not alive:
                if child.poll()is None:child.wait(timeout=grace)
                return {'forced_cleanup':bool(sent),'signals':sent,'leader_natural_before_cleanup':natural}
            for q in alive:
                if q['pid']in signalled:continue
                try:
                    require(process(q['pid'])==q,'Own process changed before cleanup signal')
                    os.kill(q['pid'],sig);signalled.add(q['pid']);sent.append({'pid':q['pid'],'start_ticks':q['start_ticks'],'signal':int(sig)})
                except(ProcessLookupError,FileNotFoundError):pass
            if time.monotonic()>=deadline:break
            time.sleep(.05)
    require(not members(),'Own worker descendants survived bounded TERM/KILL drain; retain lock and stop')
    if child.poll()is None:child.wait(timeout=grace)
    return {'forced_cleanup':bool(sent),'signals':sent,'leader_natural_before_cleanup':natural}

def run(config_path,grant_path,admission_only=False):
    c=validate_config(config_path)
    if not admission_only:validate_grant(config_path,grant_path)
    grant_sha=sha(grant_path)if not admission_only else None
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    statepath=root/'state.json';consumed=root/'EXECUTION_CONSUMED.json';stop=root/'STOP'
    if not admission_only:
        validate_resume_checkpoint(root)
    lock=load('existing_v2_native_parent',LOCK);a=load('existing_classified_admission_native',GUARD)
    fd=None;child=None;identity=None;state={'schema':'NATIVE_SINGLE_NODE_STATE_V1','status':'ADMISSION','started_ns':time.time_ns(),
        'core_builds':0,'workers_started':0,'native_imports':0,'config_sha256':sha(config_path),'no_detached_service':True}
    directory=root/('admission-'+str(time.time_ns()));guard=a.Guard(guard_config(c),directory)
    def user_stop(sig,frame):raise InterruptedError('User requested safe stop')
    previous={s:signal.signal(s,user_stop)for s in(signal.SIGINT,signal.SIGTERM)}
    try:
        require(os.getuid()==10028 and os.uname().nodename.split('.')[0]=='cscg-hw00','Actual authorized Host and UID')
        require(os.readlink('/proc/self/ns/pid')=='pid:[4026531836]','Actual Host PID namespace')
        fd=lock.acquire();lock.verify(fd=fd)
        guard.check(prelaunch=True);time.sleep(2);lock.verify(fd=fd);guard.check(prelaunch=True)
        if admission_only:
            state['status']='HOST_ADMISSION_PASS_NO_RUNTIME';return
        validate_grant(config_path,grant_path)
        require(not stop.exists(),'Stop before Runtime')
        qualify_plugin(c)
        with consumed.open('x')as f:json.dump({'config_sha256':sha(config_path),'grant_sha256':sha(grant_path),'consumed_ns':time.time_ns()},f)
        state.update(status='RUNNING',execution_consumed=True);write(statepath,state)
        readfd,writefd=os.pipe()
        env={k:v for k,v in c['environment'].items()}
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(c['physical_device']),ASCEND_DEVICE_ID='0',TORCH_DEVICE_BACKEND_AUTOLOAD='0',JITTOR_TORCH_SHIM='0',PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        argv=[str(NATIVE),'-I','-S','-B',str(HERE/'native_worker.py'),'--config',str(config_path),'--grant',str(grant_path),'--lease-fd',str(readfd),'--lock-fd',str(fd),'--output',str(root/'worker')]
        begin=time.monotonic()
        with(root/'worker.stdout').open('x')as so,(root/'worker.stderr').open('x')as se:
            child=subprocess.Popen(argv,env=env,cwd=HERE,stdout=so,stderr=se,pass_fds=(readfd,fd),start_new_session=True)
            os.close(readfd);identity=process(child.pid)
            lifetime=load('existing_native_parent_identity',LIFECYCLE)
            lease={'config_sha256':sha(config_path),'grant_sha256':sha(grant_path),'parent_pid':os.getpid(),'parent_identity':process(os.getpid()),'parent_watch_identity':lifetime.identity(os.getpid()),'deadline_monotonic':begin+c['worker_seconds']}
            os.write(writefd,json.dumps(lease).encode());os.close(writefd)
            state.update(worker_pid=child.pid,worker_identity=identity,workers_started=1,native_imports='UNKNOWN_UNTIL_WORKER_REPORT');write(statepath,state)
            while child.poll()is None:
                running_authority(grant_path,grant_sha)
                if(time.time_ns()-state['started_ns'])/1e9>=c['device_seconds']:raise AuthorizationStop('Native total finite stage wall budget exhausted')
                if stop.exists():raise InterruptedError('User STOP requested')
                if time.monotonic()-begin>c['worker_seconds']:raise TimeoutError('Bounded original Native worker deadline')
                # Positive warning detection stops known CPU fallback. Its absence
                # is NOT a complete fallback counter or zero-fallback proof.
                se.flush();so.flush();complete_log_audit(root/'worker.stderr',root/'worker.stdout',c['max_worker_log_bytes'])
                lock.verify(fd=fd);guard.check(own_identities={child.pid:identity},prelaunch=False)
                time.sleep(2)
        running_authority(grant_path,grant_sha)
        state['terminal_log_audit']=complete_log_audit(root/'worker.stderr',root/'worker.stdout',c['max_worker_log_bytes'])
        state.update(status='WORKER_EXITED',worker_exit=child.returncode,worker_seconds=time.monotonic()-begin)
        result=root/'worker/result.json'
        if result.exists():state['actual_result']=read(result)
        first=root/'worker/first_error.json'
        if first.exists():
            state['worker_first_error']=read(first)
            state['first_error']=state['worker_first_error'].get('error')
            if not state.get('actual_result',{}).get('original_function_entered'):state['failure_class']='PRETEST_EXECUTOR_OR_ENVIRONMENT_ERROR'
        elif not result.exists():state['failure_class']='MISSING_WORKER_RECEIPT_NOT_PRODUCT_ASSERTION'
        elif not state['actual_result'].get('original_function_entered')and state['actual_result'].get('pytest_exit',0)!=0:
            from pytest_failure_contract import pretest_failure
            detail=(root/'worker.stderr').read_text(errors='replace')[-65536:]
            failure=pretest_failure(state['actual_result'],detail)
            state.update(failure_class=failure['failure_class'],first_error=failure['error'],worker_first_error=failure)
        state['natural_worker_exit']=child.returncode>=0
        state['formal_pass']=False
        state['fallback_proof']='UNKNOWN_REQUIRES_NATIVE_SUBMISSION_AND_FALLBACK_OBSERVER'
    except BaseException as exc:
        state.update(status='BLOCKED_AUTHORIZATION'if isinstance(exc,AuthorizationStop)else'BLOCKED_RESOURCE'if isinstance(exc,a.SharedResourceConflict)else'STOPPED_BEFORE_RUNTIME'if child is None and isinstance(exc,InterruptedError)else'SAFETY_STOP',error_type=type(exc).__name__,first_error=str(exc),traceback=traceback.format_exc(),formal_pass=False)
        if child is not None:
            rc=child.poll();state['pre_cleanup_worker_exit']=rc;state['natural_worker_exit']=rc is not None and rc>=0
        raise
    finally:
        cleanup_verified=child is None
        try:
            if child is not None:
                state['cleanup']=cleanup_own_session(child,identity);cleanup_verified=True
            if fd is not None and cleanup_verified:
                lock.verify(fd=fd);state['v2_identity_verified_at_release']=True
                os.close(fd);fd=None;state['v2_released']=True
        except BaseException as cleanup_error:
            state.update(cleanup_error_type=type(cleanup_error).__name__,cleanup_error=str(cleanup_error),
                         v2_released=False,v2_retained_until_own_process_exit=True,
                         unsafe_cleanup_not_hidden=True)
            raise
        finally:
            state['ended_ns']=time.time_ns();write(root/('admission-only-result.json'if admission_only else'state.json'),state)
            for sig,handler in previous.items():signal.signal(sig,handler)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('admission-check','run','resume','status','stop'));p.add_argument('--config',type=Path,required=True);p.add_argument('--grant',type=Path);a=p.parse_args()
    c=validate_config(a.config);root=Path(c['output'])
    if a.action=='status':
        print(json.dumps(read(root/'state.json')if(root/'state.json').exists()else{'status':'NOT_RUN','live_pid_not_inferred':True},indent=2));return
    if a.action=='stop':
        if not(root/'state.json').exists():print('NOT_RUNNING_NO_STOP_FILE_CREATED');return
        root.mkdir(parents=True,exist_ok=True);(root/'STOP').touch(exist_ok=True);print('STOP_REQUESTED_ONLY_OWN_WORKER_BOUNDARY');return
    if a.action in('run','resume')and a.grant is None:p.error('--grant required for actual Native execution')
    run(a.config,a.grant,admission_only=a.action=='admission-check')
if __name__=='__main__':main()

"""One admitted private Core build followed by one unchanged official count test.

Check-only never imports a framework, locks a real card, or queries a device.
Device mode additionally requires an explicit, manifest-bound unified grant.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
import traceback

STAGE = Path(__file__).resolve().parent
LIFETIME_LEASE_FD = None


class WorkerDeadlineExpired(subprocess.TimeoutExpired):
    """Only the outer worker's own monotonic deadline expired."""


def exception_evidence(error):
    evidence = dict(type=type(error).__name__, error=str(error),
                    signal=getattr(error, 'signum', None),
                    traceback=traceback.format_exc())
    if isinstance(error, subprocess.TimeoutExpired):
        evidence.update(cmd=error.cmd, timeout=error.timeout)
        for name in ('stdout', 'stderr'):
            value = getattr(error, name, None)
            evidence[name] = (dict(encoding='hex', value=value.hex())
                              if isinstance(value, bytes) else value)
    return evidence


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write_once(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')

def identity(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(') ', 1)[1].split()
    return dict(pid=pid, uid=root.stat().st_uid, start_ticks=int(fields[19]))

def live_session(session_id):
    rows=[]
    for root in Path('/proc').iterdir():
        if not root.name.isdigit():
            continue
        try:
            if root.stat().st_uid != os.getuid():
                continue
            fields=(root/'stat').read_text().rsplit(') ',1)[1].split()
            if int(fields[3]) == session_id and fields[0] != 'Z':
                rows.append(dict(pid=int(root.name),uid=root.stat().st_uid,
                                 start_ticks=int(fields[19]),group=int(fields[2])))
        except (FileNotFoundError,ProcessLookupError):
            continue
    return rows

def close_owned_session(session_id):
    rows=live_session(session_id)
    assert all(row['uid'] == os.getuid() for row in rows), 'unknown session ownership'
    groups=sorted({row['group'] for row in rows})
    for group in groups:
        current=[row for row in live_session(session_id) if row['group'] == group]
        assert all(row in rows for row in current), 'session identity changed before cleanup'
        if current:
            try:
                os.killpg(group,signal.SIGKILL)
            except ProcessLookupError:
                pass
    deadline=time.monotonic()+3
    while live_session(session_id) and time.monotonic()<deadline:
        time.sleep(.02)
    remaining=live_session(session_id)
    if remaining:
        # Acceptance is already FAIL. Never release a lease over a live owned
        # session. This supervision cannot turn a late exit into a PASS.
        alert=STAGE/'SAFETY_HOLD.json'
        if not alert.exists():
            write_once(alert,dict(status='FAIL_HOLD_LEASE',session_id=session_id,processes=remaining))
        while remaining:
            time.sleep(.25)
            remaining=live_session(session_id)
    return dict(session_id=session_id,remaining_live_processes=remaining,
                forced_groups=groups,observed_leftovers=rows)

def lock_fields(value):
    return dict(dev=value.st_dev, ino=value.st_ino, uid=value.st_uid,
                mode=value.st_mode, bytes=value.st_size,
                mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns)

def acquire_existing_kernel(row, uid):
    # Same existing-inode, O_NOFOLLOW, nonblocking flock protocol as A's
    # npu_tp_selection_v1; never creates, replaces, truncates or removes a lock.
    fd = os.open(row['path'], os.O_RDWR | os.O_NOFOLLOW)
    try:
        opened = os.fstat(fd)
        expected = {key: value for key, value in row.items() if key != 'path'}
        assert stat.S_ISREG(opened.st_mode) and opened.st_size == 0 and opened.st_uid == uid
        assert lock_fields(opened) == expected == lock_fields(os.lstat(row['path']))
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise

def parse_snapshot(raw, card):
    lines = raw.splitlines()
    rows = [index for index, line in enumerate(lines)
            if re.match(r'^\|\s*' + str(card) + r'\s+910B3\s*\|', line)]
    assert len(rows) == 1 and rows[0]+1 < len(lines), 'unrecognized hardware row'
    metrics = lines[rows[0]+1]
    assert re.match(r'^\|\s*0\s*\|\s*0000:', metrics), 'unrecognized chip mapping'
    pairs = re.findall(r'(\d+)\s*/\s*(\d+)', metrics)
    assert len(pairs) == 2, 'unrecognized HBM metrics'
    used, total = map(int, pairs[-1])
    assert total == 65536 and 0 <= used <= total
    empty = re.findall(r'No running processes found in NPU\s+' + str(card) + r'\s+\|', raw)
    processes = re.findall(r'^\|\s*' + str(card) + r'\s+0\s*\|\s*(\d+)\s*\|', raw, re.M)
    assert len(empty) == 1 and not processes, 'card busy or process table is UNKNOWN'
    return dict(physical_device=card, soc='Ascend 910B3', chip=0,
                bus_row=metrics, free_mib=total-used, used_mib=used,
                total_mib=total, processes=[], query_is_not_permission=True)

def validate_grant(config, manifest_sha, grant):
    assert grant.get('execution_authorized') is True
    assert grant.get('once') is True and grant.get('run_id') == config['run_id']
    assert grant.get('manifest_sha256') == manifest_sha
    assert grant.get('physical_devices') == [3]
    assert grant.get('agent_a_release_ack') is True
    assert grant.get('shared_hccl_conflict_cleared') is True
    assert grant.get('core_build_attempts') == 1 and grant.get('official_test_attempts') == 1
    assert grant.get('models') == 0

def verify():
    manifest = STAGE / 'RUN_MANIFEST.json'
    config = json.loads((STAGE / 'RUN_CONFIG.json').read_text())
    pins = json.loads(manifest.read_text())
    for row in pins['files']:
        assert sha(row['path']) == row['sha256'], 'frozen source/environment changed: '+row['path']
    assert not any((STAGE/name).exists() for name in ['STOP', 'once-intent.json', 'future-run'])
    assert not any(n in sys.modules for n in ['jittor','torch','vllm','jittor_core'])
    return config, sha(manifest)

def run_bounded(command, env, directory, label, timeout):
    assert type(LIFETIME_LEASE_FD) is int and LIFETIME_LEASE_FD > 2, "exact inherited V2 fd required"
    record = dict(command=command, timeout_seconds=timeout, started_ns=time.time_ns(),
                  forced_signals=[], timed_out=False)
    with (directory/(label+'.stdout')).open('x') as out, (directory/(label+'.stderr')).open('x') as err:
        process = subprocess.Popen(command, cwd=STAGE, env=env, stdout=out, stderr=err,
                                   start_new_session=True, pass_fds=(LIFETIME_LEASE_FD,))
        record['process'] = identity(process.pid)
        seen={};started_monotonic=time.monotonic();deadline=started_monotonic+timeout;next_check=time.monotonic()
        record['started_monotonic_seconds']=started_monotonic
        record['deadline_monotonic_seconds']=deadline
        try:
            while process.poll() is None:
                for row in live_session(process.pid):seen[row['pid']]=row
                if time.monotonic()>=deadline:raise WorkerDeadlineExpired(command,timeout)
                if time.monotonic()>=next_check:
                    # Callback is only the approved Host shared-resource guard.
                    shared_check(seen)
                    next_check=time.monotonic()+5
                try:status=process.wait(timeout=min(.5,max(.01,deadline-time.monotonic())))
                except subprocess.TimeoutExpired:continue
            status=process.wait()
        except WorkerDeadlineExpired as error:
            record['timed_out']=True
            record['timeout_origin']='worker_monotonic_deadline'
            record['worker_deadline_error']=exception_evidence(error)
            if process.poll() is None:
                assert identity(process.pid)==record['process'];os.killpg(process.pid,signal.SIGTERM)
                record['forced_signals'].append('SIGTERM_OWN_PROCESS_GROUP_AFTER_TIMEOUT')
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    assert identity(process.pid)==record['process'];os.killpg(process.pid,signal.SIGKILL);record['forced_signals'].append('SIGKILL_OWN_PROCESS_GROUP_AFTER_TIMEOUT')
            status=process.wait()
        except BaseException as error:
            # A TimeoutExpired from shared_check is a failed resource guard,
            # never evidence that the worker exhausted its own time budget.
            receiver_fatal = getattr(error, 'receiver_failure', None)
            if type(receiver_fatal) is dict:
                record['http_receiver_fatal_abort'] = exception_evidence(error)
                record['http_receiver_fatal_abort']['original_receiver_failure'] = receiver_fatal
            else:
                record['shared_resource_abort']=exception_evidence(error)
            if process.poll() is None:
                assert identity(process.pid)==record['process'];os.killpg(process.pid,signal.SIGTERM)
                record['forced_signals'].append('SIGTERM_OWN_PROCESS_GROUP_HTTP_RECEIVER_FATAL' if type(receiver_fatal) is dict else 'SIGTERM_OWN_PROCESS_GROUP_SHARED_RESOURCE_ABORT')
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    assert identity(process.pid)==record['process'];os.killpg(process.pid,signal.SIGKILL);record['forced_signals'].append('SIGKILL_OWN_PROCESS_GROUP_HTTP_RECEIVER_FATAL' if type(receiver_fatal) is dict else 'SIGKILL_OWN_PROCESS_GROUP_SHARED_RESOURCE_ABORT')
            status=process.wait()
        record['observed_session_identities']=list(seen.values())
    record.update(process_exit_code=status, finished_ns=time.time_ns(),
                  normal_exit=status == 0 and not record['timed_out'] and not record['forced_signals'])
    record['session_closeout']=close_owned_session(process.pid)
    if record['session_closeout']['forced_groups']:
        record['normal_exit']=False
    write_once(directory/(label+'.process.json'), record)
    return record

def device(grant_path):
    config, manifest_sha = verify()
    grant = json.loads(Path(grant_path).read_text())
    validate_grant(config, manifest_sha, grant)
    assert os.getuid() == config['uid']
    assert os.readlink('/proc/self/ns/pid') == config['host_pid_namespace'], 'host PID namespace required'
    # Consume the one-shot before resource admission; refusal never retries.
    write_once(STAGE/'once-intent.json', dict(manifest_sha256=manifest_sha,
               controller=identity(os.getpid()), time_ns=time.time_ns()))
    output = STAGE/'future-run'
    output.mkdir(mode=0o700)
    fd = None
    result = dict(status='BLOCKED', official_test_attempts=0, core_build_attempts=0,
                  manifest_sha256=manifest_sha, support_count_change=0)
    try:
        fd = acquire_existing_kernel(config['kernel_lock'], config['uid'])
        query = subprocess.run(['/usr/local/bin/npu-smi','info'], capture_output=True,text=True,timeout=30)
        (output/'npu-smi.stdout').write_text(query.stdout)
        (output/'npu-smi.stderr').write_text(query.stderr)
        assert query.returncode == 0, 'management query failed'
        snapshot = parse_snapshot(query.stdout, 3)
        assert snapshot['free_mib'] >= 16384, 'insufficient admitted memory'
        write_once(output/'RESOURCE_ADMISSION.json', dict(snapshot=snapshot,
            kernel_lock=config['kernel_lock'], management_exit_code=query.returncode,
            agent_a_release_ack=True, shared_hccl_conflict_cleared=True,
            protocol='EXISTING_NONBLOCKING_KERNEL_FLOCK_PRIVATE_RUN_IDENTITY',
            global_claims_created=0, opaque_other_service_fds='UNKNOWN_NOT_DECLARED_ABSENT'))
        # Reread every frozen file under the retained lease immediately before use.
        for row in json.loads((STAGE/'RUN_MANIFEST.json').read_text())['files']:
            assert sha(row['path']) == row['sha256'], row['path']
        write_once(output/'owner.json',dict(controller=identity(os.getpid()),physical_devices=[3],
            run_id=config['run_id'],scope='Private Core + one official count node only'))
        env = dict(config['environment'], B_COUNT_AUTHORIZED_MANIFEST=manifest_sha)
        core_env = dict(env, JT_HCCL_LOCAL_RANK='0', ASCEND_RT_VISIBLE_DEVICES='3',
                        ASCEND_DEVICE_ID='0', JITTOR_VLLM_ACL_PHYSICAL_DEVICES='3')
        result['phase'] = 'private_core'
        result['core_build_attempts'] = 1
        core = run_bounded(config['core_command'], core_env, output, 'core', 1200)
        result['core_process'] = core
        assert core['normal_exit'], 'private Core build/load or natural exit failed; official test NOT_RUN'
        core_record = json.loads((output/'core.json').read_text())
        assert core_record['status'] == 'PASS_BUILD_LOAD_ONLY' and core_record['fallback_after_activation'] == 0
        result['phase'] = 'official_count'
        result['official_test_attempts'] = 1
        count = run_bounded(config['count_command'], env, output, 'count-controller', 210)
        result['count_controller_process'] = count
        launch=output/'count.json.launch.json'
        if launch.exists():
            launched=json.loads(launch.read_text())
            who=launched['test_process']
            assert who['uid'] == os.getuid() and launched['session_id'] == who['pid']
            try:
                assert identity(who['pid']) == who
            except FileNotFoundError:
                pass
            result['pytest_session_closeout']=close_owned_session(who['pid'])
            assert not result['pytest_session_closeout']['forced_groups'], 'official pytest required forced cleanup'
        assert count['normal_exit'], 'official controller failed or forced exit'
        test = json.loads((output/'count.json').read_text())
        process = json.loads((output/'count.json.process.json').read_text())
        assert test['exit_code'] == 0 and test['phase'] == 'complete'
        assert test['npu_assertion_evidence_complete'] is True
        assert all(test[k] == 0 for k in ['fallback_before','fallback_after','fallback_after_scope','fallback_finally'])
        assert process['test_process_exit_code'] == 0 and not process['timed_out']
        result.update(status='L1_PASS_SINGLE_NODE_ONLY', phase='complete',
                      official_device_result='PASS', l2='NOT_EVALUATED')
    except BaseException as error:
        result.update(error_type=type(error).__name__, first_error=str(error),
                      official_device_result='FAIL' if result['official_test_attempts'] else 'NOT_RUN')
        if result['core_build_attempts'] or result['official_test_attempts']:
            result['status'] = 'FAIL'
        raise
    finally:
        # run_bounded has observed actual terminal children before this release.
        result['finished_ns'] = time.time_ns()
        write_once(output/'RESULT.json', result)
        if fd is not None:
            os.close(fd)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--device',action='store_true')
    parser.add_argument('--grant',type=Path)
    args=parser.parse_args()
    if args.check_only:
        assert args.grant is None
        _,digest=verify()
        print(json.dumps(dict(status='PASS_CPU_PACKET_ONLY',manifest_sha256=digest,device_calls=0)))
    else:
        assert args.grant is not None, 'explicit unified grant file required'
        device(args.grant)

if __name__ == '__main__':
    main()

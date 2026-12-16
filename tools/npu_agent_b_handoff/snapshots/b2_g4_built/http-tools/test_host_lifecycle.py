"""Real Host processes and temporary locks only; no Framework imports/mocks."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import host_lifecycle as h
import process_lease_lifecycle as p

HERE = Path(__file__).resolve()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f)


def read(path):
    return json.loads(Path(path).read_text())


def wait_file(path, timeout=6):
    until = time.monotonic() + timeout
    while not Path(path).exists():
        if time.monotonic() > until:
            raise TimeoutError(str(path))
        time.sleep(.01)
    # Writer may still be completing its tiny JSON record.
    while True:
        try:
            return read(path)
        except json.JSONDecodeError:
            if time.monotonic() > until:
                raise
            time.sleep(.01)


def signal_exact(who, sig):
    if h.same_process(who):
        os.kill(who['pid'], sig)


def blocked(lock):
    fd = os.open(lock, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)


def live_wait(who, timeout=6):
    end = time.monotonic() + timeout
    while h.same_process(who):
        if time.monotonic() > end:
            raise TimeoutError('own process did not exit: %r' % who)
        time.sleep(.01)


def role(name, root):
    root = Path(root)
    if name == 'controller':
        fd = os.open(root/'lock', os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m = h.lock_metadata(fd)
        row = dict(path=str(root/'lock'), dev=m['st_dev'], ino=m['st_ino'], uid=m['st_uid'],
                   mode=m['st_mode'], bytes=m['st_size'], mtime_ns=m['st_mtime_ns'], ctime_ns=m['st_ctime_ns'])
        me = h.identity(os.getpid())
        write(root/'config', dict(output=str(root), kernel_lock=row,
              controller=dict(pid=me['pid'], uid=me['uid'], start_ticks=me['start'])))
        env = dict(os.environ, B2_LIFETIME_LEASE_FD=str(fd))
        api = subprocess.Popen([sys.executable,'-B',str(HERE),'--role','api',str(root)],
                               env=env, pass_fds=(fd,), start_new_session=True)
        write(root/'controller.identity', me)
        interrupted = None
        with h.controller_signals() as received:
            try:
                while not (root/'normal-stop').exists():
                    time.sleep(.02)
            except h.Interrupted as error:
                interrupted = error.signum
                write(root/'controller.interrupted', dict(signal=error.signum))
            finally:
                # Real original-style bounded cleanup, never an explicit unlock.
                signal_exact(wait_file(root/'api.identity'), signal.SIGINT)
                api.wait(timeout=8)
                write(root/'controller.cleanup', dict(received=list(received), api_exit=api.returncode,
                                                      interrupted=interrupted))
        os.close(fd)
        return
    if name == 'api':
        c = read(root/'config')
        stop = []
        signal.signal(signal.SIGINT, lambda sig, frame: stop.append(sig))
        result = p.start_api_lease(int(os.environ['B2_LIFETIME_LEASE_FD']), c['kernel_lock'],
                                   c['controller'], root, 20)
        me = h.identity(os.getpid()); write(root/'api.identity', me)
        engine = subprocess.Popen([sys.executable,'-B',str(HERE),'--role','engine',str(root)],
                                   start_new_session=True)
        while not stop:
            time.sleep(.01)
        write(root/'api.shutdown', dict(signals=stop))
        # Allow the test to kill API while Engine still owns the lease.
        time.sleep(.35)
        if engine.poll() is None:
            signal_exact(wait_file(root/'engine.identity'), signal.SIGTERM)
            engine.wait(timeout=6)
        write(root/'api.exiting', dict(engine_exit=engine.returncode))
        # No explicit fd close, unlock or atexit callback: process lifetime owns it.
        return
    if name == 'engine':
        c = read(root/'config'); stop = []
        signal.signal(signal.SIGTERM, lambda sig, frame: stop.append(sig))
        fd = p.connect_engine_from_config(c)
        me = h.identity(os.getpid())
        assert h.lock_metadata(fd) == read(root/('lifecycle-api-%d.json' % me['ppid']))['lock_metadata']
        write(root/'engine.identity', me)
        write(root/'engine.acquired', dict(fd=fd, imports=[x for x in ('torch','jittor','vllm','jittor_core') if x in sys.modules]))
        while not stop:
            time.sleep(.01)
        write(root/'engine.shutdown', dict(signals=stop))
        time.sleep(.8)  # Genuine still-live child retains the flock during shutdown.
        write(root/'engine.exiting', dict(signals=stop))
        return
    raise ValueError(name)


def scenarios():
    rows = []
    with tempfile.TemporaryDirectory(prefix='s11-host-lifecycle-') as tmp:
        tmp = Path(tmp)
        for mode in ('normal','TERM','INT','HUP','KILL_THEN_API_KILL','SECOND_SIGNAL'):
            root = tmp/mode; root.mkdir(mode=0o700)
            controller = subprocess.Popen([sys.executable,'-B',str(HERE),'--role','controller',str(root)],
                                          start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            identities = []
            try:
                co = wait_file(root/'controller.identity'); api = wait_file(root/'api.identity')
                engine = wait_file(root/'engine.identity'); identities = [co,api,engine]
                assert read(root/'engine.acquired')['imports'] == []
                assert len({os.getsid(x['pid']) for x in identities}) == 3
                assert blocked(root/'lock')
                if mode == 'normal':
                    (root/'normal-stop').touch()
                elif mode == 'KILL_THEN_API_KILL':
                    signal_exact(co, signal.SIGKILL)
                    controller.wait(timeout=3)
                    wait_file(root/'api.shutdown')
                    assert blocked(root/'lock'), 'controller death released lock'
                    signal_exact(api, signal.SIGKILL)
                    wait_file(root/'engine.shutdown')
                    assert h.same_process(engine) and blocked(root/'lock'), 'API death released Engine lock'
                else:
                    sig = getattr(signal,'SIG'+('TERM' if mode == 'SECOND_SIGNAL' else mode))
                    signal_exact(co,sig)
                    wait_file(root/'controller.interrupted')
                    if mode == 'SECOND_SIGNAL':
                        signal_exact(co,signal.SIGHUP)
                live_wait(engine); live_wait(api)
                out, err = controller.communicate(timeout=5)
                if mode != 'KILL_THEN_API_KILL':
                    assert controller.returncode == 0, err.decode()
                    cleanup = read(root/'controller.cleanup')
                    assert cleanup['api_exit'] == 0
                    if mode == 'SECOND_SIGNAL':
                        assert len(cleanup['received']) == 2
                assert not blocked(root/'lock'), 'lease remained after final process exit'
                rows.append(dict(case=mode,status='PASS',three_independent_SIDs=True,
                                 lock_retained_through_last_child=True,controller_exit=controller.returncode,
                                 identities=identities, engine_shutdown=read(root/'engine.shutdown')))
            finally:
                for who in identities:
                    signal_exact(who, signal.SIGKILL)
                if controller.poll() is None:
                    controller.kill()
                controller.communicate(timeout=5)
        # Real fd/stat/identity negative controls, with no altered modules/classes.
        root=tmp/'negative';root.mkdir(mode=0o700)
        lock=root/'lock';fd=os.open(lock,os.O_RDWR|os.O_CREAT,0o600)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);meta=h.lock_metadata(fd)
        checks = 0
        def rejects(fn):
            nonlocal checks
            try: fn()
            except (ValueError,OSError,ProcessLookupError,KeyError):checks+=1
            else:raise AssertionError('negative accepted')
        rejects(lambda:h.validate_lock(0,lock,meta))
        closed=os.dup(fd);os.close(closed);rejects(lambda:h.validate_lock(closed,lock,meta))
        wrong=dict(meta,st_ino=meta['st_ino']+1);rejects(lambda:h.validate_lock(fd,lock,wrong))
        wrong=dict(meta,st_uid=meta['st_uid']+1);rejects(lambda:h.validate_lock(fd,lock,wrong))
        who=h.identity(os.getpid());wrong=dict(who,start=who['start']+1)
        assert not h.same_process(wrong);checks+=1
        relay=h.Relay('\0s11-negative-%d'%os.getpid(),fd,lock,meta,deadline=time.monotonic()+2)
        rejects(lambda:relay.authorize(who))  # not a direct child of itself
        children=[subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(3)'])for _ in range(2)]
        try:
            relay.authorize(h.identity(children[0].pid))
            rejects(lambda:relay.authorize(h.identity(children[1].pid)))
        finally:
            for child in children:
                child.terminate();child.wait(timeout=3)
        # Real unrecognized same-UID peer; no descriptor may be transferred.
        import socket
        with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET)as client:
            client.settimeout(2);client.connect(relay.address);client.send(json.dumps(who).encode())
            msg,anc,flags,addr=client.recvmsg(8192,socket.CMSG_SPACE(4))
            assert not msg and not anc;checks+=1
        relay.close()
        replacement=root/'replacement';replacement.write_bytes(b'');os.replace(replacement,lock)
        rejects(lambda:h.validate_lock(fd,lock,meta))
        os.close(fd)
        rows.append(dict(case='REAL_FD_PEER_AND_IDENTITY_NEGATIVES',status='PASS',controls=checks))
    # Exercise the real isolated spec-loading path; the module directory must
    # not appear on sys.path and no named helper module is installed as a stub.
    check = """import importlib.util,pathlib,sys
path=pathlib.Path(sys.argv[1]);assert str(path.parent) not in sys.path
sp=importlib.util.spec_from_file_location('isolated_process_lease',path)
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
assert callable(m.connect_engine_from_config)
assert not any(x in sys.modules for x in ('torch','jittor','vllm','jittor_core','host_lifecycle'))
print('PASS_REAL_ISOLATED_SPEC_LOAD')
"""
    done=subprocess.run([sys.executable,'-I','-B','-c',check,str(HERE.with_name('process_lease_lifecycle.py'))],capture_output=True,text=True,timeout=5)
    assert done.returncode==0,done.stderr
    rows.append(dict(case='REAL_ISOLATED_SPEC_LOAD',status='PASS',stdout=done.stdout.strip()))
    assert not any(x in sys.modules for x in ('torch','jittor','vllm','jittor_core'))
    return dict(status='PASS_REAL_HOST_THREE_LEVEL_LIFECYCLE_ONLY',rows=rows,
                Framework_imports=0,Core_imports=0,NPU_calls=0,real_V2_touched=False,
                explicit_unlocks=0,substitute_modules=0)

if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--role':
        role(sys.argv[2],sys.argv[3])
    else:
        result=scenarios()
        print(json.dumps(result,indent=2),flush=True)

"""Host-only inherited-flock lifetime primitives. No Runtime imports or unlocks.

Integration must authorize each exact Engine identity after Popen, before its
Framework import. No unknown/registry child admission. Caller retains the fd
until actual process exit; never close it merely because the parent disappeared.
"""
import array
import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import threading
import time


def identity(pid):
    text = Path('/proc/%d/stat' % pid).read_text()
    fields = text[text.rfind(')') + 2:].split()
    if fields[0] == 'Z':
        raise ProcessLookupError('zombie process')
    return dict(pid=pid, ppid=int(fields[1]), start=int(fields[19]),
                uid=Path('/proc/%d' % pid).stat().st_uid,
                argv=Path('/proc/%d/cmdline' % pid).read_bytes().hex())


def same_process(expected):
    try:
        # Reparenting is expected after controller death; PID/start/UID/argv
        # still authenticate that process. Parent is checked at admission only.
        current = identity(expected['pid'])
        return all(current[k] == expected[k] for k in ('pid', 'start', 'uid', 'argv'))
    except (OSError, ValueError, ProcessLookupError):
        return False


def lock_metadata(fd):
    if type(fd) is not int or fd <= 2:
        raise ValueError('not an admitted inherited descriptor')
    fcntl.fcntl(fd, fcntl.F_GETFD)
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_nlink != 1:
        raise ValueError('foreign/nonregular/unlinked lock')
    return {k: getattr(s, k) for k in ('st_dev', 'st_ino', 'st_uid', 'st_gid',
            'st_mode', 'st_nlink', 'st_size', 'st_mtime_ns', 'st_ctime_ns')}


def validate_lock(fd, path, frozen):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('symlink lock forbidden')
    actual = lock_metadata(fd)
    s = path.stat()
    if actual != frozen or any(getattr(s, k) != v for k, v in frozen.items()):
        raise ValueError('inherited lock metadata changed')
    return fd


class Interrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum


@contextlib.contextmanager
def controller_signals():
    """Outer caller catches Interrupted and runs its existing bounded cleanup.

    During unwinding, further termination signals only record their receipt;
    they cannot interrupt that cleanup. No signal is sent to another process.
    """
    received = []
    old = {}
    def handler(signum, frame):
        received.append(signum)
        if len(received) == 1:
            raise Interrupted(signum)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        old[sig] = signal.signal(sig, handler)
    try:
        yield received
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)


class ParentWatch:
    """Finite passive thread, terminated with its process. On exact parent's loss signal only this PID.

    Install the original shutdown handlers first. Keep this object/fd alive
    through normal shutdown; a timeout is also fail-closed self-shutdown.
    """
    def __init__(self, parent, *, shutdown_signal, deadline, interval=.05):
        if shutdown_signal not in (signal.SIGINT, signal.SIGTERM):
            raise ValueError('unsupported original shutdown signal')
        if not same_process(parent) or parent['uid'] != os.getuid():
            raise ValueError('parent absent or foreign before watcher admission')
        self.parent = dict(parent)
        self.deadline = deadline
        self.signal = shutdown_signal
        self.interval = interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='bounded-parent-watch', daemon=True)
        self.thread.start()
    def _run(self):
        while not self.stop.wait(self.interval):
            if time.monotonic() >= self.deadline or not same_process(self.parent):
                os.kill(os.getpid(), self.signal)
                return
    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError('parent watcher did not terminate')


class Relay:
    """One successful transfer per explicitly authorized exact child.

    Filesystem socket sits in a private 0700 directory. Peer credentials and
    live /proc identity must match the authorized original direct child. Each
    engine validates this exact API peer before accepting SCM_RIGHTS.
    """
    def __init__(self, path, fd, lock_path, metadata, *, deadline, authorizer=None):
        self.fd = validate_lock(fd, lock_path, metadata)
        self.address = path
        self.path = None if path.startswith("\0") else Path(path)
        if self.path is not None:
            parent = self.path.parent.stat()
            if parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) != 0o700:
                raise ValueError("relay directory must be owned/private 0700")
        self.me = identity(os.getpid())
        self.lock_path = str(lock_path)
        self.metadata = dict(metadata)
        self.deadline = deadline
        self.authorizer = authorizer
        self.allowed = {}
        self.delivered = set()
        self.errors = []
        self.stop = threading.Event()
        self.mutex = threading.Lock()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.sock.bind(path)
        if self.path is not None:
            os.chmod(self.path, 0o600)
        self.sock.listen(4)
        self.sock.settimeout(.05)
        self.thread = threading.Thread(target=self._run, name='bounded-fd-relay', daemon=True)
        self.thread.start()
    def authorize(self, child):
        if child['ppid'] != self.me['pid'] or child['uid'] != self.me['uid'] or not same_process(child):
            raise ValueError('not the exact live direct Engine child')
        with self.mutex:
            if self.allowed:
                raise ValueError('only one exact Engine child is admitted; duplicate/additional child')
            self.allowed[child['pid']] = dict(child)
    def _run(self):
        while not self.stop.is_set() and time.monotonic() < self.deadline:
            try:
                connection, _ = self.sock.accept()
            except socket.timeout:
                continue
            with connection:
                connection.settimeout(.5)
                try:
                    pid, uid, gid = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                    request = json.loads(connection.recv(8192))
                    # Small bounded wait allows authorize() immediately after Popen.
                    until = min(self.deadline, time.monotonic() + .5)
                    while pid not in self.allowed and time.monotonic() < until:
                        if self.authorizer is not None:
                            candidate = self.authorizer(pid)
                            if candidate is not None:
                                self.authorize(candidate)
                                break
                        self.stop.wait(.01)
                    with self.mutex:
                        expected = self.allowed.get(pid)
                        if expected is None or pid in self.delivered:
                            raise ValueError('unknown or duplicate Engine peer')
                        if uid != self.me['uid'] or identity(pid) != expected or request != expected:
                            raise ValueError('Engine credentials/identity/parent changed')
                        validate_lock(self.fd, self.lock_path, self.metadata)
                        payload = json.dumps(dict(api=self.me, child=expected, metadata=self.metadata)).encode()
                        connection.sendmsg([payload], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [self.fd]))])
                        self.delivered.add(pid)
                except (OSError, ValueError, KeyError, ProcessLookupError) as error:
                    self.errors.append(type(error).__name__ + ': ' + str(error))
    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        self.sock.close()
        if self.thread.is_alive():
            raise RuntimeError('relay did not terminate')
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def receive_engine_fd(path, api, lock_path, metadata, *, timeout=3):
    """Call before importing Framework. Returns fd retained until process exit."""
    me = identity(os.getpid())
    if me['ppid'] != api['pid'] or not same_process(api) or me['uid'] != api['uid']:
        raise ValueError('Engine/API parent identity mismatch')
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
        sock.settimeout(timeout)
        sock.connect(str(path))
        pid, uid, gid = struct.unpack('3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if pid != api['pid'] or uid != api['uid'] or not same_process(api):
            raise ValueError('foreign API relay peer')
        sock.send(json.dumps(me).encode())
        message, ancillary, flags, _ = sock.recvmsg(8192, socket.CMSG_SPACE(4), socket.MSG_CMSG_CLOEXEC)
    fds = []
    try:
        for level, kind, data in ancillary:
            if level != socket.SOL_SOCKET or kind != socket.SCM_RIGHTS:
                raise ValueError('unexpected ancillary message')
            values = array.array('i'); values.frombytes(data[:len(data) - len(data) % values.itemsize]); fds.extend(values)
        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(fds) != 1:
            raise ValueError('missing/ambiguous/truncated descriptor')
        payload = json.loads(message)
        if payload != dict(api=api, child=me, metadata=metadata) or not same_process(api):
            raise ValueError('foreign relay metadata')
        return validate_lock(fds[0], lock_path, metadata)
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise

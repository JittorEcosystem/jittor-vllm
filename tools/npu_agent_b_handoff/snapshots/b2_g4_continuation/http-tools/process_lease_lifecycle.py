"""Finite Host lease handoff interface for source-authenticated executor hooks.

The caller MUST first perform its existing exact CPython spawn-argv AST check.
Engine role declaration is preliminary: original bootstrap CodeType validation
must still pass later, otherwise the execution fails. Never use this to admit
registry or unrecognized children. There are no Runtime/device imports here.
"""
import json
import os
from pathlib import Path
import signal
import sys
import time
import importlib.util
_spec = importlib.util.spec_from_file_location('source_bound_host_lifecycle', Path(__file__).with_name('host_lifecycle.py'))
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
Relay, ParentWatch = _host.Relay, _host.ParentWatch
identity, same_process = _host.identity, _host.same_process
lock_metadata, validate_lock = _host.lock_metadata, _host.validate_lock
controller_signals, Interrupted = _host.controller_signals, _host.Interrupted

_PROCESS_LIFETIME_HANDLES = []


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)


def _read_owned(path):
    p = Path(path)
    if p.is_symlink() or p.stat().st_uid != os.getuid():
        raise ValueError('foreign lifecycle declaration')
    return json.loads(p.read_text())


def _identity(value):
    """Accept our canonical identity or the executor's documented field names."""
    v = dict(value)
    if 'start' not in v:
        v['start'] = v.get('start_ticks', v.get('start_tick'))
    if isinstance(v.get('argv'), list):
        v['argv'] = b''.join(os.fsencode(x) + b'\0' for x in v['argv']).hex()
    current = identity(v['pid'])
    if not all(v.get(k) == current[k] for k in ('pid', 'start', 'uid')) or ('argv' in v and v['argv'] != current['argv']):
        raise ValueError('frozen process identity mismatch')
    return current


def _lock(fd, row):
    actual = lock_metadata(fd)
    aliases = dict(dev='st_dev', ino='st_ino', uid='st_uid', mode='st_mode',
                   bytes='st_size', mtime_ns='st_mtime_ns', ctime_ns='st_ctime_ns')
    for key, field in aliases.items():
        if key not in row or row[key] != actual[field]:
            raise ValueError('frozen lock field mismatch: ' + key)
    validate_lock(fd, row['path'], actual)
    return actual


def start_api_lease(fd, lock_row, controller_identity, output, max_seconds):
    """Return JSON-compatible {api,endpoint,lock_metadata,...}; keep fd until exit.

    Read fd number from B2_LIFETIME_LEASE_FD; controller Popen must use
    pass_fds=(fd,). No preexec_fn, detach, explicit unlock or early fd close.
    """
    controller = _identity(controller_identity)
    me = identity(os.getpid())
    if me['ppid'] != controller['pid']:
        raise ValueError('API is not exact controller child')
    if type(max_seconds) not in (int, float) or not 0 < max_seconds <= 86400:
        raise ValueError('finite lifecycle deadline required')
    meta = _lock(fd, lock_row)
    root = Path(output)
    endpoint = '\0s11-lease-%d-%d-%d' % (me['uid'], me['pid'], me['start'])
    deadline = time.monotonic() + max_seconds
    def authorize(pid):
        path = root / ('lifecycle-engine-%d.json' % pid)
        if not path.exists():
            return None
        declaration = _read_owned(path)
        if declaration.get('role') != 'engine-before-framework' or declaration.get('api') != me or declaration.get('controller') != controller:
            raise ValueError('unknown/preliminary Engine role or parent binding')
        child = declaration['child']
        if identity(pid) != child or child['ppid'] != me['pid']:
            raise ValueError('Engine declaration differs from live exact child')
        return child
    relay = Relay(endpoint, fd, lock_row['path'], meta, deadline=deadline, authorizer=authorize)
    watch = ParentWatch(controller, shutdown_signal=signal.SIGINT, deadline=deadline)
    result = dict(api=me, controller=controller, endpoint=endpoint,
                  lock_metadata=meta, lock_path=lock_row['path'], max_seconds=max_seconds,
                  admission='PRELIMINARY_ORIGINAL_SPAWN_ONLY_BOOTSTRAP_PROOF_STILL_REQUIRED')
    _PROCESS_LIFETIME_HANDLES.append((fd, relay, watch))
    _write(root / ('lifecycle-api-%d.json' % me['pid']), result)
    return result


def connect_engine_lease(endpoint, lock_row, expected_API_identity, controller_identity, output):
    """Write preliminary exact-spawn declaration and acquire same OFD before Framework.

    endpoint is the complete JSON result from start_api_lease, read from
    execution/lifecycle-api-<actual_ppid>.json. Return fd; keep handles globally.
    Existing exact original bootstrap/profile gate remains mandatory later.
    """
    api = _identity(expected_API_identity)
    controller = _identity(controller_identity)
    me = identity(os.getpid())
    if me['ppid'] != api['pid'] or endpoint['api'] != api or endpoint['controller'] != controller:
        raise ValueError('Engine/API/controller identity chain mismatch')
    if endpoint['lock_path'] != lock_row['path']:
        raise ValueError('foreign lock path')
    _write(Path(output) / ('lifecycle-engine-%d.json' % me['pid']),
           dict(role='engine-before-framework', api=api, controller=controller, child=me))
    fd = _host.receive_engine_fd(endpoint['endpoint'], api, lock_row['path'], endpoint['lock_metadata'])
    try:
        _lock(fd, lock_row)
        watch = ParentWatch(api, shutdown_signal=signal.SIGTERM,
                            deadline=time.monotonic() + endpoint['max_seconds'])
    except BaseException:
        os.close(fd)
        raise
    _PROCESS_LIFETIME_HANDLES.append((fd, watch))
    imported=[name for name in ('jittor','jittor_core','torch','vllm','acl') if name in sys.modules]
    assert not imported, 'Framework imported before exact Engine lifetime lease'
    _write(Path(output) / ('lifecycle-engine-%d.lease.json' % me['pid']),
           dict(child=me, api=api, controller=controller, fd=fd, lock_metadata=lock_metadata(fd),
                same_open_file_description_via='SCM_RIGHTS', Framework_imports_before_lease=imported))
    return fd


def connect_engine_from_config(config):
    """Convenience for authenticated original Engine spawn sitecustomize hook."""
    root = Path(config['output'])
    api_pid = os.getppid()
    endpoint = _read_owned(root / ('lifecycle-api-%d.json' % api_pid))
    if endpoint['api']['pid'] != api_pid:
        raise ValueError('foreign API receipt')
    return connect_engine_lease(endpoint, config['kernel_lock'], endpoint['api'],
                                endpoint['controller'], root)

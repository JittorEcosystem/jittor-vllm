"""Strict formal-ledger publication, separate from queue/Host observations.

The runner supplies an already qualified current receipt and its pinned phase.
This module grants no execution permission and imports no tensor/runtime code.
"""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time
import uuid

CANONICAL_LEDGER = Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/npu-test-coordination-20261118/OFFICIAL_NODE_RESULTS.json')
GATES = ('original_assertions', 'exact_acl_callsite', 'zero_fallback',
         'device_residency', 'source_identity', 'isolation', 'natural_exit', 'cache_integrity')
IDENTITY = ('framework', 'adapter', 'upstream_commit', 'core_sha256',
            'physical_device', 'v2_lock_sha256')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def pin(path):
    path = Path(path)
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)


def checked(item):
    require(isinstance(item, dict), 'Evidence pin must be an object')
    path = Path(item.get('path', ''))
    require(path.is_absolute() and path.is_file(), 'Missing absolute evidence file')
    require(digest(path) == item.get('sha256'), 'Evidence SHA changed: '+str(path))
    if 'bytes' in item:
        require(path.stat().st_size == item['bytes'], 'Evidence size changed')
    return path


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def _inside(path, root):
    return Path(path).resolve().is_relative_to(root.resolve())


def authority(descriptor, ledger):
    """Avoid a descriptor/phase SHA cycle via two runner-supplied references.

    descriptor_path names the original pinned descriptor. publication_phase is
    the exact phase pin just validated by the runner; neither may replace its
    original frozen descriptor field. Only these two extra fields are allowed.
    """
    original_path = Path(descriptor.get('descriptor_path', ''))
    require(original_path.is_absolute() and original_path.is_file(), 'Original descriptor path required')
    original = read(original_path)
    require({k:v for k,v in descriptor.items() if k not in ('descriptor_path','publication_phase')} == original,
            'Publication descriptor differs from frozen original')
    phase_path = checked(descriptor.get('publication_phase'))
    phase = read(phase_path)
    require(phase.get('schema') == 'finite-npu-screening-phase-v1', 'Unknown publication phase')
    require(phase.get('backend_grant_enforced') is True and phase.get('user_authority_evidence'),
            'Explicit user authority/backend grant required')
    require(phase.get('core_builds') == 0, 'Publication phase permits Core builds')
    now = time.time()
    require(phase.get('not_before_unix', now+1) <= now < phase.get('expires_unix', 0), 'Publication phase expired')
    require(digest(original_path) in phase.get('descriptor_sha256', []), 'Descriptor outside publication phase')
    require(descriptor.get('physical_device') in phase.get('physical_devices', []), 'Device outside phase')
    formal = phase.get('formal_ledger', {})
    require(formal.get('publication_authorized') is True and formal.get('path') == str(ledger),
            'Exact formal ledger publication authority required')
    pins = phase.get('authority_pins', [])
    require(isinstance(pins, list) and pins, 'Publication authority pins required')
    for item in pins:
        checked(item)
    fixture = phase.get('host_fixture') is True
    if fixture:
        root = Path(phase.get('fixture_root', ''))
        require(root.is_absolute() and _inside(root, Path(tempfile.gettempdir()))
                and root != Path(tempfile.gettempdir()) and (root/'.npu-ledger-host-fixture').is_file(),
                'Explicit isolated temporary fixture root required')
        require(ledger != CANONICAL_LEDGER and _inside(ledger, root), 'Fixture cannot write canonical/outside ledger')
        require(original.get('host_fixture') is True, 'Fixture descriptor must be explicit')
        for path in [original_path, phase_path] + [checked(p) for p in pins]:
            require(_inside(path, root), 'Fixture authority escaped temporary root')
    else:
        require(ledger == CANONICAL_LEDGER and original.get('host_fixture') is not True,
                'Only the explicit canonical ledger is allowed')
        json_authorities = [read(p['path']) for p in pins if p['path'].endswith('.json')]
        require(not any(isinstance(value,dict) and value.get('host_fixture') is True
                        for value in json_authorities),
                'Fixture evidence cannot authorize canonical publication')
    return phase, fixture


def qualify(receipt_path, d, fixture):
    r = read(receipt_path)
    require(r.get('schema') == 'qualified-npu-packet-result-v1'
            and r.get('qualification_kind') == 'runner-executed'
            and d.get('qualification_kind') in (None, 'runner-executed'),
            'Only actual runner-executed qualified receipts may publish')
    require(d.get('schema') == 'reviewed-npu-packet-v1'
            and d.get('worker_isolation') in ('independent-serial','single-pytest-qualified-v1'),
            'Unknown runner descriptor/profile')
    require(r.get('host_fixture', False) is fixture and d.get('host_fixture', False) is fixture,
            'Receipt fixture scope mismatch')
    for key in IDENTITY:
        require(key in d and type(r.get(key)) is type(d[key]) and r[key] == d[key],
                'Receipt identity mismatch: '+key)
    require(type(d['physical_device']) is int, 'Physical device must be an integer')
    require(d.get('core_builds') == 0 and d.get('retry_count') == 0 and r.get('core_builds') == 0,
            'Core build/retry not permitted')
    require(type(r.get('core_imports')) is int and 0 < r['core_imports'] <= d.get('max_core_imports', 0)
            and r.get('core_imports_complete') is True, 'Incomplete Core import evidence')
    require(r.get('safe_to_continue') is True and r.get('controller_natural_exit') is True,
            'Unsafe/non-natural controller terminal')
    require(isinstance(d.get('nodes'), list) and d['nodes'] and len(d['nodes']) == len(set(d['nodes'])),
            'Exact distinct descriptor nodes required')
    require(all(isinstance(n,str) and '::' in n for n in d['nodes']), 'Invalid node ID')
    pins = d.get('pins', [])
    require(isinstance(pins,list) and pins, 'Descriptor input pins required')
    pinned = {}
    for item in pins:
        path = checked(item); pinned[str(path.resolve())] = item['sha256']
    for field in ('core_file','core_stamp','verifier_file'):
        path = Path(d.get(field,''))
        require(path.is_absolute() and str(path.resolve()) in pinned, 'Unpinned '+field)
    require(digest(d['core_file']) == d['core_sha256'], 'Actual Core SHA differs')
    if not fixture:
        require(Path(d['verifier_file']).resolve() in {
            Path(__file__).with_name('npu_screen_projector.py').resolve(),
            Path(__file__).with_name('npu_screen_shared_verifier.py').resolve()},
            'Unreviewed formal verifier source')
    rows = r.get('nodes', [])
    require(isinstance(rows,list) and len(rows) == len(d['nodes'])
            and [x.get('node_id') for x in rows] == d['nodes'], 'Missing/duplicate/reordered nodes')
    eligible = []; skipped = []
    for row in rows:
        status = row.get('status'); node = row['node_id']
        require(status in ('PASS','FAIL','BLOCKED','SKIP','UNKNOWN','NOT_RUN','TIMEOUT'), 'Unknown node status')
        if status not in ('PASS','FAIL'):
            skipped.append(dict(node=node,status=status,reason='queue-only status')); continue
        if status == 'FAIL' and row.get('eligible_formal_execution') is not True:
            skipped.append(dict(node=node,status=status,reason='FAIL lacks explicit formal eligibility')); continue
        evidence = row.get('evidence', [])
        require(isinstance(evidence,list) and evidence, 'Raw node evidence pins required')
        for item in evidence:
            checked(item)
        require(row.get('official_function_entered') is True
                and row.get('extra_compute_used_for_acceptance') is False,
                'Official function/extra-compute evidence incomplete')
        required = GATES if status == 'PASS' else GATES[1:]
        require(all(row.get('checks',{}).get(g) is True for g in required), 'Incomplete formal acceptance gates')
        source = d.get('official_sources', {}).get(node)
        source_path = checked(source)
        require(pinned.get(str(source_path.resolve())) == source['sha256'], 'Official source not descriptor-pinned')
        official_file = Path(node.split('::',1)[0])
        require(not official_file.is_absolute() and '..' not in official_file.parts
                and source_path.as_posix().endswith('/'+official_file.as_posix()),
                'Official source path differs from exact node file')
        if status == 'FAIL':
            inputs = row.get('device_input_evidence', [])
            require(isinstance(inputs,list) and inputs, 'FAIL requires actual device input evidence')
            known = {(str(Path(p['path']).resolve()),p['sha256']) for p in evidence}
            for item in inputs:
                path = checked(item)
                require((str(path.resolve()),item['sha256']) in known, 'Device input evidence outside raw pins')
        eligible.append((row,source))
    return r, eligible, skipped


def ledger_counts(data):
    rows = data.get('current_NPU_results')
    require(isinstance(rows,list) and isinstance(data.get('results'),list), 'Unsupported formal ledger schema')
    keys = [(r.get('official_upstream_commit'),r.get('backend'),r.get('node')) for r in rows]
    require(len(keys) == len(set(keys)) and all(k[1]=='Jittor ACL' and k[2] for k in keys), 'Duplicate/invalid current ledger nodes')
    require(all(r.get('status') in ('PASS','FAIL') for r in rows), 'Nonformal status in current ledger')
    return dict(NPU_executed=len(rows), NPU_PASS=sum(r['status']=='PASS' for r in rows),
                NPU_FAIL=sum(r['status']=='FAIL' for r in rows))


def publish(receipt_path, descriptor, ledger_path):
    """Publish strict current observations under an explicit phase authority.

    The caller must first run its pinned verifier. This boundary validates all
    evidence again, serializes own writers, preserves a byte-exact before file,
    and atomically replaces only the expressly authorized ledger.
    """
    require(isinstance(descriptor,dict), 'Validated descriptor object required')
    ledger = Path(ledger_path)
    require(ledger.is_absolute() and ledger.is_file() and not ledger.is_symlink(), 'Existing absolute regular ledger required')
    require(str(ledger) == str(ledger.resolve()), 'Canonical ledger path must not alias')
    receipt_pin = pin(Path(receipt_path).resolve())
    phase, fixture = authority(descriptor, ledger)
    descriptor_pin = pin(descriptor['descriptor_path'])
    r, eligible, skipped = qualify(receipt_path, descriptor, fixture)
    require(digest(receipt_path) == receipt_pin['sha256'], 'Receipt changed during qualification')
    require(Path(receipt_path).stat().st_mtime >= phase['not_before_unix'], 'Receipt predates current phase')
    if fixture:
        root = Path(phase['fixture_root'])
        require(_inside(receipt_path,root), 'Fixture receipt outside temporary root')
        for p in descriptor['pins']:
            require(_inside(p['path'],root), 'Fixture input outside temporary root')
        for node in r['nodes']:
            for item in node.get('evidence',[]) + node.get('device_input_evidence',[]):
                require(_inside(item['path'],root), 'Fixture raw evidence outside temporary root')
    lockpath = ledger.with_name(ledger.name+'.publisher.lock')
    fd = os.open(lockpath,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        lock_stat = os.fstat(fd)
        require(lock_stat.st_uid == os.getuid() and stat.S_ISREG(lock_stat.st_mode),
                'Publisher lock is not an own regular file')
        fcntl.flock(fd,fcntl.LOCK_EX)
        ledger_mode = stat.S_IMODE(ledger.stat().st_mode)
        before_bytes = ledger.read_bytes(); before_sha = hashlib.sha256(before_bytes).hexdigest()
        data = json.loads(before_bytes); counts = ledger_counts(data)
        require(all(data.get('summary',{}).get(k) == v for k,v in counts.items()), 'Existing ledger counts disagree')
        prior = data.get('automatic_publications', [])
        require(isinstance(prior,list), 'Invalid publication history')
        if any(p['receipt']['sha256'] == receipt_pin['sha256'] for p in prior):
            return dict(status='ALREADY_PUBLISHED',published=0,skipped=skipped,ledger_sha256=before_sha)
        current = {(x['official_upstream_commit'],x['backend'],x['node']):x for x in data['current_NPU_results']}
        historical_pass = {(x.get('official_upstream_commit'),x.get('backend'),x.get('node'))
                           for x in data['results'] if x.get('status') == 'PASS'}
        new_rows = []
        for row, source in eligible:
            key = (r['upstream_commit'],'Jittor ACL',row['node_id'])
            old = current.get(key)
            if key in historical_pass or (old and old['status'] == 'PASS'):
                skipped.append(dict(node=row['node_id'],status=row['status'],reason='Existing formal PASS preserved')); continue
            if old and old['status'] == row['status'] and old.get('evidence_pins') == row['evidence']:
                skipped.append(dict(node=row['node_id'],status=row['status'],reason='No new raw node evidence')); continue
            item = dict(node=row['node_id'],status=row['status'],backend='Jittor ACL',
                        official_upstream_commit=r['upstream_commit'],official_test_sha256=source['sha256'],
                        official_test_source=copy.deepcopy(source),
                        framework=r['framework'],product=r['adapter'],Core_sha256=r['core_sha256'],
                        physical_device=r['physical_device'],v2_lock_sha256=r['v2_lock_sha256'],
                        Core_builds=0,Core_loads_scope='Shared packet imports: '+str(r['core_imports']),
                        fallback=0,evidence=[receipt_pin['path']]+[p['path'] for p in row['evidence']],
                        evidence_pins=copy.deepcopy(row['evidence']),receipt=receipt_pin,
                        acceptance_ns=time.time_ns(),acceptance_scope='Strict current runner verifier; not Host/collection evidence',
                        failure_class=row.get('failure_class'),checks=copy.deepcopy(row['checks']))
            current[key] = item; new_rows.append(item)
        if not new_rows:
            return dict(status='NO_NEW_FORMAL_EVIDENCE',published=0,skipped=skipped,ledger_sha256=before_sha)
        tx = str(time.time_ns())+'-'+uuid.uuid4().hex
        directory = ledger.parent/(ledger.name+'.publication-history')/tx
        directory.mkdir(parents=True,exist_ok=False)
        with (directory/'before.json').open('xb') as stream:
            stream.write(before_bytes);stream.flush();os.fsync(stream.fileno())
        with (directory/'receipt.json').open('xb') as stream:
            stream.write(Path(receipt_path).read_bytes());stream.flush();os.fsync(stream.fileno())
        require(digest(directory/'receipt.json') == receipt_pin['sha256'], 'Receipt changed during transaction')
        data['results'].extend(copy.deepcopy(new_rows))
        data['current_NPU_results'] = list(current.values())
        data['summary'].update(ledger_counts(data)); data['updated_ns'] = time.time_ns()
        transaction = dict(transaction_id=tx,receipt=receipt_pin,descriptor=descriptor_pin,
                           phase=descriptor['publication_phase'],before_sha256=before_sha,published=len(new_rows),
                           before_counts=counts,after_counts=ledger_counts(data),host_fixture=fixture)
        data.setdefault('automatic_publications',[]).append(transaction)
        write_new(directory/'PREPARED.json',transaction)
        temp = ledger.with_name('.'+ledger.name+'.'+tx+'.tmp')
        write_new(temp,data)
        os.chmod(temp,ledger_mode)
        require(not ledger.is_symlink() and digest(ledger) == before_sha, 'Ledger changed outside writer transaction')
        require(digest(receipt_path) == receipt_pin['sha256'], 'Receipt changed before commit')
        require(digest(descriptor_pin['path']) == descriptor_pin['sha256'], 'Descriptor changed before commit')
        authority(descriptor, ledger)
        os.replace(temp,ledger)
        dirfd = os.open(ledger.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dirfd)
        finally:os.close(dirfd)
        after = pin(ledger)
        write_new(directory/'COMMITTED.json',dict(transaction,ledger=after))
        return dict(status='PUBLISHED',published=len(new_rows),skipped=skipped,
                    counts=ledger_counts(data),ledger_sha256=after['sha256'],audit=str(directory/'COMMITTED.json'))
    finally:
        os.close(fd)

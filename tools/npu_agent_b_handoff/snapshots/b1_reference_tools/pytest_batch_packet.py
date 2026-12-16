"""Finite one-pytest ACL packet using the existing V2 lock and shared guard."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_device_binding(config,request=None):
    shared=load('exact_batch_approved_device_contract',Path(__file__).with_name('routine_shared_runtime.py'))
    physical=shared.device_environment(config)
    shared.shared_config(config)
    if request is not None:
        assert type(request['physical_devices'])is list and len(request['physical_devices'])==1
        assert type(request['physical_devices'][0])is int and request['physical_devices']==config['physical_devices']
    return physical


def cache_pin(item):
    assert isinstance(item,dict), 'cache contract pin required'
    path=Path(item['path'])
    assert path.is_absolute() and path.is_file() and sha(path)==item['sha256'], 'cache contract pin changed'
    if 'bytes' in item:assert path.stat().st_size==item['bytes']
    return path


def cache_rows(value):
    rows=value['files'];assert isinstance(rows,list)
    result={}
    for row in rows:
        path=Path(row['path'])
        assert path.is_absolute() and str(path) not in result, 'cache path duplicate/nonabsolute'
        assert type(row['bytes'])is int and row['bytes']>=0 and len(row['sha256'])==64
        assert all(c in '0123456789abcdef'for c in row['sha256'])
        result[str(path)]=row
    return result


def phase_cache_policy(config,manifest):
    contract=config['phase_cache_contract'];policy_path=cache_pin(contract['policy'])
    policy=read(policy_path);pins={r['path']:r['sha256']for r in manifest['files']}
    assert policy['schema']=='single-pytest-phase-cache-policy-v1'
    assert policy['phase_id']==contract['phase_id'] and policy['mutation_contract']=='native-lock-exact-official-shim-v1'
    assert pins.get(str(policy_path))==contract['policy']['sha256'], 'cache policy not immutable manifest input'
    for key in ('executor','executor_commit','candidate','Core','stamp','physical_devices',
                'expected_pci_bus','kernel_lock','lock_contract_sha256','cache_roots'):
        assert policy[key]==config[key], 'phase cache identity differs: '+key
    assert policy['upstream_commit']==read(config['source_identity'])['upstream_commit']
    assert len(policy['cache_roots'])==2 and len(set(policy['cache_roots']))==2
    for name in ('initial_baseline','strict_verifier'):
        path=cache_pin(policy[name]);assert pins.get(str(path))==policy[name]['sha256'], 'cache policy input not frozen'
    dependencies=policy['strict_verifier_dependencies'];assert dependencies
    for item in dependencies:
        path=cache_pin(item);assert pins.get(str(path))==item['sha256'], 'cache verifier dependency not frozen'
    allowed={row['path']:row['sha256']for row in policy['immutable_cache_pins']}
    assert len(allowed)==len(policy['immutable_cache_pins'])
    assert str(Path(config['Core']['path']).parents[2]/'jittor.lock')not in allowed, 'mutable native lock cannot be an immutable input'
    for field in ('Core','stamp'):
        row=config[field];assert allowed.get(row['path'])==pins.get(row['path'])==row['sha256']
    for row in manifest['files']:
        if any(Path(row['path']).is_relative_to(Path(root))for root in config['cache_roots']):
            assert allowed.get(row['path'])==row['sha256'], 'mutable cache byte included in phase manifest'
    for row in policy['immutable_cache_pins']:
        cache_pin(row);assert pins.get(row['path'])==row['sha256'], 'immutable cache ingredient not pinned'
    packets=policy['packets'];assert 1<=len(packets)<=100
    assert len({p['packet_id']for p in packets})==len(packets)
    assert len({p['packet_root']for p in packets})==len(packets)
    all_nodes=[]
    for i,item in enumerate(packets):
        assert item['predecessor_packet_id']==(packets[i-1]['packet_id']if i else None)
        assert Path(item['packet_root']).is_absolute() and 1<=len(item['nodes'])<=100
        all_nodes.extend(item['nodes'])
    assert len(all_nodes)==len(set(all_nodes)), 'phase nodes repeated across packets'
    positions=[i for i,p in enumerate(packets)if p['packet_id']==config['run_id']]
    assert len(positions)==1
    index=positions[0];item=packets[index]
    assert item['nodes']==config['nodes'] and item['packet_root']==str(Path(config['batch_evidence']).parent.parent)
    assert item['predecessor_packet_id']==contract['expected_predecessor_packet_id']
    initial=cache_rows(read(policy['initial_baseline']['path']))
    baseline_count=policy.get('initial_baseline_count',3145)
    assert type(baseline_count)is int and 0<baseline_count<=100000
    assert len(initial)==baseline_count, 'phase requires the exact reviewed baseline file count'
    assert config['cache_inventory']==policy['initial_baseline']['path']
    assert all(any(Path(p).is_relative_to(Path(root))for root in config['cache_roots'])for p in initial)
    return policy,index,initial


def phase_cache_snapshot(config,manifest,prepared_bridge=None,prepared_bridge_sha=None,check_actual=True):
    """Resolve only the immutable initial baseline or a strict in-phase POST chain.

    Pure Host: no lock acquisition, process action, device query or Runtime.
    The same resolution and full byte comparison runs again under the real V2.
    """
    policy,index,initial=phase_cache_policy(config,manifest)
    assert (prepared_bridge is None)==(prepared_bridge_sha is None), 'both cache bridge path and SHA required'
    verifier=None
    def bridge_rows(item,position):
        nonlocal verifier
        bridge_path=cache_pin(item);bridge=read(bridge_path)
        expected=policy['packets'][position];root=Path(expected['packet_root'])
        assert bridge['schema']=='single-pytest-phase-cache-bridge-v1'
        assert bridge['phase_id']==policy['phase_id'] and bridge['policy_sha256']==config['phase_cache_contract']['policy']['sha256']
        assert bridge['predecessor_packet_id']==expected['packet_id'], 'wrong predecessor packet'
        assert bridge['producer']==policy['strict_verifier'], 'bridge is not from exact strict verifier'
        names={'config':root/'RUN_CONFIG.json','manifest':root/'RUN_MANIFEST.json',
               'request':root/'PERMISSION_REQUEST.json','result':root/'execution/RESULT.json',
               'imports':root/'execution/batch.json.core-imports.json',
               'before_snapshot':root/'execution/PHASE_CACHE_BASELINE_USED.json',
               'post_snapshot':root/'execution/POST_CACHE_OBSERVATION.json'}
        for key,path in names.items():assert cache_pin(bridge[key])==path, 'predecessor evidence path differs: '+key
        qpath=cache_pin(bridge['qualification']);q=read(qpath)
        prior=bridge.get('prior_bridge')
        if position:
            assert isinstance(prior,dict), 'prior phase bridge missing'
            before=bridge_rows(prior,position-1)
        else:
            assert prior is None, 'initial predecessor cannot inherit foreign bridge'
            before=initial
        previous=read(names['config']);pm=read(names['manifest']);pr=read(names['request']);raw=read(names['result']);imports=read(names['imports'])
        _,pindex,_=phase_cache_policy(previous,pm);assert pindex==position
        assert previous['nodes']==expected['nodes'] and previous['run_id']==expected['packet_id']
        assert pr['config_sha256']==sha(names['config']) and pr['manifest_sha256']==sha(names['manifest'])
        assert raw['manifest_sha256']==sha(names['manifest']) and raw['request_sha256']==sha(names['request'])
        for row in pm['files']:assert sha(row['path'])==row['sha256'], 'predecessor frozen source changed'
        used=read(names['before_snapshot'])
        assert used['phase_id']==policy['phase_id'] and used['policy_sha256']==bridge['policy_sha256']
        assert used['prepared_bridge']==prior and cache_rows(used)==before, 'predecessor used arbitrary baseline'
        assert raw['phase_cache_input']==dict(path=str(names['before_snapshot']),sha256=sha(names['before_snapshot']))
        assert q['schema']=='qualified-npu-packet-result-v1' and q['qualification_kind']=='runner-executed'
        assert q['packet_root']==str(root) and q['safe_to_continue']is True and q['controller_natural_exit']is True
        assert q['core_builds']==0 and q['core_imports']==1 and q['core_imports_complete']is True
        for key,value in dict(framework=policy['candidate']['framework_compat'],adapter=policy['candidate']['adapter'],
                              upstream_commit=policy['upstream_commit'],core_sha256=policy['Core']['sha256'],
                              physical_device=policy['physical_devices'][0],v2_lock_sha256=policy['lock_contract_sha256']).items():
            assert type(q.get(key))is type(value) and q[key]==value, 'predecessor qualified identity differs'
        assert [r['node_id']for r in q['nodes']]==expected['nodes']
        qpins={}
        for row in q['nodes']:
            assert row.get('extra_compute_used_for_acceptance')is False
            assert row.get('checks',{}).get('zero_fallback')is True
            for evidence in row['evidence']:
                path=cache_pin(evidence);qpins[str(path)]=evidence['sha256']
        close=q['current_closeout']
        assert close['status']=='PASS_CURRENT_EXACT_HOST_CACHE_CLOSEOUT' and close['current_exact_saved_POST']is True
        assert close['V2_lock_holders']==[]
        for item in close['evidence']:
            path=cache_pin(item);qpins[str(path)]=item['sha256']
        assert all(qpins.get(str(path))==sha(path)for key,path in names.items()if key in ('result','imports','post_snapshot','before_snapshot'))
        assert raw['natural_terminal_including_original_node_failures']is True
        assert raw['Core_builds']==0 and raw['Core_imports']==1 and raw['physical_device']==policy['physical_devices'][0]
        outer=raw['worker_process'];end=outer['session_closeout']
        assert outer['process_exit_code']in (0,1) and not outer.get('timed_out') and not outer.get('forced_signals') and not outer.get('shared_resource_abort')
        assert not end.get('forced_groups') and not end.get('remaining_live_processes')
        assert raw['fallback'] and all(type(v)is int and v==0 for v in raw['fallback'].values())
        assert raw['native_core_imports']==imports and imports['actual_loaded_core']==policy['Core']['path']
        assert imports['worker_pid']==outer['process']['pid']
        assert imports['exit_status']==outer['process_exit_code'] and imports['core_builds']==0
        assert len(imports['native_import_events'])==1 and imports['native_import_events'][0]['path']==policy['Core']['path']
        after=cache_rows(read(names['post_snapshot']))
        if verifier is None:
            verifier=load('exact_phase_cache_saved_delta_verifier',policy['strict_verifier']['path'])
        delta=verifier.cache_delta(previous,raw,imports,before,after)
        assert delta==close['cache_delta'], 'predecessor saved delta differs from strict verifier'
        frozen={r['path']:r['sha256']for r in pm['files']}
        for origin in delta['added']:
            for key in ('source','deployment_source'):
                row=origin[key];assert frozen.get(row['path'])==row['sha256'], 'shim origin not frozen'
        native_source=str(Path(previous['framework_directory'])/'src/runtime/lock.cc')
        assert frozen.get(native_source)==sha(native_source), 'native lock source not frozen'
        return after
    if index:
        assert prepared_bridge is not None, 'prepared predecessor cache bridge required'
        item=dict(path=str(prepared_bridge),sha256=prepared_bridge_sha)
        expected=bridge_rows(item,index-1)
    else:
        assert prepared_bridge is None, 'first packet must use fixed initial baseline'
        item=None;expected=initial
    if check_actual:
        actual={str(p)for root in config['cache_roots']for p in Path(root).rglob('*')if p.is_file()}
        assert actual==set(expected), 'phase current cache set differs from verified snapshot'
        for path,row in expected.items():
            assert Path(path).stat().st_size==row['bytes'] and sha(path)==row['sha256'], 'phase current cache bytes differ: '+path
    assert not {'torch','jittor','jittor_core','vllm'}&set(sys.modules)
    return dict(files=list(expected.values()),phase_id=policy['phase_id'],
                policy_sha256=config['phase_cache_contract']['policy']['sha256'],prepared_bridge=item)


def verify(packet, manifest_sha, request_sha, prepared_bridge=None, prepared_bridge_sha=None):
    assert sha(packet/'RUN_MANIFEST.json') == manifest_sha
    assert sha(packet/'PERMISSION_REQUEST.json') == request_sha
    manifest = read(packet/'RUN_MANIFEST.json')
    config = read(packet/'RUN_CONFIG.json')
    request = read(packet/'PERMISSION_REQUEST.json')
    assert request['manifest_sha256'] == manifest_sha
    assert request['config_sha256'] == sha(packet/'RUN_CONFIG.json')
    physical=require_device_binding(config,request)
    assert config['Core_builds'] == request['Core_builds'] == config['retries'] == 0
    assert config['Core_imports_max'] == request['Core_imports_max'] == 1
    assert 1 <= len(config['nodes']) <= 100 and len(set(config['nodes'])) == len(config['nodes'])
    assert config['nodes'] == request['nodes']
    assert 0 < config['worker_seconds'] < config['device_seconds'] <= 1500
    assert request['device_seconds'] == config['device_seconds']
    assert request['worker_seconds'] == config['worker_seconds']
    assert request['management_queries_max'] == config['management_queries_max']
    assert config['management_queries_max'] >= 3 + (config['worker_seconds'] + 4) // 5
    assert config['environment']['JITTOR_NO_BUILD'] == '1'
    assert config['environment']['ASCEND_RT_VISIBLE_DEVICES'] == str(physical)
    assert config['environment']['JITTOR_VLLM_ACL_PHYSICAL_DEVICES'] == str(physical)
    assert config['environment']['ASCEND_DEVICE_ID'] == '0'
    assert config['environment']['JT_HCCL_LOCAL_RANK'] == '0'
    assert all(type(k) is str and (k.isupper() or k == 'backend_fallback')
               and type(v) is str for k, v in config['environment'].items())
    assert config['environment']['backend_fallback'] == 'error'
    assert subprocess.check_output(['git','--no-optional-locks','-C',config['executor'],
                                    'rev-parse','HEAD'], text=True).strip() == config['executor_commit']
    assert not subprocess.check_output(['git','--no-optional-locks','-C',config['executor'],
                                       'status','--porcelain'], text=True).strip(), 'executor worktree dirty'
    assert os.getuid() == config['uid']
    assert os.readlink('/proc/self/ns/pid') == config['host_pid_namespace']
    for row in manifest['files']:
        assert sha(row['path']) == row['sha256'], 'frozen input changed: '+row['path']
    assert sha(config['Core']['path']) == config['Core']['sha256']
    assert sha(config['stamp']['path']) == config['stamp']['sha256']
    stamp = read(config['stamp']['path'])
    base = Path(config['framework_directory'])
    for relative, expected in stamp['sources'].items():
        st = (base/relative).stat()
        assert [st.st_mtime_ns, st.st_size] == expected, 'Core source stamp differs: '+relative
    assert sha(config['authority']['path']) == config['authority']['sha256']
    assert sha(config['lock_binding']['path']) == config['lock_binding']['sha256']
    lock = load('batch_original_v2_binding', config['lock_binding']['path'])
    lock.verify()
    assert lock.CONTRACT_SHA == config['lock_contract_sha256']
    assert config['kernel_lock'] == lock.module().row()
    tools = Path(config['executor'])/'tools'
    sys.path.insert(0, str(tools))
    import basic_batch
    import run_upstream_tests
    assert all(node in basic_batch.NODES for node in config['nodes'])
    basic_batch.check_sources()  # Execute the actual worker's AST gates in this Python ABI.
    # Exercise the actual dispatch and strict argv gate without importing a framework.
    common = ['-c', str(run_upstream_tests.SNAPSHOT/'pyproject.toml'),
              '--confcutdir', str(run_upstream_tests.SNAPSHOT), '-p', 'no:cacheprovider', '-q']
    assert config['pytest_arguments'] == common+config['nodes']
    assert config['worker_command'] == [config['python'], '-B',
            str(tools/'single_session_entry.py'), str(packet/'RUN_CONFIG.json')]
    assert not {'torch','jittor','jittor_core','vllm'} & set(sys.modules)
    if config.get('phase_cache_contract') is not None:
        phase_cache_snapshot(config,manifest,prepared_bridge,prepared_bridge_sha)
    else:
        assert prepared_bridge is None and prepared_bridge_sha is None, 'legacy packet cannot accept phase bridge'
        cache = read(config['cache_inventory'])['files']
        actual = {str(p) for root in config['cache_roots'] for p in Path(root).rglob('*') if p.is_file()}
        assert actual == {row['path'] for row in cache}, 'cache set changed before batch'
        assert all(sha(r['path']) == r['sha256'] for r in cache)
    return config, request, lock


def run(packet, manifest_sha, request_sha, prepared_bridge=None, prepared_bridge_sha=None):
    config, request, lock = verify(packet, manifest_sha, request_sha,prepared_bridge,prepared_bridge_sha)
    physical=require_device_binding(config,request)
    output = packet/'execution'
    assert output.is_dir() and not any(output.iterdir()), 'actual execution is once only'
    import routine_shared_runtime as shared
    import classified_shared_admission as classified
    import routine_host_lifecycle as lifetime
    host = load('original_bounded_shared_supervisor', Path(config['executor'])/'tools/routine_supervision.py')
    host.STAGE = output
    stage = packet/'prepare'/'fresh-admission'
    stage.mkdir(exist_ok=False)
    guard = classified.Guard(shared.shared_config(config), stage/'resources')
    first = guard.check(prelaunch=True)
    time.sleep(5)
    second = guard.check(prelaunch=True)
    proof = stage/'resources/sample-0002.json'
    grant = dict(schema='ONE_PYTEST_FINITE_STANDING_AUTHORITY_BINDING_V1',
                 manifest_sha256=manifest_sha, permission_request_sha256=request_sha,
                 authorization_source='Direct user ordinary continuous official NPU testing and explicit single-pytest batch instruction',
                 authority=config['authority'], physical_devices=[physical],
                 nodes=config['nodes'], Core_builds=0, Core_imports_max=1,
                 device_seconds=config['device_seconds'], retries=0,
                 shared_pre_admission={'path': str(proof), 'sha256': sha(proof)},
                 recorded_ns=time.time_ns(), execution_authorized=True, once=True)
    guard.previous = shared.previous_admission(grant, config)
    write(packet/'ROOT_GO.json', grant)
    result = dict(schema='ONE_PYTEST_ACTUAL_BATCH_RESULT_V1',status='BLOCKED_BEFORE_WORKER',
                  nodes=[], Core_builds=0, Core_imports=0, manifest_sha256=manifest_sha,
                  request_sha256=request_sha, physical_device=physical, started_ns=time.time_ns())
    fd = None
    try:
        fd = lock.acquire(config)
        write(output/'LEASE.json', {'controller': lifetime.identity(os.getpid()),
                                   'lock': config['kernel_lock'], 'fd': fd})
        admitted = guard.check(prelaunch=True)
        write(output/'RESOURCE_ADMISSION.json', admitted)
        # Recheck source/current Core immediately under the same original inode lock.
        assert sha(config['Core']['path']) == config['Core']['sha256']
        assert sha(config['stamp']['path']) == config['stamp']['sha256']
        if config.get('phase_cache_contract') is not None:
            used=phase_cache_snapshot(config,read(packet/'RUN_MANIFEST.json'),prepared_bridge,prepared_bridge_sha)
            write(output/'PHASE_CACHE_BASELINE_USED.json',used)
            result['phase_cache_input']=dict(path=str(output/'PHASE_CACHE_BASELINE_USED.json'),sha256=sha(output/'PHASE_CACHE_BASELINE_USED.json'))
        deadline = time.monotonic()+config['device_seconds']
        environment = dict(config['environment'])
        lease = dict(schema='B1_ROUTINE_SHARED_EXISTING_OFD_V1',
                     parent=lifetime.identity(os.getpid()), deadline=deadline,
                     lock_path=config['kernel_lock']['path'], metadata=lifetime.lock_metadata(fd))
        environment.update(B1_ROUTINE_LIFETIME_FD=str(fd),
                           B1_ROUTINE_LIFETIME_LEASE=json.dumps(lease))
        host.LIFETIME_LEASE_FD = fd
        def monitor(seen):
            return shared.guarded_check(guard, config['management_queries_max'],
                                        own_identities=seen, prelaunch=False)
        host.shared_check = monitor
        command = config['worker_command']
        result['status'] = 'WORKER_RUNNING'
        write(output/'ACTUAL_LAUNCH.json', dict(command=command, cwd=str(output),
                                               controller=lifetime.identity(os.getpid()),
                                               budget_seconds=config['worker_seconds']))
        with lifetime.controller_signals():
            outer = host.run_bounded(command, environment, output, 'batch-worker', config['worker_seconds'])
        result['worker_process'] = outer
        raw = Path(config['batch_evidence'])
        if not raw.is_file():
            raise RuntimeError('actual worker has no original evidence; inspect raw stderr')
        observed = read(raw)
        result['original_worker_evidence'] = str(raw)
        result['original_worker_error'] = {
            key: observed.get(key) for key in ('phase', 'error_type', 'error', 'exit_code')}
        imports = read(str(raw)+'.core-imports.json')
        assert imports['worker_pid'] == outer['process']['pid'], 'Core receipt belongs to another process'
        assert imports['exit_status'] == outer['process_exit_code'], 'Core receipt exit mismatch'
        if observed.get('error') and not observed.get('collected'):
            raise RuntimeError('Original worker failed before collection: '+
                               str(observed['error']))
        assert imports['build_guard'] == '1' and imports['core_builds'] == 0
        assert observed.get('collected') == config['nodes'], 'actual collection differs from exact packet'
        assert not observed.get('collection_errors'), 'official collection failed'
        pooled = observed.get('pooled_nodes', {})
        assert list(pooled) == config['nodes'][:len(pooled)], 'unexpected node or different batch order'
        assert all(row.get('node') == node and row.get('collected') == [node]
                   for node, row in pooled.items()), 'cross-node evidence assignment'
        for ordinal,(node,row) in enumerate(pooled.items(),1):
            boundary=row.get('shared_batch_boundary',{})
            assert boundary.get('node')==node and boundary.get('ordinal')==ordinal
            assert boundary.get('worker_pid')==outer['process']['pid']
            assert boundary.get('Core_module_id')==imports['native_module_id']
            witness=row.get('pooler_node_evidence',{}).get('witness')
            if witness is not None:
                assert witness.get('shared_boundary')==boundary
                assert witness.get('history_contract')=='SHARED_WORKER_VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1'

        assert observed.get('core_file') == config['Core']['path']
        assert observed.get('core_sha256') == config['Core']['sha256']
        assert observed.get('runner_sha256') == config['runner_sha256']
        mapping = observed.get('npu_identity', {}).get('sdk_mapping', {})
        assert mapping == dict(user_device=0, logical_device=0, physical_device=physical,
                               runtime_masked=True, backend='acl', api_device_type='cuda')
        assert imports['actual_loaded_core'] == config['Core']['path'], 'wrong actually loaded Core'
        assert len(imports['native_import_events']) == 1
        assert Path(imports['native_import_events'][0]['path']).resolve() == Path(config['Core']['path']).resolve()
        result['Core_imports'] = 1
        result['native_core_imports'] = imports
        result['actual_pytest_collected'] = observed.get('collected', [])
        result['fallback'] = {k: observed.get(k) for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally')}
        result['nodes'] = [dict(node=node, status=(
            'PASS_PENDING_FULL_CLOSEOUT' if row.get('node_status') == 'PASS_PENDING_NATURAL_WORKER_EXIT'
            else 'SKIP' if row.get('node_status') == 'SKIP' else 'FAIL'),
            evidence=str(raw)+'.nodes/%03d.json' % (index+1),
            safe_to_continue=row.get('safe_to_continue'), reports=row.get('reports'),
            protocol_seconds=row.get('node_protocol_seconds'))
            for index,(node,row) in enumerate(observed.get('pooled_nodes', {}).items())]
        result['not_run'] = [n for n in config['nodes'] if n not in observed.get('pooled_nodes', {})]
        closeout = outer.get('session_closeout', {})
        natural_terminal = (outer.get('process_exit_code') in (0,1)
                            and not outer.get('timed_out') and not outer.get('forced_signals')
                            and not outer.get('shared_resource_abort')
                            and not closeout.get('forced_groups')
                            and not closeout.get('remaining_live_processes'))
        result['natural_terminal_including_original_node_failures'] = natural_terminal
        assert natural_terminal, 'worker did not terminate naturally and release its owned session'
        assert all(v == 0 for v in result['fallback'].values()), 'fallback observed'
        assert sha(config['Core']['path']) == config['Core']['sha256']
        assert sha(config['stamp']['path']) == config['stamp']['sha256']
        result['status'] = ('COMPLETED_WITH_NODE_RESULTS' if not result['not_run']
                            else 'INCOMPLETE_SAFETY_STOP')
        return 0 if result['status'] == 'COMPLETED_WITH_NODE_RESULTS' else 1
    except BaseException as error:
        result.update(status='FAIL_RUNTIME_OR_EVIDENCE',error_type=type(error).__name__,
                      first_error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        result['finished_ns'] = time.time_ns()
        result['elapsed_seconds'] = (result['finished_ns']-result['started_ns'])/1e9
        write(output/'RESULT.json', result)
        acquired = fd is not None
        if acquired:
            os.close(fd)
        write(output/'LOCK_CLOSEOUT.json', {'lock':config['kernel_lock'],
                                           'controller_acquired':acquired,
                                           'controller_fd_closed':acquired,
                                           'global_release_requires_actual_proc_locks_postcheck':True})
        rows = []
        for root in config['cache_roots']:
            for path in sorted(Path(root).rglob('*')):
                if path.is_file():
                    rows.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
        write(output/'POST_CACHE_OBSERVATION.json',dict(files=rows,automatically_resealed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--manifest-sha', required=True)
    parser.add_argument('--request-sha', required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--prepared-cache-bridge',type=Path)
    parser.add_argument('--prepared-cache-bridge-sha')
    args = parser.parse_args()
    packet = args.packet.resolve(strict=True)
    if args.check_only:
        config, _, _ = verify(packet,args.manifest_sha,args.request_sha,args.prepared_cache_bridge,args.prepared_cache_bridge_sha)
        assert not any((packet/'execution').iterdir()) and not (packet/'ROOT_GO.json').exists()
        print(json.dumps(dict(status='PASS_ACTUAL_HOST_BATCH_ENTRY',nodes=len(config['nodes']),
                              device_calls=0,Core_imports=0,Core_builds=0)))
        return 0
    return run(packet,args.manifest_sha,args.request_sha,args.prepared_cache_bridge,args.prepared_cache_bridge_sha)


if __name__ == '__main__':
    raise SystemExit(main())

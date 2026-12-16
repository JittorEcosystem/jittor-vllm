"""One exact no-key RoPE representative; check-only imports only B tools."""
import importlib.util as _v2import
_v2spec=_v2import.spec_from_file_location('role_lock_v2', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/npu-test-coordination-20261118/lock-v2-activation-20261129/bindings/B1/lock_binding.py')
_v2lock=_v2import.module_from_spec(_v2spec)
assert __import__('hashlib').sha256(__import__('pathlib').Path(_v2spec.origin).read_bytes()).hexdigest()=='46b851ab7c0cadfdeb655e8c4398e67cc2fea4e2a528a5b7e287d41fcad1b094'
_v2spec.loader.exec_module(_v2lock)
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

# Same isolated sibling resolution as the accepted physical4 entry.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pooler_batch as _pooler_profile
import routine_shared_runtime as shared_runtime
import classified_shared_admission as approved_shared

HERE = Path(__file__).resolve().parents[2]
OUTPUT = HERE / 'execution'
GUARD_ERROR = 'Official platform is not the reviewed logical CUDA / physical ACL implementation'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


STARTUP_IDENTITY = None


def checked_binding(config, manifest):
    source_path = Path(config['source_identity'])
    files = {r['path']: r['sha256'] for r in manifest['files']}
    assert sha(HERE / 'RUN_CONFIG.json') == files[str(HERE / 'RUN_CONFIG.json')], 'unbound RUN_CONFIG'
    assert sha(source_path) == files[str(source_path)], 'unbound SOURCE_IDENTITY'
    source = read(source_path)
    guard = source['packet_binding_guard']
    assert sha(guard['path']) == guard['sha256'] == files[guard['path']], 'unbound binding guard'
    spec = importlib.util.spec_from_file_location('frozen_sampler_binding', guard['path'])
    binding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binding)
    return binding


def validate_profile_exports():
    import remaining_batch as profile
    import basic_batch as base
    assert profile.node_status is base.node_status, 'actual profile must re-export original strict node verdict'
    assert callable(profile.continuation_decision), 'actual profile missing original continuation function'
    return profile


def validate_scope(config):
    profile=validate_profile_exports()
    import basic_batch
    expected=tuple(basic_batch.ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES[1:])
    assert tuple(profile.NODES)==expected and [row['node'] for row in config['nodes']]==list(expected), 'exact three unrun suffix; completed first PASS excluded'
    assert basic_batch.validate_routine_neoxfalse_partial32_layout_scope(basic_batch.ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES), 'unchanged four original source contracts'
    assert config['scope']=='THREE_REMAINING_ORIGINAL_NEOX_FALSE_PARTIAL32_NPU0'
    assert config['core_load_attempts']==config['pooler_worker_attempts']==config['batch_worker_attempts']==len(config['nodes'])==3
    assert config['batch_device_timeout_seconds']==3600 and config['test_timeout_seconds']==180 and config['controller_timeout_seconds']==210
    assert config['retries']==config['core_build_attempts']==0
    assert config['environment']['JT_BUILD_NVCC_FLAGS']==''
    assert config['verification_contract']=='ONE_FULL_PRELOCK_BATCH_BOUNDARY_WITH_CRITICAL_NODE_BOUNDARIES_V1'


def verify_prelaunch():
    """Fast host identity only; controller verifies every input before lock."""
    global STARTUP_IDENTITY
    config=read(HERE/'RUN_CONFIG.json');validate_scope(config)
    _v2lock.verify()
    assert config['lock_contract_sha256']==_v2lock.CONTRACT_SHA and config['kernel_lock']==_v2lock.module().row(),'mixed V2 lock configuration'
    manifest=read(HERE/'RUN_MANIFEST.json');binding=checked_binding(config,manifest)
    binding.validate_static(config,read(config['source_identity']),manifest)
    STARTUP_IDENTITY=dict(status='STATIC_IDENTITY_ONLY_FULL_CONTROLLER_PRELOCK_PENDING',device_calls=0,core_loads=0,locks_acquired=0)
    assert not any(name in sys.modules for name in ('jittor','torch','vllm','jittor_core'))
    return config,sha(HERE/'RUN_MANIFEST.json')


def verify_files():
    global STARTUP_IDENTITY
    config = read(HERE / 'RUN_CONFIG.json')
    validate_scope(config)
    manifest = read(HERE / 'RUN_MANIFEST.json')
    binding = checked_binding(config, manifest)
    STARTUP_IDENTITY = binding.verify_startup(config, read(config['source_identity']), manifest)
    # Exercise the same complete dependency closure before any once/lease/worker.
    for row in runtime_boundary_rows(config, manifest):
        assert sha(row['path']) == row['sha256'], 'runtime input changed before lock: ' + row['path']
    for row in read(HERE / 'RUN_MANIFEST.json')['files']:
        if not any(Path(row['path']).is_relative_to(Path(root)) for root in config['cache_roots']):
            assert sha(row['path']) == row['sha256'], 'bound input changed: ' + row['path']
    config = read(HERE / 'RUN_CONFIG.json')
    sys.path.insert(0,str(Path(config['runner']).parent))
    cache = read(config['cache_inventory'])['files']
    for row in cache:
        assert sha(row['path']) == row['sha256'], 'initial cache content changed: ' + row['path']
    config['_cache_rows'] = cache
    config['_manifest_sha256'] = sha(HERE/'RUN_MANIFEST.json')
    actual = {str(path) for root in config['cache_roots']
              for path in Path(root).rglob('*') if path.is_file()}
    assert actual == {row['path'] for row in cache}, 'private cache file set changed'
    stamp = read(config['core_stamp'])
    base = Path(config['framework_directory'])
    roots = [base / 'src', *(base / 'backends' / name for name in ('cpu', 'cuda', 'acl', 'rocm', 'corex', 'comm'))]
    source_set = {str(path.relative_to(base)) for root in roots if root.exists()
                  for path in root.rglob('*') if path.is_file()}
    assert source_set == set(stamp['sources']), 'Core source file set changed'
    for name, expected in stamp['sources'].items():
        info = (base / name).stat()
        assert [info.st_mtime_ns, info.st_size] == expected, 'Core source stat changed: ' + name
    for name, expected in stamp['ingredients']['generators']['files'].items():
        path = base / name
        info = path.stat()
        assert dict(mtime_ns=info.st_mtime_ns, size=info.st_size, sha256=sha(path)) == expected
    info = Path(config['core_file']).stat()
    assert [info.st_mtime_ns, info.st_size] == stamp['output']
    assert sha(config['core_file']) == config['core_sha256']
    assert config['environment']['JITTOR_NO_BUILD'] == '1'
    return config


def verify():
    config = verify_files()
    assert not any((OUTPUT / name).exists() for name in ('STOP', 'once-intent.json', 'future-run'))
    assert not any(name in sys.modules for name in ('jittor', 'torch', 'vllm', 'jittor_core'))
    return config, sha(HERE / 'RUN_MANIFEST.json')


def validate_grant(config,digest,grant):
    expected=dict(execution_authorized=True,once=True,run_id=config['run_id'],
        manifest_sha256=digest,permission_request_sha256=sha(HERE/'PERMISSION_REQUEST.json'),physical_devices=[0],agent_a_release_ack=True,
        shared_hccl_conflict_cleared=True,core_load_attempts=len(config['nodes']),core_build_attempts=0,
        batch_worker_attempts=len(config['nodes']),official_nodes=[r['node'] for r in config['nodes']],
        official_test_max_calls_per_node=1,batch_device_timeout_seconds=config['batch_device_timeout_seconds'],
        count_worker_attempts=0,sampler_worker_attempts=0,pooler_worker_attempts=len(config['nodes']),models=0,attention=0,hccl_world=0,retries=0,
        stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT',continue_on_isolated_node_failure=True,
        management_queries_max=config['management_queries_max'])
    assert all(type(grant.get(k)) is type(v) and grant.get(k)==v for k,v in expected.items()),'new exact batch grant required'


def host_helpers(config):
    # Reuse frozen host supervision and original-inode flock, not a device entry.
    spec = importlib.util.spec_from_file_location('r15_frozen_host_utilities', config['r14_controller'])
    utilities = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utilities)
    utilities.HERE = OUTPUT
    shared=importlib.util.spec_from_file_location('existing_shared_supervision',Path(__file__).with_name('routine_supervision.py'));host=importlib.util.module_from_spec(shared);shared.loader.exec_module(host);host.STAGE=OUTPUT
    return utilities,host


def original_reports_passed(test, config):
    spec = importlib.util.spec_from_file_location('frozen_sampler_evidence', Path(config['runner']).parent / 'basic_batch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return len(test.get('collected',[])) == 1 and module.reports_passed(test, test['collected'][0])


def basic_execution_tensors_valid(test,config):
    spec=importlib.util.spec_from_file_location('frozen_basic_tensor_acceptance',Path(config['runner']).parent/'basic_batch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.execution_tensors_valid(test)

def assess(test, process, outer, config, session_clean):
    guard = test.get('platform_guard', {})
    rejected = test.get('error') == GUARD_ERROR
    result = dict(official_pooler='NOT_RUN' if test.get('phase') == 'device_probe' else 'UNKNOWN',
        platform_guard='REJECTED' if rejected else 'UNKNOWN', l1='NOT_ACCEPTED',
        first_error=test.get('error'), actual_platform=guard,
        observed_field_comparisons={key: value.get('matches') for key, value in guard.get('fields', {}).items()})
    if rejected:
        return dict(result, status='BLOCKED_PLATFORM_GUARD')
    checks = {}
    checks['natural_outer_exit'] = bool(outer.get('normal_exit'))
    checks['natural_test_exit'] = process.get('test_process_exit_code') == 0 and process.get('timed_out') is False
    checks['owned_sessions_clean'] = session_clean
    checks['original_evidence_complete'] = (test.get('npu_assertion_evidence_complete') is True
        and test.get('phase') == 'complete' and test.get('exit_code') == 0
        and original_reports_passed(test, config))
    checks['private_core'] = test.get('core_file') == config['core_file'] and test.get('core_sha256') == config['core_sha256']
    checks['all_fallback_points_zero'] = all(test.get(key) == 0 for key in
        ('fallback_before', 'fallback_after', 'fallback_after_scope', 'fallback_finally'))
    checks['observed_platform_contract'] = (guard.get('exact_class_identity') is True and
        all(guard.get('fields', {}).get(key, {}).get('matches') is True for key in
            ('device_type', 'physical_backend', 'dist_backend')))
    selector = guard.get('selector_environment', {})
    checks['child_selector_environment'] = selector.get('JT_BACKEND') == selector.get('JITTOR_VLLM_PLATFORM') == 'acl'
    identity = test.get('npu_identity', {})
    mapping = identity.get('sdk_mapping', {})
    checks['actual_sdk_mapping'] = (identity.get('build_backend') == 'acl' and identity.get('has_acl') is True
        and identity.get('platform_sha256') == config['acl_platform_sha256']
        and mapping.get('backend') == 'acl' and mapping.get('api_device_type') == 'cuda'
        and mapping.get('user_device') == 0 and mapping.get('physical_device') == 0
        and mapping.get('runtime_masked') is True)
    values = test.get('pooler_node_evidence', {}).get('execution', {})
    checks['pooler_acl_tensors'] = basic_execution_tensors_valid(test, config)
    if all(checks.values()):
        return dict(result, status='L1_PASS_SINGLE_NODE_ONLY', official_pooler='PASS',
            platform_guard='PASSED', l1='PASS_SINGLE_NODE_ONLY', acceptance_checks=checks)
    failed = [name for name, passed in checks.items() if not passed]
    return dict(result, status='FAIL_RUNTIME_OR_EVIDENCE', acceptance_checks=checks,
        failed_checks=failed, official_pooler='FAIL' if test.get('reports') else result['official_pooler'])


def close_test_session(host, output):
    launch = output / 'pooler.json.launch.json'
    if not launch.exists():
        return dict(session_observed=False, forced_groups=[], remaining_live_processes=[])
    launched = read(launch)
    who = launched['test_process']
    assert who['uid'] == os.getuid() and launched['session_id'] == who['pid']
    try:
        assert host.identity(who['pid']) == who, 'test PID identity changed; no signal allowed'
    except FileNotFoundError:
        pass
    return dict(host.close_owned_session(who['pid']), session_observed=True)


def runtime_required_paths(config):
    """One exact dependency set shared by packet construction and live boundaries."""
    source=read(config['source_identity']);installed=read(HERE/'ACTUAL_INSTALLATION.json')
    required={str(HERE/'RUN_CONFIG.json'),config['source_identity'],str(HERE/'ACTUAL_INSTALLATION.json'),str(HERE/'CORE_REUSE_AUDIT.json'),str(HERE/'PROBE_REFRESH_POLICY.json'),config['core_file'],config['core_stamp'],config['r14_controller'],config['admission_helpers']}
    required.update(source['official_and_implementation_sources'])
    required.update(row['path'] for row in source['batch_modules'].values())
    required.add(source['packet_binding_guard']['path'])
    for row in installed['adapter_payload']:required.update((row['path'],row['source']))
    required.update(installed['adapter_metadata_files'])
    policy=read(HERE/'PROBE_REFRESH_POLICY.json');required.update(policy[k] for k in ('guard_path','before_snapshot','after_snapshot'))
    return required


def runtime_boundary_rows(config,manifest):
    source=read(config['source_identity'])
    roots=[Path(config['runner']).parents[1],Path(config['python_executable']).parent.parent,Path(source['product_worktree'])]
    required=runtime_required_paths(config)
    files={r['path']:r for r in manifest['files']}
    assert required<=set(files),'missing actual runtime identity/dependency from Manifest'
    # Frozen active executor, actual installed environment and current product
    # sources stay covered. Historical archived source trees are not executed.
    selected={name for name in files if name in required or Path(name).parent==HERE or any(Path(name).is_relative_to(root) for root in roots) or not Path(name).is_relative_to(Path(source['lab_root']))}
    cache_roots=[Path(p) for p in config['cache_roots']]
    return [files[name] for name in sorted(selected) if name in (config['core_file'],config['core_stamp']) or not any(Path(name).is_relative_to(root) for root in cache_roots)]


def verify_between_nodes(config):
    assert sha(HERE/'RUN_MANIFEST.json')==config['_manifest_sha256'],'frozen Manifest changed'
    manifest=read(HERE/'RUN_MANIFEST.json')
    for row in runtime_boundary_rows(config,manifest):
        assert sha(row['path'])==row['sha256'],'runtime input changed: '+row['path']
    # The only allowed modification to a pre-existing cache input is the
    # framework's existing lock ledger; new private operator JIT/shims are saved.
    rows=config.get('_cache_rows',read(config['cache_inventory'])['files'])
    policy=read(HERE/'PROBE_REFRESH_POLICY.json')
    assert sha(policy['guard_path'])==policy['guard_sha256']
    spec=importlib.util.spec_from_file_location('exact_between_node_probe_guard',policy['guard_path'])
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    changed=[dict(path=row['path'],before=row['sha256'],after=sha(row['path'])) for row in rows if sha(row['path'])!=row['sha256']]
    probe=Path(policy['probe_path']).read_bytes()
    if policy.get('unchanged_probe_only'):
        assert guard.digest(probe)==policy['before_sha256'],'probe must remain exact current B alias'
    elif guard.digest(probe)!=policy['before_sha256']:
        guard.validate_recorded_changes(changed,Path(policy['before_snapshot']).read_bytes(),probe,policy)
    for row in changed:
        assert row['path'] in ((policy['lock_path'],) if policy.get('unchanged_probe_only') else (policy['lock_path'],policy['probe_path'])),'existing private cache input changed'

    assert sha(config['core_file'])==config['core_sha256'],'Core changed; rebuild forbidden'
    assert sha(config['core_stamp'])==read(HERE/'CORE_REUSE_AUDIT.json')['stamp_sha256'],'stamp changed'
    binding=checked_binding(config,manifest)
    binding.validate_static(config,read(config['source_identity']),manifest)


def verify_continuation(config,host,utilities,acceptance,current_output):
    """One bounded management read only after the prior worker is terminal."""
    assert sha(config['core_file'])==config['core_sha256'],'Core changed between workers'
    assert sha(config['core_stamp'])==read(HERE/'CORE_REUSE_AUDIT.json')['stamp_sha256'],'stamp changed between workers'
    lock=config['kernel_lock']
    assert host.lock_fields(os.lstat(lock['path']))=={k:v for k,v in lock.items() if k!='path'},'original lock inode/metadata changed'
    held=utilities.lease_lines(lock)
    assert any(str(os.getpid()) in line.split() for line in held),'own original lock not held'
    proof=shared_runtime.guarded_check(config['_shared_guard'],config['management_queries_max'],prelaunch=True)
    proof.update(core_unchanged=True,stamp_unchanged=True,original_lock_identity_same=True,own_lock_still_held=True,proc_locks=held,core_loads=0,extra_tensor_work=False)
    host.write_once(current_output/'CONTINUATION_RESOURCE_ADMISSION.json',proof)
    return proof


def device(grant_path):
    import time
    config,digest=verify();grant=read(grant_path);validate_grant(config,digest,grant)
    assert os.getuid()==config['uid'] and os.readlink('/proc/self/ns/pid')==config['host_pid_namespace']
    utilities,host=host_helpers(config)
    assert str(host.STAGE)==config['controller_cwd'],'actual controller cwd'
    host.write_once(OUTPUT/'BATCH_BOUNDARY_VERIFICATION.json',dict(manifest_sha256=digest,full_bound_inputs=len(read(HERE/'RUN_MANIFEST.json')['files']),verification_contract=config['verification_contract'],full_verification_completed_before_lock=True,device_calls=0,Core_loads=0))
    host.write_once(OUTPUT/'PRELOCK_EXECUTOR_IDENTITY.json',STARTUP_IDENTITY)
    host.write_once(OUTPUT/'EFFECTIVE_CACHE_BASELINE.json',dict(files=config['_cache_rows']))
    host.write_once(OUTPUT/'once-intent.json',dict(manifest_sha256=digest,controller=host.identity(os.getpid()),nodes=[x['node'] for x in config['nodes']]))
    output=OUTPUT/'future-run';output.mkdir(mode=0o700)
    fd=None;current_output=None;deadline=time.monotonic()+config['batch_device_timeout_seconds']
    rows=[dict(node=r['node'],status='NOT_RUN',attempts=0) for r in config['nodes']]
    result=dict(status='BLOCKED_BEFORE_WORKERS',nodes=rows,batch_worker_attempts=0,core_build_attempts=0,
        support_count_change=0,l2='NOT_EVALUATED',manifest_sha256=digest,
        stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT',management_queries=0,node_errors=[])
    try:
        fd=_v2lock.acquire(config)
        host.write_once(output/'LEASE.json',dict(controller=host.identity(os.getpid()),fd=fd,lock=config['kernel_lock'],proc_locks=utilities.lease_lines(config['kernel_lock'])))
        batch_module_path=Path(config['runner']).parent/'remaining_batch.py'
        spec=importlib.util.spec_from_file_location('frozen_batch_acceptance',batch_module_path)
        acceptance=importlib.util.module_from_spec(spec);spec.loader.exec_module(acceptance)
        guard=approved_shared.Guard(shared_runtime.shared_config(config),output/'shared-monitor');guard.previous=shared_runtime.previous_admission(grant,config);config['_shared_guard']=guard
        admitted=shared_runtime.guarded_check(guard,config['management_queries_max'],prelaunch=True)
        host.write_once(output/'RESOURCE_ADMISSION.json',admitted)
        host.LIFETIME_LEASE_FD=fd
        host.shared_check=lambda seen:shared_runtime.guarded_check(guard,config['management_queries_max'],own_identities=shared_runtime.own_sessions(host,seen,current_output),prelaunch=False)
        os.set_inheritable(fd,True)
        lifetime=shared_runtime.local('routine_host_lifecycle')
        worker_lease=dict(schema='B1_ROUTINE_SHARED_EXISTING_OFD_V1',parent=lifetime.identity(os.getpid()),deadline=deadline,lock_path=config['kernel_lock']['path'],metadata=lifetime.lock_metadata(fd))
        config['environment'].update(B1_ROUTINE_LIFETIME_FD=str(fd),B1_ROUTINE_LIFETIME_LEASE=json.dumps(worker_lease))
        # Full input verification already completed before original lock.
        # Each fresh worker still receives critical runtime/cache safety checks.
        binding=checked_binding(config,read(HERE/'RUN_MANIFEST.json'))
        for index,selection in enumerate(config['nodes']):
            if (OUTPUT/'YIELD_TO_ENGINE').exists():
                result['stop_reason']='OPERATOR_YIELD_AFTER_SAFE_WORKER_BOUNDARY';break
            if time.monotonic()+240>deadline:
                binding.transition(rows,index,'BLOCKED');result.setdefault('first_error','BATCH_TIME_BUDGET_BEFORE_NEXT_NODE');result['stop_reason']='BATCH_TIME_BUDGET_BEFORE_NEXT_NODE';break
            verify_between_nodes(config)
            if time.monotonic()+240>deadline:
                binding.transition(rows,index,'BLOCKED');result.setdefault('first_error','BATCH_TIME_BUDGET_AFTER_SOURCE_VERIFICATION');result['stop_reason']='BATCH_TIME_BUDGET_AFTER_SOURCE_VERIFICATION';break
            current_output=Path(selection['evidence']).parent;current_output.mkdir(parents=True,mode=0o700)
            rows[index]['attempts']=1;result['batch_worker_attempts']+=1
            outer=host.run_bounded(config['commands'][index],config['environment'],current_output,'pooler-controller',210)
            closeout=close_test_session(host,current_output)
            clean=closeout['session_observed'] and not closeout['forced_groups'] and not closeout['remaining_live_processes']
            test=read(current_output/'pooler.json');process=read(current_output/'pooler.json.process.json');launch=read(current_output/'pooler.json.launch.json')
            assert process['test_process_identity']==launch['test_process'],'same PID receipts'
            assert binding.validate_worker_receipt(config,test,process),'actual runner receipt mismatch'
            status=acceptance.node_status(test,process,outer,selection['node'])
            assessed=assess(test,process,outer,config,clean)
            if status=='PASS' and assessed['status']!='L1_PASS_SINGLE_NODE_ONLY':status='FAIL'
            binding.transition(rows,index,status)
            rows[index].update(result=str(current_output/'pooler.json'),process=process,controller=outer,
                session_closeout=closeout,assessment=assessed,executor_binding='PASS_PRELOCK_AND_ACTUAL_RECEIPT')
            if status!='PASS':
                failed=next((r for r in test.get('reports',[]) if r.get('outcome')!='passed'),{})
                e=test.get('pooler_node_evidence',{})
                error=e.get('first_error') or e.get('original_exception') or test.get('error') or failed.get('detail') or 'NODE_REPORT_OR_EXIT_REJECTED'
                rows[index]['first_error']=error;result['node_errors'].append(dict(node=selection['node'],error=error))
                result.setdefault('first_error',error)
            logs=(current_output/'pooler-controller.stderr').read_text(errors='replace')+'\n'+(current_output/'pooler-controller.stdout').read_text(errors='replace')+'\n'+str(test.get('reports',[]))
            decision=acceptance.continuation_decision(test,process,outer,selection['node'],config,clean,logs)
            if status=='FAIL' and acceptance.node_status(test,process,outer,selection['node'])=='PASS':
                decision.update(safe_candidate=False,reason='OUTER_ASSESSMENT_MISMATCH')
            rows[index]['continuation']=dict(safe_to_continue=False,decision=decision)
            if not decision['safe_candidate']:
                result['stop_reason']=dict(node=selection['node'],reason=decision['reason'])
                host.write_once(current_output/'NODE_RESULT.json',rows[index]);current_output=None
                break
            if index+1<len(config['nodes']):
                try:
                    assert time.monotonic()+240<=deadline,'BATCH_TIME_BUDGET_BEFORE_CONTINUATION'
                    assert guard.counter<config['management_queries_max'],'finite shared query allowance exhausted'
                    result['management_queries']+=1
                    proof=verify_continuation(config,host,utilities,acceptance,current_output)
                    rows[index]['continuation'].update(safe_to_continue=True,resource_admission=proof,
                        immutable_sources_verified_again_before_next_node=True)
                except Exception as error:
                    result['stop_reason']=dict(node=selection['node'],reason='CONTINUATION_SAFETY_FAILED',error=str(error))
                    host.write_once(current_output/'NODE_RESULT.json',rows[index]);current_output=None
                    break
            host.write_once(current_output/'NODE_RESULT.json',rows[index]);current_output=None
        result['status']=('PASS_SELECTED_BATCH_ONLY' if all(r['status']=='PASS' for r in rows) else
            'COMPLETE_SELECTED_BATCH_WITH_NONPASS' if all(r['attempts']==1 for r in rows) else 'INCOMPLETE_BATCH_SAFETY_STOPPED')
        return 0 if result['status']=='PASS_SELECTED_BATCH_ONLY' else 1
    except BaseException as error:
        result.setdefault('first_error',str(error))
        result.update(fatal_error=str(error),error_type=type(error).__name__,
            status='FAIL_BATCH_RUNTIME_OR_EVIDENCE' if result['batch_worker_attempts'] else 'BLOCKED_BEFORE_WORKERS')
        pending=next((i for i,r in enumerate(rows) if r['status']=='NOT_RUN'),None)
        if pending is not None:
            rows[pending]['status']='FAIL' if rows[pending]['attempts'] else 'BLOCKED'
        raise
    finally:
        if current_output is not None:
            result['interrupted_node_session_closeout']=close_test_session(host,current_output)
        result['management_queries']=config['_shared_guard'].counter if '_shared_guard'in config else 0
        host.write_once(output/'RESULT.json',result)
        if fd is not None:os.close(fd)
        host.write_once(output/'LOCK_CLOSEOUT.json',dict(lock=config['kernel_lock'],proc_locks_after_fd_close=utilities.lease_lines(config['kernel_lock'])))
        saved=[]
        for root in config['cache_roots']:
            for path in sorted(Path(root).rglob('*')):
                if path.is_file():saved.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
        host.write_once(output/'POST_CACHE_OBSERVATION.json',dict(files=saved,automatically_resealed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-only', action='store_true')
    modes.add_argument('--device', action='store_true')
    parser.add_argument('--grant', type=Path)
    args = parser.parse_args()
    if args.check_only:
        assert OUTPUT.is_dir() and not any(OUTPUT.iterdir()), 'execution output must remain pristine'
        config, digest = verify()
        if args.grant is not None:
            validate_grant(config,digest,read(args.grant))
        assert not any(OUTPUT.iterdir()), 'prepare-only wrote execution output'
        print(json.dumps(dict(status='PASS_CPU_PACKET_AND_ACTUAL_IMPORT_IDENTITY', manifest_sha256=digest, device_calls=0, executor_identity=STARTUP_IDENTITY, grant_checked=args.grant is not None, permission_request_sha256=sha(HERE/'PERMISSION_REQUEST.json') if args.grant is not None else None, fresh_resource_admission_checked=False, execution_consumed=False)))
        return 0
    assert args.grant is not None, 'new exact-scope grant required'
    return device(args.grant)


if __name__ == '__main__':
    raise SystemExit(main())

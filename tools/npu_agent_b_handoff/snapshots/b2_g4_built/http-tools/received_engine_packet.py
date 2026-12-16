"""One received Engine run, reusing B's admitted lock/query/supervision helpers."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import threading
import traceback


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_environment(environ):
    # The original controller runs with -I -S, so use this exact sibling path.
    helper = load(Path(__file__).with_name('received_engine_environment.py'),
                  'received_engine_launch_environment')
    helper.require_environment(environ)


def inventory(roots):
    return [dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))
            for root in roots for p in sorted(Path(root).rglob('*')) if p.is_file()]


def load_http_receiver(rows, config=None):
    if config is not None and config.get('support4_original_batch_chat'):
        path = Path(__file__).resolve().with_name('group4_http_workflow.py')
        pinned = {row['path']: row for row in rows}
        for name in ('group4_http_workflow.py', 'group4_contract.py', 'run_original_group4.py',
                     'GROUP4_HTTPX_BINDING.json', 'support68_http_workflow.py'):
            item = path.with_name(name)
            assert str(item) in pinned and sha(item) == pinned[str(item)]['sha256'] and item.stat().st_size == pinned[str(item)]['bytes']
        receiver = load(path, 'exact_support4_original_batch_chat_receiver')
        receiver.verify_native_contract(config)
        return receiver
    if config is not None and config.get('support18_original_api'):
        path=Path(__file__).resolve().with_name('group18_http_workflow.py')
        pinned={r['path']:r for r in rows}
        for name in ('group18_http_workflow.py','group18_contract.py','run_original_group18.py','support68_http_workflow.py'):
            item=path.with_name(name);assert str(item) in pinned and sha(item)==pinned[str(item)]['sha256'] and item.stat().st_size==pinned[str(item)]['bytes']
        receiver=load(path,'exact_original_support18_receiver');receiver.verify_native_contract(config);return receiver
    if config is not None and config.get('support12_original_score_api'):
        path=Path(__file__).resolve().with_name('group12_http_workflow.py')
        pinned={row['path']:row for row in rows}
        for name in ('group12_http_workflow.py','group12_score_contract.py','run_original_group12_score.py','support68_http_workflow.py'):
            item=path.with_name(name);assert str(item)in pinned and sha(item)==pinned[str(item)]['sha256'] and item.stat().st_size==pinned[str(item)]['bytes']
        receiver=load(path,'exact_support12_original_score_receiver');receiver.verify_native_contract(config);return receiver
    if config is not None and config.get('support62_original_otlp'):
        path=Path(__file__).resolve().with_name('group62_http_workflow.py')
        pinned={row['path']:row for row in rows}
        for name in ('group62_http_workflow.py','group62_collector.py','group62_trace_contract.py','run_original_group62.py','support68_http_workflow.py'):
            item=path.with_name(name);assert str(item)in pinned and sha(item)==pinned[str(item)]['sha256']
        receiver=load(path,'exact_support62_real_otlp_receiver');receiver.verify_native_contract(config);return receiver
    if config is not None and config.get('support3_original_clients'):
        path = Path(__file__).resolve().with_name('group3_http_workflow.py')
        pinned = {row['path']: row for row in rows}
        for name in ('group3_http_workflow.py','run_original_group3.py','GROUP3_SDK_BINDING.json','support68_http_workflow.py','run_original_completion_timed.py'):
            item=path.with_name(name)
            assert str(item) in pinned and sha(item)==pinned[str(item)]['sha256'] and item.stat().st_size==pinned[str(item)]['bytes']
        receiver=load(path,'exact_group3_original_clients_receiver');receiver.verify_native_contract(config);return receiver
    if config is not None and config.get('support68_step_trace_profile'):
        path = Path(__file__).resolve().with_name('support68_http_workflow.py')
        helpers = [path, path.with_name('http_receiver_contract.py'),
                   path.with_name('support68_step_trace.py'),
                   path.with_name('SUPPORT68_MODE1_SOURCE_BINDING.json'),
                   path.with_name('run_original_completion_timed.py'),
                   path.with_name('SUPPORT68_SDK_LIFECYCLE_BINDING.json')]
        pinned = {row['path']: row for row in rows}
        for item in helpers:
            assert str(item) in pinned, 'Support68 direct observer source pin missing'
            assert sha(item) == pinned[str(item)]['sha256'] and item.stat().st_size == pinned[str(item)]['bytes']
        receiver = load(path, 'exact_support68_completion_receiver')
        receiver.verify_native_contract(config)
        return receiver
    path = Path(__file__).resolve().with_name('http_original_workflow.py')
    helper = path.with_name('jina_native_launch_observation.py')
    pinned = {row['path']: row for row in rows}
    for item in (path, helper):
        assert str(item) in pinned, 'HTTP source lacks direct manifest pin: ' + str(item)
        assert sha(item) == pinned[str(item)]['sha256'] and item.stat().st_size == pinned[str(item)]['bytes']
    receiver = load(path, 'exact_original_http_receiver')
    assert Path(receiver.run_client_then_shutdown.__code__.co_filename).resolve() == path
    receiver.load_native_validator()
    return receiver


def worker_invocation(config):
    command=config['worker_command']
    prefix=config.get('official_instrument_prefix', [])
    if config.get('support62_fastapi_cli'):
        gate=load(Path(__file__).with_name('group62_fastapi_contract.py'),'exact_official_fastapi_launch_gate')
        gate.verify(config)
        assert len(command)==5 and command[1]=='-B' and command[3]=='--config'
        assert command[2]==str(Path(__file__).with_name('received_engine_worker.py'))
        assert command[4]==str(Path(config['output']).parent/'RUN_CONFIG.json')
    else:
        assert prefix==[], 'arbitrary instrumentation prefix forbidden'
    return prefix+command


def verify_worker_identity(config, root, worker_environment):
    result = subprocess.run(worker_invocation(config) + ['--identity-only'], env=worker_environment,
                            cwd=root, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    identity = json.loads(result.stdout)
    assert identity['worker'] == config['worker_command'][2]
    assert identity['worker_sha256'] == sha(config['worker_command'][2])
    assert identity['python'] == config['worker_command'][0]
    assert identity['package_directory'] == config['installed_product_directory']
    assert identity['framework_modules'] == [] and identity['Core_loads'] == 0
    assert identity['launch_environment']['environment']['VLLM_WORKER_MULTIPROC_METHOD'] == 'spawn'
    assert identity['launch_environment']['environment']['VLLM_ENABLE_V1_MULTIPROCESSING'] == config['environment']['VLLM_ENABLE_V1_MULTIPROCESSING']
    if config.get('support12_original_score_api') or config.get('support18_original_api') or config.get('support4_original_batch_chat') or config.get('group4_passive_timing'):
        hook=identity['actual_score_api_startup_hook']
        assert hook['status']=='PASS_ACTUAL_PYTHON_STARTUP_HOOK_BEFORE_RUNTIME' and hook['Engine_spawn_executed'] is False
        assert hook['source']==config['http_receiver_hook']['path'] and hook['sha256']==config['http_receiver_hook']['sha256']
        assert hook['Core_loads']==hook['NPU_calls']==0 and hook['actual_PYTHONPATH']==config['environment']['PYTHONPATH']
    if config.get('support62_fastapi_cli'):
        proof=identity['official_fastapi_launch']
        assert proof['status']=='PASS_ACTUAL_OFFICIAL_INSTRUMENT_CLI_STARTUP_AND_LIFECYCLE'
        assert proof['official_FastAPI_auto_instrumentation'] is True
        assert proof['startup']['source']==config['http_receiver_hook']['path']
        assert proof['startup']['sha256']==config['http_receiver_hook']['sha256']
    return identity


def verify(root):
    config = read(root / 'RUN_CONFIG.json')
    lifecycle_sources=load(Path(__file__).with_name('lifecycle_source_gate.py'),'http_lifecycle_host_source_gate')
    lifecycle_sources.verify(config)  # Before lock, management query, worker or Runtime.
    require_environment(config['environment'])
    device = load(Path(__file__).with_name('physical_device_binding.py'), 'authorized_physical_device_binding')
    device.require_config(config)
    rows = read(root / 'RUN_MANIFEST.json')['files']
    for row in rows:
        assert Path(row['path']).stat().st_size == row['bytes'] and sha(row['path']) == row['sha256'], row['path']
    if config['workflow_kind'] == 'http':
        load_http_receiver(rows, config).verify_native_contract(config)
    actual = inventory(config['cache_roots'])
    assert {r['path']: (r['bytes'], r['sha256']) for r in actual} == {
        r['path']: (r['bytes'], r['sha256']) for r in read(root / 'CACHE_BASELINE.json')['files']}, 'cache baseline changed'
    assert subprocess.check_output(['git', '-C', config['executor_source'], 'rev-parse', 'HEAD'], text=True).strip() == config['executor_commit']
    assert not subprocess.check_output(['git', '-C', config['executor_source'], 'status', '--porcelain'])
    assert not (root / 'execution').exists() and not (root / 'once-intent.json').exists()
    assert Path(config['host_helpers']).resolve()==Path(__file__).with_name('supervision_lifecycle.py').resolve()
    assert sha(config['host_helpers'])==config['host_helpers_sha256']
    host = load(config['host_helpers'], 'received_engine_original_host')
    binding = load(config['lock_binding'], 'approved_B2_lock_binding')
    assert sha(config['lock_binding']) == config['lock_binding_sha256']
    assert binding.CONTRACT_SHA == config['lock_contract_sha256']
    binding.verify()
    lock = config['kernel_lock']
    assert host.lock_fields(os.lstat(lock['path'])) == {k: v for k, v in lock.items() if k != 'path'}
    proxy = load(Path(__file__).with_name('host_proxy_projection.py'), 'declared_host_proxy_projection')
    worker_environment = proxy.project(config, os.environ)
    identity=verify_worker_identity(config,root,worker_environment)
    assert not any(x in sys.modules for x in ('jittor', 'torch', 'vllm', 'jittor_core'))
    return config, rows, identity, host


def validate_cache_delta(delta, config):
    assert not delta['missing'], 'cache files removed'
    for row in delta['changed']:
        assert row['path'] == config['compiler_lock_file'], 'unapproved existing cache content change: ' + row['path']
    shim = {row['path']: row for row in config['official_shim_files']}
    for row in delta['added']:
        if row['path'] in shim:
            assert (row['bytes'], row['sha256']) == (shim[row['path']]['bytes'], shim[row['path']]['sha256']), 'official shim content mismatch: ' + row['path']
        elif row['path'] == config['official_modelinfo']['path']:
            info = read(row['path'])
            assert set(info) == {'hash', 'modelinfo'} and info == config['official_modelinfo']['expected'], 'original Qwen3 metadata differs'
        elif Path(row['path']).parent == Path(config['temporary_output_policy']['root']):
            helper = load(Path(__file__).with_name('received_engine_temporary.py'), 'received_engine_original_filestore_output')
            policy=config['model_download_lock_policy']
            if Path(row['path']).name==policy['basename']:
                helper.validate_exact_model_download_lock(row['path'], policy, config['uid'])
            else:
                helper.validate_new_filestore(row['path'], config['temporary_output_policy'], config['uid'])
        else:
            assert any(row['path'].startswith(p + '/') for p in config['allowed_new_cache_roots']), 'new cache outside approved operator or exact shim scope: ' + row['path']


def cache_closeout(root, config, process):
    before = {r['path']: r for r in read(root / 'CACHE_BASELINE.json')['files']}
    after_rows = inventory(config['cache_roots'])
    after = {r['path']: r for r in after_rows}
    delta = dict(added=[r for p, r in after.items() if p not in before],
                 missing=[p for p in before if p not in after],
                 changed=[dict(path=p, before=r['sha256'], after=after[p]['sha256'])
                          for p, r in before.items() if p in after and r['sha256'] != after[p]['sha256']])
    dump(root / 'execution/POST_CACHE_OBSERVATION.json', dict(files=after_rows, automatically_resealed=False))
    dump(root / 'execution/CACHE_DELTA.json', delta)
    validate_cache_delta(delta, config)
    return delta


def registry_receipts(output, config, require_complete):
    startup = [read(p) for p in sorted(output.glob('registry-*.startup.json'))]
    final = [read(p) for p in sorted(output.glob('registry-*.final.json'))]
    if require_complete:
        count = config['registry_expected_count']
        assert type(count) is int and count in (0, 1)
        assert len(startup) == len(final) == count, 'exact original registry/cache-hit contract'
        if count == 0:
            proof = config['registry_preexisting_modelinfo']
            assert sha(proof['path']) == proof['sha256']
            assert read(proof['path']) == config['official_modelinfo']['expected']
        for first, last in zip(startup, final):
            assert first['status'] == 'PASS_INSTALLED_LAZY_SOURCE'
            assert last['status'] == 'PASS_ACTUAL_REGISTRY_RECEIPT'
            assert first['pid'] == last['pid']
            assert first['package_directory'] == last['package_directory'] == config['installed_product_directory']
            assert last['native'].get('Core_loaded') is True
    main = read(output / 'NATIVE_CORE_RECEIPT.json') if (output / 'NATIVE_CORE_RECEIPT.json').exists() else {}
    engine = [read(p) for p in sorted(output.glob('engine-spawn-*.final.json'))]
    assert not engine or config['workflow_kind'] == 'http', 'unexpected EngineCore child for synchronous entry'
    assert len(engine) <= (1 if config['workflow_kind'] == 'http' else 0)
    if require_complete and config['workflow_kind'] == 'http':
        assert len(engine) == 1 and engine[0]['status'] == 'PASS_ACTUAL_ENGINE_FINAL'
    loads = int(main.get('Core_loaded', False)) + sum(int(r.get('native', {}).get('Core_loaded', False)) for r in final + engine)
    assert len(startup) <= 1 and loads <= config['Core_loads_max'], 'unapproved extra Core process'
    return dict(startup=startup, final=final, Core_loads_observed=loads,
                incomplete_child_receipt=len(startup) != len(final))



def require_official_port_free():
    # Original ordinary client is hard-coded to localhost:8000. Read only the
    # actual Host socket table; never signal a listener or rewrite the client.
    listeners = []
    for name in ('tcp', 'tcp6'):
        path = Path('/proc/net') / name
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == 8000:
                listeners.append(dict(table=str(path), local=fields[1], uid=int(fields[7]), inode=fields[9]))
    assert not listeners, 'BLOCKED_OFFICIAL_PORT_8000: ' + repr(listeners)
    return dict(port=8000, listeners=listeners, method='read-only actual Host /proc/net socket tables')


class FatalUnverifiedHTTPReceiver(RuntimeError):
    """No request can proceed, and service_identity refused API ownership."""
    def __init__(self, record):
        self.receiver_failure = json.loads(json.dumps(record))
        super().__init__('Original HTTP receiver identity failed before requests: ' +
                         json.dumps(self.receiver_failure, sort_keys=True))


def guard_resource_and_receiver(resource_check, record, own):
    result = resource_check(own)  # Original live safety guard remains authoritative.
    if (isinstance(record, dict) and record.get('status') == 'FAIL_ORIGINAL_HTTP_CLIENT'
            and isinstance(record.get('failure_shutdown'), dict)
            and record['failure_shutdown'].get('status') == 'NO_VERIFIED_API_NO_SIGNAL'):
        raise FatalUnverifiedHTTPReceiver(record)
    return result


class ResourceSafetyAbort(RuntimeError):
    """An original live safety guard stopped our worker, not a product assertion."""
    def __init__(self, evidence):
        self.resource_evidence = json.loads(json.dumps(evidence))
        super().__init__(evidence.get('error', 'Live resource safety stop'))


def require_no_resource_safety_abort(process):
    if not isinstance(process, dict):
        return
    evidence = process.get('shared_resource_abort')
    if (isinstance(evidence, dict)
            and evidence.get('type') == 'SharedResourceConflict'
            and 'SIGTERM_OWN_PROCESS_GROUP_SHARED_RESOURCE_ABORT' in process.get('forced_signals', [])
            and process.get('normal_exit') is False):
        raise ResourceSafetyAbort(evidence)


def require_no_original_http_failure(record):
    if isinstance(record, dict) and record.get('status') == 'FAIL_ORIGINAL_HTTP_CLIENT':
        original = load(Path(__file__).with_name('support68_http_workflow.py'),
                        'exact_original_http_failure_priority')
        original.require_completed_client(record)


def check_grant(root, c, path, host_check_only=False):
    grant=read(path)
    expected=dict(run_id=c['run_id'],execution_authorized=True,once=True,manifest_sha256=sha(root/'RUN_MANIFEST.json'),request_sha256=sha(root/'PERMISSION_REQUEST.json'),executor_commit=c['executor_commit'],product_commit=c['product_commit'],physical_devices=[c['physical_device']],Core_loads_max=c['Core_loads_max'],Core_builds=0,retries=0,Engine_initializations=1,generated_tokens_max=c['generated_tokens_max'],management_queries_max=c['management_queries_max'],management_query_interval_seconds=c['management_query_interval_seconds'])
    if c.get('support4_original_batch_chat'):
        expected.update(engine_receiver_hook_sha256=c['http_receiver_hook']['sha256'],
            physical_pci=c['physical_pci'], user_device=c['user_device'], framework_commit=c['framework_commit'],
            worker_timeout_seconds=c['worker_timeout_seconds'], controller_timeout_seconds=c['controller_timeout_seconds'],
            device_phase_timeout_seconds=c['device_phase_timeout_seconds'], core_sha256=c['core_sha256'],
            core_stamp_sha256=c['core_stamp_sha256'], original_http_requests_max=5, original_conversations_max=9,
            requests_retries=0, official_client_sha256=c['official_client_sha256'], public_argv=c['public_argv'],
            group4_base_url=c['group4_base_url'], httpx_timeout_seconds=60, httpx_max_retries=0,
            generation_budget_scope=c['generation_budget_scope'], device_ccache_directory=c['environment']['CCACHE_DIR'],
            probe_cache_policy='JT_PROBE_CACHE=0', VLLM_CACHE_ROOT=c['environment']['VLLM_CACHE_ROOT'],
            registry_modelinfo_sha256=c['registry_preexisting_modelinfo']['sha256'])
    if c.get('support4_original_batch_chat') and not c.get('group4_passive_timing') and not c.get('core_current_passive_counter'):
        expected.update(diagnostic_only=False, eligible_for_complete_group_review=True,
            counts_as_formal_Support_PASS=False, additional_requests_ops_readbacks_syncs_Core_API_calls=0)
    if c.get('core_current_passive_counter'):
        assert c.get('support4_original_batch_chat') is True and not c.get('group4_passive_timing')
        policy = c['counter_diagnostic_scope']
        assert policy['only_existing_Engine_profile'] is True
        assert type(policy['max_natural_target_calls']) is int and policy['max_natural_target_calls'] == 8192
        assert type(policy['max_complete_target_intervals']) is int and policy['max_complete_target_intervals'] == 4096
        assert type(policy['max_target_errors']) is int and policy['max_target_errors'] == 16
        assert type(policy['extra_Tensor_ops_reads_HTTP_syncs_Core_checks']) is int and policy['extra_Tensor_ops_reads_HTTP_syncs_Core_checks'] == 0
        expected.update(diagnostic_only=True, eligible_for_complete_group_review=False,
            counts_as_formal_Support_PASS=False, additional_requests_ops_readbacks_syncs_Core_API_calls=0,
            core_current_passive_counter=c['core_current_passive_counter'], counter_diagnostic_scope=policy,
            expected_logical_device=c['expected_logical_device'],
            sdk_id_domains=dict(user_device=c['user_device'],logical_device=c['expected_logical_device'],physical_device=c['physical_device'],visible_mask=c['environment']['ASCEND_RT_VISIBLE_DEVICES']))
    if c.get('group4_passive_timing'):
        expected.update(diagnostic_only=True, counts_as_formal_Support_PASS=False,
            passive_timing_profile=c['group4_passive_timing']['profile'],
            passive_timing_binding_sha256=c['group4_passive_timing']['sha256'],
            additional_requests_ops_readbacks_syncs_Core_API_calls=0)
    if c.get('support18_original_api'):
        expected.update(engine_receiver_hook_sha256=c['http_receiver_hook']['sha256'],physical_pci=c['physical_pci'],user_device=c['user_device'],framework_commit=c['framework_commit'],worker_timeout_seconds=c['worker_timeout_seconds'],controller_timeout_seconds=c['controller_timeout_seconds'],device_phase_timeout_seconds=c['device_phase_timeout_seconds'],core_sha256=c['core_sha256'],core_stamp_sha256=c['core_stamp_sha256'],original_http_requests_max=2,requests_retries=0,official_client_sha256=c['official_client_sha256'],client_argvs=c['client_argvs'],public_argv=c['public_argv'],device_ccache_directory=c['environment']['CCACHE_DIR'],probe_cache_policy='JT_PROBE_CACHE=0',VLLM_CACHE_ROOT=c['environment']['VLLM_CACHE_ROOT'],registry_modelinfo_sha256=c['registry_preexisting_modelinfo']['sha256'])
    if c.get('support12_original_score_api'):
        expected.update(engine_receiver_hook_sha256=c['http_receiver_hook']['sha256'],VLLM_CACHE_ROOT=c['environment']['VLLM_CACHE_ROOT'],registry_modelinfo_sha256=c['registry_preexisting_modelinfo']['sha256'],physical_pci=c['physical_pci'],user_device=c['user_device'],framework_commit=c['framework_commit'],worker_timeout_seconds=c['worker_timeout_seconds'],controller_timeout_seconds=c['controller_timeout_seconds'],device_phase_timeout_seconds=c['device_phase_timeout_seconds'],core_sha256=c['core_sha256'],core_stamp_sha256=c['core_stamp_sha256'],original_http_requests_max=3,score_pairs_max=5,embedding_requests_max=9,requests_retries=0,official_client_sha256=c['official_client_sha256'],client_argv=c['client_argv'],public_argv=c['public_argv'],device_ccache_directory=c['environment']['CCACHE_DIR'],probe_cache_policy='JT_PROBE_CACHE=0')
    if c.get('support62_original_otlp'):
        expected.update(collector_binary_sha256=c['collector_binary_sha256'],collector_plan_sha256=c['collector_plan_sha256'],collector_wall_seconds=10800,original_http_requests_max=1,requests_retries=0,generation_budget_scope=c['generation_budget_scope'],support62_server_protocol=c['support62_server_protocol'],support62_client_protocol=c['support62_client_protocol'],support62_client_endpoint=c['support62_client_endpoint'],support62_fastapi_cli=c.get('support62_fastapi_cli',False),official_instrument_prefix=c.get('official_instrument_prefix',[]))
    if c.get('support62_fastapi_cli'):
        expected.update(fastapi_worker_python=c['worker_command'][0],fastapi_dependency_target=c['fastapi_cli_contract']['dependency_target'],fastapi_receiver_wheel_sha256=c['fastapi_cli_contract']['receiver_wheel']['sha256'],probe_cache_policy='JT_PROBE_CACHE=0',device_ccache_directory=c['environment']['CCACHE_DIR'])
    if host_check_only and grant.get('host_check_only') is True:
        assert Path(path).name=='HOST_BINDING_TEMPLATE_NOT_EXECUTION.json', 'Host template filename identity'
        expected['execution_authorized']=False
        expected['host_check_only']=True
    assert all(type(grant.get(k))is type(v)and grant.get(k)==v for k,v in expected.items()),'Machine binding changed'
    return dict(status='PASS_EXACT_MACHINE_BINDING_STANDING_SUPPORT_AUTHORIZATION',NPU_calls=0,Core_loads=0)

def execute(root, grant_path):
    c, rows, identity, host = verify(root)
    manifest_sha, request_sha = sha(root / 'RUN_MANIFEST.json'), sha(root / 'PERMISSION_REQUEST.json')
    check_grant(root,c,grant_path)
    grant = read(grant_path)
    expected = dict(run_id=c['run_id'], execution_authorized=True, once=True,
                    manifest_sha256=manifest_sha, request_sha256=request_sha,
                    executor_commit=c['executor_commit'], product_commit=c['product_commit'],
                    physical_devices=[c['physical_device']], Core_loads_max=c['Core_loads_max'], Core_builds=0, retries=0,
                    Engine_initializations=1, generated_tokens_max=c['generated_tokens_max'],management_queries_max=c['management_queries_max'],management_query_interval_seconds=c['management_query_interval_seconds'])
    assert all(type(grant.get(k)) is type(v) and grant.get(k) == v for k, v in expected.items()), 'exact machine identity binding required; standing Support authorization already exists'
    assert read(root / 'PERMISSION_REQUEST.json')['execution_authorized'] is False
    assert socket.gethostname().split('.')[0] == 'cscg-hw00' and os.getuid() == 10028
    assert os.readlink('/proc/self/ns/pid') == c['host_pid_namespace']
    # Use existing pure resource-conflict helpers, not a new device implementation.
    sys.path.insert(0, str(Path(c['resource_helpers']).parent))
    resources = load(c['resource_helpers'], 'received_engine_original_resources')
    tasks = resources.registered_tasks()
    assert all(r.get('fd_visibility') == 'READABLE' and not r.get('devices') for r in tasks), 'tagged resource conflict or UNKNOWN'
    assert not resources.shared_cache_users({'environment': c['environment']}), 'another explicit shared-cache user'
    require_official_port_free()
    if c.get('support62_original_otlp'): load_http_receiver(rows,c).collector.require_ports_free(c)
    started = time.monotonic()
    binding = load(c['lock_binding'], 'approved_B2_lock_binding_runtime')
    fd = binding.acquire(c)
    output = root / 'execution'
    output.mkdir(mode=0o700)
    dump(root / 'once-intent.json', dict(manifest_sha256=manifest_sha, request_sha256=request_sha, controller=host.identity(os.getpid())))
    dump(output / 'PRELOCK_EXECUTOR_IDENTITY.json', identity)
    dump(output / 'LEASE.json', dict(controller=host.identity(os.getpid()), fd=fd, lock=c['kernel_lock'], tagged_resources=tasks))
    status = dict(status='BLOCKED', first_error=None, Core_builds=0, retries=0,
                  official_workflow=True, Support_groups_added=0)
    process = None
    collector_handle=None
    collector_http=None
    client_record = None
    try:
        query = subprocess.run(['/usr/local/bin/npu-smi', 'info'], capture_output=True, text=True, timeout=30)
        dump(output / 'MANAGEMENT_COMMAND.json', dict(argv=query.args, exit_code=query.returncode, stdout_sha256=hashlib.sha256(query.stdout.encode()).hexdigest(), stderr=query.stderr))
        with (output / 'management.stdout').open('x') as stream:
            stream.write(query.stdout)
        with (output / 'management.stderr').open('x') as stream:
            stream.write(query.stderr)
        assert query.returncode == 0, query.stderr
        device = load(Path(__file__).with_name('physical_device_binding.py'), 'authorized_physical_device_binding_runtime')
        admission = device.evaluate_resource_text(resources, query.stdout, c, identity_log=output/'INITIAL_SHARED_PROCESS_IDENTITIES.json')
        dump(output / 'RESOURCE_ADMISSION.json', admission)
        # Repeat exact immutable/cache checks under the same original lease.
        for row in rows:
            assert sha(row['path']) == row['sha256'], row['path']
        assert {r['path']: r['sha256'] for r in inventory(c['cache_roots'])} == {r['path']: r['sha256'] for r in read(root / 'CACHE_BASELINE.json')['files']}
        host.STAGE = output
        host.LIFETIME_LEASE_FD=fd
        monitor=device.RuntimeMonitor(c,output,host.identity)
        host.shared_check=lambda own: guard_resource_and_receiver(monitor.check, client_record, own)
        if c.get('support62_original_otlp'):
            collector_http=load_http_receiver(rows,c)
            collector_handle=collector_http.start_collector(c,output)
        http = None
        client_record = None
        if c['workflow_kind'] == 'http':
            http = load_http_receiver(rows, c)
            client_record = {}
            client_stop = threading.Event()
            client_thread = threading.Thread(target=http.run_client_then_shutdown, args=(c, output, client_record, client_stop))
            client_thread.start()
        try:
            proxy = load(Path(__file__).with_name('host_proxy_projection.py'), 'declared_host_proxy_projection_actual')
            worker_environment = proxy.project(c, os.environ)
            worker_environment['B2_LIFETIME_LEASE_FD']=str(fd)
            process = host.run_bounded(worker_invocation(c), worker_environment, output, 'engine', c['worker_timeout_seconds'])
        finally:
            if http is not None:
                client_stop.set()
                client_thread.join(timeout=c['http_client_timeout_seconds'] + 5)
                assert not client_thread.is_alive(), 'original Host client did not terminate'
        status['process'] = process
        require_no_resource_safety_abort(process)
        require_no_original_http_failure(client_record)
        assert process['normal_exit'] and process['session_closeout']['remaining_live_processes'] == [], 'worker exit or cleanup failed'
        receipt = read(output / 'ACTUAL_WORKER_IDENTITY.json')
        assert receipt == identity, 'actual worker loading changed'
        if c.get('support62_fastapi_cli'):
            cli_exec=read(output/'ACTUAL_OFFICIAL_CLI_EXEC_IDENTITY.json')
            assert cli_exec['actual_worker_pid']==process['process']['pid']
            assert cli_exec['actual_worker_argv']==c['worker_command']
            assert cli_exec['declared_official_prefix']==c['official_instrument_prefix']
            status['official_cli_exec_identity']=cli_exec
        stages = []
        for line in (output / 'engine.stdout').read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get('stage'):
                stages.append(record)
        if c['workflow_kind'] == 'http':
            parsed = http.validate_complete(c, output, process, client_record)
        else:
            parser = load(c['stage_helper'], 'received_engine_single_rank_stages')
            parsed = parser.validate_official(stages, read(output / ('OFFICIAL_JINA_RECEIPT.json' if c['workflow_kind']=='jina_offline' else 'OFFICIAL_TENSORIZER_RECEIPT.json')),
                worker_pid=process['process']['pid'],native_path=c['native_distributed_provider'],
                compat_path=c['compat_distributed_provider'],source_hashes=c['singleton_provider_source_hashes'],
                artifact_root=c['artifact_root'],artifact_max_bytes=c['artifact_max_bytes'])
        dump(output / 'ORIGINAL_ENGINE_STAGES.json', parsed)
        slot_sources = read(output / 'ACTUAL_SLOT_WARMUP_SOURCES.json')
        status['auxiliary_slot_sources'] = slot_sources
        registry = registry_receipts(output, c, require_complete=True)
        status['registry_receipts'] = registry
        if c['workflow_kind'] == 'http':
            api_lease=read(output / ('lifecycle-api-%s.json' % process['process']['pid']))
            children=[read(p) for p in output.glob('lifecycle-engine-*.lease.json')]
            assert len(children)==1, 'exact Engine lifetime lease receipt required'
            child=children[0]; engine_start=read(output / ('engine-spawn-%s.startup.json' % child['child']['pid']))
            assert child['api']==api_lease['api'] and child['controller']==api_lease['controller']
            assert child['lock_metadata']==api_lease['lock_metadata']
            assert child['child']['ppid']==api_lease['api']['pid']
            assert child['child']['start']==engine_start['start_ticks'] and child['child']['uid']==engine_start['uid']
            assert child['same_open_file_description_via']=='SCM_RIGHTS'
            status['actual_process_lifetime_leases']=dict(api=api_lease, engine=child)
        native = read(output / 'NATIVE_CORE_RECEIPT.json')
        assert native.get('Core_loaded') is True and native['fallback_final'] == 0 and native['source_current']
        group = '4' if c.get('support4_original_batch_chat') else '18' if c.get('support18_original_api') else '12' if c.get('support12_original_score_api') else '62' if c.get('support62_original_otlp') else ('3' if c.get('support3_original_clients') else ('68' if c.get('support68_step_trace_profile') else '11'))
        status.update(status='OFFICIAL_SUPPORT' + group + '_' + c['workflow_kind'].upper() + '_CASE_PASS_GROUP_REVIEW_PENDING', stages=stages, native=native)
    except BaseException as error:
        status.update(status=('BLOCKED_RESOURCE' if isinstance(error, ResourceSafetyAbort) else ('FAIL' if process is not None else 'BLOCKED')), first_error=dict(type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
        if isinstance(error, ResourceSafetyAbort):
            status['resource_primary_cause'] = error.resource_evidence
            status['error_causality'] = 'Live guard initiated own worker stop; later HTTP startup/end failure is secondary. Unknown PID ownership remains UNKNOWN.'
        if isinstance(client_record, dict) and client_record.get('status') == 'FAIL_ORIGINAL_HTTP_CLIENT':
            status['original_http_client_failure'] = client_record
        if (output / 'FIRST_ERROR.json').exists():
            status['worker_first_error'] = read(output / 'FIRST_ERROR.json')
    finally:
        try:
            if collector_handle is not None:
                status['collector_closeout']=collector_http.stop_collector(c,output,collector_handle)
            status['registry_observation'] = registry_receipts(output, c, require_complete=False)
            status['cache_delta'] = cache_closeout(root, c, process)
            for row in rows:
                if not any(Path(row['path']).is_relative_to(Path(p)) for p in c['cache_roots']) or row['path'] in (c['core_file'], c['core_stamp']):
                    assert sha(row['path']) == row['sha256'], 'immutable input changed: ' + row['path']
            assert time.monotonic() - started <= c['device_phase_timeout_seconds'], 'device stage bound exceeded'
        except BaseException as error:
            status['closeout_error'] = str(error)
            status['status'] = 'FAIL_CLOSEOUT'
        if c.get('group4_passive_timing'):
            status.update(diagnostic_only=True, counts_as_formal_Support_PASS=False,
                passive_timing=[dict(path=str(path), sha256=sha(path), receipt=read(path))
                    for path in sorted(output.glob('PASSIVE_HTTP_TIMING.*.json'))])
        dump(output / 'RESULT.json', status)
        os.close(fd)
        dump(output / 'LOCK_RELEASED.json', dict(controller=host.identity(os.getpid()), original_lock=c['kernel_lock'], released_fd=fd, device_management_calls_after=0))
    group = '4' if c.get('support4_original_batch_chat') else '18' if c.get('support18_original_api') else '12' if c.get('support12_original_score_api') else '62' if c.get('support62_original_otlp') else ('3' if c.get('support3_original_clients') else ('68' if c.get('support68_step_trace_profile') else '11'))
    return 0 if status['status'] == 'OFFICIAL_SUPPORT' + group + '_' + c['workflow_kind'].upper() + '_CASE_PASS_GROUP_REVIEW_PENDING' else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--grant', type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument('--check-only', action='store_true')
    m.add_argument('--execute-once', action='store_true')
    args = p.parse_args()
    if args.check_only:
        c, rows, identity, host = verify(args.packet)
        if args.grant is not None: check_grant(args.packet,c,args.grant,host_check_only=True)
        prepare = args.packet / 'prepare'
        prepare.mkdir(exist_ok=True)
        receipt = prepare / 'CHECK_ONLY_IDENTITY.json'
        if not receipt.exists():
            dump(receipt, identity)
        print(json.dumps(dict(status='PASS_FILES_CACHE_LOCK_FIELDS_AND_ACTUAL_INSTALLED_PYTHON_LOADING', files=len(rows), Core_loads=0, device_calls=0, locks_acquired=0)))
        return 0
    lifecycle=load(Path(__file__).with_name('host_lifecycle.py'),'http_controller_lifecycle')
    with lifecycle.controller_signals():
        assert args.grant is not None, 'Root machine handoff binding path required'
        return execute(args.packet,args.grant)


if __name__ == '__main__':
    raise SystemExit(main())

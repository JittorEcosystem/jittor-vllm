"""Reviewed replacements for the existing packet's grant and device loop.

The frozen renderer inserts these function bodies into its original host-only
controller. All source/host/Core checks, locking, bounded child supervision and
session cleanup stay in the existing helpers. This module never auto-runs.
"""
def validate_grant(config,digest,grant):
    expected=dict(execution_authorized=True,once=True,run_id=config['run_id'],
        manifest_sha256=digest,physical_devices=[3],agent_a_release_ack=True,
        shared_hccl_conflict_cleared=True,core_load_attempts=1,core_build_attempts=0,
        batch_worker_attempts=1,official_nodes=[r['node'] for r in config['nodes']],
        official_test_max_calls_per_node=1,batch_device_timeout_seconds=360,
        count_worker_attempts=0,sampler_worker_attempts=0,pooler_worker_attempts=1,models=0,attention=0,hccl_world=0,retries=0,
        stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT',continue_on_isolated_node_failure=True,
        management_queries_max=1)
    assert all(type(grant.get(k)) is type(v) and grant.get(k)==v for k,v in expected.items()),'new exact batch grant required'


def verify_between_nodes(config):
    manifest=read(HERE/'RUN_MANIFEST.json')
    cache_roots=[Path(p) for p in config['cache_roots']]
    for row in manifest['files']:
        path=Path(row['path'])
        if not any(path.is_relative_to(root) for root in cache_roots):
            assert sha(path)==row['sha256'],'immutable input changed: '+str(path)
    # The only allowed modification to a pre-existing cache input is the
    # framework's existing lock ledger; new private operator JIT/shims are saved.
    for row in config.get('_cache_rows',read(config['cache_inventory'])['files']):
        if not row['path'].endswith('/jittor.lock'):
            assert sha(row['path'])==row['sha256'],'existing private cache input changed'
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
    query=subprocess.run(['/usr/local/bin/npu-smi','info'],capture_output=True,text=True,timeout=30)
    excerpt=utilities.card3_excerpt(query.stdout)
    (current_output/'continuation-npu3.stdout').write_text(excerpt)
    (current_output/'continuation-npu3.stderr').write_text(query.stderr)
    assert query.returncode==0,'continuation management query failed'
    snapshot=host.parse_snapshot(query.stdout,3)
    proof=acceptance.validate_card3_snapshot(snapshot,excerpt,config['expected_pci_bus'])
    proof.update(core_unchanged=True,stamp_unchanged=True,original_lock_identity_same=True,
        own_lock_still_held=True,proc_locks=held,query_stdout_sha256=hashlib.sha256(query.stdout.encode()).hexdigest(),
        management_query_attempts=1,core_loads=0,extra_tensor_work=False)
    host.write_once(current_output/'CONTINUATION_RESOURCE_ADMISSION.json',proof)
    return proof


def device(grant_path):
    import time
    config,digest=verify();grant=read(grant_path);validate_grant(config,digest,grant)
    assert os.getuid()==config['uid'] and os.readlink('/proc/self/ns/pid')==config['host_pid_namespace']
    utilities,host=host_helpers(config)
    assert str(host.STAGE)==config['controller_cwd'],'actual controller cwd'
    host.write_once(HERE/'PRELOCK_EXECUTOR_IDENTITY.json',STARTUP_IDENTITY)
    host.write_once(HERE/'EFFECTIVE_CACHE_BASELINE.json',dict(files=config['_cache_rows']))
    host.write_once(HERE/'once-intent.json',dict(manifest_sha256=digest,controller=host.identity(os.getpid()),nodes=[x['node'] for x in config['nodes']]))
    output=HERE/'future-run';output.mkdir(mode=0o700)
    fd=None;current_output=None;deadline=time.monotonic()+360
    rows=[dict(node=r['node'],status='NOT_RUN',attempts=0) for r in config['nodes']]
    result=dict(status='BLOCKED_BEFORE_WORKERS',nodes=rows,batch_worker_attempts=0,core_build_attempts=0,
        support_count_change=0,l2='NOT_EVALUATED',manifest_sha256=digest,
        stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT',management_queries=0,node_errors=[])
    try:
        fd=host.acquire_existing_kernel(config['kernel_lock'],config['uid'])
        host.write_once(output/'LEASE.json',dict(controller=host.identity(os.getpid()),fd=fd,lock=config['kernel_lock'],proc_locks=utilities.lease_lines(config['kernel_lock'])))
        batch_module_path=Path(config['runner']).parent/'remaining_batch.py'
        spec=importlib.util.spec_from_file_location('frozen_batch_acceptance',batch_module_path)
        acceptance=importlib.util.module_from_spec(spec);spec.loader.exec_module(acceptance)
        result['management_queries']+=1
        query=subprocess.run(['/usr/local/bin/npu-smi','info'],capture_output=True,text=True,timeout=30)
        (output/'npu3-only.stdout').write_text(utilities.card3_excerpt(query.stdout));(output/'npu-smi.stderr').write_text(query.stderr)
        assert query.returncode==0,'management query failed'
        snapshot=host.parse_snapshot(query.stdout,3)
        acceptance.validate_card3_snapshot(snapshot,utilities.card3_excerpt(query.stdout),config['expected_pci_bus'])
        host.write_once(output/'RESOURCE_ADMISSION.json',dict(snapshot=snapshot,management_stdout_sha256=hashlib.sha256(query.stdout.encode()).hexdigest(),agent_a_release_ack=True,shared_hccl_conflict_cleared=True,opaque_service_fds='UNKNOWN'))
        verify_files()
        binding=checked_binding(config,read(HERE/'RUN_MANIFEST.json'))
        for index,selection in enumerate(config['nodes']):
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
                    assert result['management_queries']<len(config['nodes']),'continuation query allowance exhausted'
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
        host.write_once(output/'RESULT.json',result)
        if fd is not None:os.close(fd)
        host.write_once(output/'LOCK_CLOSEOUT.json',dict(lock=config['kernel_lock'],proc_locks_after_fd_close=utilities.lease_lines(config['kernel_lock'])))
        saved=[]
        for root in config['cache_roots']:
            for path in sorted(Path(root).rglob('*')):
                if path.is_file():saved.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
        host.write_once(output/'POST_CACHE_OBSERVATION.json',dict(files=saved,automatically_resealed=False))

"""Single native DataView worker; no implicit grant, build or retry."""
def validate_grant(config,digest,grant):
    expected=dict(execution_authorized=True,once=True,run_id=config['run_id'],manifest_sha256=digest,
        physical_devices=[3],native_workers=1,core_load_attempts=1,core_build_attempts=0,
        official_nodes=[],retries=0,models=0,attention=0,hccl_world=0)
    assert all(type(grant.get(k)) is type(v) and grant.get(k)==v for k,v in expected.items()),'new exact native grant required'

def device(grant_path):
    import time
    deadline=time.monotonic()+360
    config,digest=verify();grant=read(grant_path);validate_grant(config,digest,grant)
    assert os.getuid()==config['uid'] and os.readlink('/proc/self/ns/pid')==config['host_pid_namespace']
    utilities,host=host_helpers(config);assert str(host.STAGE)==config['controller_cwd']
    host.write_once(HERE/'PRELOCK_EXECUTOR_IDENTITY.json',STARTUP_IDENTITY)
    host.write_once(HERE/'once-intent.json',dict(manifest_sha256=digest,controller=host.identity(os.getpid()),native_workers=1))
    output=HERE/'future-run';output.mkdir(mode=0o700);fd=None;child=None
    result=dict(status='BLOCKED_BEFORE_NATIVE',manifest_sha256=digest,Core_loads_max=1,Core_builds=0,native_workers=0,support_count_change=0)
    try:
        fd=host.acquire_existing_kernel(config['kernel_lock'],config['uid'])
        host.write_once(output/'LEASE.json',dict(controller=host.identity(os.getpid()),fd=fd,lock=config['kernel_lock'],proc_locks=utilities.lease_lines(config['kernel_lock'])))
        query=subprocess.run(['/usr/local/bin/npu-smi','info'],capture_output=True,text=True,timeout=30)
        (output/'npu3-only.stdout').write_text(utilities.card3_excerpt(query.stdout));(output/'npu-smi.stderr').write_text(query.stderr)
        assert query.returncode==0
        snapshot=host.parse_snapshot(query.stdout,3)
        sys.path.insert(0,str(Path(config['runner']).parent))
        from pooler_batch import validate_card3_snapshot
        from native_dataview import validate_result
        validate_card3_snapshot(snapshot,utilities.card3_excerpt(query.stdout),config['expected_pci_bus'])
        host.write_once(output/'RESOURCE_ADMISSION.json',dict(snapshot=snapshot,management_queries=1))
        verify_files()
        assert time.monotonic()+195<=deadline,'NATIVE_DEVICE_PHASE_BUDGET_BEFORE_WORKER'
        result['native_workers']=1
        child=host.run_bounded(config['commands'][0],config['environment'],output,'native',180)
        assert not child['timed_out'] and not child['forced_signals'] and not child['session_closeout']['remaining_live_processes'] and not child['session_closeout']['forced_groups']
        native=read(output/'native.json');result['native_status']=native['status'];result['worker_pid']=native['pid']
        assert child['process']['pid']==native['pid'] and child['process']['start_ticks']==native['start_ticks'],'same native worker'
        if child['process_exit_code']!=0:
            result.update(status='FAIL_NATIVE_DATAVIEW',first_error=native.get('first_error'));return 1
        validate_result(native)
        assert native['entry_file']==config['runner'] and native['entry_sha256']==sha(config['runner'])
        assert native['native_identity']['core_file']==config['core_file'] and native['native_identity']['core_sha256']==config['core_sha256']
        assert sha(config['core_file'])==config['core_sha256'] and sha(config['core_stamp'])==read(HERE/'CORE_REUSE_AUDIT.json')['stamp_sha256']
        result.update(status='PASS_NATIVE_DATAVIEW_ONLY',source_current=True,worker_exit=0,Core_loads=1)
        return 0
    except BaseException as error:
        result.update(status='FAIL_NATIVE_OR_ADMISSION',first_error=str(error),error_type=type(error).__name__);raise
    finally:
        if fd is not None:os.close(fd)
        host.write_once(output/'LOCK_CLOSEOUT.json',dict(lock=config['kernel_lock'],proc_locks_after_fd_close=utilities.lease_lines(config['kernel_lock'])))
        result['Core_unchanged']=sha(config['core_file'])==config['core_sha256']
        result['stamp_unchanged']=sha(config['core_stamp'])==read(HERE/'CORE_REUSE_AUDIT.json')['stamp_sha256']
        result['worker_process']=child
        files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for root in config['cache_roots'] for p in sorted(Path(root).rglob('*')) if p.is_file()]
        host.write_once(output/'POST_CACHE_OBSERVATION.json',dict(files=files,automatically_resealed=False))
        budget_ok=time.monotonic()<=deadline
        if not budget_ok:result.update(status='FAIL_NATIVE_DEVICE_PHASE_BUDGET',first_error='NATIVE_DEVICE_PHASE_BUDGET_EXCEEDED')
        host.write_once(output/'RESULT.json',result)
        assert budget_ok,'NATIVE_DEVICE_PHASE_BUDGET_EXCEEDED'

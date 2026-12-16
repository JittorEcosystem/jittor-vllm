#!/usr/bin/env python3
"""Finite, recoverable generic SCREENING queue. No formal PASS projection."""
import argparse,collections,fcntl,os,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
from screening_common import *
from phase_timing import PhaseTimings
from prelaunch_wait import validate_policy,await_admission,AuthorizationBlocked,PrelaunchStopped,check_running_authorization
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))

def verify(cfg):
 require(cfg['schema']=='GENERIC_NPU_SCREENING_CONFIG_V1','wrong schema');validate_policy(cfg);pins(cfg['pins'])
 if cfg.get('parent_child_source_review'):
  from child_source_contract import proof_for
  proof_for(cfg);require(cfg['conditional_family_policy']=={'parent_source_reviewed_child':True,'formal_ledger_write':False},'child source policy differs')
 else:
  require(cfg['conditional_family_policy']=={'representative_first':True,'independent_merge_second':True,'release_held_only_after_safe_representative':True,'ordinary_safe_failures_continue_after_release':True,'formal_ledger_write':False},'conditional stage policy differs')
 inbox=cfg['a_inbox'];expected_inbox=HERE.parents[1]/'npu-test-coordination-20261118/A_INBOX';require(inbox=={'mode':'LOCAL_DURABLE_JSON_ONLY','path':str(expected_inbox),'A_ACK':False},'unapproved local handoff destination/mode');require(expected_inbox.resolve(strict=True)==expected_inbox and not expected_inbox.is_symlink()and expected_inbox.stat().st_uid==os.getuid(),'inbox identity differs')
 require(os.access(cfg['python'],os.X_OK),'actual Python not executable')
 require(Path(cfg['output']).is_absolute()and not Path(cfg['output']).is_symlink(),'noncanonical output')
 require(all(isinstance(k,str)and isinstance(v,str)for k,v in cfg['environment'].items()),'environment contains Host explanation fields')
 require(cfg['environment']['PYTHONDONTWRITEBYTECODE']=='1'and cfg['environment']['PYTEST_DISABLE_PLUGIN_AUTOLOAD']=='1','plugin or bytecode pollution risk')
 require(cfg['upstream_commit']==UPSTREAM,'upstream mismatch')
 require(all(any(Path(root).is_relative_to(Path(protected))for protected in cfg['cache_roots'])for root in cfg['native_cache_roots']),'f2b native caches not covered by global Root baseline')
 require(cfg['Core_builds']==0 and cfg['environment']['JITTOR_NO_BUILD']=='1','build forbidden')
 require(cfg['Core_imports_max']==cfg['max_core_imports']and cfg['run_id']==cfg['phase_id']and cfg['run_id'].startswith(HERE.parent.name+'-'),'legacy identity/import budget alias differs')
 require(1<=cfg['max_batches']<=100 and 1<=cfg['max_nodes']<=10000 and 1<=cfg['max_core_imports']<=100,'finite budgets')
 require(0<cfg['worker_seconds']<cfg['device_seconds']<=3600,'invalid time budget')
 require(cfg['batch_sizes']and all(type(n)is int and 1<=n<=100 for n in cfg['batch_sizes']),'invalid batch sizes')
 require(len(cfg['nodes'])==len(set(cfg['nodes']))and len(cfg['nodes'])<=cfg['max_nodes'],'nodes duplicate/budget')
 require(set(cfg['nodes'])<=set(candidates(cfg)),'candidate not new NOT_RUN in original DB')
 require(read(Path(cfg['snapshot']).parent/'lock.json')['commit']==UPSTREAM,'snapshot provenance')
 for node in cfg['nodes']:selector(node,cfg['snapshot'])
 from runtime_jit_contract import verify_policy_binding
 verify_policy_binding(cfg)
 require(cfg['source_pins']and all(str(selector(n,cfg['snapshot']))in{r['path']for r in cfg['source_pins']}for n in cfg['nodes']),'official sources not frozen');pins(cfg['source_pins'])
 for key in ('Core','stamp','cached_helper','lock_binding','cache_receipt','baseline','python_lock_source_origin'):pins([cfg[key]])
 origin=read(cfg['python_lock_source_origin']['path']);require(origin['framework_commit']==cfg['candidate']['framework_compat']=='f2b5739f149f80c13d696f45f6c282bcee115296'and origin['sha256']=='516d262896334538ce14af0323361e868a24bf479540a12167455c6ad189ebf2','Python writer exact Framework mismatch');pins([{'path':origin['installed_source'],'sha256':origin['sha256']}]);require(origin['installed_source']in{x['path']for x in cfg['pins']},'Python writer source not pre-pinned')
 stamp=read(cfg['stamp']['path'])
 for rel,expected in stamp['sources'].items():
  st=(Path(cfg['framework_directory'])/rel).stat();require([st.st_mtime_ns,st.st_size]==expected,'Core source stamp differs: '+rel)
 if cfg.get('parent_cache_transition'):
  from parent_controller_adapter import validate_cache_transition
  validate_cache_transition(cfg)
 else:require(read(cfg['cache_receipt']['path'])['status']=='PASS_ROOT_EXACT_TERMINAL_POST_RECEIVED_FOR_NEXT_WORKFLOW','Root complete cache receipt required')
 sys.path.insert(0,cfg['tools']);shared=load('generic_shared',HERE/'routine_shared_runtime_lowload.py');shared.device_environment(cfg);shared.shared_config(cfg)
 lock=load('generic_v2',cfg['lock_binding']['path']);lock.verify();require(lock.CONTRACT_SHA==cfg['lock_contract_sha256']and cfg['kernel_lock']==lock.module().row(),'V2 mismatch')
 import run_upstream_tests as original
 original.check()
 require(not FORBIDDEN.intersection(sys.modules),'Host preflight imported runtime')
 return lock,shared

def snapshot(roots):
 from complete_cache_snapshot import snapshot as complete_snapshot
 return complete_snapshot(roots)

def before_cache(cfg):
 # Unverified expected inventory ONLY. Actual full SHA validation remains after V2 acquire.
 return {x['path']:x for x in read(cfg['baseline']['path'])['files']}

def cache_close(cfg,previous,after,raw,process,job,*,saved_python_holder_bytes=None):
 # Reuse the exact deployed-shim planner + native PID/time/cmd lock auditor.
 m=load('screening_exact_saved_cache',cfg['cache_verifier'])
 adapter=dict(cfg,cache_roots=cfg['cache_roots'],executor=cfg['executor'],worker_seconds=cfg['worker_seconds'],worker_command=process['command'])
 source=dict(raw,worker_process=process)
 imports=dict(worker_pid=raw['worker_pid'],worker_entry_wall_ns=raw['worker_entry_wall_ns'],worker_exit_observation_wall_ns=raw['worker_exit_observation_wall_ns'])
 own_roots=cfg['native_cache_roots'];old={p:r for p,r in previous.items()if any(Path(p).is_relative_to(Path(x))for x in own_roots)};new={p:r for p,r in after.items()if any(Path(p).is_relative_to(Path(x))for x in own_roots)}
 adapter['cache_roots']=own_roots
 from cache_holder_audit import cache_delta
 from runtime_jit_contract import verify_policy_binding,audit_runtime_groups,split_new_jit_rows
 policy=verify_policy_binding(cfg);jit_root=Path(policy['jit_directory'])
 reduced,jit_added=split_new_jit_rows(policy,old,new)
 # Existing exact holder/shim auditor sees every non-JIT addition and mutation.
 # Only complete newly added groups, validated separately, are removed from its copy.
 delta=cache_delta(adapter,source,imports,old,reduced,m,saved_python_holder_bytes=saved_python_holder_bytes)
 runtime_raw=dict(raw,_evidence_output=str(Path(process['_evidence_output'])))
 delta['runtime_jit']=audit_runtime_groups(cfg,old,new,runtime_raw,process,policy)
 other_old={p:r for p,r in previous.items()if p not in old};other_new={p:r for p,r in after.items()if p not in new}
 require(other_old==other_new,'other workflow caches changed');return delta

def resume_cache(cfg,state):
 require(state.get('status')=='STOPPED'and state.get('config_sha256')==sha(cfg['_config_path']),'invalid resume state')
 item=state['last_cache'];require(item.get('safe')is True,'last batch not independently safe');pins([item])
 saved={r['path']:r for r in read(item['path'])['files']};return saved  # Still unverified until the full locked snapshot below.

def unattempted_nodes(cfg,db):
 attempted={r[0]for r in db.execute('SELECT node FROM attempts')}
 return[n for n in cfg['nodes']if n not in attempted]

def restored_progress(used):
 batches=used.get('batches',0);imports=used.get('Core_imports',0);seconds=used.get('device_seconds_used',0)
 require(type(batches)is int and batches>=0 and type(imports)is int and imports>=0 and type(seconds)in(int,float)and seconds>=0,'invalid persisted budgets')
 return batches,imports,float(seconds)

def preserved_checkpoint(used,db):
 result={'counts':dict(db.execute('SELECT status,COUNT(*)FROM attempts GROUP BY status').fetchall())}
 if used.get('last_cache')is not None:result['last_cache']=used['last_cache']
 for key in ('resource_wait_seconds','prelaunch_wait_deadline_epoch','runtime_jit_usage','conditional_family_hold','conditional_family_release','phase_started_epoch','phase_deadline_epoch','supervised_worker_seconds_total'):
  if key in used:result[key]=used[key]
 return result

def validate_request_binding(cfg,config_path,grant):
 # Authorize exact immutable Request bytes for the same local phase before
 # Runtime/resource work. No old grant or manual external SHA check is needed.
 import hashlib,json,stat
 config_path=Path(config_path);request_path=config_path.parent/'REQUEST.json'
 require(config_path.is_absolute()and config_path.resolve(strict=True)==config_path,'noncanonical config path')
 require(request_path.is_file()and not request_path.is_symlink()and request_path.resolve(strict=True)==request_path,'same-phase Request identity differs')
 st=request_path.stat();require(stat.S_ISREG(st.st_mode)and st.st_uid==os.getuid(),'foreign/nonregular Request')
 data=request_path.read_bytes();digest=hashlib.sha256(data).hexdigest()
 require(type(grant.get('request_sha256'))is str and grant['request_sha256']==digest,'exact Request SHA mismatch')
 request=json.loads(data)
 expected={'schema':'GENERIC_NPU_SCREENING_REQUEST_V1','config_sha256':sha(config_path),'core_builds':cfg['Core_builds'],'max_nodes':cfg['max_nodes'],'max_batches':cfg['max_batches'],'max_core_imports':cfg['max_core_imports'],'auxiliary_new_imports':0,'auxiliary_process_imports':0,'auxiliary_builds':0,'cached_helper_imports_max':5,'cached_helper':cfg['cached_helper'],'device_seconds':cfg['device_seconds'],'worker_seconds':cfg['worker_seconds'],'nodes':cfg['nodes'],'physical_devices':cfg['physical_devices'],'formal_pass':False,'needs_root_actual_admission':True,'source_only_actual_collection':'DEFERRED_TO_REAL_WORKER_BUDGET_NOT_HOST_PASS','runtime_jit_contract':cfg['runtime_jit_contract'],'current_f2b_compiler_lease':True,'no_old_go_reuse':True,'prelaunch_wait':cfg['prelaunch_wait'],'conditional_family_policy':cfg['conditional_family_policy'],'runtime_stage_limits':cfg['runtime_stage_limits']}
 if cfg.get('parent_child_source_review'):expected['parent_child_source_review']=cfg['parent_child_source_review']
 else:expected['fixed_candidate_review']=cfg['fixed_candidate_review']
 if cfg.get('parent_cache_transition'):expected['parent_cache_transition']=cfg['parent_cache_transition']
 # Type-sensitive comparison rejects Python True==1 / False==0 aliases.
 require(type(request)is dict and json.dumps(request,sort_keys=True,separators=(',',':'))==json.dumps(expected,sort_keys=True,separators=(',',':')),'Request config/budget/nodes/device/scope mismatch')
 return {'path':str(request_path),'sha256':digest,'config_sha256':expected['config_sha256']}

def validate_legacy_authorization_fields(cfg,config_path,grant):
 request=validate_request_binding(cfg,config_path,grant)
 expected={'schema':'GENERIC_NPU_SCREENING_GRANT_V1','config_sha256':sha(config_path),'execution_authorized':True,'Core_builds':0,'max_nodes':cfg['max_nodes'],'max_batches':cfg['max_batches'],'max_core_imports':cfg['max_core_imports'],'physical_devices':cfg['physical_devices'],'device_seconds':cfg['device_seconds']}
 require(json.dumps({k:grant.get(k)for k in expected},sort_keys=True,separators=(',',':'))==json.dumps(expected,sort_keys=True,separators=(',',':')),'exact grant mismatch')
 require(grant.get('user_authority_evidence')and grant['not_before']<=time.time()<grant['expires'],'authority missing/expired')
 return request


def validate_authorization(cfg,config_path,grant):
 require(not grant.get("HOST_TEST_NOT_AUTHORITY"),"Host fixture cannot authorize execution")
 if cfg.get("parent_child_source_review"):
  from parent_controller_adapter import validate_derived
  validate_derived(cfg,config_path,grant)
 elif grant.get("parent_derived") is not None:raise RuntimeError("Derived grant cannot enter fixed121 contract")
 return validate_legacy_authorization_fields(cfg,config_path,grant)

def run(cfg,config_path,grant_path,resume):
 timing=PhaseTimings();cfg['_config_path']=str(config_path);cfg['_config_sha256']=sha(config_path);grant=read(grant_path);request_binding=timing.call('request_authorization_binding',validate_authorization,cfg,config_path,grant);lock,shared=timing.call('source_identity_and_host_preflight',verify,cfg)
 require(os.getuid()==cfg['uid']and socket.gethostname().split('.')[0]==cfg['host']and os.readlink('/proc/self/ns/pid')==cfg['host_pid_namespace'],'actual Host identity differs')
 root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=True);db=queue_db(root)
 control=root/'control.json';state=root/'state.json'
 validate_current_phase_history(cfg,db)
 if resume:
  save(control,{'stop':False,'reason':'explicit manual resume'})
 elif control.exists():require(not read(control).get('stop'),'persisted stop; use resume after review')
 execution_lock=(root/'controller.lock').open('a');fcntl.flock(execution_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 life=load('generic_lifetime',Path(cfg['tools'])/'routine_host_lifecycle.py');host=load('generic_supervisor',Path(cfg['tools'])/'routine_supervision.py');classified=load('generic_classified',Path(cfg['tools'])/'classified_shared_admission.py')
 guard=None;fd=None;started=time.monotonic();controller=life.identity(os.getpid());available=unattempted_nodes(cfg,db);rows=[];used=read(state)if state.exists()else{};batch_index,imports,used_seconds=restored_progress(used)
 phase_begin=used.get('phase_started_epoch',time.time());phase_deadline=used.get('phase_deadline_epoch',min(phase_begin+cfg['device_seconds'],grant['expires']))
 require(type(phase_begin)in(int,float)and type(phase_deadline)in(int,float)and phase_begin<=phase_deadline<=min(phase_begin+cfg['device_seconds'],grant['expires']),'persisted phase absolute deadline invalid')
 def phase_elapsed():return max(used_seconds+time.monotonic()-started,time.time()-phase_begin)
 summary={'request_binding':request_binding,'schema':'GENERIC_NPU_SCREENING_STATE_V1','controller':controller,'status':'RUNNING','formal_pass':False,'batches':batch_index,'Core_imports':imports,'Core_builds':0,'nodes_remaining':available,'device_seconds_used':used_seconds,'grant_sha256':sha(grant_path),'config_sha256':sha(config_path)}
 summary.update(preserved_checkpoint(used,db));summary.update(phase_started_epoch=phase_begin,phase_deadline_epoch=phase_deadline,phase_wall_seconds_used=phase_elapsed(),timing_semantics='device_seconds_used is legacy total phase wall including Host/wait; supervised_worker_seconds_total excludes outer Host/wait and is not pure NPU compute');save(state,summary)
 try:
  summary['lifecycle_stage']='EXPECTED_CACHE_MANIFEST_UNVERIFIED';save(state,summary)
  previous=timing.call('expected_cache_manifest_read_unverified',before_cache,cfg) if not resume or not used.get('last_cache') else timing.call('resume_checkpoint_manifest_read_unverified',resume_cache,cfg,used)
  summary['lifecycle_stage']='RESOURCE_ADMISSION';save(state,summary)
  guard=classified.Guard(shared.shared_config(cfg),root/('resources-%d'%time.time_ns()))
  def resource_check(label):
   require(guard.counter<cfg['management_queries_max'],'management budget exhausted')
   return timing.call(label,guard.check,prelaunch=True)
  def authorize_wait():
   validate_authorization(cfg,config_path,grant)
   if phase_elapsed()+cfg['worker_seconds']>=cfg['device_seconds']or time.time()+cfg['worker_seconds']>=phase_deadline:
    raise PrelaunchStopped('DEVICE_BUDGET')
  def stopped():return control.exists()and read(control).get('stop')is True
  def emit_state(row):
   row['device_seconds_used']=row['phase_wall_seconds_used']=phase_elapsed();save(state,row)
  while available and batch_index<cfg['max_batches']and imports<cfg['max_core_imports']:
   from fixed_candidate_contract import select_available
   available=select_available(cfg,db,available,summary);summary['nodes_remaining']=available;save(state,summary)
   if not available:break
   if stopped():raise PrelaunchStopped('USER_STOP')
   if time.time()>=grant['expires']:raise AuthorizationBlocked('Grant expired before next batch')
   if phase_elapsed()+cfg['worker_seconds']>=cfg['device_seconds']or time.time()+cfg['worker_seconds']>=phase_deadline:summary['stop_reason']='DEVICE_BUDGET';break
   require(not (root/'SAFETY_STOP.json').exists(),'safety stop retained')
   # Re-evaluate original history; do not run nodes another legal workflow completed.
   require(not set(available).intersection(historic(cfg)),'history changed after phase freeze')
   fd=await_admission(cfg,grant,summary,authorize=authorize_wait,check=resource_check,acquire=lambda:timing.call('v2_lock_acquire',lock.acquire,cfg),release=os.close,emit=emit_state,stop_requested=stopped,resource_error=classified.SharedResourceConflict)
   timing.call('batch_frozen_identity_hashes',pins,cfg['pins']);timing.call('batch_original_source_hashes',pins,cfg['source_pins'])
   require(timing.call('complete_cache_hash_under_lock',snapshot,cfg['cache_roots'])==previous,'actual full locked cache does not match exact expected inventory')
   host.LIFETIME_LEASE_FD=fd
   size=cfg['batch_sizes'][min(batch_index,len(cfg['batch_sizes'])-1)];nodes=available[:size];batch_index+=1
   batch=root/('batch-%03d'%batch_index);batch.mkdir(exist_ok=False);out=batch/'execution';out.mkdir();private=batch/'private';private.mkdir()
   job={'schema':'GENERIC_SCREENING_JOB_V1','nodes':nodes,'output':str(out),'pins':cfg['source_pins']};save(batch/'JOB.json',job)
   env=dict(cfg['environment'])
   for k in ('TMPDIR','CCACHE_DIR','CCACHE_TEMPDIR','ASCEND_WORK_PATH','ASCEND_CACHE_PATH','ASCEND_PROCESS_LOG_PATH'):
    p=private/k.lower();p.mkdir();env[k]=str(p)
   lease={'schema':'B1_ROUTINE_SHARED_EXISTING_OFD_V1','parent':controller,'deadline':time.monotonic()+cfg['worker_seconds']+60,'lock_path':cfg['kernel_lock']['path'],'metadata':life.lock_metadata(fd)}
   env.update(B1_ROUTINE_LIFETIME_FD=str(fd),B1_ROUTINE_LIFETIME_LEASE=json.dumps(lease))
   from f2b_compiler_lease import bind_current_lease
   bind_current_lease(env,lease,fd,private/'compiler-receipts')
   host.STAGE=out
   def monitor(seen):
    check_running_authorization(grant_path,summary['grant_sha256'])
    if phase_elapsed()>=cfg['device_seconds']or time.time()>=phase_deadline:raise AuthorizationBlocked('Absolute phase wall budget expired during Worker')
    require(guard.counter<cfg['management_queries_max'],'management budget exhausted')
    policy=read(cfg['runtime_jit_contract']['path']);log_paths=[out/'worker.stdout',out/'worker.stderr'];require(sum(p.stat().st_size for p in log_paths if p.exists())<=policy['max_log_bytes'],'runtime native log byte budget exhausted')
    return guard.check(own_identities=seen,prelaunch=False)
   host.shared_check=monitor
   command=[cfg['python'],'-B',str(HERE/'screening_worker.py'),str(config_path),str(batch/'JOB.json')]
   for n in nodes:db.execute('INSERT INTO attempts(node,status,batch,started)VALUES(?,?,?,?)',(n,'SCREENING_RUNNING',str(batch),time.time()))
   db.commit();imports+=1;summary.update(batches=batch_index,Core_imports=imports,current_batch=str(batch),nodes_remaining=available,status='RUNNING',lifecycle_stage='WORKER_RUNNING');save(state,summary)
   with life.controller_signals():process=timing.call('supervised_worker_including_subprocess_startup',host.run_bounded,command,env,out,'worker',cfg['worker_seconds'])
   process['_evidence_output']=str(out);save(out/'PROCESS_TERMINAL.json',process)
   if (process.get('shared_resource_abort')or{}).get('type')=='AuthorizationBlocked':
    decision={'schema':'RUNNING_WORKER_AUTHORIZATION_ABORT_V1','status':'BLOCKED_AUTHORIZATION','formal_pass':False,'product_FAIL':False,'primary_error':process['shared_resource_abort'],'original_process':process,'original_result_present':(out/'result.json').is_file(),'actual_Core_loads':'UNKNOWN_NOT_RECONCILED_AFTER_AUTH_ABORT','fallback':'UNKNOWN','automatic_retry':False,'cache_baseline_accepted':False}
    save(out/'AUTHORIZATION_ABORT.json',decision)
    for n in nodes:db.execute('UPDATE attempts SET status=?,record=?,ended=? WHERE node=?',('SCREENING_BLOCKED_AUTHORIZATION',json.dumps(dict(decision,node_id=n)),time.time(),n))
    db.commit();summary.update(status='BLOCKED_AUTHORIZATION',counts=dict(db.execute('SELECT status,COUNT(*)FROM attempts GROUP BY status').fetchall()),last_cache={'path':str(out/'AUTHORIZATION_ABORT.json'),'sha256':sha(out/'AUTHORIZATION_ABORT.json'),'safe':False},authorization_abort_evidence=str(out/'AUTHORIZATION_ABORT.json'),automatic_retry=False)
    raise AuthorizationBlocked(process['shared_resource_abort']['error'])
   if not(out/'result.json').is_file():
    from missing_result_contract import resource_abort_without_result,resource_attempt_record
    decision=resource_abort_without_result(process,nodes,cfg['uid'])
    if decision is not None:
     # Keep the exact resource abort as primary; no unsupported product/fallback conclusion.
     after=timing.call('resource_abort_complete_cache_after_hash',snapshot,cfg['cache_roots'])
     evidence=out/'RESOURCE_ABORT_POST_CACHE_OBSERVATION.json'
     save(evidence,{'files':list(after.values()),'automatically_resealed':False,'cache_acceptance':'NOT_VALIDATED_WITHOUT_WORKER_RESULT','protected_previous_baseline_retained':cfg['baseline']})
     save(out/'RESOURCE_ABORT_NO_RESULT.json',decision)
     for n in nodes:
      record=resource_attempt_record(n,decision)
      db.execute('UPDATE attempts SET status=?,record=?,ended=? WHERE node=?',(record['status'],json.dumps(record),time.time(),n))
     db.commit();summary.update(status='STOPPED_BLOCKED_RESOURCE',stop_reason=decision['status'],last_worker_pid=process['process']['pid'],actual_Core_loads='UNKNOWN_NO_WORKER_RESULT',counts=dict(db.execute('SELECT status,COUNT(*)FROM attempts GROUP BY status').fetchall()),last_cache={'path':str(evidence),'sha256':sha(evidence),'safe':False},resource_abort_evidence=str(out/'RESOURCE_ABORT_NO_RESULT.json'),nodes_remaining=available[len(nodes):],automatic_retry=False)
     return 3
    require(False,'worker result missing without fully verified clean shared-resource abort; inspect PROCESS_TERMINAL.json')
   raw=read(out/'result.json');natural=process['process_exit_code']==0 and not process['forced_signals']and not process['timed_out']and not process.get('shared_resource_abort')and not process['session_closeout']['forced_groups']and not process['session_closeout']['remaining_live_processes']
   require(raw['worker_pid']==process['process']['pid'],'worker result identity mismatch');require(raw['requested']==nodes and raw.get('collection_contract_validated')is True,'requested selectors/collection contract differs')
   from collection_contract import validate_collection
   validate_collection(nodes,raw['collected'],raw['collection_errors'],raw['collection_skips']);require(len(raw['native_import_events'])==1 and Path(raw['native_import_events'][0]['path']).resolve()==Path(cfg['Core']['path']).resolve(),'actual unique Core import differs')
   after=timing.call('complete_cache_after_hash',snapshot,cfg['cache_roots']);timing.call('post_cache_evidence_write',save,out/'POST_CACHE_OBSERVATION.json',{'files':list(after.values()),'automatically_resealed':False});delta=timing.call('exact_cache_delta_audit',cache_close,cfg,previous,after,raw,process,job);save(out/'CACHE_DELTA.json',delta)
   from fixed_candidate_contract import advance_runtime_usage
   jit_root=Path(read(cfg['runtime_jit_contract']['path'])['jit_directory'])
   added_bytes=sum(row['bytes']for path,row in after.items()if path not in previous and Path(path).parent==jit_root)
   log_bytes=sum((out/name).stat().st_size for name in ('worker.stdout','worker.stderr'))
   summary['runtime_jit_usage']=advance_runtime_usage(summary.get('runtime_jit_usage',{}),groups=len(delta['runtime_jit']['groups']),added_bytes=added_bytes,log_bytes=log_bytes)
   safe=natural and not raw['unsafe']and raw.get('fallback_final')==0
   checkpoint=out/'POST_CACHE_OBSERVATION.json'
   summary['last_cache']={'path':str(checkpoint),'sha256':sha(checkpoint),'safe':safe}
   summary['supervised_worker_seconds_total']=summary.get('supervised_worker_seconds_total',0.)+(raw['worker_exit_observation_wall_ns']-raw['worker_entry_wall_ns'])/1e9
   for n,r in raw['nodes'].items():db.execute('UPDATE attempts SET status=?,record=?,ended=? WHERE node=?',(r['status'],json.dumps(r),time.time(),n))
   db.commit();rows.extend(raw['nodes'].values());available=available[len(nodes):];previous=after
   summary.update(status='RUNNING',lifecycle_stage='BATCH_FINISHED',batches=batch_index,Core_imports=imports,nodes_remaining=available,device_seconds_used=phase_elapsed(),counts=dict(db.execute('SELECT status,COUNT(*)FROM attempts GROUP BY status').fetchall()),last_batch=str(batch),last_worker_pid=raw['worker_pid'],last_worker_seconds=(raw['worker_exit_observation_wall_ns']-raw['worker_entry_wall_ns'])/1e9,last_pytest_seconds=raw.get('pytest_seconds'),cache_delta_path=str(out/'CACHE_DELTA.json'));save(state,summary)
   with timing.span('batch_failure_summary_and_inbox'):deliver_failures(db,cfg,root,'BATCH_%03d'%batch_index)
   if not safe:save(root/'SAFETY_STOP.json',{'reason':'UNSAFE_WORKER','batch':str(batch),'process':process});summary['stop_reason']='UNSAFE_WORKER';break
   os.close(fd);fd=None;host.LIFETIME_LEASE_FD=None
  summary.setdefault('stop_reason','QUEUE_EXHAUSTED'if not available else'FINITE_BUDGET_COMPLETE');summary['status']='QUEUE_EXHAUSTED'if not available else'STOPPED';return 0
 except AuthorizationBlocked as e:
  summary.update(status='BLOCKED_AUTHORIZATION',stop_reason=str(e),automatic_retry=False);return 4
 except PrelaunchStopped as e:
  summary.update(status='STOPPED',stop_reason=e.reason);return 0
 except KeyboardInterrupt as e:
  if not summary.get('lifecycle_stage')=='WORKER_RUNNING':
   summary.update(status='STOPPED',stop_reason='USER_SIGINT_DURING_PRELAUNCH');return 0
  summary.update(status='BLOCKED_REVIEW_REQUIRED',error=repr(e),traceback=traceback.format_exc());save(root/'SAFETY_STOP.json',summary);raise
 except BaseException as e:
  summary.update(status='BLOCKED_REVIEW_REQUIRED',error=repr(e),traceback=traceback.format_exc());save(root/'SAFETY_STOP.json',summary);raise
 finally:
  # run_bounded retains inherited lock until actual owned session termination.
  if fd is not None:os.close(fd)
  summary.update(device_seconds_used=phase_elapsed(),phase_wall_seconds_used=phase_elapsed(),finished=time.time(),controller_fd_closed=True,v2_fd_held_at_finally=fd is not None);save(state,summary)
  with timing.span('terminal_failure_summary_and_inbox'):deliver_failures(db,cfg,root,'TERMINAL')
  db.close();execution_lock.close();save(root/'TIMING.json',timing.report())

def deliver_failures(db,cfg,root,event):
 # A local delivery problem does not retroactively change original test results.
 # Raw queue always persists and a terminal retry is independent of NPU execution.
 write_failures(db,cfg,root)
 try:
  from failure_inbox import publish
  receipt=publish(cfg['a_inbox']['path'],cfg['_config_path'],root/'A_FAILURE_QUEUE.json',cfg['phase_id'],event,cfg['_config_sha256'])
 except Exception as error:
  receipt={'status':'BLOCKED_LOCAL_HANDOFF','error':repr(error),'traceback':traceback.format_exc(),'A_ACK':False,'raw_queue_retained':str(root/'A_FAILURE_QUEUE.json')}
 save(root/('A_INBOX_DELIVERY_'+event+'.json'),receipt)
 return receipt

def first_effective_error(record,bad=None):
 bad=bad or next((r for r in record.get('reports',[])if r.get('outcome')=='failed'),{})
 if bad.get('detail'):return bad['detail']
 for item in record.get('collection_errors',[]):
  if isinstance(item,dict)and item.get('error'):return item['error']
 return record.get('traceback')or record.get('error')or'Unresolved raw attempt; inspect original worker stderr'

def observed_reproduction(batch,node):
 b=Path(batch);proc=b/'execution/worker.process.json';job=b/'JOB.json';raw=read(proc)if proc.exists()else{}
 return {'observed_controller_argv':list(sys.argv),'observed_worker_argv':raw.get('command'),'original_job':str(job),'original_selector':node,'original_job_selectors':read(job).get('nodes')if job.exists()else None,'worker_cannot_run_bare':True,'requires_parent_v2_lease':True,'consumed_grant_must_not_be_reused':True,'repair_revalidation_requires_new_finite_binding':True}

def write_failures(db,cfg,root):
 groups={}
 for node,status,batch,encoded in db.execute('SELECT node,status,batch,record FROM attempts'):
  if status not in ('SCREENING_ASSERTION_FAIL','SCREENING_BLOCKED_UNSAFE','SCREENING_UNKNOWN','SCREENING_BLOCKED_COLLECTION'):continue
  record=json.loads(encoded)if encoded else{};bad=next((x for x in record.get('reports',[])if x['outcome']=='failed'),{})
  detail=first_effective_error(record,bad)
  # First effective line is only a clustering candidate, not a diagnosed root cause.
  key=next((line.strip()for line in detail.splitlines()if line.strip().startswith(('E ','E\t','E:'))),detail.splitlines()[-1]if detail.splitlines()else status)
  groups.setdefault(key,[]).append({'node_id':node,'status':status,'Native_result':'NOT_RUN','Jittor_result':status,'first_error':detail,'evidence':batch,'reproduction':observed_reproduction(batch,node),'candidate':cfg['candidate'],'Core':cfg['Core'],'formal_pass':False})
 save(root/'A_FAILURE_QUEUE.json',{'schema':'SCREENING_FAILURE_CANDIDATES_NOT_DIAGNOSED_V1','groups':[{'root_cause_candidate':k,'affected_node_count':len(v),'nodes':v}for k,v in groups.items()],'automatic_product_bug_claim':False,'formal_ledger_modified':False})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('action',choices=['check','run','resume','status','stop']);ap.add_argument('--grant',type=Path);a=ap.parse_args();cfg=read(a.config);cfg['_config_path']=str(a.config.resolve())
 if a.action=='check':
  if a.grant is not None:validate_authorization(cfg,a.config.resolve(),read(a.grant))
  verify(cfg);print('SCREENING_HOST_CHECK_PASS',len(cfg['nodes']),'EXACT_REQUEST_GRANT_BOUND'if a.grant is not None else'CONFIG_ONLY');return 0
 if a.action=='status':print(json.dumps(read(Path(cfg['output'])/'state.json'),indent=2));return 0
 if a.action=='stop':save(Path(cfg['output'])/'control.json',{'stop':True,'reason':'manual boundary stop','time':time.time()});print('STOP_REQUESTED_AT_BATCH_BOUNDARY');return 0
 require(a.grant is not None,'grant required');return run(cfg,a.config.resolve(),a.grant.resolve(),a.action=='resume')
if __name__=='__main__':raise SystemExit(main())

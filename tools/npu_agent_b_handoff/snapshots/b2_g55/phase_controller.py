"""Finite independent G55 Core+BLAS qualification -> original offline workflow.
No grant generation. No implicit retry. Full entry remains NOT_RUN_AUTO_REVIEW.
"""
import argparse,copy,hashlib,importlib.util,json,os,pathlib,shutil,socket,sys,time,traceback
D=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def load(p,n):
 spec=importlib.util.spec_from_file_location(n,p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
checks=load(D/'packet_checks.py','g55_exact_phase_checks');h=load(D/'host_lifecycle.py','g55_exact_phase_lifecycle')
def save(p,v):pathlib.Path(p).write_text(json.dumps(v,indent=2)+'\n')
def run(grant_path):
 contract=checks.verify();go=read(grant_path);checks.validate_grant(go)
 assert os.getuid()==10028 and socket.gethostname()=='cscg-hw00'and os.readlink('/proc/self/ns/pid')=='pid:[4026531836]'
 assert not(D/'execution').exists(),'one requested phase only, no retries';E=D/'execution';E.mkdir();fd=None;guard=None;cache=None;cfg=None;before=None
 result={'status':'NOT_COMPLETED','started_ns':time.time_ns(),'Core_build_transactions_reserved':0,'official_offline_executions':0,'Support_increment':0};limits=checks.load('PHASE_BUDGET.json');started=time.monotonic();deadline=min(started+limits['total_device_stage_seconds_max'],started+(go['end_wall_ns']-time.time_ns())/1e9)
 try:
  assert shutil.disk_usage(D).free>8*1024**3
  resource=pathlib.Path(contract['resource_helpers']);sys.path.insert(0,str(resource.parent));rs=load(resource,'g55_original_resource_checks')
  assert all(t.get('fd_visibility')=='READABLE'and not t.get('devices')for t in rs.registered_tasks())
  assert not rs.shared_cache_users({'environment':{'JITTOR_HOME':str(D/'private/jittor-home')}})
  fd=load(pathlib.Path(contract['V2_B_binding']),'g55_actual_v2').acquire();shared=load(D/'shared_admission.py','g55_phase_shared');guard=shared.Guard(copy.deepcopy(go['shared_admission']),E/'resource-monitor')
  def safety(own=None,prelaunch=False):
   checks.validate_grant(read(grant_path),require_full_window=False)
   assert time.monotonic()<deadline,'total stage deadline reached';assert guard.counter<limits['management_queries_max'],'finite management query budget exhausted'
   return guard.check(own_identities=own,prelaunch=prelaunch)
  result['admission_first']=safety(prelaunch=True);time.sleep(.5);result['admission_second']=safety(prelaunch=True)
  checks.full_cache_preservation();checks.protected();assert not any((D/'private/jittor-home').iterdir()),'new private cache must start empty'
  parent=h.identity(os.getpid());save(E/'ONCE_INTENT.json',dict(root_go=dict(path=str(grant_path),sha256=sha(grant_path)),controller=parent,manifest_sha256=sha(D/'RUN_MANIFEST.json'),Core_build_attempts=1,process_import_attempts_max=5,deadline=deadline))
  host=load(D/'supervision_shared.py','g55_bounded_phase');host.STAGE=E;host.LIFETIME_LEASE_FD=fd;host.shared_check=lambda own:safety(own,False)
  env=checks.load('ENVIRONMENT.json');physical=go['physical_devices'][0]
  env.update(ASCEND_RT_VISIBLE_DEVICES=str(physical),ASCEND_DEVICE_ID='0',JT_HCCL_LOCAL_RANK='0',JITTOR_VLLM_ACL_PHYSICAL_DEVICES=str(physical),B_ALLOCATED_NPU=str(physical),R67_AUTHORIZED_MANIFEST=sha(D/'RUN_MANIFEST.json'),PYTHONPATH=str(D/'site')+':'+str(D/'env/lib/python3.11/site-packages'))
  def lease(seconds,role,output,command):
   remaining=deadline-time.monotonic();assert remaining>seconds,'insufficient remaining approved time'
   binding=dict(schema='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1',enforce_source_purpose=True,parent=parent,max_seconds=seconds,deadline=min(time.monotonic()+seconds-5,deadline-5),lock_path=str(pathlib.Path('/proc/self/fd',str(fd)).resolve()),metadata=h.lock_metadata(fd))
   return binding,dict(env,F2B_HOST_LEASE_FD=str(fd),F2B_HOST_LEASE=json.dumps(binding),F2B_ALLOWED_PYTHON_ARGV=json.dumps([command]),F2B_HOST_RECEIPT_DIR=str(output),BCAF_PHASE_ROLE=role,R67_WORKER_BUDGET_SECONDS=str(seconds),BCAF_PHASE_OUTPUT=str(output))
  qout=E/'qualification';(qout/'logs').mkdir(parents=True);command=[str(D/'env/bin/python'),'-I','-B',str(D/'core_and_minimal_validation.py'),'--root-go',str(grant_path)];binding,qenv=lease(1500,'qualification',qout,command)
  shell=['/bin/bash','--noprofile','--norc','-c','source "$1"\nshift\nexec "$@"','g55-qualification',contract['sdk']['set_env_path']]+command
  result['Core_build_transactions_reserved']=1;save(E/'PHASE_RESULT.json',result);qproc=host.run_bounded(shell,qenv,qout/'logs','qualification',1500);result['qualification_process']=qproc
  assert qproc['normal_exit']and not qproc['forced_signals']and not qproc['timed_out']and not qproc['session_closeout']['remaining_live_processes'],'qualification failed; no retry'
  q=read(qout/'CORE_VALIDATION_RESULT.json');assert q['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY'and 2<=q['Core_import_attempts']<=3 and q['BLAS_qualification']['status']=='PASS'
  result['qualification_Core_import_attempts']=q['Core_import_attempts'];safety(prelaunch=True);checks.protected();checks.full_cache_preservation()
  assert deadline-time.monotonic()>=780,'remaining original main720+closeout60 budget insufficient'
  cfg=load(D/'main_packet_binding.py','g55_actual_main_bindings').prepare(q,go);M=D/'main-tools';out=M/'execution/main';out.mkdir(parents=True)
  cache=load(M/'cache_audit.py','g55_existing_strict_cache_audit');before=cache.snapshot(cfg);save(out/'CACHE_BEFORE.json',before)
  # Verify the actual qualification-created public BLAS product using the existing strict auditor before accepting PRE-main baseline.
  stem='gen_ops_blas_batched_matmul_blas_matmul';root=pathlib.Path(cfg['core_file']).parent;allowed={str(root/'custom_ops'/(stem+x))for x in('.cc','.h','.cpython-311-aarch64-linux-gnu.so','.cpython-311-aarch64-linux-gnu.so.key','.cpython-311-aarch64-linux-gnu.so.build_stamp.json')}
  for name in(stem,'blas_batched_matmul_op','blas_matmul_op','blas_runtime'):
   allowed.update(str(root/'obj_files'/(name+'.cc.o'+ext))for ext in('','.d','.key'))
  files={p for p in allowed if p in before};assert files,'new BLAS product is missing'
  result['qualification_BLAS_provenance']=cache.auxiliary(cfg,cache.policy_value(cfg),files,allowed,before,qout,qproc)
  command=cfg['main_command'];binding,menv=lease(720,'main',out,command);binding.update(stage_role='support55',g55_task_id=cfg['run_id'],mode='main')
  save(M/'execution/ROOT_ONCE_INTENT.json',dict(controller=parent,deadline=deadline,manifest=dict(path=str(D/'RUN_MANIFEST.json'),sha256=sha(D/'RUN_MANIFEST.json')),task_id=cfg['run_id'],budgets=cfg['independent_budgets']))
  menv.update(cfg['environment']);menv.update(F2B_HOST_LEASE=json.dumps(binding),F2B_HOST_LEASE_FD=str(fd),F2B_ALLOWED_PYTHON_ARGV=json.dumps([command]),F2B_HOST_RECEIPT_DIR=str(out),G55_OUTPUT=str(out),G55_ROOT_MANIFEST=str(D/'RUN_MANIFEST.json'),BCAF_PHASE_ROLE='main')
  result['official_offline_executions']=1;save(E/'PHASE_RESULT.json',result);proc=host.run_bounded(command,menv,out,'main',720);result['main_process']=proc
  after=cache.snapshot(cfg);save(out/'CACHE_AFTER.json',after);result['main_cache_audit']=cache.audit(before,after,'main',proc,config=cfg,directory=out)
  assert proc['normal_exit']and not proc['forced_signals']and not proc['timed_out']and not proc['session_closeout']['remaining_live_processes']
  worker=read(out/'G55_WORKER_RESULT.json');assert worker['status']=='PASS';result['main_worker']=worker
  imports=list(out.glob('CORE_IMPORT_*.json'));assert len(imports)==2 and {read(p)['role']for p in imports}=={'main','registry'}
  result['Core_import_attempts_upper_bound']=q['Core_import_attempts']+2;assert result['Core_import_attempts_upper_bound']<=5
  assert time.monotonic()<deadline;result['status']='WORKFLOW_COMPLETE_PENDING_INDEPENDENT_GROUP_CONTRACT_REVIEW'
 except BaseException as error:
  result.update(status='FAIL_OR_BLOCKED_REVIEW_ORIGINAL_EVIDENCE',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc());raise
 finally:
  errors=[]
  for name,operation in [('prior_Core_protection',checks.protected),('prior_cache_protection',checks.full_cache_preservation)]:
   try:result[name]=operation()
   except BaseException as error:errors.append(dict(check=name,type=type(error).__name__,error=str(error)))
  result['final_audit_errors']=errors
  if errors:result['status']='FAIL_POST_RUN_INTEGRITY_AUDIT'
  if fd is not None:os.close(fd);result['controller_fd_closed']=True
  result['management_queries_actual']=guard.counter if guard else 0;result['finished_ns']=time.time_ns();result['total_elapsed_seconds']=time.monotonic()-started;save(E/'PHASE_RESULT.json',result)
  if errors:raise RuntimeError('Post-run integrity failed; original evidence retained')
 return 0
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-go',type=pathlib.Path,required=True);args=parser.parse_args()
 with h.controller_signals():raise SystemExit(run(args.root_go.resolve()))

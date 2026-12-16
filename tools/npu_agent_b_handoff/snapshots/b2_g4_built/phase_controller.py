"""Finite new 955e bootstrap -> original HTTP60, using existing lifecycle machinery.
No grant embedded; --check-only never acquires lock or calls management/Runtime.
"""
import argparse,copy,hashlib,importlib.util,json,os,pathlib,socket,subprocess,sys,threading,time,traceback
D=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
checks=load(D/'packet_checks.py','http955e_checks');h=load(D/'host_lifecycle.py','http955e_host')
def save(p,v):pathlib.Path(p).write_text(json.dumps(v,indent=2)+'\n')
def check_only():
 c=checks.verify();limits=checks.load('PHASE_BUDGET.json')
 assert limits['Core_process_imports_max']==2+1+2==5 and limits['total_device_stage_seconds_max']==1500+1080
 assert limits['HTTP_worker_seconds_max']==600+5*60+60
 assert not any(x in sys.modules for x in('jittor','torch','vllm','jittor_core','acl'))
 for p in list(D.glob('*.py'))+list((D/'compiler-candidate').glob('*.py'))+list((D/'lease_site').glob('*.py'))+list((D/'http-tools').glob('*.py')):compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
 return dict(status='PASS_SOURCE_BOUND_CONTROLLER_HOST_ONLY',Core_builds=0,Core_imports=0,NPU_calls=0,grant_or_lock_consumed=False,physical_variants=[0,1],limits=limits)

def environment(go):
 env=checks.load('ENVIRONMENT.json');env.update(ASCEND_RT_VISIBLE_DEVICES=str(go['physical_devices'][0]),JITTOR_VLLM_ACL_PHYSICAL_DEVICES=str(go['physical_devices'][0]),B_ALLOCATED_NPU=str(go['physical_devices'][0]),ASCEND_DEVICE_ID='0',PYTHONPATH=str(D/'site')+':'+'/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/lib/python3.11/site-packages',R67_AUTHORIZED_MANIFEST=sha(D/'RUN_MANIFEST.json'),JT_BUILD_NVCC_FLAGS='',JT_HCCL_LOCAL_RANK='0')
 for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH'):
  if k in os.environ:env[k]=os.environ[k]
 return checks.project_proxies(env)

def phase_lease(fd,seconds,deadline,out):
 return dict(schema='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1',enforce_source_purpose=True,parent=h.identity(os.getpid()),max_seconds=seconds,deadline=min(time.monotonic()+seconds-5,deadline-5),lock_path=str(pathlib.Path('/proc/self/fd',str(fd)).resolve()),metadata=h.lock_metadata(fd))

def run(go_path):
 c=checks.verify();go=json.loads(go_path.read_text());checks.validate_grant(go);os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8]);assert socket.gethostname()=='cscg-hw00'and os.getuid()==10028 and os.readlink('/proc/self/ns/pid')=='pid:[4026531836]'
 assert not(D/'execution').exists(),'one phase only, no implicit retry';E=D/'execution';E.mkdir();fd=None;record={'status':'FAIL','started_ns':time.time_ns(),'Core_builds_reserved':0,'actual_qualification_import_attempts':0,'HTTP_executions':0};guard=None
 try:
  resource=pathlib.Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-simt-admission-reused-20261118/executor/tools/npu_simt_packet.py');sys.path.insert(0,str(resource.parent));rs=load(resource,'original_resource_helpers')
  assert all(t.get('fd_visibility')=='READABLE'and not t.get('devices')for t in rs.registered_tasks())
  assert not rs.shared_cache_users({'environment':{'JITTOR_HOME':str(D/'private/jittor-home')}})
  v2=load(pathlib.Path(c['V2_B_binding']),'actual_V2_binding');fd=v2.acquire()
  shared=load(D/'shared_admission.py','phase_shared');policy=copy.deepcopy(go['shared_admission']);assert policy['physical_device']==go['physical_devices'][0]and policy['user_device']==0 and policy['physical_pci']=={0:'0000:C1:00.0',1:'0000:C2:00.0'}[policy['physical_device']]
  assert policy['minimum_free_mib']>=49152 and policy['own_reported_memory_watch_mib']<=24576
  guard=shared.Guard(policy,E/'resource-monitor');limits=checks.load('PHASE_BUDGET.json');http_query_origin=None
  def checked_guard(own=None,prelaunch=False):
   assert guard.counter<limits['management_queries_max'],'Finite total phase management budget exhausted'
   if http_query_origin is not None:assert guard.counter-http_query_origin<limits['HTTP_management_queries_max'],'Finite HTTP management budget exhausted'
   return guard.check(own_identities=own,prelaunch=prelaunch)
  checked_guard(prelaunch=True);time.sleep(.5);checked_guard(prelaunch=True)
  checks.full_cache_preservation();checks.protected()
  assert not any((D/'private/jittor-home').iterdir()),'fresh private Core cache required by this exact plan'
  limits=checks.load('PHASE_BUDGET.json');deadline=min(time.monotonic()+limits['total_device_stage_seconds_max'],time.monotonic()+(go['end_wall_ns']-time.time_ns())/1e9)
  save(E/'ONCE_INTENT.json',dict(root_go=dict(path=str(go_path),sha256=sha(go_path)),controller=h.identity(os.getpid()),manifest_sha256=sha(D/'RUN_MANIFEST.json'),Core_build_attempts=1,process_import_attempts_max=5,deadline=deadline))
  host=load(D/'supervision_shared.py','actual_bounded_phase_host');host.STAGE=E;host.LIFETIME_LEASE_FD=fd;host.shared_check=lambda own:checked_guard(own,prelaunch=False)
  env=environment(go);out=E/'qualification';(out/'logs').mkdir(parents=True)
  command=['/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/bin/python','-I','-B',str(D/'core_and_minimal_validation.py'),'--root-go',str(go_path)]
  binding=phase_lease(fd,1500,deadline,out);env.update(F2B_HOST_LEASE_FD=str(fd),F2B_HOST_LEASE=json.dumps(binding),F2B_ALLOWED_PYTHON_ARGV=json.dumps([command]),F2B_HOST_RECEIPT_DIR=str(out),R67_WORKER_BUDGET_SECONDS='1500',BCAF_PHASE_OUTPUT=str(out),BCAF_PHASE_ROLE='qualification')
  record['Core_builds_reserved']=1;save(E/'PHASE_RESULT.json',record)
  shell=['/bin/bash','--noprofile','--norc','-c','source "$1"\nshift\nexec "$@"','http955e-phase',c['sdk']['set_env_path']]+command
  result=host.run_bounded(shell,env,out/'logs','qualification',1500);record['qualification_process']=result
  assert result['normal_exit']and not result['forced_signals']and not result['timed_out']and not result['session_closeout']['remaining_live_processes'],'qualification failed; no retry'
  q=json.loads((out/'CORE_VALIDATION_RESULT.json').read_text());assert q['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY';record['actual_qualification_import_attempts']=q['Core_import_attempts'];assert 2<=q['Core_import_attempts']<=3
  assert len(list(out.glob('AUXILIARY_IMPORT_ADMISSION.json')))<=1
  checked_guard(prelaunch=True);checks.full_cache_preservation();checks.protected();assert deadline-time.monotonic()>=1080,'remaining approved phase budget insufficient for full HTTP stage'
  packet=load(D/'http_packet_binding.py','qualified_http_packet_builder');hc,root=packet.materialize(q,go['physical_devices'][0],go);apiout=root/'execution';apiout.mkdir()
  save(root/'once-intent.json',dict(manifest_sha256=sha(D/'RUN_MANIFEST.json'),request_sha256=sha(D/'PERMISSION_REQUEST.json'),controller=h.identity(os.getpid())))
  hc['environment']=checks.project_proxies(hc['environment']);save(root/'RUN_CONFIG.json',hc)
  receiver=load(D/'http-tools/received_engine_packet.py','original_HTTP_receiver');http=receiver.load_http_receiver(checks.load('RUN_MANIFEST.json')['files'],hc)
  receiver.require_official_port_free();http.verify_native_contract(hc)
  httpenv=hc['environment'];command=hc['worker_command'];binding=phase_lease(fd,960,deadline,apiout);httpenv.update(F2B_HOST_LEASE_FD=str(fd),F2B_HOST_LEASE=json.dumps(binding),F2B_ALLOWED_PYTHON_ARGV=json.dumps([command]),F2B_HOST_RECEIPT_DIR=str(apiout),BCAF_PHASE_ROLE='http',B2_LIFETIME_LEASE_FD=str(fd),R67_AUTHORIZED_MANIFEST=sha(D/'RUN_MANIFEST.json'))
  # All ordinary output state is captured before the first API Runtime import.
  identity=receiver.verify_worker_identity(hc,root,httpenv);save(apiout/'PRELOCK_EXECUTOR_IDENTITY.json',identity)
  cache=load(D/'phase_cache_audit.py','http_phase_cache');cache.prepare(hc);before=cache.snapshot(hc);save(apiout/'PRIVATE_CACHE_BEFORE.json',before)
  http_query_origin=guard.counter
  record['HTTP_executions']=1;save(E/'PHASE_RESULT.json',record);client={};stop=threading.Event();thread=threading.Thread(target=http.run_client_then_shutdown,args=(hc,apiout,client,stop));thread.start()
  try:process=host.run_bounded(command,httpenv,apiout,'engine',960)
  finally:stop.set();thread.join(timeout=hc['http_client_timeout_seconds']+5);assert not thread.is_alive(),'original HTTP client thread remains'
  record['HTTP_process']=process;record['HTTP_client']=client
  after=cache.snapshot(hc);save(apiout/'PRIVATE_CACHE_AFTER.json',after);record['cache_closeout']=cache.audit(hc,before,after,process,apiout)
  assert process['normal_exit']and not process['forced_signals']and not process['timed_out']and not process['session_closeout']['remaining_live_processes']
  assert client.get('status')!='FAIL_ORIGINAL_HTTP_CLIENT';record['HTTP_contract']=http.validate_complete(hc,apiout,process,client)
  record['registry_and_Core_imports']=receiver.registry_receipts(apiout,hc,require_complete=True);assert record['registry_and_Core_imports']['Core_loads_observed']==2
  api_lease=json.loads((apiout/('lifecycle-api-%s.json'%process['process']['pid'])).read_text());children=list(apiout.glob('lifecycle-engine-*.lease.json'));assert len(children)==1;child=json.loads(children[0].read_text());assert child['api']==api_lease['api']and child['controller']==api_lease['controller']and child['lock_metadata']==api_lease['lock_metadata']and child['child']['ppid']==api_lease['api']['pid']and child['same_open_file_description_via']=='SCM_RIGHTS'
  native=json.loads((apiout/'NATIVE_CORE_RECEIPT.json').read_text());assert native['fallback_final']==0 and native['source_current']and native['core_sha256']==q['core']['sha256']
  record.update(status='PASS_ORIGINAL_HTTP60_DIAGNOSTIC_ONLY_COMPLETE_GROUP_REVIEW_NOT_CLAIMED',counts_as_formal_Support_PASS=False,Core_import_attempts_upper_bound=q['Core_import_attempts']+2)
 except BaseException as error:record.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc());raise
 finally:
  try:record['protected_prior']=checks.protected();record['old_cache']=checks.full_cache_preservation()
  finally:
   if fd is not None:os.close(fd);record['V2_fd_closed']=True
   record['management_queries_actual']=guard.counter if guard else 0;record['finished_ns']=time.time_ns();save(E/'PHASE_RESULT.json',record)
 return 0

def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--check-only',action='store_true');g.add_argument('--execute',action='store_true');p.add_argument('--root-go',type=pathlib.Path);a=p.parse_args()
 if a.check_only:print(json.dumps(check_only()));return
 assert a.root_go is not None
 with h.controller_signals():raise SystemExit(run(a.root_go.resolve()))
if __name__=='__main__':main()

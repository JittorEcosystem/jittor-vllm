"""One real pytest Session; generic SCREENING only, never a formal node PASS."""
import json,os,sys,time,traceback,threading
from pathlib import Path
from screening_common import *
from phase_timing import PhaseTimings
from npu_screen_context import serial_state
def main():
 timing=PhaseTimings();config=read(sys.argv[1]);job=read(sys.argv[2]);out=Path(job['output']);started=time.time_ns()
 require(os.environ.get('JITTOR_NO_BUILD')=='1','Core build forbidden')
 require(not FORBIDDEN.intersection(sys.modules),'runtime preloaded')
 timing.call('worker_source_and_job_identity_hashes',pins,config['pins']);timing.call('worker_job_identity_hashes',pins,job['pins'])
 sys.path.insert(0,config['tools'])
 import routine_shared_runtime as shared
 fd,watch=timing.call('inherited_v2_lease_attach',shared.attach_lease)
 lock=load('screening_exact_v2',config['lock_binding']['path']);lock.verify(fd=fd)
 imports=[]
 def audit(event,args):
  if event=='import'and args and args[0]=='jittor_core'and len(args)>1 and isinstance(args[1],str)and args[1].endswith('.so'):imports.append({'path':args[1]})
 sys.addaudithook(audit)
 result={'schema':'GENERIC_NPU_SCREENING_RESULT_V1','formal_pass':False,'native_paired':False,'worker_pid':os.getpid(),'worker_entry_wall_ns':started,'nodes':{},'reports':[],'collected':[],'collection_errors':[],'collection_skips':[],'unsafe':False,'Core_builds':0,'requested':job['nodes']}
 status=2;jt=None
 try:
  from f2b_spawn_guard import install as install_spawn_guard
  result['f2b_current_lease_spawn_guard']=install_spawn_guard()
  import run_upstream_tests as original
  require(Path(original.SNAPSHOT).resolve()==Path(config['snapshot']).resolve(),'snapshot mismatch')
  timing.call('worker_original_source_metadata_check',original.check)
  os.chdir(config['snapshot'])  # Exact original project before shim/frontend activation.
  from jittor_vllm.runtime import _activate_frontend
  mark=time.monotonic();jt,torch=timing.call('frontend_and_Core_activation',_activate_frontend);result['activation_seconds']=time.monotonic()-mark
  original.verify_backend(torch,'jittor',jt)
  require(Path(jt.core.__file__).resolve()==Path(config['Core']['path']).resolve(),'loaded Core path mismatch')
  require(timing.call('loaded_Core_identity_hash',sha,jt.core.__file__)==config['Core']['sha256'],'loaded Core SHA mismatch')
  import pytest
  def history():return original.npu_sampler_launch_history(jt)
  from sampler_evidence import parse_launch_history
  def sequence(h):
   return max([r['sequence']for r in parse_launch_history(h)]+[0])
  def children():
   p=Path('/proc/self/task')/str(os.getpid())/'children'
   return p.read_text().split()if p.exists()else[]
  class Evidence:
   def pytest_sessionstart(self,session):self.collection_started=time.monotonic_ns()
   @pytest.hookimpl(hookwrapper=True)
   def pytest_runtest_setup(self,item):
    with timing.span('pytest_fixture_setup'):yield
   @pytest.hookimpl(hookwrapper=True)
   def pytest_runtest_call(self,item):
    with timing.span('pytest_original_function_call_including_JIT_and_compute'):yield
   @pytest.hookimpl(hookwrapper=True)
   def pytest_runtest_teardown(self,item,nextitem):
    with timing.span('pytest_fixture_teardown'):yield
   def pytest_collection_finish(self,session):
    timing.interval('pytest_collection',self.collection_started,time.monotonic_ns());result['collected']=[i.nodeid for i in session.items]
    from collection_contract import validate_collection
    validate_collection(job['nodes'],result['collected'],result['collection_errors'],result['collection_skips'])
    result['fixtures']={i.nodeid:list(i.fixturenames)for i in session.items}
   def pytest_collectreport(self,report):
    if report.failed:result['collection_errors'].append({'node':report.nodeid,'error':str(report.longrepr)})
    elif report.skipped:result['collection_skips'].append({'node':report.nodeid,'reason':str(report.longrepr)})
   @pytest.hookimpl(hookwrapper=True)
   def pytest_runtest_makereport(self,item,call):
    outcome=yield
    report=outcome.get_result()
    if call.excinfo is not None:
     from collection_contract import exception_metadata
     report.screening_exception=exception_metadata(call.excinfo.value)
   def pytest_runtest_logreport(self,report):
    result['reports'].append({'node':report.nodeid,'phase':report.when,'outcome':report.outcome,'duration':report.duration,'xfail':getattr(report,'wasxfail',None),'detail':str(report.longrepr)if report.longrepr else None,'exception':getattr(report,'screening_exception',None)})
   @pytest.hookimpl(hookwrapper=True,tryfirst=True)
   def pytest_runtest_protocol(self,item,nextitem):
    node=item.nodeid;begin=time.monotonic();node_result={'status':'SCREENING_UNKNOWN','formal_pass':False,'started':True};result['nodes'][node]=node_result
    try:
     observer_start=time.monotonic_ns();lock.verify(fd=fd);before=serial_state(config,jt,torch);fallback_before=int(jt.core.backend_fallback_count());h0=history();child0=children();threads0={t.ident for t in threading.enumerate()}
     timing.interval('node_observer_before',observer_start,time.monotonic_ns());timing.call('node_progress_evidence_write',save,out/'progress.json',result)
     with jt.runtime.scope(use_cuda=1,backend_fallback='error'):
      yield
      timing.call('node_final_acl_sync',jt.sync_all,True)
     observer_start=time.monotonic_ns();after=serial_state(config,jt,torch);fallback_after=int(jt.core.backend_fallback_count());h1=history();reports=[r for r in result['reports']if r['node']==node]
     errors='\n'.join(r['detail']or''for r in reports).lower()
     serious=any(x in errors for x in ('out of memory','507033','device lost','device fault','backend fallback','aclrt','allocation failed'))
     safe=before==after and fallback_before==fallback_after==0 and children()==child0 and {t.ident for t in threading.enumerate()}==threads0 and not serious
     # A visible ACL history window is generic device evidence only, NOT exact target attribution.
     advanced=sequence(h1)>sequence(h0)
     node_result.update(status=classify(reports,safe,advanced),seconds=time.monotonic()-begin,fallback_before=fallback_before,fallback_after=fallback_after,state_restored=before==after,state_before=before,state_after=after,history_before=h0,history_after=h1,acl_window_advanced=advanced,acl_scope='same pytest protocol includes fixture/setup/cleanup; exact target attribution not claimed',reports=reports,children_before=child0,children_after=children(),threads_before=sorted(x for x in threads0 if x is not None),threads_after=sorted(t.ident for t in threading.enumerate()if t.ident is not None),safe_to_continue=safe,node_scope_policy='lexical runtime.scope restores declared backend flags after original fixture teardown; all other state identities remain strict')
     timing.interval('node_observer_after',observer_start,time.monotonic_ns())
     if not safe:result['unsafe']=True;item.session.shouldstop='SCREENING_SAFETY_STOP'
     print(node_result['status'],node,flush=True)
    except BaseException as e:
     result['unsafe']=True;node_result.update(status='SCREENING_BLOCKED_UNSAFE',error=repr(e),traceback=traceback.format_exc());item.session.shouldstop='SCREENING_SAFETY_STOP';raise
    finally:timing.call('node_progress_evidence_write',save,out/'progress.json',result)
  with jt.runtime.scope(use_cuda=1,backend_fallback='error'):
   from f2b_runtime_gate import require_npu
   timing.call('actual_platform_Core_SDK_mapping_validation',require_npu,config,torch,jt,result)
   require(int(jt.core.backend_fallback_count())==0,'initial fallback')
   # No artificial Tensor probe; mapping/Core + real official-node history only.
   os.chdir(config['snapshot']);mark=time.monotonic()
   args=['-c',str(Path(config['snapshot'])/'pyproject.toml'),'--confcutdir',config['snapshot'],'-p','no:cacheprovider','-q','-s','-o','maxfail=0']+job['nodes']
   result['pytest_arguments']=args;result['pytest_exit']=int(timing.call('pytest_session',pytest.main,args,plugins=[Evidence()]));result['pytest_seconds']=time.monotonic()-mark
   from collection_contract import finalize_collection
   finalize_collection(result)
   timing.call('session_final_acl_sync',jt.sync_all,True);result['fallback_final']=int(jt.core.backend_fallback_count());require(result['fallback_final']==0,'final fallback')
  require(int(jt.core.backend_fallback_count())==0,'post scope fallback')
  require(timing.call('post_Core_identity_hash',sha,config['Core']['path'])==config['Core']['sha256'],'Core changed');timing.call('post_v2_lock_check',lock.verify,fd=fd)
  status=2 if result['unsafe']else 0
 except BaseException as e:result.update(unsafe=True,error=repr(e),traceback=traceback.format_exc());raise
 finally:
  for n in job['nodes']:result['nodes'].setdefault(n,{'status':'SCREENING_NOT_RUN','formal_pass':False})
  result.update(worker_exit_observation_wall_ns=time.time_ns(),native_import_events=imports,actual_loaded_core=getattr(sys.modules.get('jittor_core'),'__file__',None),exit_status=status,build_guard=os.environ.get('JITTOR_NO_BUILD'))
  result['passive_timing']=timing.report();save(out/'result.json',result);watch.close()
 return status
if __name__=='__main__':raise SystemExit(main())

"""One exact f2b official bootstrap then existing private ACL Core validation; original bootstrap arithmetic probe and source/SDK mapping only, no model/Engine."""
from pathlib import Path
import subprocess,argparse,hashlib,importlib.machinery,importlib.metadata,json,os,sys,time,traceback,ctypes,sysconfig
P=Path(__file__).resolve().parent; E=Path(os.environ.get('BCAF_PHASE_OUTPUT',str(P/'execution/qualification'))); F=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-g55-21db-core-offline-request-20261214/env/lib/python3.11/site-packages'); sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=argparse.ArgumentParser();a.add_argument('--check-only',action='store_true');a.add_argument('--root-go',type=Path);args=a.parse_args()
def validate_stage_budget(go):
 budget=json.loads((P/'CORE_BUILD_CONTRACT.json').read_text())['budgets']
 assert go['budgets']==budget,'qualification grant budget differs from formal stage contract'
 assert go['core_build_attempts']==budget['Core_build_attempts'] and go['core_loads_max']==budget['Core_import_attempts_max'] and go['retries']==budget['product_retries'],'qualification grant scalar budgets differ from formal contract'
 return budget

def verify_sources():
 for row in json.loads((P/'prepare/STATIC_SOURCE_INPUTS.json').read_text())['files']:
  f=Path(row['path']);assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],str(f)
 assert not any(x in sys.modules for x in ('jittor','torch','vllm','jittor_core'))
 assert sys.version_info[:2]==(3,11) and sysconfig.get_config_var('SOABI')=='cpython-311-aarch64-linux-gnu'
 ds=[d for d in importlib.metadata.distributions(path=[str(F)]) if d.metadata['Name'].lower().replace('_','-') in ('jittor','jittor-compat')]
 assert (Path(sys.executable).absolute().parent.parent/'lib/python3.11/site-packages').resolve()==F
 if not sys.flags.no_site:assert Path(sysconfig.get_path('purelib')).resolve()==F
 assert sorted((d.metadata['Name'],d.version)for d in ds)==[('jittor','2.0.2'),('jittor-compat','2.0.2')]
 spec=importlib.machinery.PathFinder.find_spec('jittor',[str(F)]);assert Path(spec.origin).resolve()==F/'jittor/__init__.py'
verify_sources()
if args.check_only:
 assert args.root_go is None
 print('PASS_FORMAL_WHEEL_SOURCE_ABI_IDENTITY_ONLY_NO_FRAMEWORK_IMPORT');raise SystemExit(0)
assert args.root_go is not None
req=P/'PERMISSION_REQUEST.json';manifest=P/'RUN_MANIFEST.json';go=json.loads(args.root_go.read_text())
assert go['execution_authorized']is True and go['approved']is True and go['once']is True and go['request_sha256']==sha(req)and go['manifest_sha256']==sha(manifest)and go['framework_commit']=='21dbcb6687ef125004f5419cb7901360cbcc1e18' and go['adapter_commit']=='5df0cd310cef37bb7ca4d811607a878f7a2f72f6'
assert go['user_authorization_sha256']==sha(P/'USER_AUTHORIZATION.json') and go['physical_devices'] in ([0],[1])
validate_stage_budget(go)
assert os.environ['R67_AUTHORIZED_MANIFEST']==sha(manifest)
assert os.environ['JITTOR_NO_BUILD']=='1' and os.environ['JT_BACKEND']=='acl' and os.environ['ASCEND_RT_VISIBLE_DEVICES']==str(go['physical_devices'][0]) and os.environ['ASCEND_DEVICE_ID']=='0' and os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES']==str(go['physical_devices'][0])
assert Path(sysconfig.get_path('purelib')).resolve()==F
sys.path[:0]=[str(P/'site'),str(F)]
# Independent copied old objects may exist; only official source-current qualification can accept them.
import importlib.util as _iu
_spec=_iu.spec_from_file_location('f2b_executor_support',P/'executor_support.py');support=_iu.module_from_spec(_spec);_spec.loader.exec_module(support)
_checks=support.local('packet_checks');_checks.verify()
_lease_module,_actual_lifetime_lease=support.lease(E)
r={'status':'FAIL','phase':'CORE_BUILD','pid':os.getpid(),'uid':os.getuid(),'start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),'started_ns':time.time_ns(),'framework_commit':go['framework_commit'],'Core_build_attempts':1,'Core_loads':0,'official_bootstrap_invocations':0,'Core_import_attempts_budget':3,'Engine':0,'Tensor_tests':0,'Generator_suite':0,'new_signals':0};beg=time.monotonic()
def save():(E/'CORE_VALIDATION_RESULT.json').write_text(json.dumps(r,indent=2)+'\n')
save()
try:
 from jittor_vllm.acl_installation import verify
 r['formal_installation']=verify();save()
 assert not any(x in sys.modules for x in ('jittor','torch','vllm','jittor_core'))
 command=[sys.executable,'-B','-m','jittor_utils.bootstrap']
 r['bootstrap_argv']=command;r['official_bootstrap_invocations']=1;save()
 with (E/'logs/bootstrap.stdout').open('w')as out,(E/'logs/bootstrap.stderr').open('w')as err:
  bootstrap=subprocess.run(command,env=dict(os.environ),stdout=out,stderr=err,timeout=max(1,float(os.environ['R67_WORKER_BUDGET_SECONDS'])-(time.monotonic()-beg)-20))
 stdout=(E/'logs/bootstrap.stdout').read_text();stderr=(E/'logs/bootstrap.stderr').read_text()
 markers=stderr.count('jit_utils was rebuilt; rerunning')
 admissions=sorted(E.glob('bootstrap-probe-admission-*.json'))
 child_attempts=len(admissions)
 assert 1<=child_attempts<=2 and child_attempts==1+markers
 r['bootstrap']=dict(returncode=bootstrap.returncode,rerun_markers=markers,child_process_attempts=child_attempts,count_basis='Exact pinned official bootstrap for-range2 and rerun-marker stderr; no modified bootstrap',stdout_sha256=sha(E/'logs/bootstrap.stdout'),stderr_sha256=sha(E/'logs/bootstrap.stderr'))
 r['Core_import_attempts']=child_attempts;r['Core_loads']=None;save()
 assert bootstrap.returncode==0,'Official bootstrap failed; no retry'
 assert markers<=1 and 'has_cuda:   1'in stdout and 'bootstrapped in 'in stdout, 'Original ACL bootstrap receipt missing'
 if (E/'AUXILIARY_IMPORT_ADMISSION.json').exists():
  auxiliary=json.loads((E/'AUXILIARY_IMPORT_PROCESS_EXIT.json').read_text())
  auxiliary_completion=json.loads((E/'AUXILIARY_IMPORT_COMPLETION.json').read_text())
  assert auxiliary['returncode']==0 and auxiliary['natural_exit']and auxiliary_completion['jit_utils_core_import_observed']and auxiliary_completion['Framework_jittor_core_imports']==0
  r['auxiliary_jit_utils_core_only']=dict(process=auxiliary,completion=auxiliary_completion,imports_max=1,excluded_from_Framework_ACL_jittor_core_budget=True)
 else:
  assert not(E/'AUXILIARY_IMPORT_PROCESS_EXIT.json').exists()and not(E/'AUXILIARY_IMPORT_COMPLETION.json').exists()
  r['auxiliary_jit_utils_core_only']={'separate_imports':0,'cached_component_reuse_not_a_Core_qualification_claim':True}
 os.environ['JITTOR_NO_BUILD']='1'
 with(E/'qualification-import-admission.json').open('x')as admission:json.dump(dict(pid=os.getpid(),kind='actual_first_Framework_import_attempt',wall_ns=time.time_ns()),admission)
 import jittor as jt
 r['validation_Core_loads']=1;r['Core_import_attempts']=child_attempts+1
 r['Core_loads_known_minimum']=2;r['Core_loads_upper_bound']=child_attempts+1
 r['Core_loads_exact']='NOT_CLAIMED; bootstrap does not emit a per-child dlopen counter; actual successful probe plus this validation establish at least2'
 assert r['Core_import_attempts']<=3 and r['Core_import_attempts']<=3

 assert 'torch'not in sys.modules,'Core validation must not import NativeTorch or compat Torch at all'
 r['Torch_imported']=False
 assert Path(jt.__file__).resolve()==F/'jittor/__init__.py'
 assert jt.compiler.has_acl and jt.compiler.build_config.backend=='acl'
 capability=jt.capability.accelerator('acl');r['ACL_capability']={'enabled':capability.enabled,'evidence':dict(capability.evidence)};assert capability.enabled and capability.evidence.get('build_backend')=='acl'
 current=jt.compiler.core_build_is_current();r['source_current_return_type']=type(current).__name__;save();assert isinstance(current,dict) and current,'Frozen compiler success contract returns verified stamp dictionary'
 core=Path(jt.core.__file__).resolve();assert core.is_relative_to(Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-g55-21db-core-offline-request-20261214/private/jittor-home'))
 stamp=core.with_name(core.name+'.build_stamp.json');assert stamp.is_file()
 actual=json.loads(stamp.read_text());assert actual==current and actual['sources']==jt.compiler.core_source_signature() and actual['ingredients']==jt.compiler.core_build_ingredients()
 assert jt.compiler.build_config.cc_path==str(P/'compiler-candidate/lease-g++'),'stamp must reflect actual new compiler path'
 assert str(core).endswith(sysconfig.get_config_var('EXT_SUFFIX'))
 r['compiler_runtime_lock_file']=str(Path(sys.modules['jittor_utils'].cache_path)/'jittor.lock')
 r['core']={'path':str(core),'sha256':sha(core),'stamp_path':str(stamp),'stamp_sha256':sha(stamp),'source_current':True,'source_file':jt.__file__,'source_commit':go['framework_commit'],'var_header_sha256':sha(F/'jittor/src/core/var.h'),'build_ingredients':actual['ingredients'],'source_signature_count':len(actual['sources'])};r['Core_build_elapsed_seconds']=time.monotonic()-beg;save()
 jt.flags.use_cuda=1;jt.flags.device_id=0
 acl=ctypes.CDLL('libascendcl.so')
 def query(name,value=None):
  api=getattr(acl,name);api.restype=ctypes.c_int;api.argtypes=([ctypes.c_int]if value is not None else[])+[ctypes.POINTER(ctypes.c_int)];out=ctypes.c_int(-1);code=api(*(([value]if value is not None else[])+[ctypes.byref(out)]));r.setdefault('sdk_queries',[]).append({'api':name,'input':value,'code':code,'output':out.value});save();assert code==0;return out.value
 import importlib.util as _device_iu
 _device_spec=_device_iu.spec_from_file_location('g55_accepted_sdk_mapping',P/'main-tools/g55_device.py');_device=_device_iu.module_from_spec(_device_spec);_device_spec.loader.exec_module(_device)
 r['actual_sdk_mapping']=_device.collect_mapping(query,go['physical_devices'][0])
 r['fallback_final']=int(jt.core.backend_fallback_count());assert r['fallback_final']==0
 # One public BLAS preparation in this same already-qualified validator process.
 import runpy as _blas_runpy
 _helper=Path(json.loads((P/'BLAS_BINDING.json').read_text())['helper']['path'])
 _helper_pin=json.loads((P/'BLAS_BINDING.json').read_text())['helper'];assert sha(_helper)==_helper_pin['sha256']
 _blas_calls=[];_compile_owner=str(F/'jittor/build/compilation.py');_prior_profile=sys.getprofile()
 def _observe_blas(frame,event,arg):
  if _prior_profile is not None:_prior_profile(frame,event,arg)
  if event=='call'and frame.f_code.co_filename==_compile_owner and frame.f_code.co_name=='compile_custom_ops':
   fields=frame.f_locals;_blas_calls.append({'filenames':list(fields['filenames']),'backend':fields['backend'],'return_module':fields['return_module'],'source':_compile_owner,'source_sha256':sha(_compile_owner)})
 _argv_before=sys.argv[:];sys.argv=[str(_helper),'--mode','prepare','--out',str(E/'blas-value')]
 sys.setprofile(_observe_blas)
 try:
  try:_blas_runpy.run_path(str(_helper),run_name='__main__')
  except SystemExit as error:assert error.code in(0,None),'Original public BLAS prepare failed'
 finally:sys.setprofile(_prior_profile);sys.argv=_argv_before
 _blas=json.loads((E/'blas-value/RESULT.json').read_text());assert _blas['status']=='PASS'and _blas['Core_and_stamp_unchanged']and _blas['NO_BUILD_restored']
 assert _blas['Core']==str(core)and _blas['Core_sha256']==sha(core)and _blas['stamp_sha256']==sha(stamp)
 assert len(_blas_calls)==1 and _blas_calls[0]['backend']=='cpu'and _blas_calls[0]['return_module']is True
 r['BLAS_qualification']={'status':'PASS','actual_public_BLAS_compile_call':_blas_calls,'actual_BLAS_artifact':{'path':_blas['library'],'sha256':_blas['library_sha256']},'original_helper_receipt':_blas,'Core_imports_added':0,'separate_processes':0,'product_builds_max':1,'product_imports_max':1};save()
 assert os.environ['JITTOR_NO_BUILD']=='1'and int(jt.core.backend_fallback_count())==0
 assert time.monotonic()-beg<=float(os.environ['R67_WORKER_BUDGET_SECONDS'])
 r.update(status='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY',phase='COMPLETE',physical_NPU=go['physical_devices'][0],user_ordinal=0,Tensor_calculation='Original bootstrap ones3_times2_sum_item_probe_only' ,Support_change=0)
except BaseException as error:
 r.update(status='FAIL_FIRST_ERROR',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc());raise
finally:
 if 'jt'in globals():r['fallback_finally']=int(jt.core.backend_fallback_count())
 r['finished_ns']=time.time_ns();r['worker_elapsed_seconds']=time.monotonic()-beg;save()

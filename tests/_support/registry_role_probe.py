from pathlib import Path
import os,sys,json,subprocess,tempfile,multiprocessing,traceback
s=Path(os.environ['JITTOR_REGISTRY_PROBE_OUTPUT']).resolve(strict=True)

def inspect_actual_registry():
 import multiprocessing,sys,os
 from jittor_vllm import acl_async,worker
 actual=acl_async.registry_inspection()
 assert actual and worker._STATE is None and worker._SCOPE is None
 try:worker.bootstrap()
 except Exception as e:
  assert 'must activate the original Jittor shim'in str(e),(type(e).__name__,str(e))
  owner_refusal=str(e)
 else:raise AssertionError('An unactivated frontend must not be admitted')
 return dict(registry=actual,pid=os.getpid(),ppid=os.getppid(),method=multiprocessing.get_start_method(allow_none=True),orig_argv=sys.orig_argv,Core_loaded='jittor'in sys.modules,EngineCore_state=worker._STATE,unowned_frontend_refusal=owner_refusal)

def spawn_probe(pipe):
 from jittor_vllm import acl_async
 try:
  role=acl_async.registry_inspection();session,parent=acl_async.validate_identity()
  pipe.send(dict(registry=role,pid=os.getpid(),method=multiprocessing.get_start_method(),parent=parent['pid']))
 finally:pipe.close()

def main():
 os.environ.update(HOME=str(s/'role-home'),JITTOR_HOME=str(s/'role-no-core'),VLLM_PLUGINS='',JT_BACKEND='acl',JITTOR_VLLM_PLATFORM='acl',JITTOR_VLLM_ACL_HTTP='1',JITTOR_VLLM_ACL_POOLING_ENGINE='0',JITTOR_VLLM_ACL_BASIC_ENGINE='1',JITTOR_VLLM_ACL_GREEDY_ENGINE='1',JITTOR_VLLM_ACL_TENSORIZER='0',JITTOR_VLLM_ACL_PRIVATE_GENERATOR='0',VLLM_USE_V2_MODEL_RUNNER='0',VLLM_ENABLE_V1_MULTIPROCESSING='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',JITTOR_VLLM_EXPERIMENTAL_ENGINE='1',JITTOR_VLLM_ACL_PHYSICAL_DEVICES='3',ASCEND_RT_VISIBLE_DEVICES='3',JITTOR_NO_BUILD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 (s/'role-home').mkdir(exist_ok=True);(s/'role-no-core').mkdir(exist_ok=True)
 from jittor_vllm import acl_async
 for key in (acl_async.SESSION,acl_async.PARENT,acl_async.PARENT_TICKS):os.environ.pop(key,None)
 acl_async.prepare_identity()
 from vllm.model_executor.models.registry import _run_in_subprocess
 import cloudpickle
 records=[]
 actual=_run_in_subprocess(inspect_actual_registry)
 assert actual['registry']and not actual['Core_loaded']and actual['EngineCore_state']is None and actual['ppid']==os.getpid()
 records.append(dict(case='genuine_original_exec_registry',result=actual))
 original_ticks=os.environ[acl_async.PARENT_TICKS];os.environ[acl_async.PARENT_TICKS]='0'
 try:
  try:_run_in_subprocess(inspect_actual_registry)
  except RuntimeError as e:assert 'parent was replaced'in str(e);records.append(dict(case='stale_parent_rejected',error='authenticated parent start_ticks mismatch'))
  else:raise AssertionError('Stale parent must fail')
 finally:os.environ[acl_async.PARENT_TICKS]=original_ticks
 with tempfile.TemporaryDirectory(dir=s)as tmp:
  payload=cloudpickle.dumps((inspect_actual_registry,str(Path(tmp)/'output')))
  code="import runpy;runpy.run_module('vllm.model_executor.models.registry',run_name='__main__',alter_sys=True)"
  rejected=subprocess.run([sys.executable,'-c',code],input=payload,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
  assert rejected.returncode!=0 and b'not the original exec command'in rejected.stderr
  (s/'wrong-command.stderr').write_bytes(rejected.stderr);records.append(dict(case='runpy_c_spoof_rejected',exitcode=rejected.returncode))
 code="from jittor_vllm import acl_async;assert not acl_async.registry_inspection();acl_async.validate_identity()"
 rejected=subprocess.run([sys.executable,'-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
 assert rejected.returncode!=0 and b'fresh spawn child'in rejected.stderr
 (s/'ordinary-exec.stderr').write_bytes(rejected.stderr);records.append(dict(case='ordinary_nonspawn_child_still_rejected',exitcode=rejected.returncode))
 ctx=multiprocessing.get_context('spawn');rx,tx=ctx.Pipe();p=ctx.Process(target=spawn_probe,args=(tx,));p.start();tx.close()
 try:
  assert rx.poll(20);result=rx.recv();p.join(10)
  assert p.exitcode==0 and result['registry']is False and result['method']=='spawn'and result['parent']==os.getpid()
 finally:
  rx.close()
  if p.is_alive():p.terminate();p.join();raise AssertionError('Own Host probe failed to exit')
 records.append(dict(case='actual_EngineCore_spawn_identity_retained',result=result,exitcode=p.exitcode))
 assert not any(x in sys.modules for x in('jittor','jittor_core','acl'))
 r=dict(status='ACTUAL_ORIGINAL_REGISTRY_AND_SPAWN_ROLE_CONTRACT_PASS',records=records,Core_loaded=False,NPU=0,frontend_positive_scope='registry role only; native Torch is deliberately refused by bootstrap',full_EngineCore_runtime='NOT_RUN')
 (s/'ACTUAL_REGISTRY_ROLE.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

if __name__=='__main__':main()

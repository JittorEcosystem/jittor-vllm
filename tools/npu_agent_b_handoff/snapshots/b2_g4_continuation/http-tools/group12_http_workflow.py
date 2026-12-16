"""Original Score API workflow on inherited exact HTTP lifecycle and Core guards."""
import importlib.util,json,os,signal,socket,subprocess,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
def load(name):
 s=importlib.util.spec_from_file_location('s12_'+name,P/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=load('support68_http_workflow');contract=load('group12_score_contract')
def verify_native_contract(c):return contract.contract(c)
def run_client_then_shutdown(c,out,record,stop):
 api=None
 try:
  verify_native_contract(c);deadline=time.monotonic()+c['http_startup_timeout_seconds'];path=Path(c['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
  while not path.exists():
   if stop.is_set():raise RuntimeError('API stopped before original source evidence')
   if time.monotonic()>=deadline:raise TimeoutError('API source evidence timeout')
   time.sleep(.5)
  evidence=base.read(path);api,child=base.service_identity(evidence,c)
  while True:
   try:
    with socket.create_connection(('127.0.0.1',8000),timeout=1):break
   except OSError:
    if time.monotonic()>=deadline:raise TimeoutError('API not ready')
    assert base.process(api['pid'])==api;time.sleep(.5)
  command=[c['worker_command'][0],'-I','-B',str(P/'run_original_group12_score.py'),'--config',c['worker_command'][-1]]
  env=dict(c['environment']);elapsed=time.clock_gettime(time.CLOCK_BOOTTIME)-api['start_ticks']/os.sysconf('SC_CLK_TCK');budget=min(c['http_client_timeout_seconds'],c['worker_timeout_seconds']-elapsed-120);assert budget>0
  with(out/'original-client.stdout').open('x')as so,(out/'original-client.stderr').open('x')as se:r=subprocess.run(command,env=env,cwd=out,stdout=so,stderr=se,timeout=budget)
  record.update(client_command=command,client_exit_code=r.returncode,applied_client_timeout_seconds=budget,service_evidence=evidence,initial_api=api,initial_engine=child);assert r.returncode==0,'Original score API client failed'
  receipt=base.read(out/'ORIGINAL_SCORE_API_CLIENT_RECEIPT.json');assert receipt['status']=='PASS_UNCHANGED_ORIGINAL_SCORE_API_CLIENT';record['score_validation']=contract.validate(receipt['rows'],c['expected_response_model'])
  assert base.process(api['pid'])==api and base.process(child['pid'])==child
  base.dump(out/'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json',record);os.kill(api['pid'],signal.SIGINT)
  record.update(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED',intentional_shutdown_signal='SIGINT_EXACT_OWN_API_AFTER_ORIGINAL_THREE_SCORE_POSTS')
 except BaseException as e:
  record.update(status='FAIL_ORIGINAL_HTTP_CLIENT',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());base.cleanup_failed_client(c,out,record,api)
 finally:base.dump(out/'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json',record)
def validate_complete(c,out,process,record):
 base.require_completed_client(record)
 assert record.get('score_validation',{}).get('status')=='PASS_ORIGINAL_THREE_HTTP200_FIVE_ORDERED_FINITE_SCORES','required actual 3POST/5pair proof'
 result=base.validate_complete(c,out,process,record);result.update(status='ORIGINAL_SUPPORT12_SCORE_API_COMPLETE',score_validation=record['score_validation'],complete_group_PASS=False);return result

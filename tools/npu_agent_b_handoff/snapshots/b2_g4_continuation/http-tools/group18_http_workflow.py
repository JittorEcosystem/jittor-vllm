"""Two exact original /generate clients with inherited ordinary lifecycle."""
import importlib.util,json,os,signal,socket,subprocess,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
def load(name):
 s=importlib.util.spec_from_file_location('s18_'+name,P/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=load('support68_http_workflow');contract=load('group18_contract')
def verify_native_contract(c):return contract.contract(c)
def run_client_then_shutdown(c,out,record,stop):
 api=None
 try:
  verify_native_contract(c);deadline=time.monotonic()+c['http_startup_timeout_seconds'];path=Path(c['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
  while not path.exists():
   if stop.is_set():raise RuntimeError('API stopped before original source evidence')
   if time.monotonic()>=deadline:raise TimeoutError('API source evidence timeout')
   time.sleep(.5)
  evidence=base.read(path);assert evidence['workflow']=='original_api_server' and evidence['server_sha256']==c['official_entry_sha256'];api,child=base.service_identity(evidence,c)
  while True:
   try:
    with socket.create_connection(('127.0.0.1',8000),timeout=1):break
   except OSError:
    if time.monotonic()>=deadline:raise TimeoutError('API not ready')
    assert base.process(api['pid'])==api;time.sleep(.5)
  rows=[];commands=[]
  for mode in ('nonstream','stream'):
   command=[c['worker_command'][0],'-I','-B',str(P/'run_original_group18.py'),'--config',c['worker_command'][-1],'--mode',mode]
   elapsed=time.clock_gettime(time.CLOCK_BOOTTIME)-api['start_ticks']/os.sysconf('SC_CLK_TCK');budget=min(c['http_client_timeout_seconds'],c['worker_timeout_seconds']-elapsed-c['http_shutdown_reserve_seconds']);assert budget>0
   with(out/('original-client-'+mode+'.stdout')).open('x')as so,(out/('original-client-'+mode+'.stderr')).open('x')as se:r=subprocess.run(command,env=c['environment'],cwd=out,stdout=so,stderr=se,timeout=budget)
   commands.append(dict(argv=command,exit_code=r.returncode,timeout=budget));assert r.returncode==0,'Original '+mode+' client failed';rows.append(base.read(out/('ORIGINAL_CLIENT_'+mode+'.json')))
  record.update(client_commands=commands,client_exit_code=0,service_evidence=evidence,initial_api=api,initial_engine=child,original_client_rows=rows,validation=contract.validate(rows))
  assert base.process(api['pid'])==api and base.process(child['pid'])==child
  base.dump(out/'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json',record);os.kill(api['pid'],signal.SIGINT)
  record.update(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED',intentional_shutdown_signal='SIGINT_EXACT_OWN_API_AFTER_TWO_ORIGINAL_CLIENTS')
 except BaseException as e:
  record.update(status='FAIL_ORIGINAL_HTTP_CLIENT',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());base.cleanup_failed_client(c,out,record,api)
 finally:base.dump(out/'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json',record)
def validate_complete(c,out,process,record):
 base.require_completed_client(record)
 assert record['validation']['status']=='PASS_ORIGINAL_NONSTREAM_AND_STREAM_HTTP200_SEMANTICS'
 producer=base.read(out/'ORIGINAL_SERVER_PRODUCER_OUTPUTS.json');producer_validation=contract.validate_producer(producer,record['original_client_rows'])
 result=base.validate_complete(c,out,process,record);result.update(status='ORIGINAL_SUPPORT18_TWO_CLIENT_COMPLETE',producer=producer,producer_validation=producer_validation,actual_generated_tokens=producer_validation['actual_generated_tokens'],additional_token_computation=0,complete_group_PASS=False);return result

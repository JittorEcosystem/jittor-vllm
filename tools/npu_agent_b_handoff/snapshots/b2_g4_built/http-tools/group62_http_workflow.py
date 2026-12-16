"""Reuse the source-bound HTTP lifecycle; require the true OTLP beam workflow."""
import hashlib,importlib.util,json,os,signal,socket,subprocess,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
def load(n):
 p=HERE/(n+'.py');s=importlib.util.spec_from_file_location('s62_'+n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=load('support68_http_workflow');collector=load('group62_collector');trace=load('group62_trace_contract')
def verify_native_contract(c):
 assert c['support62_original_otlp']is True and c['workflow_kind']=='http'
 assert c['original_http_requests_max']==1 and c['requests_retries']==0
 assert c['Core_builds']==0 and c['Core_loads_max']==2 and c['generated_tokens_max']==28
 assert c['generation_budget_scope']=='Source-bound beam internal single-token requests<=28; final returned usage<=30; warmup has separate frozen original contract; no task-global token meter claimed'
 assert (c['worker_timeout_seconds'],c['controller_timeout_seconds'],c['device_phase_timeout_seconds'])==(9120,9240,9360)
 assert (c['http_startup_timeout_seconds'],c['http_client_timeout_seconds'],c['http_shutdown_reserve_seconds'])==(600,8400,90)
 assert c['public_argv']==['serve']+c['official_argv']
 protocol=c['support62_server_protocol'];assert protocol in ('grpc','http/protobuf')
 endpoint={'grpc':'grpc://127.0.0.1:4317','http/protobuf':'http://127.0.0.1:4318/v1/traces'}[protocol]
 assert c['support62_client_protocol']=='grpc' and c['support62_client_endpoint']=='http://127.0.0.1:4317'
 for flag,value in [('--served-model-name','facebook/opt-125m'),('--otlp-traces-endpoint',endpoint),('--kv-cache-memory-bytes','1073741824')]:assert c['official_argv'][c['official_argv'].index(flag)+1]==value
 assert '--chat-template'not in c['official_argv']
 assert c['environment']['OTEL_SERVICE_NAME']=='vllm-server'and c['environment']['OTEL_EXPORTER_OTLP_TRACES_PROTOCOL']==protocol and c['environment']['OTEL_EXPORTER_OTLP_TRACES_INSECURE']=='true'
 for r in c['support62_contract_sources']:assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
 load('run_original_group62').contract(c);collector.verify(c)
 if c.get('support62_fastapi_cli'):load('group62_fastapi_contract').verify(c)
 return dict(status='PASS_SUPPORT62_EXACT_ORIGINAL_DUAL_PROTOCOL_BEAM_AND_REAL_COLLECTOR_CONTRACT',Core_loads=0,NPU_calls=0)
def start_collector(c,out):return collector.start(c,out)
def stop_collector(c,out,handle):return collector.stop(c,out,handle)
def run_client_then_shutdown(c,out,record,stop):
 api=None
 try:
  verify_native_contract(c);deadline=time.monotonic()+600;path=Path(c['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
  while not path.exists():
   if stop.is_set():raise RuntimeError('API stopped before real source evidence')
   if time.monotonic()>=deadline:raise TimeoutError('API source evidence timeout')
   time.sleep(.5)
  evidence=base.read(path);api,child=base.service_identity(evidence,c)
  while True:
   try:
    with socket.create_connection(('127.0.0.1',8000),timeout=1):break
   except OSError:
    if time.monotonic()>=deadline:raise TimeoutError('API not ready')
    assert base.process(api['pid'])==api;time.sleep(.5)
  collector.require_live(out)
  env=dict(c['environment']);env.update(OTEL_SERVICE_NAME='client-service',OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=c['support62_client_protocol'],OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=c['support62_client_endpoint'],OTEL_EXPORTER_OTLP_ENDPOINT=c['support62_client_endpoint'])
  command=[c['worker_command'][0],'-I','-B',str(HERE/'run_original_group62.py'),'--config',c['worker_command'][-1]]
  elapsed=time.clock_gettime(time.CLOCK_BOOTTIME)-api['start_ticks']/os.sysconf('SC_CLK_TCK');budget=min(8400,9120-elapsed-180);assert budget>0
  with(out/'original-client.stdout').open('x')as so,(out/'original-client.stderr').open('x')as se:r=subprocess.run(command,env=env,cwd=out,stdout=so,stderr=se,timeout=budget)
  record.update(client_command=command,client_exit_code=r.returncode,applied_client_timeout_seconds=budget,service_evidence=evidence,initial_api=api,initial_engine=child);assert r.returncode==0,'Original OTLP client failed'
  receipt=base.read(out/'ORIGINAL_DUMMY_CLIENT_RECEIPT.json');deadline=time.monotonic()+60;last=None
  for attempt in range(13):
   try:
    collector.require_live(out)
    body=collector.local_json(c['collector_query_url']+'/api/traces/'+receipt['trace_id']);proof=trace.validate(body,receipt,c)
    base.dump(out/'REAL_JAEGER_TRACE.json',body);base.dump(out/'REAL_JAEGER_TRACE_VALIDATION.json',proof);record['real_trace']=proof;break
   except (OSError,ValueError,KeyError,AssertionError)as e:
    last=str(e)
    if attempt==12 or time.monotonic()>=deadline:raise AssertionError('Real correlated client/server OTLP trace missing: '+last)
    time.sleep(5)
  assert base.process(api['pid'])==api and base.process(child['pid'])==child
  base.dump(out/'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json',record);os.kill(api['pid'],signal.SIGINT)
  record.update(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED',intentional_shutdown_signal='SIGINT_EXACT_OWN_API_AFTER_ORIGINAL_OTLP_BEAM_AND_JAEGER_PROOF')
 except BaseException as e:
  record.update(status='FAIL_ORIGINAL_HTTP_CLIENT',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());base.cleanup_failed_client(c,out,record,api)
 finally:base.dump(out/'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json',record)
def validate_complete(c,out,process,record):
 base.require_completed_client(record)
 assert record.get('status')=='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED', 'Original client/trace workflow incomplete: '+json.dumps({k:record.get(k)for k in ('status','error_type','error','client_exit_code')},sort_keys=True)
 assert isinstance(record.get('real_trace'),dict), 'Required correlated real trace proof missing'
 assert record['real_trace'].get('status')=='PASS_REAL_JAEGER_ORIGINAL_CLIENT_AND_SERVER_BEAM_TRACE', 'Required correlated real trace status not PASS'
 result=base.validate_complete(c,out,process,record);result.update(status='ORIGINAL_SUPPORT62_HTTP_BEAM_REAL_CORRELATED_OTLP_COMPLETE',historical_results_used_for_current_PASS=False);return result

"""Original Group3 clients over one genuine source-bound service; Host receiver."""
import ast,hashlib,importlib.util,json,math,os,signal,socket,subprocess,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(name):
 p=HERE/(name+'.py');s=importlib.util.spec_from_file_location('group3_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=load('support68_http_workflow')

def verify_native_contract(c):
 assert c['support3_original_clients']is True and c['workflow_kind']=='http'
 assert [(x['kind'],x['stream'])for x in c['group3_cases']]==[('completion',False),('completion',True),('chat',False),('chat',True)]
 runner=load('run_original_group3')
 for case in c['group3_cases']:runner.contract(c,case)
 for row in c['group3_contract_sources']:
  p=Path(row['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
 assert c['public_argv']==['serve']+c['official_argv']
 assert '--chat-template'in c['official_argv']and c['official_argv'][c['official_argv'].index('--chat-template')+1]==c['group3_chat_template']
 assert (c['management_queries_max'],c['management_query_interval_seconds'])==(1880,5)
 assert c['Core_builds']==0 and c['Core_loads_max']==2 and c['generated_tokens_max']==216
 assert (c['worker_timeout_seconds'],c['controller_timeout_seconds'],c['device_phase_timeout_seconds'])==(9120,9240,9360)
 assert (c['http_client_timeout_seconds'],c['http_shutdown_reserve_seconds'],c['http_startup_timeout_seconds'])==(8400,90,600)
 return {'status':'PASS_GROUP3_CLOSED_SOURCE_AND_ORIGINAL_REQUEST_CONTRACT','Core_loads':0,'device_calls':0}

ALLOWED={'Completion','CompletionChoice','Logprobs','CompletionUsage','PromptTokensDetails','CompletionTokensDetails','ChatCompletion','ChatCompletionChunk','Choice','ChoiceDelta','ChatCompletionMessage','ChoiceLogprobs'}
def decode(n):
 if isinstance(n,ast.Constant)and type(n.value)in(str,int,float,bool,type(None)):return n.value
 if isinstance(n,(ast.List,ast.Tuple)):return [decode(x)for x in n.elts]
 if isinstance(n,ast.Dict):return {decode(k):decode(v)for k,v in zip(n.keys,n.values)}
 if isinstance(n,ast.UnaryOp)and isinstance(n.op,ast.USub):
  v=decode(n.operand);assert type(v)in(int,float);return -v
 if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id in ALLOWED and not n.args:
  names=[x.arg for x in n.keywords];assert None not in names and len(names)==len(set(names));return dict(__type__=n.func.id,**{x.arg:decode(x.value)for x in n.keywords})
 raise AssertionError('Unrecognized original SDK repr')
def receive(text,case,model):
 kind=case['kind'];prefix='ChatCompletionChunk('if kind=='chat'and case['stream']else'ChatCompletion('if kind=='chat'else'Completion('
 rows=[decode(ast.parse(line,mode='eval').body)for line in text.splitlines()if line.startswith(prefix)];assert rows,'Missing original response'
 assert all(r['model']==model and isinstance(r['id'],str)and r['id']for r in rows)
 assert len({r['id']for r in rows})==1,'Multiple original requests hidden in output'
 expected={0}if kind=='chat'else{0,1};content={i:''for i in expected};finish={};token_counts={i:0 for i in expected}
 assert case['stream']or len(rows)==1
 for r in rows:
  assert r['object']==('chat.completion.chunk'if kind=='chat'and case['stream']else'chat.completion'if kind=='chat'else'text_completion')
  for choice in r['choices']:
   i=choice['index'];assert i in expected and i not in finish,'Invalid choice or data after final marker'
   if kind=='chat':
    value=choice['delta']if case['stream']else choice['message'];part=value.get('content')or'';assert type(part)is str
    if value.get('role')is not None:assert value['role']=='assistant'
   else:
    part=choice['text'];assert type(part)is str
    logs=choice['logprobs'];assert isinstance(logs,dict)
    for k in ('tokens','token_logprobs','top_logprobs','text_offset'):assert isinstance(logs[k],list)
    assert len({len(logs[k])for k in ('tokens','token_logprobs','top_logprobs','text_offset')})==1
    assert all(isinstance(v,dict)and 0<len(v)<=4 for v in logs['top_logprobs'])
    assert all(type(v)in(int,float)and math.isfinite(v)for v in logs['token_logprobs']);token_counts[i]+=len(logs['tokens'])
   content[i]+=part
   if choice.get('finish_reason')is not None:
    assert choice['finish_reason']in('stop','length','content_filter');finish[i]=choice['finish_reason']
 assert set(finish)==expected and all(content.values()),'Missing complete nonempty output/final marker'
 if kind=='completion':assert all(0<n<=16 for n in token_counts.values())
 if not case['stream']:
  usage=rows[0]['usage'];assert usage['prompt_tokens']>0 and 0<usage['completion_tokens']<=76;assert usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens']
 return dict(case=case['id'],rows=len(rows),id=rows[0]['id'],model=model,finish=finish,text=content,original_request_unchanged=True,token_counts=token_counts if kind=='completion'else'Original streaming does not report token counts; no extra readback')

def case_budget(c,start,now):
 assert type(start)is int and type(now)in(int,float)and math.isfinite(now)
 elapsed=now-start/os.sysconf('SC_CLK_TCK');assert elapsed>=0
 available=c['worker_timeout_seconds']-elapsed-c['http_shutdown_reserve_seconds'];assert available>0,'Worker budget exhausted before request'
 return min(2100,available)

def run_client_then_shutdown(c,output,record,stop):
 api=None
 try:
  verify_native_contract(c);deadline=time.monotonic()+c['http_startup_timeout_seconds'];path=Path(c['environment']['JITTOR_VLLM_SERVE_EVIDENCE'])
  while not path.exists():
   if stop.is_set():raise RuntimeError('API ended before startup evidence')
   if time.monotonic()>=deadline:raise TimeoutError('Original startup evidence missing')
   time.sleep(.5)
  evidence=base.read(path);api,child=base.service_identity(evidence,c)
  while True:
   try:
    with socket.create_connection(('127.0.0.1',8000),timeout=1):break
   except OSError:
    if time.monotonic()>=deadline:raise TimeoutError('Original service not ready')
    assert base.process(api['pid'])==api;time.sleep(.5)
  record.update(service_evidence=evidence,initial_api=api,initial_engine=child,cases=[])
  for case in c['group3_cases']:
   assert base.process(api['pid'])==api and base.process(child['pid'])==child
   directory=output/case['id'];directory.mkdir();command=[c['worker_command'][0],'-I','-B',str(HERE/'run_original_group3.py'),'--config',str(Path(c['worker_command'][-1])),'--case',case['id']]
   timeout=case_budget(c,api['start_ticks'],time.clock_gettime(time.CLOCK_BOOTTIME))
   with(directory/'stdout').open('x')as so,(directory/'stderr').open('x')as se:r=subprocess.run(command,env=c['environment'],cwd=output,stdout=so,stderr=se,timeout=timeout)
   row=dict(case=case['id'],argv=command,exit_code=r.returncode,timeout_seconds=timeout,SDK_read_timeout_seconds=600,SDK_max_retries=2);record['cases'].append(row);assert r.returncode==0,'Original client failed '+case['id']
   row['received']=receive((directory/'stdout').read_text(),case,c['expected_response_model'])
   timing=base.read(directory/'SDK_ORIGINAL_CALL_TIMING.json');assert timing['status']=='PASS_PASSIVE_SDK_FRAME_TIMING'and timing['source_errors']==[];row['SDK_timing']=timing
  assert len(record['cases'])==4 and base.process(api['pid'])==api and base.process(child['pid'])==child
  base.dump(output/'ORIGINAL_CLIENT_AND_PRE_SHUTDOWN.json',record);os.kill(api['pid'],signal.SIGINT);record.update(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED',intentional_shutdown_signal='SIGINT_EXACT_OWN_API_AFTER_FOUR_ORIGINAL_CLIENTS')
 except BaseException as e:
  record.update(status='FAIL_ORIGINAL_HTTP_CLIENT',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());base.cleanup_failed_client(c,output,record,api)
 finally:base.dump(output/'ORIGINAL_HTTP_CLIENT_AND_SHUTDOWN_REQUEST.json',record)

def validate_complete(c,output,process,record):
 base.require_completed_client(record)
 assert len(record['cases'])==4 and [x['case']for x in record['cases']]==[x['id']for x in c['group3_cases']]
 result=base.validate_complete(c,output,process,record);result.update(status='ORIGINAL_GROUP3_FOUR_CLIENT_MODES_AND_SERVICE_COMPLETE',historical_nonstream_reference=c['historical_nonstream_reference'],historical_results_used_for_current_PASS=False);return result

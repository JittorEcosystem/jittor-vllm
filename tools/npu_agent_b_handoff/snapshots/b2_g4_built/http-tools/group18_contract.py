"""Exact original server/client contract; pure Host receiving only."""
import hashlib,json
from pathlib import Path
SERVER='14d832488615331b04fc9404987e539fbe8fd966d704a491157058c4eef95483'
CLIENT='8128d47fc248351177f92eaa052e589190c251506ec0599bcf0e1838d77a308d'
def payload(stream):return dict(prompt='San Francisco is a',n=1,temperature=0.0,max_tokens=16,stream=stream)
def validate(rows):
 assert len(rows)==2
 for row,stream in zip(rows,(False,True)):
  assert row['request']==payload(stream) and row['url']=='http://127.0.0.1:8000/generate' and row['status_code']==200
  assert row['original_post_calls']==1 and row['original_main_returns']==1 and row['errors']==[]
  frames=row['frames'];assert frames
  if not stream:assert len(frames)==1
  for frame in frames:
   text=frame['text'];assert type(text)is list and len(text)==1 and type(text[0])is str and text[0].startswith('San Francisco is a')
  assert frames[-1]['text'][0]!='San Francisco is a','nonempty actual generation'
 return dict(status='PASS_ORIGINAL_NONSTREAM_AND_STREAM_HTTP200_SEMANTICS',POSTs=2,outputs=2,additional_requests=0,early_EOS_allowed=True)
def contract(c):
 assert c['support18_original_api'] is True and c['workflow_kind']=='http'
 for key,digest in [('official_entry',SERVER),('official_client',CLIENT)]:assert hashlib.sha256(Path(c[key]).read_bytes()).hexdigest()==digest and c[key+'_sha256']==digest
 assert (c['Core_loads_max'],c['Core_builds'],c['Engine_initializations'],c['retries'],c['original_http_requests_max'],c['requests_retries'],c['generated_tokens_max'])==(2,0,1,0,2,0,32)
 assert not any(c.get(x)for x in ('support12_original_score_api','support62_original_otlp','support62_fastapi_cli','support68_step_trace_profile','native_submission_profile','official_instrument_prefix'))
 assert c['public_argv']==['example',c['official_entry'],'--']+c['official_argv']
 assert tuple(c['environment'][k] for k in ('JITTOR_VLLM_ACL_BASIC_ENGINE','JITTOR_VLLM_ACL_GREEDY_ENGINE','JITTOR_VLLM_ACL_POOLING_ENGINE','JITTOR_VLLM_ACL_TENSORIZER'))==('1','1','0','1')
 assert c['environment']['JT_PROBE_CACHE']=='0' and c['environment']['JITTOR_NO_BUILD']=='1'
 assert c['environment']['PYTHONPATH']==c['installed_product_target']+':'+str(Path(c['http_receiver_hook']['path']).parent)+':'+str(Path(c['framework_directory']).parent)
 assert c['registry_expected_count']==0
 for flag,val in [('--model',c['model_path']),('--load-format','tensorizer'),('--dtype','bfloat16'),('--max-model-len','128'),('--kv-cache-memory-bytes','1073741824'),('--gpu-memory-utilization','0.25'),('--shutdown-timeout','60')]:assert c['official_argv'][c['official_argv'].index(flag)+1]==val
 assert c['client_argvs']==[['--host','127.0.0.1','--port','8000'],['--host','127.0.0.1','--port','8000','--stream']]
 return dict(status='PASS_EXACT_ORIGINAL_SUPPORT18_SOURCE_CONTRACT',Core_loads=0,NPU_calls=0)

def validate_producer(producer,rows):
 assert producer['errors']==[] and len(producer['completed'])==len(rows)==2
 identifiers=[x['request_id'] for x in producer['completed']]
 assert all(type(x)is str and x for x in identifiers) and len(set(identifiers))==2,'unique actual request IDs required'
 counts=[]
 for row,client in zip(producer['completed'],rows):
  assert row['finished']is True and row['prompt']=='San Francisco is a' and len(row['outputs'])==1
  output=row['outputs'][0];tokens=output['token_ids']
  assert type(output['index'])is int and output['index']==0 and type(output['text'])is str
  assert type(tokens)is list and 0<len(tokens)<=16 and all(type(t)is int and t>=0 for t in tokens),'actual nonnegative integer producer token IDs'
  assert client['frames'][-1]['text']==[row['prompt']+output['text']],'serial producer/final HTTP text mismatch'
  counts.append(len(tokens))
 assert sum(counts)<=32
 return dict(actual_generated_tokens=sum(counts),per_request_token_counts=counts,request_ids=identifiers,association='Original clients run strictly nonstream then stream; each original request naturally returns/fully consumes before next starts. Passive original server finished RequestOutput publication events retain that order, unique IDs and matching final HTTP text. No extra request, tokenizer or readback.')

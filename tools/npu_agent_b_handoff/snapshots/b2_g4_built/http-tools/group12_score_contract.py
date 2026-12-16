"""Pure receiver contract for the unchanged original three POSTs; no computation."""
import hashlib,json,math
from pathlib import Path
SOURCE_SHA='8faad2eddc5514dc495d0424a04c8fae0949fea8004e07579720571129a65142'
def payloads(model):
 b='What is the capital of Brazil?';f='What is the capital of France?';bd='The capital of Brazil is Brasilia.';fd='The capital of France is Paris.'
 return [dict(model=model,queries=b,documents=bd),dict(model=model,queries=f,documents=[bd,fd]),dict(model=model,queries=[b,f],documents=[bd,fd])]
def validate(rows,model):
 assert len(rows)==3,'exact original 3 POSTs'
 for ordinal,(row,payload,count) in enumerate(zip(rows,payloads(model),(1,2,2))):
  assert row['request']==payload and row['method']=='POST' and row['url']=='http://127.0.0.1:8000/score','original payload/route'
  assert row['status']==200,'actual HTTP 200 required'
  raw=Path(row['response_file']).read_bytes();assert len(raw)==row['response_bytes']>0 and hashlib.sha256(raw).hexdigest()==row['response_sha256']
  body=json.loads(raw);assert type(body)is dict and not any(k in body for k in ('error','detail','message')),'not error payload'
  assert body['model']==model and body['object']=='list' and type(body['id'])is str and body['id']
  data=body['data'];assert type(data)is list and len(data)==count
  for index,item in enumerate(data):
   assert item['index']==index and type(item['index'])is int and item['object']=='score'
   assert type(item['score'])in(int,float)and math.isfinite(item['score']),'finite original cosine score'
  usage=body['usage'];assert type(usage['prompt_tokens'])is int and usage['prompt_tokens']>0 and usage['total_tokens']==usage['prompt_tokens']
 return dict(status='PASS_ORIGINAL_THREE_HTTP200_FIVE_ORDERED_FINITE_SCORES',HTTP_POSTs=3,pairs=5,original_embedding_requests=9,extra_requests=0,extra_tensor_computation=0,numerical_threshold_added=False,ranking_requirement_added=False)
def contract(c):
 assert c['support12_original_score_api']is True and c['workflow_kind']=='http'
 assert c['official_client_sha256']==SOURCE_SHA and hashlib.sha256(Path(c['official_client']).read_bytes()).hexdigest()==SOURCE_SHA
 assert c['original_http_requests_max']==3 and c['score_pairs_max']==5 and c['embedding_requests_max']==9 and c['requests_retries']==0 and c['generated_tokens_max']==0
 assert c['Core_builds']==0 and c['Core_loads_max']==2 and c['Engine_initializations']==1 and c['retries']==0
 assert not c.get('support62_original_otlp')and not c.get('support62_fastapi_cli')and not c.get('official_instrument_prefix')
 assert c['public_argv']==['serve']+c['official_argv']
 assert c['environment']['JITTOR_VLLM_ACL_POOLING_ENGINE']=='1'and c['environment']['JT_PROBE_CACHE']=='0'and c['environment']['JITTOR_NO_BUILD']=='1'
 for key,value in [('--runner','pooling'),('--convert','embed'),('--dtype','bfloat16'),('--served-model-name','Qwen3-0.6B'),('--max-model-len','128'),('--shutdown-timeout','60'),('--kv-cache-memory-bytes','1073741824')]:assert c['official_argv'][c['official_argv'].index(key)+1]==value
 assert c['model_path']=='/beegfs/home/tuser028/models/qwen/Qwen3-0.6B'and c['official_argv'][0]==c['model_path']
 assert c['environment']['PYTHONPATH']==c['installed_product_target']+__import__('os').pathsep+str(Path(c['http_receiver_hook']['path']).parent)
 assert c['registry_expected_count']==0 and c['environment']['VLLM_CACHE_ROOT']==str(Path(c['output']).parent/'runtime-private/vllm-cache')
 assert c['registry_preexisting_modelinfo']['sha256']=='44b6fc78a0f3d4125057069530e1ecbd0c2bd327d78872c82180de1efc1e5c58'
 assert c['client_argv']==['--host','127.0.0.1','--port','8000','--model','Qwen3-0.6B']
 assert(c['worker_timeout_seconds'],c['controller_timeout_seconds'],c['device_phase_timeout_seconds'])==(1800,1920,2040)
 assert(c['http_startup_timeout_seconds'],c['http_client_timeout_seconds'],c['http_shutdown_reserve_seconds'])==(600,1080,90)
 for row in c['support12_contract_sources']:assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
 return dict(status='PASS_SOURCE_ONLY_ORIGINAL_SCORE_API_CONTRACT',Core_loads=0,NPU_calls=0,network_calls=0)

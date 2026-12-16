"""Receiver-only FastAPI assertions, never real service/collector evidence."""
from pathlib import Path
import copy,importlib.util,json,os,sys
HERE=Path(__file__).resolve().parent
P=HERE.parent.parent/'group62-fastapi-env-fixed-packet';c=json.loads((P/'RUN_CONFIG.json').read_text());checks=[]
def load(n):
 s=importlib.util.spec_from_file_location(n,HERE/(n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
f=load('group62_fastapi_contract');t=load('group62_trace_contract');w=load('group62_http_workflow')
def check(name,fn,reject=False):
 try:fn()
 except(AssertionError,KeyError,ValueError):
  assert reject,name;checks.append(dict(name=name,status='PASS_REJECTED'));return
 assert not reject,name;checks.append(dict(name=name,status='PASS'))
check('all original beam/protocol/collector plus FastAPI closed contract',lambda:w.verify_native_contract(c))
check('actual CLI launch projection and real auto instrumentation',lambda:f.require_launch(c,os.environ))
for name,mut in [('prefix',lambda x:x['official_instrument_prefix'].pop()),('build',lambda x:x['environment'].update(JITTOR_NO_BUILD='0')),('source',lambda x:x['fastapi_cli_contract']['source_bindings'][0].update(sha256='0'*64)),('source-parent',lambda x:x['fastapi_cli_contract'].update(direct_original_client_parent_required=False))]:
 b=copy.deepcopy(c);mut(b);check('closed contract rejects '+name,lambda b=b:f.verify(b),True)
b=dict(os.environ);b['PYTHONPATH']=c['environment']['PYTHONPATH'];check('actual launch rejects missing official auto site',lambda:f.require_launch(c,b),True)
body=dict(id='cmpl-fixture',object='text_completion',model='facebook/opt-125m',choices=[dict(index=i,text='fixture',finish_reason='length')for i in range(3)],usage=dict(completion_tokens=30,prompt_tokens=5,total_tokens=35));receipt=dict(trace_id='1'*32,client_span_id='2'*16,response=body)
def tag(k,v):return dict(key=k,value=v)
def ref(parent='2'*16):return [dict(refType='CHILD_OF',traceID='1'*32,spanID=parent)]
a=c['span_attribute_keys'];client=dict(traceID='1'*32,spanID='2'*16,processID='p1',operationName='client-span',tags=[tag('span.kind','client'),tag('prompt','San Francisco is a')]);beam=dict(traceID='1'*32,spanID='3'*16,processID='p2',operationName='llm_request',references=ref(),tags=[tag('span.kind','server'),tag(a['GEN_AI_REQUEST_ID'],'cmpl-fixture-round-beam-0'),tag(a['GEN_AI_USAGE_COMPLETION_TOKENS'],1),tag(a['GEN_AI_USAGE_PROMPT_TOKENS'],5)]);http=dict(traceID='1'*32,spanID='4'*16,processID='p2',operationName='POST /v1/completions',references=ref(),tags=[tag('span.kind','server'),tag('http.method','POST'),tag('http.route','/v1/completions'),tag('http.status_code',200)])
fixture=dict(data=[dict(traceID='1'*32,spans=[client,beam,http],processes={'p1':dict(serviceName='client-service'),'p2':dict(serviceName='vllm-server')})],errors=None)
check('strict original beam AND FastAPI direct original parent fixture',lambda:t.validate(fixture,receipt,c))
for name,mut in [('no-FastAPI',lambda x:x['data'][0]['spans'].pop()),('FastAPI-child-of-beam',lambda x:x['data'][0]['spans'][2].update(references=ref('3'*16))),('beam-child-of-FastAPI',lambda x:x['data'][0]['spans'][1].update(references=ref('4'*16))),('FAPI-wrong-route',lambda x:x['data'][0]['spans'][2]['tags'][2].update(value='/health')),('FAPI-error',lambda x:x['data'][0]['spans'][2]['tags'][3].update(value=500)),('FAPI-internal',lambda x:x['data'][0]['spans'][2]['tags'][0].update(value='internal')),('duplicate-FAPI',lambda x:x['data'][0]['spans'].append(dict(http,spanID='5'*16))),('no-beam',lambda x:x['data'][0]['spans'].pop(1))]:
 b=copy.deepcopy(fixture);mut(b);check('trace rejects '+name,lambda b=b:t.validate(b,receipt,c),True)
assert not any(x in sys.modules for x in ('jittor','torch','vllm','jittor_core'))
print(json.dumps(dict(status='PASS_FASTAPI_HOST_ONLY_CONTRACT_AND_NEGATIVES',checks=checks,total=len(checks),Core_loads=0,NPU_calls=0,service_starts=0,collector_starts=0,fixture_status='NOT_PRODUCT_ACCEPTANCE'),indent=2))

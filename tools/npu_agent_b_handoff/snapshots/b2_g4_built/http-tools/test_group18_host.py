"""Finite pure Host receiver/source negatives; never create fake Engine/Core."""
import argparse,copy,importlib.util,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text())
def load(n):
 s=importlib.util.spec_from_file_location(n,P/(n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('group18_contract');rows=[]
def pos(n,fn):fn();rows.append(dict(name=n,status='PASS_EXPECTED_ACCEPT'))
def neg(n,fn):
 try:fn()
 except (AssertionError,KeyError,TypeError,ValueError) as e:rows.append(dict(name=n,status='PASS_EXPECTED_REJECT',error=str(e)))
 else:raise AssertionError('Negative accepted '+n)
pos('exact_formal_contract',lambda:m.contract(c))
for name,mut in [('pooling_profile',lambda x:x['environment'].update(JITTOR_VLLM_ACL_POOLING_ENGINE='1')),('no_tensorizer',lambda x:x['environment'].update(JITTOR_VLLM_ACL_TENSORIZER='0')),('extra_Core',lambda x:x.update(Core_loads_max=3)),('build',lambda x:x.update(Core_builds=1)),('third_request',lambda x:x.update(original_http_requests_max=3)),('retry',lambda x:x.update(requests_retries=1)),('wrong_source',lambda x:x.update(official_client_sha256='0'*64)),('wrong_original_argv',lambda x:x['client_argvs'][1].remove('--stream')),('wrong_public_entry',lambda x:x['public_argv'].__setitem__(0,'serve')),('wrong_hook_chain',lambda x:x['environment'].update(PYTHONPATH=x['installed_product_target'])),('old_trace_profile',lambda x:x.update(support68_step_trace_profile='SUPPORT68_TWO_NATURAL_SYNC_WINDOWS_MODE1_V1'))]:
 x=copy.deepcopy(c);mut(x);neg(name,lambda:m.contract(x))
# These explicit JSON receiver fixtures are not server responses or Runtime evidence.
fixture=[dict(request=m.payload(s),url='http://127.0.0.1:8000/generate',status_code=200,original_post_calls=1,original_main_returns=1,frames=[dict(text=['San Francisco is a city'])],errors=[]) for s in (False,True)]
pos('HOST_JSON_fixture_not_inference',lambda:m.validate(fixture))
for name,mut in [('HTTP500',lambda x:x[0].update(status_code=500)),('wrong_route',lambda x:x[0].update(url='http://127.0.0.1:8000/v1/completions')),('extra_POST',lambda x:x[0].update(original_post_calls=2)),('extra_row',lambda x:x.append(x[0])),('empty_stream',lambda x:x[1].update(frames=[])),('wrong_prompt',lambda x:x[0]['frames'][0].update(text=['wrong'])),('wrong_n',lambda x:x[1]['frames'][0].update(text=['San Francisco is a city']*2)),('different_temperature',lambda x:x[0]['request'].update(temperature=1)),('different_max16',lambda x:x[0]['request'].update(max_tokens=17)),('observer_error',lambda x:x[1].update(errors=['failure']))]:
 x=copy.deepcopy(fixture);mut(x);neg(name,lambda:m.validate(x))
producer=dict(errors=[],completed=[dict(request_id='HOST_FIXTURE_'+str(i),finished=True,prompt='San Francisco is a',outputs=[dict(index=0,text=' city',token_ids=[12,34])])for i in range(2)])
pos('HOST_JSON_producer_fixture_not_Runtime',lambda:m.validate_producer(producer,fixture))
for name,mut in [('duplicate_request_id',lambda x:x['completed'][1].update(request_id=x['completed'][0]['request_id'])),('producer_wrong_text',lambda x:x['completed'][0]['outputs'][0].update(text='different')),('producer_bool_token',lambda x:x['completed'][0]['outputs'][0].update(token_ids=[True])),('producer_negative_token',lambda x:x['completed'][0]['outputs'][0].update(token_ids=[-1])),('producer_float_token',lambda x:x['completed'][0]['outputs'][0].update(token_ids=[1.2]))]:
 x=copy.deepcopy(producer);mut(x);neg(name,lambda:m.validate_producer(x,fixture))
ordered=copy.deepcopy(fixture);ordered[1]['frames'][-1]['text']=['San Francisco is a second'];pp=copy.deepcopy(producer);pp['completed'][1]['outputs'][0]['text']=' second'
pos('HOST_JSON_distinct_serial_outputs_accept',lambda:m.validate_producer(pp,ordered));pp['completed'].reverse();neg('producer_wrong_order_distinct_text',lambda:m.validate_producer(pp,ordered))
assert not any(x in sys.modules for x in ('torch','vllm','jittor','jittor_core'))
a.output.write_text(json.dumps(dict(status='PASS_PURE_HOST_CONTRACT_RECEIVER_CONTROLS',scope='Source/JSON fixtures only, never Engine/Core/inference proof',records=rows,cases=len(rows),Core_loads=0,NPU_calls=0,HTTP_requests=0),indent=2)+'\n');print(len(rows))

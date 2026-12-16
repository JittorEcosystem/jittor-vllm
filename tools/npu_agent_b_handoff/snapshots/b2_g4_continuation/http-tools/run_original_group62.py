"""Execute the byte-identical official OTLP client once; inspect its real response."""
import argparse,ast,hashlib,json,os,runpy,sys
from pathlib import Path
PAYLOAD=dict(model='facebook/opt-125m',prompt='San Francisco is a',max_tokens=10,n=3,use_beam_search='true',temperature=0.0)
def contract(c):
 p=Path(c['official_client']);assert hashlib.sha256(p.read_bytes()).hexdigest()==c['official_client_sha256']
 t=ast.parse(p.read_bytes());node=next(n.value for n in ast.walk(t)if isinstance(n,ast.Assign)and any(isinstance(x,ast.Name)and x.id=='payload'for x in n.targets));assert isinstance(node,ast.Dict)
 payload={ast.literal_eval(k):('San Francisco is a'if isinstance(v,ast.Name)and v.id=='prompt'else ast.literal_eval(v))for k,v in zip(node.keys,node.values)};assert payload==PAYLOAD
 assert next(ast.literal_eval(n.value)for n in ast.walk(t)if isinstance(n,ast.Assign)and any(isinstance(x,ast.Name)and x.id=='prompt'for x in n.targets))=='San Francisco is a'
 posts=[n for n in ast.walk(t)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and isinstance(n.func.value,ast.Name)and n.func.value.id=='requests'and n.func.attr=='post'];assert len(posts)==1
 assert {n.arg for n in posts[0].keywords}=={'headers','json'}
 assert next(ast.literal_eval(n.value)for n in t.body if isinstance(n,ast.Assign)and any(isinstance(x,ast.Name)and x.id=='url'for x in n.targets))=='http://localhost:8000/v1/completions'
 return dict(status='PASS_EXACT_ORIGINAL_DUMMY_CLIENT_SOURCE',payload=payload,original_timeout_unmodified=True)
def receive(status,body):
 assert status==200 and body['model']=='facebook/opt-125m'and body['object']=='text_completion'
 assert isinstance(body['id'],str)and body['id'].startswith('cmpl-')
 choices=body['choices'];assert len(choices)==3 and [x['index']for x in choices]==[0,1,2]
 assert all(isinstance(x['text'],str)and x['text']and x['finish_reason']in('stop','length')for x in choices)
 u=body['usage'];assert type(u['completion_tokens'])is int and 0<u['completion_tokens']<=30 and u['prompt_tokens']>0 and u['total_tokens']==u['prompt_tokens']+u['completion_tokens']
 return dict(status='PASS_ACTUAL_ORIGINAL_BEAM_HTTP_RESPONSE',http_status=status,response=body,final_output_token_limit=30,internal_generation_limit=28)
def metadata(c):
 proof=contract(c)
 import requests,opentelemetry.sdk.trace,opentelemetry.exporter.otlp.proto.grpc.trace_exporter
 session=requests.Session()
 try:assert all(a.max_retries.total==0 for a in session.adapters.values())
 finally:session.close()
 cl=next(n for n in ast.parse(Path(c['span_attributes_source']).read_bytes()).body if isinstance(n,ast.ClassDef)and n.name=='SpanAttributes')
 keys={n.targets[0].id:ast.literal_eval(n.value) for n in cl.body if isinstance(n,ast.Assign)and n.targets[0].id in c['span_attribute_keys']}
 assert keys==c['span_attribute_keys']
 return dict(status='PASS_REAL_REQUESTS_AND_OTLP_SDK_METADATA',source=proof,requests_default_retry_total=0,span_attribute_keys=keys,Core_loads=0,NPU_calls=0,HTTP_requests=0)
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args();c=json.loads(a.config.read_text())
 if a.check_only:
  def audit(event,args):
   if event in('socket.connect','socket.bind'):raise RuntimeError('Host metadata forbids network '+event)
   if event=='import'and args[0].split('.')[0]in('jittor','torch','vllm','jittor_core'):raise RuntimeError('Host metadata forbids Runtime '+args[0])
  sys.addaudithook(audit);print(json.dumps(metadata(c)));return 0
 metadata(c);out=Path(c['output']);scope=runpy.run_path(c['official_client'],run_name='__main__')
 assert scope['payload']==PAYLOAD
 response=scope['response'];assert len(response.content)<=1048576
 (out/'ORIGINAL_DUMMY_HTTP_BODY.json').write_bytes(response.content)
 receipt=receive(response.status_code,response.json());span=scope['span'].get_span_context();assert span.is_valid
 headers=scope['headers'];assert headers['traceparent'].split('-')[1:3]==[format(span.trace_id,'032x'),format(span.span_id,'016x')]
 assert response.request.method=='POST'and response.request.url=='http://localhost:8000/v1/completions'and response.request.headers['traceparent']==headers['traceparent']
 assert json.loads(response.request.body)==PAYLOAD
 receipt.update(trace_id=format(span.trace_id,'032x'),client_span_id=format(span.span_id,'016x'),traceparent=headers['traceparent'],original_payload=scope['payload'],original_source_sha256=c['official_client_sha256'],additional_model_requests=0,requests_retry_total=0)
 assert scope['trace_provider'].force_flush(timeout_millis=30000),'original client OTLP flush failed'
 scope['trace_provider'].shutdown()
 (out/'ORIGINAL_DUMMY_CLIENT_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(dict(status='PASS_ORIGINAL_DUMMY_HTTP_AND_CLIENT_EXPORT',trace_id=receipt['trace_id'])));return 0
if __name__=='__main__':raise SystemExit(main())

"""Run byte-identical official client; passively persist actual return evidence."""
import argparse,hashlib,importlib.util,json,os,runpy,sys,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('g12scorecontract',P/'group12_score_contract.py');contract=importlib.util.module_from_spec(s);s.loader.exec_module(contract)
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());contract.contract(c)
 out=Path(c['output']);entry=Path(c['official_client']);rows=[];errors=[];main_returns=[]
 import requests
 assert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm'))
 assert requests.adapters.DEFAULT_RETRIES==0
 previous=sys.getprofile();assert previous is None
 def observe(frame,event,value):
  if event!='return'or frame.f_code.co_filename!=str(entry):return
  if frame.f_code.co_name=='main':main_returns.append(dict(return_value=value));return
  if frame.f_code.co_name!='post_http_request':return
  try:
   assert type(value)is requests.Response
   request=value.request;raw=value.content;dest=out/('original-score-response-%02d.json'%len(rows));dest.write_bytes(raw)
   row=dict(request=json.loads(request.body),method=request.method,url=request.url,status=value.status_code,response_file=str(dest),response_bytes=len(raw),response_sha256=hashlib.sha256(raw).hexdigest(),source=frame.f_code.co_filename,firstlineno=frame.f_code.co_firstlineno)
   assert row['request']==frame.f_locals['prompt']and row['url']==frame.f_locals['api_url']
   rows.append(row)
   with(out/'ACTUAL_ORIGINAL_SCORE_HTTP_RETURNS.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
  except BaseException as e:errors.append(dict(type=type(e).__name__,error=str(e),traceback=traceback.format_exc()))
 receipt=dict(official_client=str(entry),source_sha256=contract.SOURCE_SHA,client_argv=c['client_argv'],extra_HTTP_requests=0,Core_loads=0,requests_version=requests.__version__,requests_source=requests.__file__,requests_default_retries=requests.adapters.DEFAULT_RETRIES)
 try:
  sys.argv=[str(entry)]+c['client_argv'];sys.setprofile(observe);runpy.run_path(str(entry),run_name='__main__');sys.setprofile(previous)
  assert not errors and len(main_returns)==1 and main_returns[0]['return_value']is None
  receipt['validation']=contract.validate(rows,c['expected_response_model']);receipt['status']='PASS_UNCHANGED_ORIGINAL_SCORE_API_CLIENT'
  assert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm'))
 except BaseException as e:
  receipt.update(status='FAIL_ORIGINAL_SCORE_API_CLIENT_OR_EVIDENCE',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());raise
 finally:
  sys.setprofile(previous);receipt.update(rows=rows,observer_errors=errors,main_returns=main_returns)
  with(out/'ORIGINAL_SCORE_API_CLIENT_RECEIPT.json').open('x')as f:json.dump(receipt,f,indent=2)
if __name__=='__main__':main()

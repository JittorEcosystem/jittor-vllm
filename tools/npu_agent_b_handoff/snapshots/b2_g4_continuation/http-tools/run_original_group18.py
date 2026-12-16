"""Execute unchanged original client; passively capture existing Python frames."""
import argparse,hashlib,json,runpy,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--mode',choices=['nonstream','stream'],required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args();c=json.loads(a.config.read_text());source=c['official_client'];assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==c['official_client_sha256'];stream=a.mode=='stream';argv=c['client_argvs'][int(stream)];row=dict(request=None,url=None,status_code=None,original_post_calls=0,original_main_returns=0,frames=[],errors=[])
if a.check_only:
 scope=runpy.run_path(source,run_name='original_client_host_metadata');sys.argv=[source]+argv;args=scope['parse_args']();assert (args.host,args.port,args.n,args.prompt,args.stream)==('127.0.0.1',8000,1,'San Francisco is a',stream);print(json.dumps(dict(status='PASS_ACTUAL_ORIGINAL_PARSE_ARGS',mode=a.mode,Runtime_imports=0,HTTP_requests=0)));raise SystemExit(0)
def observe(frame,event,arg):
 if frame.f_code.co_filename!=source:return
 name=frame.f_code.co_name
 if name=='post_http_request':
  if event=='call':row['original_post_calls']+=1
  elif event=='return':
   assert arg is not None;row.update(request=frame.f_locals['pload'].copy(),url=frame.f_locals['api_url'],status_code=arg.status_code)
 elif event=='return' and name=='get_response' and type(arg)is list:row['frames'].append(dict(text=arg))
 elif event=='return' and name=='get_streaming_response' and type(arg)is list:
  raw=frame.f_locals['chunk'];body=json.loads(raw);assert body['text']==arg;row['frames'].append(dict(text=arg,original_chunk_hex=raw.hex()))
 elif event=='return' and name=='main':row['original_main_returns']+=1
assert sys.getprofile()is None;sys.argv=[source]+argv;sys.setprofile(observe)
try:runpy.run_path(source,run_name='__main__')
except BaseException as e:row['errors'].append(dict(type=type(e).__name__,error=str(e)));raise
finally:
 sys.setprofile(None);out=Path(c['output'])/('ORIGINAL_CLIENT_'+a.mode+'.json');out.write_text(json.dumps(row,indent=2)+'\n')

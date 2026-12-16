"""Run one byte-identical original client; SDK/default behavior stays original."""
import argparse,ast,hashlib,importlib.util,json,os,runpy,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(name):
 p=HERE/(name+'.py');s=importlib.util.spec_from_file_location('group3_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def contract(c,case):
 p=Path(case['source']);assert hashlib.sha256(p.read_bytes()).hexdigest()==case['sha256']
 tree=ast.parse(p.read_bytes());calls=[x for x in ast.walk(tree)if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and x.func.attr=='create'];assert len(calls)==1
 kw={x.arg:x.value for x in calls[0].keywords};assert 'max_tokens'not in kw
 assert set(kw)==({'model','messages','stream'}if case['kind']=='chat'else{'model','prompt','echo','n','stream','logprobs'})
 if case['kind']=='chat':
  messages=next(ast.literal_eval(x.value)for x in tree.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='messages'for t in x.targets));assert messages==c['original_chat_messages']
 else:
  assert ast.literal_eval(kw['n'])==2 and ast.literal_eval(kw['logprobs'])==3 and ast.literal_eval(kw['echo'])is False
  assert ast.literal_eval(kw['prompt'])=='A robot may not injure a human being'
 assert isinstance(kw['stream'],ast.Attribute)and isinstance(kw['stream'].value,ast.Name)and kw['stream'].value.id=='args'and kw['stream'].attr=='stream'
 return {'source':str(p),'sha256':case['sha256'],'original_create_fields':sorted(kw),'original_request_unchanged':True}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--case',required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args();c=json.loads(a.config.read_text());case=next(x for x in c['group3_cases']if x['id']==a.case);proof=contract(c,case)
 from openai import _constants
 assert (_constants.DEFAULT_TIMEOUT.read,_constants.DEFAULT_TIMEOUT.connect,_constants.DEFAULT_MAX_RETRIES)==(600,5,2)
 argv=[case['source']]+(['--stream']if case['stream']else[]);old=list(sys.argv)
 if a.check_only:
  scope=runpy.run_path(case['source'],run_name='group3_host_original_source')
  try:
   sys.argv=argv;args=scope['parse_args']();assert args.stream is case['stream'];assert scope['openai_api_base']=='http://localhost:8000/v1'
  finally:sys.argv=old
  print(json.dumps(dict(status='PASS_ORIGINAL_SOURCE_AND_ACTUAL_PARSE_ARGS_SDK_DEFAULTS',proof=proof,argv=argv,Core_loads=0,device_calls=0)));return 0
 timing=load('run_original_completion_timed');binding=json.loads((HERE/'GROUP3_SDK_BINDING.json').read_text());t=timing.SDKTiming(binding,Path(c['output'])/case['id']);error=None;sys.argv=argv;assert sys.getprofile()is None;sys.setprofile(t.profile)
 try:runpy.run_path(case['source'],run_name='__main__')
 except BaseException as e:error=dict(type=type(e).__name__,error=str(e));raise
 finally:
  sys.setprofile(None);sys.argv=old;t.finish(error)
 return 0
if __name__=='__main__':raise SystemExit(main())

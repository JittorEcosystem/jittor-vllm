"""Execute exact original client once; passively time its existing SDK frames.
No SDK method replacement, transport override, timeout override or extra request.
"""
import argparse,dis,hashlib,json,os,runpy,sys,time
from pathlib import Path
from types import CodeType

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clock():return dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),boottime_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME))
def original_codes(path,names):
 found={}
 def walk(c):
  if c.co_qualname in names:found[c.co_qualname]=c
  for x in c.co_consts:
   if isinstance(x,CodeType):walk(x)
 walk(compile(Path(path).read_bytes(),str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize))
 assert set(found)==set(names)
 return found
def verify_binding(c):
 bpath=Path(__file__).with_name('SUPPORT68_SDK_LIFECYCLE_BINDING.json')
 assert c['sdk_lifecycle_binding']==dict(path=str(bpath.resolve()),sha256=sha(bpath))
 b=json.loads(bpath.read_text());assert b['schema']=='SUPPORT68_ORIGINAL_SDK_DEFAULT_LIFECYCLE_V1'
 assert b['profile']==c['http_time_profile']=='SUPPORT68_HTTP_WORKER2820_CLIENT2100_SDK600_RETRY2_RESERVE90_V1'
 assert b['defaults']==dict(read_seconds=600,connect_seconds=5,max_retries=2,max_retry_after_delay_seconds=120)
 client=Path(c['official_client']);assert sha(client)==c['official_client_sha256']==b['official_client']['sha256']=='c6a0b835c8a7744ae9d4ea1cea5b7a4c407d1518445abcde72aa29cb61cf7a35'
 assert str(client)==b['official_client']['path']
 for row in b['sources']:assert sha(row['path'])==row['sha256']
 return b
class SDKTiming:
 def __init__(self,binding,output):
  self.output=Path(output);self.pending={};self.events=[];self.errors=[];self.source_errors=[];self.cap=256;self.truncated=False;self.codes={}
  for row in binding['sources']:
   assert sha(row['path'])==row['sha256']
   for name,code in original_codes(row['path'],row.get('functions',[])).items():self.codes[(row['path'],name)]=(row['module'],code)
  self.timeline=self.output/'SDK_ORIGINAL_CALL_TIMELINE.jsonl'
  with self.timeline.open('x'):pass
 def event(self,item):
  if len(self.events)>=self.cap:self.truncated=True;return
  item=dict(item,**clock());self.events.append(item)
  with self.timeline.open('a')as f:f.write(json.dumps(item)+'\n')
 def profile(self,frame,event,value):
  if event not in('call','return'):return
  found=self.codes.get((frame.f_code.co_filename,frame.f_code.co_qualname))
  if found is None:return
  try:
   module,code=found
   if frame.f_code!=code or frame.f_globals is not vars(sys.modules[module]):
    self.source_errors.append(dict(function=frame.f_code.co_qualname,error='original SDK frame ownership changed'));return
   name=frame.f_code.co_qualname
   if event=='call':
    row=dict(event='call',function=name,frame=id(frame),parent_frame=id(frame.f_back))
    ancestor=frame
    for _ in range(128):
     if ancestor is None:break
     if ancestor.f_code.co_qualname in('Models.list','Completions.create'):
      row['original_highlevel_context']=ancestor.f_code.co_qualname;row['highlevel_frame']=id(ancestor);break
     ancestor=ancestor.f_back

    if name=='SyncAPIClient.request':
     client=frame.f_locals['self'];row['actual_sdk_defaults']=dict(max_retries=client.max_retries,read=client.timeout.read,connect=client.timeout.connect)
     if row['actual_sdk_defaults']!=dict(max_retries=2,read=600,connect=5):self.source_errors.append(dict(error='actual SDK default values differ',observed=row['actual_sdk_defaults']))
    if name=='SyncAPIClient._sleep_for_retry':row['original_retry_arguments']={k:frame.f_locals[k]for k in('retries_taken','max_retries')}
    self.pending[id(frame)]=dict(function=name,begin_ns=time.monotonic_ns());self.event(row)
   else:
    start=self.pending.pop(id(frame),None)
    natural=frame.f_lasti>=0 and dis.opname[frame.f_code.co_code[frame.f_lasti]]in('RETURN_VALUE','RETURN_CONST')
    row=dict(event='return'if natural else'exception_unwind',function=name,frame=id(frame),wall_scope_ns=None if start is None else time.monotonic_ns()-start['begin_ns'])
    if name=='SyncAPIClient.request':row['actual_retry_loop_at_return']={k:frame.f_locals.get(k)for k in('max_retries','retries_taken')}
    self.event(row)
  except Exception as e:self.errors.append(dict(type=type(e).__name__,error=str(e)))
 def complete(self,counts,original_error):
  # This is a diagnostic capture status, never HTTP/numerical acceptance.
  return (not self.errors and not self.source_errors and not self.truncated
          and not self.pending and original_error is None
          and counts['Models.list']==counts['Completions.create']==1
          and counts['SyncAPIClient.request']==2
          and 2<=counts['SyncAPIClient._send_request']<=6
          and 0<=counts['SyncAPIClient._sleep_for_retry']<=4)
 def finish(self,original_error):
  counts={name:sum(x['event']=='call'and x['function']==name for x in self.events)for name in('Models.list','Completions.create','SyncAPIClient.request','SyncAPIClient._send_request','SyncAPIClient._sleep_for_retry')}
  r=dict(status='PASS_PASSIVE_SDK_FRAME_TIMING'if self.complete(counts,original_error) else'INCOMPLETE_SDK_TIMING',pid=os.getpid(),clocks='wall/monotonic/boottime snapshots; Host call scopes, not hardware timings',counts=counts,events=self.events,pending=self.pending,observer_errors=self.errors,source_errors=self.source_errors,truncated=self.truncated,original_exception=original_error,controller_retries=0,SDK_default_max_retries=2,subsequent_high_level_request='NOT_APPLICABLE; only original models.list and original one completions.create',SDK_numbers_or_behavior_modified=False,extra_requests=0)
  with (self.output/'SDK_ORIGINAL_CALL_TIMING.json').open('x')as f:json.dump(r,f,indent=2);f.write('\n')

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());b=verify_binding(c);client=Path(c['official_client']);assert sys.getprofile()is None
 t=SDKTiming(b,c['output']);prior_argv=list(sys.argv);error=None;sys.argv=[str(client)];callback=t.profile;sys.setprofile(callback)
 try:runpy.run_path(str(client),run_name='__main__')
 except BaseException as e:error=dict(type=type(e).__name__,error=str(e));raise
 finally:
  sys.setprofile(None);sys.argv=prior_argv
  try:t.finish(error)
  except Exception:pass  # A diagnostic write error must not replace the original SDK exception.
if __name__=='__main__':main()

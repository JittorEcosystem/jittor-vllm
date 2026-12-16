"""Exact source-qualified platform file/uname reads, bounded own children only."""
import hashlib,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
REAL_POPEN=subprocess.Popen
_ACTIVE=None
_LOCAL=threading.local()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def identity(pid):
 p=Path('/proc')/str(pid);a=(p/'stat').read_text().rsplit(')',1)[1].split();return {'pid':pid,'uid':p.stat().st_uid,'start_ticks':int(a[19]),'ppid':int(a[1])}
def validate_contract(contract):
 assert contract['schema']=='EXACT_NATIVE_CPUINFO_HOST_READ_SUBPROCESS_V1'
 assert contract['maximum_processes']==4 and contract['process_seconds']==5
 for row in [contract['python_target'],contract['platform_source'],contract['cpuinfo_source']]+[x['binary']for x in contract['commands'].values()]:
  p=Path(row['path']);assert p.resolve(strict=True)==p and p.is_file() and sha(p)==row['sha256'] and p.stat().st_uid==row['uid'] and p.stat().st_mode==row['mode'],'Host source/binary identity changed'
 assert Path(sys.executable).resolve()==Path(contract['python_target']['path']),'Not exact Native Python'
 assert contract['commands']['file']['args']==['-b',contract['python_target']['path']]
 assert contract['commands']['uname']['args']==['-p']
 return contract
class ReadPolicy:
 def __init__(self,contract,out):
  self.contract=validate_contract(contract);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False);self.rows=[];self.count=0;self.lock=threading.Lock()
 def qualify(self,args,kwargs):
  assert isinstance(args,(list,tuple)) and all(type(x)is str for x in args),'Only exact argument vector allowed'
  assert not kwargs.get('shell') and kwargs.get('executable')is None,'No shell/alternate executable'
  assert kwargs.get('preexec_fn')is None and not kwargs.get('pass_fds') and not kwargs.get('start_new_session'),'Unexpected process controls'
  name=Path(args[0]).name;rule=self.contract['commands'].get(name);assert rule is not None,'Unknown Host process'
  assert list(args[1:])==rule['args'],'Host process argument mismatch'
  assert args[0]in(name,rule['binary']['path']),'Unknown executable path'
  assert sha(rule['binary']['path'])==rule['binary']['sha256'],'Host executable changed'
  # Genuine Python code objects in the exact stdlib call chain, not caller names alone.
  f=sys._getframe(1);origin=None
  while f:
   if str(Path(f.f_code.co_filename).resolve())==self.contract['platform_source']['path']and f.f_code.co_name==rule['platform_function']:
    origin={'file':f.f_code.co_filename,'function':f.f_code.co_name,'line':f.f_lineno};break
   f=f.f_back
  assert origin is not None,'Host process not from pinned original platform code'
  assert sha(self.contract['platform_source']['path'])==self.contract['platform_source']['sha256'],'Platform source changed'
  with self.lock:
   assert self.count<self.contract['maximum_processes'],'Host read process budget exhausted';self.count+=1
   row={'sequence':self.count,'argv':[rule['binary']['path']]+list(args[1:]),'binary':rule['binary'],'origin':origin,'started_ns':time.time_ns(),'timeout_seconds':self.contract['process_seconds'],'signals':[],'completed':False};self.rows.append(row)
  return row
 def save(self):
  p=self.out/'HOST_READ_PROCESSES.json'
  with self.lock:
   temp=p.with_suffix('.tmp');temp.write_text(json.dumps({'schema':'OBSERVED_EXACT_HOST_READ_PROCESS_RECEIPT_V1','processes':self.rows,'no_tensor_calculation':True},indent=2)+'\n');os.replace(temp,p)
 def start(self,args,*a,**kwargs):
  assert not a,'Unexpected positional process options'
  row=self.qualify(args,kwargs);policy=self
  class BoundedRead(REAL_POPEN):
   def __init__(self):
    _LOCAL.allowed=row['argv']
    try:super().__init__(row['argv'],**kwargs)
    finally:_LOCAL.allowed=None
    row['identity']=identity(self.pid);assert row['identity']['uid']==os.getuid()and row['identity']['ppid']==os.getpid(),'Host read is not own child'
    self._timer=threading.Timer(policy.contract['process_seconds'],self._timeout);self._timer.daemon=True;self._timer.start();policy.save()
   def _timeout(self):
    if self.poll()is not None:return self._finish()
    row['timed_out']=True
    for sig in (signal.SIGTERM,signal.SIGKILL):
     if self.poll()is not None:break
     assert identity(self.pid)==row['identity'],'Refuse signal after Host PID identity change'
     os.kill(self.pid,sig);row['signals'].append(int(sig))
     try:super().wait(timeout=.25)
     except subprocess.TimeoutExpired:pass
    self._finish()
   def _finish(self):
    rc=self.poll()
    if rc is not None:
     row.update(completed=True,exit_code=rc,finished_ns=time.time_ns());policy.save()
    return rc
   def communicate(self,*a,**kw):
    limit=kw.get('timeout');kw['timeout']=min(limit,policy.contract['process_seconds'])if limit is not None else policy.contract['process_seconds']
    try:return super().communicate(*a,**kw)
    finally:
     if self.poll()is None:self._timeout()
     self._timer.cancel();self._finish()
   def wait(self,timeout=None):
    limit=min(timeout,policy.contract['process_seconds'])if timeout is not None else policy.contract['process_seconds']
    try:return super().wait(timeout=limit)
    finally:
     if hasattr(self,'_timer')and self.poll()is not None:self._timer.cancel();self._finish()
  return BoundedRead()
def install(contract,out):
 global _ACTIVE
 assert _ACTIVE is None,'Read-only Host policy already installed'
 _ACTIVE=ReadPolicy(contract,out);subprocess.Popen=_ACTIVE.start;return _ACTIVE

def audit_process(event,args):
 if event=='subprocess.Popen':
  assert _ACTIVE is not None and getattr(_LOCAL,'allowed',None)is not None,'Unknown child process denied'
  assert list(args[1])==_LOCAL.allowed and args[0]==_LOCAL.allowed[0],'Audit child vector differs'

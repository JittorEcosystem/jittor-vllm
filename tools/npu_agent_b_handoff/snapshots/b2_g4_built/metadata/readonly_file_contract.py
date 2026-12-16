"""Exact platform.architecture -> initializing cpuinfo.DataSource metadata only."""
import hashlib,inspect,json,os,platform,sys,subprocess,types
from pathlib import Path
P=Path(__file__).resolve().parent
I=json.loads((P/'INPUTS.json').read_text())
def checked(key):
 r=I[key];p=Path(r['path']);s=p.stat()
 assert p.resolve()==Path(r.get('realpath',str(p))) and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],key+' identity changed'
 for k,a in [('bytes','st_size'),('mode','st_mode'),('uid','st_uid'),('dev','st_dev'),('ino','st_ino')]:
  if k in r:assert getattr(s,a)==r[k],key+' metadata changed'
 return p
def nested(c):
 yield c
 for x in c.co_consts:
  if type(x)is types.CodeType:yield from nested(x)
def exact_module(name,key):
 m=sys.modules.get(name);p=checked(key)
 assert type(m)is types.ModuleType and Path(m.__file__).resolve()==p.resolve(),'wrong actual module '+name
 return m,p,list(nested(compile(p.read_bytes(),str(p),'exec',dont_inherit=True,optimize=sys.flags.optimize)))
def admit(args,kwargs):
 tool=checked('file');python=checked('python');platform_module,pp,pc=exact_module('platform','platform');cm,cp,cc=exact_module('cpuinfo.cpuinfo','cpuinfo')
 assert Path(sys.executable).resolve()==python.resolve(),'foreign actual Python'
 expected=['file','-b',platform._follow_symlinks(sys.executable)]
 assert type(args)is list and args==expected,'foreign readonly metadata argv'
 assert kwargs==dict(stderr=subprocess.DEVNULL,env=dict(os.environ,LC_ALL='C'),stdout=subprocess.PIPE),'foreign metadata Popen conditions'
 assert getattr(cm.__spec__,'_initializing',False)is True,'cpuinfo not actual initializing module'
 f=inspect.currentframe().f_back;frames=[]
 while f is not None:frames.append(f);f=f.f_back
 for name in ('architecture','_syscmd_file','_follow_symlinks'):
  fn=vars(platform_module)[name];assert type(fn)is types.FunctionType and fn.__code__ in pc and fn.__globals__ is vars(platform_module)
  if name!='_follow_symlinks':assert any(f.f_code is fn.__code__ and f.f_globals is vars(platform_module)for f in frames),'foreign platform caller'
 assert any(f.f_code.co_qualname=='DataSource' and f.f_code in cc and f.f_globals is vars(cm)for f in frames),'foreign cpuinfo class caller'
 assert any(f.f_code.co_name=='<module>' and f.f_code in cc and f.f_globals is vars(cm)for f in frames),'foreign cpuinfo module caller'
 return dict(kind='readonly-file',argv=[str(tool),'-b',expected[-1]],source_keys=['platform','cpuinfo'],max_seconds=5,adds_Core_imports=0,adds_Runtime_calls=0)

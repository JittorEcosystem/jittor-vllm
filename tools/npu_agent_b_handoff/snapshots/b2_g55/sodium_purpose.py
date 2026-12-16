"""Exact genuine libnacl -> stdlib sodium metadata lookup; no Runtime imports."""
import hashlib,inspect,pathlib,subprocess,sys,types,os,json,errno,time
PINS={'libnacl': {'path': '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-g55-21db-core-offline-request-20261214/env/lib/python3.11/site-packages/libnacl/__init__.py', 'sha256': 'c74721a531564165476c9745b237c2022edb43edeea2d46927d64d1e2ee4e35a'}, 'ctypes_util': {'path': '/beegfs/home/tuser028/venvs/python-managed-20261013/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/ctypes/util.py', 'sha256': 'a54310b64a080b0103f3de5df86b21d884bc2985760f3596ab85d458eae8cba5'}, 'ldconfig': {'path': '/sbin/ldconfig', 'sha256': 'd3bf8c34dc46b78153e00d830e6d228fe7496e5f04f1f07e3e57bc8bbe65a6ef'}}
def exact_function(frame,path,name,module):
 if frame.f_code.co_filename!=str(path)or frame.f_code.co_name!=name:return False
 top=compile(path.read_bytes(),str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
 codes=[x for x in top.co_consts if isinstance(x,types.CodeType)and x.co_name==name]
 fn=vars(module).get(name)
 return isinstance(fn,types.FunctionType)and frame.f_code is fn.__code__ and fn.__code__ in codes and frame.f_globals is vars(module)and pathlib.Path(module.__file__).resolve()==path.resolve()
def authorize(command,kwargs):
 if command!=['/sbin/ldconfig','-p']:raise ValueError('not exact read-only sodium metadata command')
 if kwargs!={'stdin':subprocess.DEVNULL,'stderr':subprocess.DEVNULL,'stdout':subprocess.PIPE,'env':{'LC_ALL':'C','LANG':'C'}}:raise ValueError('sodium metadata Popen options changed')
 for row in PINS.values():
  if hashlib.sha256(pathlib.Path(row['path']).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('sodium source or tool identity changed')
 lib=sys.modules.get('libnacl');ct=sys.modules.get('ctypes.util')
 if lib is None or ct is None:raise ValueError('genuine sodium modules absent')
 frames=[];f=inspect.currentframe().f_back
 while f is not None:frames.append(f);f=f.f_back
 lp=pathlib.Path(PINS['libnacl']['path']);cp=pathlib.Path(PINS['ctypes_util']['path'])
 if not any(exact_function(f,lp,'_get_nacl',lib)for f in frames):raise ValueError('foreign sodium initializer caller')
 if not any(exact_function(f,cp,'find_library',ct)and f.f_locals.get('name')=='sodium'for f in frames):raise ValueError('foreign find_library name')
 if not any(exact_function(f,cp,'_findSoname_ldconfig',ct)and f.f_locals.get('name')=='sodium'for f in frames):raise ValueError('foreign sodium ldconfig caller')
 return {'kind':'ldconfig','source_purpose':'exact_libnacl_sodium_metadata','source_pins':PINS}

DENIALS=[]
def deny_probe(command,kwargs):
 """Do not execute a compiler/linker metadata lookup denied by this task."""
 frames=[];f=inspect.currentframe().f_back
 while f is not None:frames.append(f);f=f.f_back
 ct=sys.modules.get('ctypes.util');lib=sys.modules.get('libnacl')
 if ct is None or lib is None:return False
 cp=pathlib.Path(PINS['ctypes_util']['path']);lp=pathlib.Path(PINS['libnacl']['path'])
 callers=[f for f in frames if exact_function(f,cp,'_findLib_gcc',ct)or exact_function(f,cp,'_findLib_ld',ct)]
 if not callers:return False
 frame=callers[0]
 for row in PINS.values():
  if hashlib.sha256(pathlib.Path(row['path']).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('sodium probe source/tool changed')
 if not any(exact_function(f,lp,'_get_nacl',lib)for f in frames):raise ValueError('foreign libnacl probe caller')
 if not any(exact_function(f,cp,'find_library',ct)and f.f_locals.get('name')=='sodium'for f in frames)or frame.f_locals.get('name')!='sodium':raise ValueError('foreign probe library name')
 if frame.f_code.co_name=='_findLib_gcc':
  expected=[frame.f_locals['c_compiler'],'-Wl,-t','-o',frame.f_locals['temp'].name,'-lsodium']
  env=dict(os.environ);env.update(LC_ALL='C',LANG='C')
  if command!=expected or frame.f_locals['args']!=expected or kwargs!={'stdout':subprocess.PIPE,'stderr':subprocess.STDOUT,'env':env}:raise ValueError('foreign GCC metadata probe')
 else:
  expected=['ld','-t']
  if os.environ.get('LD_LIBRARY_PATH'):
   for path in os.environ['LD_LIBRARY_PATH'].split(':'):expected.extend(['-L',path])
  expected.extend(['-o',os.devnull,'-lsodium'])
  if command!=expected or frame.f_locals['cmd']!=expected or kwargs!={'stdout':subprocess.PIPE,'stderr':subprocess.PIPE,'universal_newlines':True}:raise ValueError('foreign LD metadata probe')
 event={'purpose':'DENIED_SOURCE_QUALIFIED_SODIUM_METADATA_PROBE','pid':os.getpid(),'time_ns':time.time_ns(),'source_function':frame.f_code.co_name,'source':PINS['ctypes_util'],'libnacl':PINS['libnacl'],'argv':command,'actual_subprocess_started':False,'exception':'PermissionError EPERM; original stdlib handles OSError and libnacl uses genuine LoadLibrary fallback'}
 DENIALS.append(event)
 if os.environ.get('F2B_HOST_RECEIPT_DIR'):
  out=pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR'])/('denied-sodium-probe-%d-%d.json'%(os.getpid(),len(DENIALS)))
  with out.open('x')as stream:json.dump(event,stream,indent=2)
 raise PermissionError(errno.EPERM,'Task forbids compiler/linker metadata probe; subprocess was not executed')

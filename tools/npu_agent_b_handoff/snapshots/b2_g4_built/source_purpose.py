"""Closed production Popen purposes: exact bootstrap or original run_cmd only."""
import hashlib,importlib.util,inspect,json,os,pathlib,sys,types,shlex
from functools import lru_cache
P=pathlib.Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-bootstrap-corrected-request-20261214')
REPAIR=P
source=json.loads((P/'prepare/STATIC_SOURCE_INPUTS.json').read_text());utils=pathlib.Path(source['site_packages'])/'jittor/build/utils/__init__.py'
expected=next(r['sha256']for r in source['files']if r['path']==str(utils))

@lru_cache(maxsize=4)
def codes(path):
 raw=path.read_bytes();return compile(raw,str(path),'exec',dont_inherit=True)

def exact_frame(frame,path,name):
 if frame.f_code.co_filename!=str(path)or frame.f_code.co_name!=name:return False
 code=codes(path)
 if name!='<module>':code=next(c for c in code.co_consts if isinstance(c,types.CodeType)and c.co_name==name)
 if name!='<module>' and frame.f_code is not getattr(frame.f_globals.get(name),'__code__',None):return False
 return frame.f_code==code and pathlib.Path(frame.f_globals.get('__file__','')).resolve()==path

def authorize(args,kwargs):
 global _sodium
 if '_sodium'not in globals():
  sp=importlib.util.spec_from_file_location('http955e_exact_sodium_purpose',P/'sodium_purpose.py');_sodium=importlib.util.module_from_spec(sp);sp.loader.exec_module(_sodium)
 _sodium.deny_probe(args,kwargs)
 command=list(args)if isinstance(args,(list,tuple))else args
 bootstrap=[sys.executable,'-B','-m','jittor_utils.bootstrap']
 frames=[];f=inspect.currentframe().f_back
 while f is not None:frames.append(f);f=f.f_back
 inputs=json.loads((P/'SPAWN_PURPOSE_INPUTS.json').read_text())
 compiler=pathlib.Path(inputs['compiler']['path'])
 auxiliary=next((f for f in frames if f.f_code.co_filename==str(compiler)and f.f_code.co_name=='_write_jit_utils_cache_key'),None)
 if auxiliary is not None:
  if os.environ.get('BCAF_PHASE_ROLE')!='qualification':raise ValueError('zero auxiliary import budget outside qualification')
  return admit_auxiliary(command,auxiliary)
 if command==['uname','-p']:
  owner=pathlib.Path(inputs['platform']['path'])
  if hashlib.sha256(owner.read_bytes()).hexdigest()!=inputs['platform']['sha256']:raise ValueError('stdlib uname owner changed')
  def nested(code):
   yield code
   for c in code.co_consts:
    if isinstance(c,types.CodeType):yield from nested(c)
  if not any(f.f_code.co_filename==str(owner)and f.f_code.co_name=='from_subprocess'and f.f_code is getattr(f.f_globals.get('_Processor'),'from_subprocess',None).__code__ and any(f.f_code==c for c in nested(codes(owner)))for f in frames):raise ValueError('foreign uname caller')
  return dict(kind='uname')
 if command==['/sbin/ldconfig','-p']:
  try:return _sodium.authorize(command,kwargs)
  except ValueError:pass
  owner=pathlib.Path(inputs['ctypes_util']['path'])
  if hashlib.sha256(owner.read_bytes()).hexdigest()!=inputs['ctypes_util']['sha256']:raise ValueError('stdlib ldconfig owner changed')
  if not any(exact_frame(f,owner,'_findSoname_ldconfig')and f.f_locals.get('name')=='gomp'for f in frames):raise ValueError('foreign ldconfig caller')
  if kwargs.get('env')!={'LC_ALL':'C','LANG':'C'}:raise ValueError('foreign ldconfig environment')
  return dict(kind='ldconfig')
 if isinstance(command,list) and command and command[0]==json.loads((P/'compiler-candidate/TOOLCHAIN.json').read_text())['python_config']['path']:
  return admit_python_headers(args,kwargs,frames)
 if command==bootstrap:
  return admit_bootstrap(command,kwargs,frames)
 if isinstance(command,list)and len(command)>=2 and command[:2]==[sys.executable,'-c']:
  if os.environ.get('BCAF_PHASE_ROLE')!='qualification':raise ValueError('zero bootstrap Core import budget outside qualification')
  spec=importlib.util.spec_from_file_location('source_purpose_original_probe_gate',P/'bootstrap_gate.py')
  # Keep one persistent gate/counter for the actual original loop.
  global _gate
  if '_gate'not in globals():_gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(_gate)
  admission=_gate.authorize_probe(command,kwargs.get('env'));return dict(kind='bootstrap-probe',admission=admission)
 if type(args)is list and args[:1]==['file']:
  spec=importlib.util.spec_from_file_location('exact_readonly_file_contract',pathlib.Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-bootstrap-corrected-request-20261214/metadata')/'readonly_file_contract.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.admit(args,kwargs)
 if not isinstance(command,str)or kwargs.get('shell')is not True:raise ValueError('unknown subprocess purpose/argv')
 if hashlib.sha256(utils.read_bytes()).hexdigest()!=expected:raise ValueError('original run_cmd owner changed')
 if not any(exact_frame(f,utils,'run_cmd')for f in frames):raise ValueError('native command outside exact original build run_cmd')
 tokens=shlex.split(command)
 tools=json.loads((P/'compiler-candidate/TOOLCHAIN.json').read_text())
 if not tokens or any(x in command for x in(';','&&','||','`','$(','\n')):raise ValueError('foreign build-shell command structure')
 if tokens[0]==tools['cc_path']:
  # Preserve exact source-bound metadata/kernel JIT, reject support/Core rebuilds.
  for index,token in enumerate(tokens):
   if token=='-o':
    if index+1>=len(tokens):raise ValueError('compiler output missing')
    output=pathlib.Path(tokens[index+1]).name
    if output.startswith(('jit_utils_core','jittor_core')) and os.environ.get('BCAF_PHASE_ROLE')!='qualification':raise ValueError('zero Core/auxiliary compilation budget outside qualification: '+output)
    if not pathlib.Path(tokens[index+1]).resolve().is_relative_to(pathlib.Path(os.environ['JITTOR_HOME']).resolve()):raise ValueError('compiler output outside new private home')
 elif tokens[0]==tools['ccec_metadata']['path']and tokens[1:]==['--version']:
  if hashlib.sha256(pathlib.Path(tokens[0]).read_bytes()).hexdigest()!=tools['ccec_metadata']['sha256']:raise ValueError('ccec metadata tool changed')
 elif tokens[0]==tools['python_config']['path']and tokens[1:]in(['--includes'],['--extension-suffix']):
  if hashlib.sha256(pathlib.Path(tokens[0]).read_bytes()).hexdigest()!=tools['python_config']['sha256']:raise ValueError('python-config changed')
 else:raise ValueError('foreign original build tool command')
 # run_cmd is the original immutable command constructor. Its C++ compiler
 # command uses the explicitly admitted cc_path. This gate never admits a
 # foreign caller merely because it supplied a compiler-looking string.
 return dict(kind='original_build_run_cmd')


def admit_auxiliary(args,frame):
 import ast
 info=json.loads((P/'SPAWN_PURPOSE_INPUTS.json').read_text())['compiler'];owner=pathlib.Path(info['path'])
 if hashlib.sha256(owner.read_bytes()).hexdigest()!=info['sha256']or not exact_frame(frame,owner,'_write_jit_utils_cache_key'):raise ValueError('foreign auxiliary source/CodeType/globals')
 g=frame.f_globals;l=frame.f_locals;home=pathlib.Path(os.environ['JITTOR_HOME']).resolve()
 output=pathlib.Path(l['output']);resolved=output.resolve(strict=True)
 if output.is_symlink()or not resolved.is_relative_to(home)or not resolved.name.startswith('jit_utils_core.')or not resolved.name.endswith('.so'):raise ValueError('auxiliary native module outside fresh private cache')
 if pathlib.Path(g['cache_path']).resolve().is_relative_to(home)is False or pathlib.Path(g['jittor_path']).resolve()!=pathlib.Path(source['site_packages'])/'jittor':raise ValueError('auxiliary source/cache roots changed')
 if l['files']!=['src/utils/cache_compile.cc','src/utils/log.cc','src/utils/tracer.cc','src/utils/jit_utils.cc','src/utils/str_utils.cc']:raise ValueError('auxiliary original input file set changed')
 expected=("import sys\nsys.path.insert(0, {module_dir!r})\nimport jit_utils_core\njit_utils_core.cache_compile({cmd!r}, {cache!r}, {jittor!r})\n").format(module_dir=str(resolved.parent),cmd=l['cmd'],cache=g['cache_path'],jittor=g['jittor_path'])
 if args!=[sys.executable,'-c',l['script']]:raise ValueError('auxiliary argv changed')
 validate_auxiliary_script(l['script'],str(resolved.parent),l['cmd'],g['cache_path'],g['jittor_path'])
 if shlex.split(l['cmd'])[0]!=str(P/'compiler-candidate/lease-g++'):raise ValueError('auxiliary compile command lost explicit toolchain')
 stat=resolved.stat()
 if stat.st_uid!=os.getuid()or stat.st_nlink!=1:raise ValueError('foreign auxiliary module ownership/link')
 binding=json.loads(os.environ['F2B_HOST_LEASE'])
 row=dict(kind='ORIGINAL_JIT_UTILS_CORE_ONLY_NOT_FRAMEWORK_JITTOR_CORE',argv=args,script_sha256=hashlib.sha256(l['script'].encode()).hexdigest(),source=info,module=dict(path=str(resolved),sha256=hashlib.sha256(resolved.read_bytes()).hexdigest(),dev=stat.st_dev,ino=stat.st_ino,bytes=stat.st_size),parent=_self_identity(),deadline=binding['deadline'])
 reserve_auxiliary_admission(row,pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR']))
 return dict(kind='auxiliary',admission=row)


def _self_identity():
 spec=importlib.util.spec_from_file_location('auxiliary_admission_real_parent',P/'host_lifecycle.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return h.identity(os.getpid())

def validate_auxiliary_script(script,module_dir,cmd,cache,jittor):
 import ast
 expected=("import sys\nsys.path.insert(0, {module_dir!r})\nimport jit_utils_core\njit_utils_core.cache_compile({cmd!r}, {cache!r}, {jittor!r})\n").format(module_dir=module_dir,cmd=cmd,cache=cache,jittor=jittor)
 if ast.dump(ast.parse(script))!=ast.dump(ast.parse(expected)):raise ValueError('auxiliary script AST changed')
 return True


def reserve_auxiliary_admission(row,directory):
 try:
  with(pathlib.Path(directory)/'AUXILIARY_IMPORT_ADMISSION.json').open('x')as stream:json.dump(row,stream)
 except FileExistsError:raise ValueError('one auxiliary native import allowance already consumed')from None


def admit_python_headers(args,kwargs,frames):
 import subprocess
 info=json.loads((REPAIR/'PREFLIGHT_SOURCE_PINS.json').read_text())
 owner=pathlib.Path(info['preflight']['path'])
 if hashlib.sha256(owner.read_bytes()).hexdigest()!=info['preflight']['sha256']:
  raise ValueError('preflight owner changed')
 tool=info['python_config']
 if hashlib.sha256(pathlib.Path(tool['path']).read_bytes()).hexdigest()!=tool['sha256']:
  raise ValueError('python-config metadata executable changed')
 if type(args)is not list or args!=[tool['path'],'--includes']:
  raise ValueError('preflight python-config list argv changed')
 if kwargs!={'stderr':subprocess.STDOUT,'universal_newlines':True,'stdout':subprocess.PIPE}:
  raise ValueError('preflight python-config Popen conditions/environment changed')
 if os.environ.get('JT_BUILD_PYTHON_CONFIG_PATH')!=tool['path'] or os.environ.get('python_config_path')not in(None,tool['path']):
  raise ValueError('preflight configured python-config environment changed')
 module=sys.modules.get('jittor_utils.preflight')
 if module is None or pathlib.Path(getattr(module,'__file__','')).resolve()!=owner:
  raise ValueError('preflight actual installed module/source missing')
 if not any(exact_frame(f,owner,'check_python_headers') and f.f_globals is module.__dict__ and f.f_locals.get('configured')==tool['path'] for f in frames):
  raise ValueError('foreign preflight function CodeType/globals/caller')
 return dict(kind='python-config-headers',source=info['preflight'],tool=tool)


def admit_bootstrap(command,kwargs,frames):
 """One original public bootstrap, explicit purpose before generic FD gate."""
 binding=json.loads((P/'BOOTSTRAP_BINDING.json').read_text())
 owner=P/'core_and_minimal_validation.py';source=binding['qualification_source_to_rebind']
 if source['path']!=str(owner)or source['realpath']!=str(owner.resolve())or hashlib.sha256(owner.read_bytes()).hexdigest()!=source['sha256']:raise ValueError('qualification bootstrap owner pin changed')
 if os.environ.get('BCAF_PHASE_ROLE')!='qualification' or not any(exact_frame(f,owner,'<module>')for f in frames):raise ValueError('bootstrap outside exact qualification')
 python=binding['python'];public=binding['public_entry']
 if command!=binding['argv']or command!=[sys.executable,'-B','-m','jittor_utils.bootstrap']:raise ValueError('original public bootstrap argv changed')
 if pathlib.Path(sys.executable).resolve()!=pathlib.Path(python['realpath'])or hashlib.sha256(pathlib.Path(sys.executable).read_bytes()).hexdigest()!=python['sha256']:raise ValueError('bootstrap Python identity changed')
 public_path=pathlib.Path(public['path'])
 if str(public_path.resolve())!=public['realpath']or hashlib.sha256(public_path.read_bytes()).hexdigest()!=public['sha256']:raise ValueError('public bootstrap source changed')
 env=kwargs.get('env');lease=os.environ.get('F2B_HOST_LEASE');fd=os.environ.get('F2B_HOST_LEASE_FD')
 if type(env)is not dict or env.get('F2B_HOST_LEASE')!=lease or env.get('F2B_HOST_LEASE_FD')!=fd:raise ValueError('bootstrap lease/environment replaced')
 row=dict(kind='OFFICIAL_BOOTSTRAP_PARENT_NOT_CORE_IMPORT',argv=command,source=source,public_entry=public,parent=_self_identity(),deadline=json.loads(lease)['deadline'])
 target=pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR'])/'BOOTSTRAP_PARENT_ADMISSION.json'
 try:
  with target.open('x')as stream:json.dump(row,stream)
 except FileExistsError:raise ValueError('one public bootstrap transaction allowance already consumed')from None
 return dict(kind='official-bootstrap',admission=row)

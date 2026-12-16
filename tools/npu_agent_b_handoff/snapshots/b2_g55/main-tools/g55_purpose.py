"""Closed G55 ordinary-workflow subprocess admission; no Runtime import."""
import importlib.util,inspect,json,os,pathlib,shlex,sys,types,hashlib,time
D=pathlib.Path(__file__).resolve().parent
C=json.loads((D/'RUN_CONFIG.json').read_text());P=pathlib.Path(C['qualified_phase_root'])
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=load(P/'source_purpose.py','g55_original_source_purposes')
def sodium_gate():
 global _sodium_gate
 if '_sodium_gate'not in globals():_sodium_gate=load(D/'sodium_purpose.py','g55_exact_sodium_metadata')
 return _sodium_gate

def authorize_sodium_role(frames):
 role=os.environ.get('G55_PROCESS_ROLE')
 if role=='registry':return
 if role!='main':raise ValueError('sodium metadata outside main/registry roles')
 owner=sys.modules.get('vllm.model_executor.models.registry');path=pathlib.Path(C['registry_source'])
 if hashlib.sha256(path.read_bytes()).hexdigest()!=C['registry_source_sha256']:raise ValueError('registry source identity changed')
 if owner is None or pathlib.Path(owner.__file__).resolve()!=path.resolve():raise ValueError('genuine registry module absent at main sodium lookup')
 cls=vars(owner).get('_LazyRegisteredModel');fn=vars(cls).get('_save_modelinfo_to_cache')if isinstance(cls,type)else None
 top=compile(path.read_bytes(),str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
 class_code=next(c for c in top.co_consts if isinstance(c,types.CodeType)and c.co_name=='_LazyRegisteredModel')
 code=next(c for c in class_code.co_consts if isinstance(c,types.CodeType)and c.co_name=='_save_modelinfo_to_cache')
 if not isinstance(fn,types.FunctionType)or fn.__code__!=code or fn.__globals__ is not vars(owner):raise ValueError('main registry cache writer implementation changed')
 if not any(f.f_code is fn.__code__ and f.f_globals is vars(owner)and isinstance(f.f_locals.get('self'),cls)for f in frames):raise ValueError('main sodium metadata outside original registry cache writer')

def authorize(args,kwargs):
 command=list(args)if isinstance(args,(list,tuple))else args
 expected=[sys.executable,'-m','vllm.model_executor.models.registry']
 if command==expected:
  assert os.environ.get('G55_PROCESS_ROLE')=='main','registry only from actual main'
  assert kwargs.get('env')is None and not kwargs.get('shell')and kwargs.get('preexec_fn')is None
  owner=sys.modules.get('vllm.model_executor.models.registry');path=pathlib.Path(C['installed_product_target'])/'vllm/model_executor/models/registry.py'
  assert owner is not None and pathlib.Path(owner.__file__).resolve()==path.resolve()
  fn=vars(owner)['_run_in_subprocess'];top=compile(path.read_bytes(),str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
  code=next(c for c in top.co_consts if isinstance(c,types.CodeType)and c.co_name=='_run_in_subprocess')
  assert isinstance(fn,types.FunctionType)and fn.__code__==code and fn.__globals__ is vars(owner)
  frames=[];f=inspect.currentframe().f_back
  while f is not None:frames.append(f);f=f.f_back
  assert any(f.f_code is fn.__code__ and f.f_globals is vars(owner)for f in frames)
  assert vars(owner)['_SUBPROCESS_COMMAND']==expected
  root=D/'execution';receipt=root/'REGISTRY_ADMISSION.json'
  with receipt.open('x')as out:json.dump({'command':command,'parent_pid':os.getpid(),'role':'registry','original_source':str(path)},out)
  return {'kind':'g55-registry'}
 # No bootstrap, Python-cache-key regeneration or arbitrary Python program is admitted.
 if isinstance(command,list)and command and pathlib.Path(command[0]).resolve()==pathlib.Path(sys.executable).resolve():
  raise ValueError('G55 no bootstrap/probe/auxiliary Python child allowance')
 gate=sodium_gate()
 frames=[];f=inspect.currentframe().f_back
 while f is not None:frames.append(f);f=f.f_back
 ct=sys.modules.get('ctypes.util')
 sodium_call=ct is not None and any(gate.exact_function(f,pathlib.Path(gate.PINS['ctypes_util']['path']),'find_library',ct)and f.f_locals.get('name')=='sodium'for f in frames)
 if sodium_call:
  try:
   authorize_sodium_role(frames)
   if command==['/sbin/ldconfig','-p']:return gate.authorize(command,kwargs)
   gate.deny_probe(command,kwargs)
   raise ValueError('unknown sodium subprocess')
  except BaseException as error:
   # Preserve the genuine sodium reason; never replace it with a gomp denial.
   if not isinstance(error,PermissionError):
    out=os.environ.get('F2B_HOST_RECEIPT_DIR')
    if out:
     row={'schema':'G55_SODIUM_ADMISSION_REJECTION_V1','pid':os.getpid(),'role':os.environ.get('G55_PROCESS_ROLE'),'time_ns':time.time_ns(),'command':command,'option_keys':sorted(kwargs),'error_type':type(error).__name__,'error':str(error)}
     with (pathlib.Path(out)/('sodium-reject-%d-%d.json'%(os.getpid(),row['time_ns']))).open('x')as stream:json.dump(row,stream,indent=2)
   raise
 result=base.authorize(args,kwargs)
 assert result and result['kind']in('ldconfig','uname','original_build_run_cmd','python-config-headers','readonly-file')
 if result['kind']=='original_build_run_cmd':
  tokens=shlex.split(args)
  if '-o'in tokens:
   target=pathlib.Path(tokens[tokens.index('-o')+1]).resolve();name=target.name
   assert not name.startswith(('jittor_core','jit_utils_core')),'G55 Core/support module rebuild forbidden'
   if name.startswith(('gen_ops_blas_','blas_')):
    assert os.environ['G55_PROCESS_ROLE']=='prepare'and os.environ['JITTOR_NO_BUILD']=='0','BLAS compile outside one public prepare'
    allowed=('gen_ops_blas_batched_matmul_blas_matmul','blas_batched_matmul_op','blas_matmul_op','blas_runtime')
    assert name.startswith(allowed),'foreign BLAS auxiliary output'
 return result

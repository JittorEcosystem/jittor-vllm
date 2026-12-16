"""Pre-native-import identity checks for the one original jit_utils_core child."""
import atexit,hashlib,importlib.machinery,json,os,pathlib,sys

def attach():
 row=json.loads(os.environ['F2B_AUXILIARY_TOOL_IMPORT']);out=pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR']);saved=json.loads((out/'AUXILIARY_IMPORT_ADMISSION.json').read_text())
 if saved!=row or row['argv']!=list(sys.orig_argv)or row['parent']['pid']!=os.getppid()or row['parent']!=json.loads(os.environ['F2B_HOST_LEASE'])['parent']:raise ValueError('foreign auxiliary admission/argv/parent')
 if 'jit_utils_core'in sys.modules or any(n in sys.modules for n in('jittor','jittor_core','torch','vllm')):raise ValueError('native import before auxiliary lease')
 module=pathlib.Path(row['module']['path']);st=module.stat()
 if module.is_symlink()or dict(dev=st.st_dev,ino=st.st_ino,bytes=st.st_size)!= {k:row['module'][k]for k in('dev','ino','bytes')}or hashlib.sha256(module.read_bytes()).hexdigest()!=row['module']['sha256']:raise ValueError('auxiliary module changed before import')
 spec=importlib.machinery.PathFinder.find_spec('jit_utils_core',[str(module.parent)])
 if spec is None or pathlib.Path(spec.origin)!=module or not isinstance(spec.loader,importlib.machinery.ExtensionFileLoader):raise ValueError('auxiliary native resolution differs')
 observations=[]
 def audit(event,args):
  if event=='import'and args[0]=='jit_utils_core'and args[1]:
   if pathlib.Path(args[1]).resolve()!=module or hashlib.sha256(module.read_bytes()).hexdigest()!=row['module']['sha256']:raise ValueError('foreign auxiliary extension load')
   observations.append(dict(path=args[1],sha256=row['module']['sha256']))
  if event=='import'and args[0].split('.')[0]in('jittor','jittor_core','torch','vllm'):raise ValueError('auxiliary tool child may not import Framework/ACL Core')
 sys.addaudithook(audit)
 with(out/'AUXILIARY_IMPORT_CHILD_LEASE.json').open('x')as stream:json.dump(dict(pid=os.getpid(),parent=os.getppid(),module=row['module'],deadline=row['deadline'],Framework_imports_before_lease=0),stream)
 def finish():
  actual=sys.modules.get('jit_utils_core');success=actual is not None and pathlib.Path(vars(actual).get('__file__','')).resolve()==module and len(observations)==1
  with(out/'AUXILIARY_IMPORT_COMPLETION.json').open('x')as stream:json.dump(dict(pid=os.getpid(),jit_utils_core_import_observed=success,observations=observations,Framework_jittor_core_imports=0),stream)
 atexit.register(finish)

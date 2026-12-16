"""Actual canonical installation metadata/source Host precheck; denies Runtime imports."""
from pathlib import Path
import hashlib,importlib.machinery,importlib.metadata,json,sys,sysconfig
D=Path(__file__).resolve().parent;F=D/'env/lib/python3.11/site-packages';denied=[]
def guard(event,args):
 if event=='import'and args and str(args[0]).split('.')[0]in('jittor','jittor_core','jit_utils_core','torch','torch_npu','acl'):
  denied.append(str(args[0]));raise RuntimeError('Host precheck forbids Runtime import: '+str(args[0]))
 if event in('subprocess.Popen','os.system','os.posix_spawn','os.fork','socket.connect','socket.bind'):raise RuntimeError('Host precheck forbids process/network operation: '+event)
 if event=='ctypes.dlopen'and args and args[0]and any(s in str(args[0]).lower()for s in ('jittor','ascend','torch_npu')):raise RuntimeError('Host precheck forbids accelerator/native load')
sys.addaudithook(guard)
assert Path(sys.prefix)==D/'env'and Path(sysconfig.get_path('purelib'))==F
sys.path.insert(0,str(F))
rows={}
for name in('jittor','jittor-compat','jittor-vllm','vllm','numpy','transformers','httpx','cffi','pyzmq'):
 dist=importlib.metadata.distribution(name);assert Path(dist.locate_file('')).resolve()==F
 rows[name]={'version':dist.version,'root':str(dist.locate_file('')),'origin':json.loads(dist.read_text('direct_url.json'))if dist.read_text('direct_url.json')else None}
for name in('jittor','torch','jittor_vllm','vllm','numpy'):
 spec=importlib.machinery.PathFinder.find_spec(name,[str(F)]);assert spec and Path(spec.origin).resolve().is_relative_to(F)
 rows.setdefault(name,{})['module_source']=spec.origin
from jittor_vllm.acl_installation import verify
verification=verify();assert verification['critical_source_files_checked']==54
import ast
scope=ast.parse((F/'jittor_vllm/acl_scope.py').read_text());commit=next(ast.literal_eval(n.value)for n in scope.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='FRAMEWORK_COMMIT'for t in n.targets));assert commit=='21dbcb6687ef125004f5419cb7901360cbcc1e18'
libs=list((F/'numpy.libs').glob('*openblas*.so'));assert len(libs)==1
assert not denied and not any(n in sys.modules for n in ('jittor','jittor_core','jit_utils_core','torch','torch_npu','acl'))
result=dict(status='PASS_ACTUAL_CANONICAL_PREFIX_METADATA_SOURCE_NO_RUNTIME',interpreter=sys.executable,prefix=sys.prefix,purelib=sysconfig.get_path('purelib'),distributions=rows,installation_guard=verification,BLAS=dict(path=str(libs[0]),sha256=hashlib.sha256(libs[0].read_bytes()).hexdigest()),Runtime_imports=0,Core_builds=0,Core_imports=0,NPU_calls=0,full_entry='NOT_RUN_AUTO_REVIEW',full_Runtime_dependencies='NOT_FULLY_IMPORTED: static metadata/source qualification only')
(D/'ACTUAL_NEW_CANONICAL_HOST_RECEIPT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

from pathlib import Path
import sys,json,hashlib,time
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'site'),'/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/lib/python3.11/site-packages']
denied=[]
def audit(event,args):
 reason=None
 if event=='import'and args and str(args[0]).split('.')[0]in('jittor','torch','jittor_core','torch_npu','acl'):reason='RUNTIME_IMPORT:'+str(args[0])
 if event in('subprocess.Popen','os.system','os.posix_spawn','os.fork','socket.connect','socket.bind'):reason=event
 if event=='ctypes.dlopen'and args and args[0]and any(x in str(args[0]).lower()for x in('jittor_core','ascend','torch_npu')):reason='RUNTIME_DLOPEN:'+str(args[0])
 if reason:denied.append(reason);raise RuntimeError('HOST_RECEPTION_DENIED '+reason)
sys.addaudithook(audit)
from jittor_vllm import acl_installation
x=acl_installation.verify()
assert x['critical_source_files_checked']==55
loaded=[k for k in sys.modules if k.split('.')[0]in('jittor','torch','jittor_core','torch_npu','acl')]
assert not loaded and not denied
out={'schema':'B_HTTP955E_REAL_INSTALLED_IDENTITY_HOST_CHECK_V1','status':'PASS_HOST_RECEIVED_SOURCE_ORIGIN','result':x,'loaded_runtime_modules':loaded,'denied_events':denied,'source':acl_installation.__file__,'source_sha256':hashlib.sha256(Path(acl_installation.__file__).read_bytes()).hexdigest(),'NPU_calls':0,'Core_loads':0,'Core_builds':0,'full_dependency_layout_bound_Host_identity_only_not_HTTP_Runtime_preflight':True}
(R/'ACTUAL_INDEPENDENT_INSTALL_SOURCE_CHECK.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

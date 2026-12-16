"""Actual bounded CPU dependency path using exactly the Worker Host process policy."""
import sys,json,argparse,importlib,traceback,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from native_common import validate_config,read,write,ST
from readonly_host_process import install,audit_process
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
c=validate_config(a.config);a.output.mkdir(exist_ok=False);root=HERE.parent
sys.path[:0]=[c['native_host_overlay']['path'],str(root/'formal-vllm'),str(root/'native-dependencies'),str(ST/'manual-native-npu-20261209/venv/lib/python3.11/site-packages'),c['official_root']]
policy=install(read(HERE/'HOST_READ_CONTRACT.json'),a.output/'host-read-processes')
def audit(event,args):
 if event=='import'and args and str(args[0]).split('.')[0]in('torch_npu','acl','vllm_ascend','jittor','jittor_vllm','jittor_core'):raise RuntimeError('HOST_PREFLIGHT_FORBIDS_PRODUCT_RUNTIME:'+str(args[0]))
 if event=='subprocess.Popen':audit_process(event,args)
 if event in('socket.connect','socket.bind','os.fork','os.posix_spawn'):raise RuntimeError('HOST_PREFLIGHT_FORBIDS_NETWORK_UNKNOWN_SPAWN:'+event)
 if event=='ctypes.dlopen'and args and args[0]and any(s in str(args[0]).lower()for s in('ascend','torch_npu','libcuda','libcudart','libhccl')):raise RuntimeError('HOST_PREFLIGHT_FORBIDS_DEVICE_LIBRARY')
sys.addaudithook(audit);result={'schema':'NATIVE_V4_ACTUAL_HOST_PREFLIGHT_V1','started_ns':time.time_ns(),'same_worker_host_policy':True,'NPU_calls':0,'Core_builds':0,'imports':[]}
try:
 for name in ['cpuinfo','uvloop']:
  m=importlib.import_module(name);result['imports'].append({'name':name,'file':m.__file__})
 result['dependencies']='PASS_GENUINE_CPUINFO_UVLOOP_WITH_EXACT_BOUNDED_HOST_READS'
 sys.path.insert(0,c['official_root'])
 result['original_conftest_host_import']='ENTERING_UNMODIFIED_ORIGINAL_SOURCE'
 conftest=importlib.import_module('tests.conftest')
 assert Path(conftest.__file__).resolve()==Path(c['official_root'])/'tests/conftest.py'
 result['status']='PASS_ORIGINAL_CONFTEST_HOST_IMPORT_NO_NATIVE_RUNTIME'
 result['original_conftest_host_import']='PASS'
 result['original_pytest_collection']='NOT_RUN'
except BaseException as e:
 result.update(status='PARTIAL_HOST_CHAIN_BLOCKED_DEVICE_DISCOVERY'if str(e).startswith('HOST_PREFLIGHT_FORBIDS_PRODUCT_RUNTIME:torch_npu')else'FAIL_HOST_PREFLIGHT',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),original_pytest_collection='NOT_RUN')
 if result['status']=='FAIL_HOST_PREFLIGHT':raise
finally:
 result['finished_ns']=time.time_ns();result['actual_product_device_modules']=[n for n in sys.modules if n.split('.')[0]in('torch','torch_npu','jittor','acl','vllm')];write(a.output/'RESULT.json',result);print(json.dumps(result))

"""Real config/pin/source qualifier only; forbids all Native/device imports."""
import json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
def audit(event,args):
 if event=='import'and args and str(args[0]).split('.')[0]in('torch','torch_npu','jittor','jittor_vllm','jittor_core','acl','vllm','llguidance','xgrammar','tvm_ffi'):raise RuntimeError('Host config check refuses product/runtime import: '+str(args[0]))
 if event in('subprocess.Popen','socket.connect','socket.bind','ctypes.dlopen'):raise RuntimeError('Host config check refuses native loading/process/network')
sys.addaudithook(audit)
from native_common import validate_config,qualify_plugin
for card in(0,1):
 c=validate_config(HERE/('physical'+str(card))/'CONFIG.json');qualify_plugin(c)
 print(json.dumps({'status':'PASS_EXACT_NATIVE_CONFIG_SOURCE_PINS_NO_RUNTIME','physical':card,'pins':len(c['pins']),'overlay_files':len(c['native_host_overlay']['files']),'TVM_FFI_DISABLE_TORCH_C_DLPACK':c['environment']['TVM_FFI_DISABLE_TORCH_C_DLPACK'],'Core_imports':0,'Runtime_calls':0,'original_collect':'NOT_RUN'},indent=2))

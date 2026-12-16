#!/usr/bin/env python3
"""Real original pytest Session; refuses execution without parent FD lease."""
import argparse
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time
import traceback

# -I -S means explicit local code and Native-only site paths, not user site hooks.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native_common import HERE,ST,NODE,PACK_NODE,LIFECYCLE,load,read,read_lease,write,require,qualify_plugin

class DenyJittor(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0]in('jittor','jittor_vllm'):
            raise RuntimeError('Independent Native forbids foreign backend: '+fullname)

def no_network_compile(event,args):
    if event=='subprocess.Popen':
        from readonly_host_process import audit_process
        audit_process(event,args)
    if event in('socket.connect','socket.bind','os.fork','os.posix_spawn'):
        raise RuntimeError('Native one-node scope denies networking/new process/compilation: '+event)
    if event=='ctypes.dlopen'and args and args[0]and any(s in str(args[0]).lower()for s in('libcuda','libcudart')):
        raise RuntimeError('No CUDA Runtime in NPU work')

def execute(c,lease,out):
    reception=HERE.parent
    result={'schema':'ORIGINAL_NATIVE_NODE_RESULT_V3','node_id':c['node_id'],'backend':'NATIVE_TORCH_NPU',
            'physical_device':c['physical_device'],'phase':'BEFORE_NATIVE_IMPORT','original_function_entered':False,
            'reports':[],'collected':[],'input_and_output_metadata':[],'fallback_count':'UNKNOWN','strict_pair_eligible':False,
            'extra_tensor_computation':0,'extra_tensor_data_reads':0,'status':'NOT_RUN_ORIGINAL_TEST'}
    def mark(name):
        result['phase']=name;result.setdefault('phase_timeline',[]).append({'phase':name,'wall_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns()});write(out/'result.json',result)
    mark('BEFORE_NATIVE_IMPORT')
    qualify_plugin(c)
    node=c['node_id'];pack_only=node==PACK_NODE
    plugin_paths=[]if pack_only else[c['native_plugin_target'],c['genuine_triton_target']]
    sys.path[:0]=[c['native_host_overlay']['path']]+plugin_paths+[str(reception/'formal-vllm'),str(reception/'native-dependencies'),str(ST/'manual-native-npu-20261209/venv/lib/python3.11/site-packages'),c['official_root']]
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',JITTOR_TORCH_SHIM='0',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',PYTHONDONTWRITEBYTECODE='1')
    for k in('PYTHONPATH','JITTOR_VLLM_PLATFORM','JT_BACKEND'):os.environ.pop(k,None)
    from readonly_host_process import install
    host_reads=install(read(HERE/'HOST_READ_CONTRACT.json'),out/'host-read-processes')
    sys.meta_path.insert(0,DenyJittor());sys.addaudithook(no_network_compile)
    mark('HOST_CPUINFO_IMPORT_BEGIN')
    import cpuinfo
    import uvloop
    mark('HOST_CPUINFO_IMPORT_END')
    mark('TORCH_IMPORT_BEGIN')
    import torch
    mark('TORCH_IMPORT_END')
    mark('TORCH_NPU_IMPORT_BEGIN')
    import torch_npu
    mark('TORCH_NPU_IMPORT_END')
    require(torch.__version__=='2.10.0+cpu'and torch_npu.__version__=='2.10.0','Actual independent Native version')
    mark('DEVICE_COUNT_BEGIN')
    require(torch.npu.device_count()==1,'One exposed native NPU')
    mark('DEVICE_COUNT_END')
    mark('SET_DEVICE_BEGIN')
    torch.npu.set_device(0)
    mark('SET_DEVICE_COMPLETED')
    # This is the official installed torch-npu mapping, never an invented module.
    # It does not provide vLLM-Ascend kernels or override official test skip marks.
    mark('PUBLIC_MAPPING_IMPORT_BEGIN')
    import torch_npu.contrib.transfer_to_npu
    result.update(phase='PUBLIC_MAPPING_BOUND',mapping_metadata={
        'device_cuda_meta_type':torch.device('cuda').type,
        'cuda_namespace_is_npu':torch.cuda is torch.npu,
        'tensor_cuda_is_tensor_npu':torch.Tensor.cuda is torch.Tensor.npu,
        'mapping_source':torch_npu.contrib.transfer_to_npu.__file__})
    write(out/'result.json',result)
    mark('PUBLIC_MAPPING_BOUND')
    # _apply_patches merges public __all__ attributes into existing modules.
    # Namespace object identity is metadata, never actual compute residency.
    require(torch.Tensor.cuda is torch.Tensor.npu,
            'Official Tensor.cuda must bind to actual public Tensor.npu method')
    require('jittor'not in sys.modules and'jittor_vllm'not in sys.modules,'No compat backend loaded')
    mark('PYTEST_IMPORT_BEGIN')
    import pytest
    mark('PYTEST_IMPORT_END')
    mark('VLLM_PLATFORM_IMPORT_BEGIN')
    from vllm.platforms import current_platform
    mark('VLLM_PLATFORM_IMPORT_END')
    if not pack_only:require(type(current_platform).__module__=='vllm_ascend.platform'and current_platform.device_type=='npu'and current_platform.simple_compile_backend=='eager','Actual official NPU platform and its unmodified eager declaration required')
    else:require('vllm_ascend'not in sys.modules,'Pack-only mode must not load synthetic or incomplete plugin')
    result.update({'node_id':node,'backend':'NATIVE_TORCH_NPU','physical_device':c['physical_device'],
            'native_torch':str(torch.__version__),'torch_source':torch.__file__,'torch_npu_source':torch_npu.__file__,
            'mapping':'OFFICIAL_TORCH_NPU_CONTRIB_TRANSFER_TO_NPU','original_platform_skip_overridden':False,
            'reports':[],'collected':[],'input_and_output_metadata':[],'fallback_count':'UNKNOWN','strict_pair_eligible':False,
            'extra_tensor_computation':0,'extra_tensor_data_reads':0,'runtime_status':'ENTERED_NATIVE_RUNTIME','phase':'ORIGINAL_PYTEST_COLLECT'})
    mark('ORIGINAL_PYTEST_COLLECT')
    class Plugin:
        def pytest_collection_modifyitems(self,session,config,items):
            result['collected']=[i.nodeid for i in items];require(result['collected']==[node],'Exact single original collection')
        def pytest_runtest_logreport(self,report):
            r={'when':report.when,'outcome':report.outcome,'duration':report.duration,'longrepr':str(report.longrepr)if report.failed or report.skipped else None}
            result['reports'].append(r);write(out/'result.json',result)
    official_file=str(Path(c['official_root'])/node.split('::')[0])
    # Passive metadata only at the original function return; no .cpu/.numpy/
    # synchronize or additional tensor calculation, and no mutation of locals.
    def profile(frame,event,arg):
        if frame.f_code.co_filename==official_file and frame.f_code.co_name==node.split('::')[-1]and event=='call':
            result['original_function_entered']=True;mark('ORIGINAL_TEST_CALL')
        if frame.f_code.co_filename==official_file and frame.f_code.co_name==node.split('::')[-1]and event=='return':
            values=[(name,frame.f_locals.get(name))for name in('x','output','expected')]
            if pack_only:
                values.extend((name,frame.f_locals.get(name))for name in('original','packed'))
                values.extend(('result:'+name,v)for name,v in frame.f_locals.get('result',[]))
            for name,v in values:
                if isinstance(v,torch.Tensor):result['input_and_output_metadata'].append({'name':name,'dtype':str(v.dtype),'shape':list(v.shape),'stride':list(v.stride()),'device':str(v.device),'object_id':id(v)})
    old=sys.getprofile();sys.setprofile(profile);start=time.perf_counter()
    try:
        os.chdir(c['official_root'])
        mark('PYTEST_SESSION_BEGIN')
        code=pytest.main(['-q','-s','-p','no:cacheprovider',node],plugins=[Plugin()])
        mark('PYTEST_SESSION_END')
    finally:sys.setprofile(old)
    result.update(pytest_exit=int(code),seconds=time.perf_counter()-start,actual_module_sources={n:getattr(sys.modules[n],'__file__',None)for n in('torch','torch_npu','vllm','vllm._C')if n in sys.modules})
    from pytest_failure_contract import pretest_failure
    stderr_path=out.parent/'worker.stderr'
    with stderr_path.open('rb')as error_stream:
        error_stream.seek(0,2);error_stream.seek(max(0,error_stream.tell()-65536));stderr_tail=error_stream.read().decode(errors='replace')
    failure=pretest_failure(result,stderr_tail)
    if failure is not None:
        result['first_error']=failure;result['failure_class']=failure['failure_class'];write(out/'first_error.json',failure)
    result['host_read_process_receipt']=str(host_reads.out/'HOST_READ_PROCESSES.json')
    reports=result['reports']; phases={r['when']:r for r in reports}
    if any(r['outcome']=='failed'for r in reports):result['status']='NATIVE_ASSERTION_OR_FIXTURE_FAIL_UNVERIFIED_FALLBACK'
    elif any(r['outcome']=='skipped'for r in reports):result['status']='SKIP_NOT_NPU_PASS'
    elif int(code)==0 and set(phases)=={'setup','call','teardown'}and all(r['outcome']=='passed'for r in reports):
        devices=[r['device']for r in result['input_and_output_metadata']]
        result['status']='NATIVE_ASSERTIONS_PASS_EVIDENCE_INCOMPLETE'
        result['observed_original_tensors_all_npu']=bool(devices)and all(d.startswith('npu:')for d in devices)
        write(out/'result.json',result)
        require(result['original_function_entered']and result['observed_original_tensors_all_npu'],'Original function must execute with all observed original tensors resident on actual NPU')
    else:result['status']='BLOCKED_COLLECTION_OR_INCOMPLETE_EXECUTION'
    write(out/'result.json',result);return int(code)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--grant',required=True);p.add_argument('--lease-fd',type=int,required=True);p.add_argument('--lock-fd',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    # Refuse before importing Torch/pytest, even if someone invokes leaf manually.
    c,lease=read_lease(a.lease_fd,a.lock_fd,a.config,a.grant)
    lifetime=load('native_existing_parent_watch',LIFECYCLE)
    import signal
    watch=lifetime.ParentWatch(lease['parent_watch_identity'],shutdown_signal=signal.SIGTERM,deadline=lease['deadline_monotonic'])
    a.output.mkdir(parents=True,exist_ok=False)
    try:return execute(c,lease,a.output)
    except BaseException as exc:
        error={'schema':'NATIVE_FIRST_ERROR_V2','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'status':'FAIL_OR_BLOCKED_NOT_FORMAL_PASS','fallback_count':'UNKNOWN','strict_pair_eligible':False}
        write(a.output/'first_error.json',error)
        prior=a.output/'result.json'
        if prior.exists():
            r=json.loads(prior.read_text());r.update(status='EXECUTION_ERROR_NOT_FORMAL_PASS',first_error=error);write(prior,r)
        raise
    finally:watch.close()
if __name__=='__main__':raise SystemExit(main())

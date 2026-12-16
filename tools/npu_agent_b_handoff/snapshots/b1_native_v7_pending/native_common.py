"""Small stdlib-only Native runner contract. No device imports."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
ST=HERE.parents[1]
NODE='tests/kernels/core/test_activation.py::test_swiglu_limit_func_without_routing_uses_output_buffer'
PACK_NODE='tests/distributed/test_packed_tensor.py::TestUnpackTensor::test_unpack_produces_independent_copies'
LOCK=ST/'npu-test-coordination-20261118/lock-v2-activation-20261129/bindings/B1/lock_binding.py'
GUARD=ST.parent/'worktrees/agent-b-native-witness-boundary-fix-20261209/tools/classified_shared_admission.py'
LIFECYCLE=ST.parent/'worktrees/agent-b-npu4-short-batch-20261209/tools/routine_host_lifecycle.py'
NATIVE=ST/'manual-native-npu-20261209/venv/bin/python'

def require(ok,message):
    if not ok: raise RuntimeError(message)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def read(p):return json.loads(Path(p).read_text())

def write(p,value):
    p=Path(p);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)

def process(pid):
    p=Path('/proc')/str(pid); fields=(p/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'uid':p.stat().st_uid,'start_ticks':int(fields[19]),'session':int(fields[3])}

def validate_config(path):
    path=Path(path).resolve();c=read(path)
    require(c['schema']=='ONE_ORIGINAL_NATIVE_ACTIVATION_CONFIG_V1','Config schema')
    modes={NODE:'OFFICIAL_ASCEND_PLUGIN_ACTIVATION',PACK_NODE:'ORIGINAL_UNPACK_NO_COMPILE_PUBLIC_NATIVE_MAPPING'}
    require(c['node_id']in modes and c['mode']==modes[c['node_id']],'One exact source-qualified frozen original selector and mode')
    require(c['core_builds']==0 and c['runs']==1 and c['retries']==0,'Bounded zero-Core-build budget')
    require(type(c['worker_seconds']) is int and 0<c['worker_seconds']<=600,'Worker deadline')
    require(type(c['device_seconds']) is int and c['worker_seconds']<c['device_seconds']<=900,'Device deadline')
    require(c['physical_device'] in (0,1)and c['physical_pci']=={0:'0000:C1:00.0',1:'0000:C2:00.0'}[c['physical_device']],'Approved physical mapping')
    require(c['minimum_free_mib']>=49152 and c['allowed_idle_contexts']=={},'Retain strict classified guard; no unqualified external contexts')
    require(c['native_python']==str(NATIVE),'Independent existing Native Python')
    require(c['lock_contract_sha256']=='d3e5020cb16c7b2e105e29ba62ff5bb2a60f61bda18b5f193c441f397349b1fe','Exact V2 contract')
    require(c['fallback_policy']=='UNKNOWN_MEANS_EVIDENCE_INCOMPLETE','No invented zero-fallback proof')
    require(c['mapping']=='OFFICIAL_TORCH_NPU_TRANSFER_TO_NPU_REQUIRES_RUNTIME_QUALIFICATION','No fabricated native platform')
    overlay=c['native_host_overlay'];expected_overlay=HERE.parent/'native-v6-terminal-review-20261214/llguidance-reception/site'
    require(overlay['path']==str(expected_overlay)and expected_overlay.resolve(strict=True)==expected_overlay and not expected_overlay.is_symlink(),'Exact genuine Host overlay path')
    require(c['environment'].get('TVM_FFI_DISABLE_TORCH_C_DLPACK')=='1'and 'XGRAMMAR_BUILD_DOCS'not in c['environment'],'Official TVM no-JIT policy and genuine grammar bindings required')
    require(c['max_worker_log_bytes']==16777216,'Finite Native stdout/stderr budget')
    require(overlay['full_original_collect']=='NOT_RUN_REQUIRES_NATIVE_RUNTIME','Host metadata is not complete original collection')
    require(len(overlay['files'])==329 and len({r['path']for r in overlay['files']})==329,'Exact installed grammar overlay inventory')
    for row in overlay['files']:
        require(Path(row['path']).is_relative_to(expected_overlay)and c['pins'].get(row['path'])==row['sha256'],'Overlay file omitted from exact config pins')
    require(c['pins'].get(overlay['receipt']['path'])==overlay['receipt']['sha256'],'Formal overlay receipt not frozen')
    require(read(overlay['receipt']['path'])['status']=='PASS_GENUINE_HOST_IMPORT_ONLY','Original Host overlay reception differs')
    native_site=ST/'manual-native-npu-20261209/venv/lib/python3.11/site-packages'
    required={str(HERE/f)for f in('native_common.py','native_controller.py','native_worker.py','readonly_host_process.py','pytest_failure_contract.py','HOST_READ_CONTRACT.json','host_preflight.py','native_safety.py')}
    required|={str(LOCK),str(GUARD),str(LIFECYCLE),str(Path(c['official_root'])/'tests/conftest.py'),str(Path(c['official_root'])/c['node_id'].split('::')[0]),
               str(native_site/'torch_npu/contrib/transfer_to_npu.py'),str(native_site/'torch_npu/_C.cpython-311-aarch64-linux-gnu.so'),
               str(Path(c['native_plugin_target'])/'vllm_ascend/platform.py'),str(Path(c['native_plugin_target'])/'vllm_ascend/__init__.py')}
    require(required<=set(c['pins']),'Missing required original, native or execution identity pins')
    for p,digest in c['pins'].items():require(Path(p).is_file() and sha(p)==digest,'Source/installed identity changed: '+p)
    return c

def validate_grant(config_path,grant_path):
    c=validate_config(config_path);g=read(grant_path);req=Path(g['request_path'])
    require(g['schema']=='ONE_ORIGINAL_NATIVE_ACTIVATION_ROOT_GO_V1','GO schema')
    require(g['uid']==os.getuid()==10028,'GO owner')
    require(g['config_sha256']==sha(config_path)and g['request_sha256']==sha(req),'Exact config/request binding')
    r=read(req)
    require(r=={'schema':'ONE_ORIGINAL_NATIVE_ACTIVATION_REQUEST_V1','config_sha256':sha(config_path),'node_id':c['node_id'],'physical_device':c['physical_device'],'runs':1,'core_builds':0,'retries':0,'worker_seconds':c['worker_seconds'],'device_seconds':c['device_seconds']},'Exact Request content')
    require(type(g['issued_epoch'])in(int,float)and type(g['expires_epoch'])in(int,float)and g['issued_epoch']<=time.time()<g['expires_epoch'],'GO expired/not yet valid')
    require(g['expires_epoch']-g['issued_epoch']<=86400,'No authorization extension')
    return c,g

def guard_config(c):
    return dict(physical_device=c['physical_device'],physical_pci=c['physical_pci'],user_device=0,
                minimum_free_mib=c['minimum_free_mib'],allowed_idle_contexts=c['allowed_idle_contexts'],
                external_cpu_fraction_limit=.1,own_reported_memory_watch_mib=4096)

def qualify_plugin(c):
    """Source-only: never execute upstream's ModuleType fallback branches."""
    if c['node_id']==PACK_NODE and c['mode']=='ORIGINAL_UNPACK_NO_COMPILE_PUBLIC_NATIVE_MAPPING':
        # Exact original unpack_tensor path has no compile/_C/communication call.
        # Formal vLLM source still executes unchanged, without installing or
        # pretending to provide an Ascend Engine plugin or overriding a skip.
        required=['vllm/distributed/weight_transfer/packed_tensor.py','vllm/distributed/__init__.py']
        for rel in required:require(str(HERE.parent/'formal-vllm'/rel)in c['pins'],'Missing original limited Native pack source pin')
        return
    plugin=Path(c['native_plugin_target'])/'vllm_ascend'
    require(plugin.joinpath('platform.py').is_file(),'Formal Native plugin not installed')
    require(sha(plugin/'platform.py')==c['pins'][str(plugin/'platform.py')],'Formal Native platform source changed')
    triton=Path(c['genuine_triton_target'])/'triton'
    for rel in('experimental/gluon/__init__.py','experimental/gluon/language/__init__.py','language/core.py','backends/ascend/__init__.py'):
        require((triton/rel).is_file(),'BLOCKED_NATIVE_PLUGIN_QUALIFICATION: genuine triton-ascend '+rel+' missing; do not execute upstream stub initialization')
    # Exact source approval is required before accepting a future install.
    require(c.get('genuine_triton_source_approved')is True,'Future Triton source requires exact independent qualification')

def read_lease(fd,lock_fd,config_path,grant_path):
    import stat
    require(stat.S_ISFIFO(os.fstat(fd).st_mode),'Worker requires inherited one-shot parent pipe')
    raw=os.read(fd,32769);os.close(fd);require(0<len(raw)<=32768,'Lease length')
    v=json.loads(raw);c,g=validate_grant(config_path,grant_path)
    require(v['config_sha256']==sha(config_path)and v['grant_sha256']==sha(grant_path),'Lease packet binding')
    require(v['parent_pid']==os.getppid()and process(os.getppid())==v['parent_identity'],'Live exact supervising parent')
    require(v['deadline_monotonic']>time.monotonic()and v['deadline_monotonic']-time.monotonic()<=c['worker_seconds'],'Bounded live lease')
    lock=load('native_existing_v2_worker',LOCK);lock.verify(fd=lock_fd)
    return c,v

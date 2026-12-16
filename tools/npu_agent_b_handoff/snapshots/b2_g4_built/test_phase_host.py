"""Real installed receiver source/ABI plus explicit contract fixtures; no Runtime."""
import copy,hashlib,importlib.util,json,pathlib,sys,time
D=pathlib.Path(__file__).resolve().parent

def audit(e,a):
 if e=='import'and str(a[0]).split('.')[0]in{'jittor','jittor_core','jit_utils_core','torch','vllm','acl','torch_npu'}:raise RuntimeError('Host Runtime import forbidden')
 if e in('socket.connect','socket.bind','os.fork','os.posix_spawn','subprocess.Popen'):raise RuntimeError('Host device/process/network operation forbidden')
sys.addaudithook(audit)
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
builder=load(D/'http_packet_binding.py','actual_new_packet_binding');contract=load(D/'http-tools/group4_contract.py','actual_tight_original_contract')
# Explicit non-executable placeholder only for schema/closed-original-source tests.
core=dict(path=str(D/'private/jittor-home/UNBUILT/jittor_core.cpython-311-aarch64-linux-gnu.so'),sha256='0'*64,stamp_path=str(D/'private/jittor-home/UNBUILT/jittor_core.cpython-311-aarch64-linux-gnu.so.build_stamp.json'),stamp_sha256='0'*64)
c=builder.make_config(0,core,dict(logical_device=0));positive=contract.contract(c);assert len(positive['requests'])==5
checks=['actual_new_HTTP_receiver_closed_original_source_and_tight_outer_contract_accept']
for key,val in [('httpx_timeout_seconds',61),('httpx_max_retries',1),('generated_tokens_max',1153),('original_http_requests_max',6),('original_conversations_max',10),('worker_timeout_seconds',9120),('controller_timeout_seconds',9240),('device_phase_timeout_seconds',9360)]:
 x=copy.deepcopy(c);x[key]=val
 try:contract.contract(x)
 except(AssertionError,ValueError):checks.append(key+'_reject')
 else:raise AssertionError(key)
for physical in(0,1):
 try:builder.bind_core({'status':'PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY','framework_commit':'bcafc8c508d2608ac03a1d7519400bbbc07f387d','fallback_final':0},physical)
 except(AssertionError,KeyError):checks.append('old_Core_candidate_reject_physical%d'%physical)
 else:raise AssertionError('old Core')
assert not any(x in sys.modules for x in('jittor','jittor_core','torch','vllm','acl'));r=dict(status='PASS_NEW_HTTP_PHASE_HOST_CONTRACT_NO_RUNTIME',recorded_ns=time.time_ns(),checks=checks,count=len(checks),original_requests=positive['requests'],placeholder_explicitly_NOT_A_CORE_OR_RUNTIME_RESULT=True,Core_imports=0,Core_builds=0,NPU_calls=0);(D/'HOST_PHASE_REGRESSION.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(status=r['status'],checks=len(checks))))

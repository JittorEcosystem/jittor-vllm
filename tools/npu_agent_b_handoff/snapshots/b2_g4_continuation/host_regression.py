"""Isolated stdlib/source-only regression. Never ACLRuntime, fake modules or execution."""
import ast,copy,hashlib,importlib.util,json,pathlib,sys,time
D=pathlib.Path(__file__).resolve().parent;O=D.parent/'b2-http955e-bootstrap-corrected-request-20261214'
def audit(event,args):
 if event=='import' and str(args[0]).split('.')[0] in {'jittor','jittor_core','jit_utils_core','torch','vllm','acl','torch_npu'}:raise RuntimeError('Host Runtime import forbidden')
 if event in {'socket.connect','socket.bind','os.fork','os.posix_spawn','subprocess.Popen','ctypes.dlopen'}:raise RuntimeError('Host device/process/network/native loading forbidden')
sys.addaudithook(audit)
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def reject(fn):
 try:fn()
 except (AssertionError,ValueError,KeyError):return
 raise AssertionError('negative case accepted')
checks=load(D/'packet_checks.py','continuation_checks');builder=load(D/'http_packet_binding.py','continuation_builder');contract=load(D/'http-tools/group4_contract.py','g4_source_contract')
q=checks.qualified();core,mapping=builder.bind_core(q,0);c=builder.make_config(0,core,mapping)
proof=contract.contract(c);assert len(proof['requests'])==5
cases=['genuine_qualified_receipt_and_core_stamp_hashes','actual_original_five_request_nine_conversation_source_contract']
for key,val in [('httpx_timeout_seconds',61),('httpx_max_retries',1),('Core_builds',1),('Core_loads_max',3),('original_http_requests_max',6),('original_conversations_max',10),('worker_timeout_seconds',961),('controller_timeout_seconds',1021),('device_phase_timeout_seconds',1081)]:
 x=copy.deepcopy(c);x[key]=val;reject(lambda:contract.contract(x));cases.append(key+'_reject')
reject(lambda:builder.bind_core(q,1));cases.append('unqualified_physical1_reject')
# Execute only the real receiver mapping Assert AST against explicit scalar fixtures.
# This is neither a fake Runtime/device nor an invocation of Runtime-facing validator.
source=D/'http-tools/support68_http_workflow.py';tree=ast.parse(source.read_text());matches=[n for n in ast.walk(tree) if isinstance(n,ast.Assert) and "report['acl_mapping']['logical_device']" in ast.unparse(n) and "config['expected_logical_device']" in ast.unparse(n)];assert len(matches)==1
mapping_code=compile(ast.Module(body=matches,type_ignores=[]),str(source),'exec')
for actual,expected,ok in [(0,0,True),(0,1,False),(1,0,False)]:
 fixture=dict(report=dict(acl_mapping=dict(logical_device=actual)),config=dict(expected_logical_device=expected))
 if ok:exec(mapping_code,fixture)
 else:reject(lambda:exec(mapping_code,fixture))
cases+=['physical0_qualified_logical0_accept','mismatched_logical_ordinal_reject_both_directions']
# Genuine nonempty cache comparison, no new files blessed by this test.
cache=checks.qualified_cache_before();old=checks.full_cache_preservation()
for p in [*D.glob('*.py'),*(D/'http-tools').rglob('*.py')]:compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
controller=ast.parse((D/'phase_controller.py').read_text());assert not any(isinstance(n,ast.Constant)and isinstance(n.value,str)and ('core_and_minimal_validation.py' in n.value or n.value=='qualification')for n in ast.walk(controller))
assert c['environment']['JITTOR_HOME']==checks.load('ENVIRONMENT.json')['JITTOR_HOME'] and c['environment']['JT_BUILD_CC_PATH']==q['core']['build_ingredients']['cc_path']
assert c['environment']['JITTOR_NO_BUILD']=='1' and c['core_file']==q['core']['path']
assert not any(x in sys.modules for x in ('jittor','jittor_core','jit_utils_core','torch','vllm','acl'))
source_pins=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())for p in [*D.glob('*.py'),D/'http-tools/support68_http_workflow.py']]
r=dict(tested_sources=source_pins,status='PASS_ISOLATED_HOST_SOURCE_ONLY',recorded_ns=time.time_ns(),cases=cases,count=len(cases),qualified_cache=cache,inherited_old_cache=old,Core_builds=0,Core_imports=0,NPU_calls=0,Runtime_validator_invocations=0,modules_faked=False,physical_variants=[0],mapping_source='actual unchanged qualified receipt SDK queries, not physical/logical equivalence assumption')
(D/'HOST_REGRESSION_RESULT.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))

"""Real phase helpers with explicit non-executable Host grant fixtures; no Runtime."""
import copy,importlib.util,json,pathlib,sys,time,tempfile,types,os
D=pathlib.Path(__file__).resolve().parent
forbidden=[]
def audit(e,a):
 if e=='import'and str(a[0]).split('.')[0]in{'jittor','jittor_core','jit_utils_core','torch','vllm','acl','torch_npu'}:raise RuntimeError('Host Runtime import forbidden')
 if e in('socket.connect','socket.bind','os.fork','os.posix_spawn','subprocess.Popen'):raise RuntimeError('Host Runtime/process forbidden')
sys.addaudithook(audit)
def mod(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
checks=mod(D/'packet_checks.py','actual_grant_checks');c=checks.load('CORE_BUILD_CONTRACT.json');b=checks.load('PHASE_BUDGET.json');now=time.time_ns();go=dict(execution_authorized=True,approved=True,once=True,framework_commit=c['framework_commit'],adapter_commit=c['adapter_commit'],manifest_sha256='m',request_sha256='r',user_authorization_sha256='u',physical_devices=[0],budgets=c['budgets'],phase_limits=b,core_build_attempts=1,core_loads_max=5,retries=0,recorded_delivery_wall_ns=now-1,end_wall_ns=now+86400*10**9-1,shared_admission=dict(physical_device=0,user_device=0,physical_pci='0000:C1:00.0',minimum_free_mib=49152,own_reported_memory_watch_mib=24576,external_cpu_fraction_limit=.1,allowed_idle_contexts={}))
def validate(v):return checks.validate_grant_values(v,c,b,'m','r','u',now)
validate(go);done=['exact_proposed_grant_fixture_accept_NOT_AUTHORITY']
for name,key,value in [('wrong_manifest','manifest_sha256','old'),('wrong_request','request_sha256','old'),('wrong_user','user_authorization_sha256','old'),('old_framework','framework_commit','bcaf'),('old_adapter','adapter_commit','47a'),('unapproved','approved',False),('wrong_device','physical_devices',[3]),('extra_import','core_loads_max',6),('no_build','core_build_attempts',0),('retry','retries',1),('expired','end_wall_ns',now-1),('extension','end_wall_ns',now+86401*10**9),('short_window','end_wall_ns',now+100*10**9)]:
 x=copy.deepcopy(go);x[key]=value
 try:validate(x)
 except(AssertionError,KeyError):done.append(name+'_reject')
 else:raise AssertionError(name)
for key,val in [('physical_pci','0000:C4:00.0'),('minimum_free_mib',1024),('own_reported_memory_watch_mib',65536),('external_cpu_fraction_limit',1),('allowed_idle_contexts',{'2':{}})]:
 x=copy.deepcopy(go);x['shared_admission'][key]=val
 try:validate(x)
 except(AssertionError,KeyError):done.append('shared_'+key+'_reject')
 else:raise AssertionError(key)
shared=mod(D/'shared_admission.py','actual_guard_no_query_fixture')
# Exercise actual exception persistence with a fixture query, never invoke management.
with tempfile.TemporaryDirectory(prefix='http955e-host-guard-',dir=D)as tmp:
 shared.subprocess=types.SimpleNamespace(run=lambda *a,**k:types.SimpleNamespace(stdout='fixture',stderr='',returncode=0));shared.management=lambda *a:dict(processes=[dict(pid=123,memory_mib=8)],physical=0,pci='0000:C1:00.0',free_mib=60000,AICore_pct=0)
 shared.proc=lambda p:dict(uid=999,pid=p,start_ticks=4,command='fixture',state='S',cpu_ticks=0)
 guard=shared.Guard(go['shared_admission'],tmp)
 try:guard.check(prelaunch=True)
 except shared.SharedResourceConflict:pass
 else:raise AssertionError('unknown external process')
 record=json.loads((pathlib.Path(tmp)/'sample-0001.json').read_text());assert record['status']=='BLOCKED_SHARED_RESOURCE'and record['snapshot']['processes'][0]['pid']==123 and record['observed_identities']['123']['uid']==999;done.append('actual_Guard_rejection_preserves_snapshot_identity_NO_QUERY')
assert b['management_queries_max']==b['total_device_stage_seconds_max']//5+8==524 and b['HTTP_management_queries_max']==1080//5+8==224;done.append('phase_and_HTTP_management_bounds_exact')
source=(D/'phase_controller.py').read_text();assert "guard.counter<limits['management_queries_max']"in source and "guard.counter-http_query_origin<limits['HTTP_management_queries_max']"in source;done.append('actual_controller_uses_both_finite_counter_guards')
builder=mod(D/'http_packet_binding.py','actual_builder_current_lock');core=dict(path=str(D/'private/jittor-home/UNBUILT/jittor_core.cpython-311-aarch64-linux-gnu.so'),sha256='0'*64,stamp_path=str(D/'private/jittor-home/UNBUILT/stamp.json'),stamp_sha256='0'*64);cfg=builder.make_config(0,core,dict(logical_device=0));v2=json.loads(pathlib.Path(c['V2_lock']).read_text());assert cfg['kernel_lock']==dict(path=v2['lock']['path'],**v2['lock']['proposed_identity'])and cfg['kernel_lock']['dev']==66;done.append('actual_builder_V2_exact_current_identity_not_legacy61')
r=dict(status='PASS_HOST_GRANT_GUARD_NEGATIVE_REGRESSION',count=len(done),checks=done,Core_builds=0,Core_imports=0,NPU_calls=0,management_queries=0,fixtures_are_NOT_execution_authority=True);(D/'HOST_GRANT_GUARD_REGRESSION.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(status=r['status'],count=len(done))))

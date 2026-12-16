"""Exact independent 955e phase input/grant checks; no Runtime import."""
import hashlib,json,pathlib,time,importlib.util,os
P=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(name):return json.loads((P/name).read_text())
def verify():
 c=load('CORE_BUILD_CONTRACT.json');m=load('RUN_MANIFEST.json')
 assert c['framework_commit']=='955e57ffac13514a4523bb3ee8df35029fc0f1ac'and c['adapter_commit']=='29a074a2f9c8ef882080d850f2a7f702231c6b20'
 for row in m['files']:
  p=pathlib.Path(row['path']);assert p.is_file()and p.stat().st_size==row['bytes']and sha(p)==row['sha256'],row['path']
 assert m['budgets']==load('PHASE_BUDGET.json')and c['budgets']['Core_import_attempts_max']==2
 return c

def validate_grant_values(go,c,b,manifest_sha,request_sha,user_sha,now_ns,require_full_window=True):
 assert go['execution_authorized']is True and go['approved']is True and go['once']is True
 assert go['framework_commit']==c['framework_commit']and go['adapter_commit']==c['adapter_commit']
 assert go['manifest_sha256']==manifest_sha and go['request_sha256']==request_sha
 assert go['user_authorization_sha256']==user_sha
 assert go['physical_devices']==[0]and go['budgets']==c['budgets']and go['phase_limits']==b
 assert go['core_build_attempts']==0 and go['core_loads_max']==2 and go['retries']==0
 assert type(go['recorded_delivery_wall_ns'])is int and type(go['end_wall_ns'])is int and 0<go['end_wall_ns']-go['recorded_delivery_wall_ns']<=86400*10**9
 assert go['recorded_delivery_wall_ns']<=now_ns<go['end_wall_ns']
 if require_full_window:assert go['end_wall_ns']-now_ns>=b['total_outer_wall_seconds_max']*10**9
 policy=go['shared_admission'];physical=go['physical_devices'][0]
 assert policy['physical_device']==physical and policy['user_device']==0 and policy['physical_pci']=={0:'0000:C1:00.0',1:'0000:C2:00.0'}[physical]
 assert policy['minimum_free_mib']==49152 and policy['own_reported_memory_watch_mib']==24576 and policy['external_cpu_fraction_limit']==.1
 assert type(policy['allowed_idle_contexts'])is dict
 for pid,entry in policy['allowed_idle_contexts'].items():
  assert pid.isdecimal()and int(pid)>1 and type(entry['uid'])is int and type(entry['start_ticks'])is int and entry['start_ticks']>0
  assert type(entry['command'])is str and entry['command']and type(entry['maximum_idle_memory_mib'])is int and entry['maximum_idle_memory_mib']>0
 return go

def validate_grant(go,user=None,require_full_window=True):
 # This file is an independent task record written only after actual new approval.
 # It is never generated from a proposed request by this package.
 user=load('USER_AUTHORIZATION.json')if user is None else user
 assert user['approved']is True and user['manifest_sha256']==sha(P/'RUN_MANIFEST.json')and user['request_sha256']==sha(P/'PERMISSION_REQUEST.json')
 assert user['recorded_delivery_wall_ns']==go['recorded_delivery_wall_ns']and user['end_wall_ns']==go['end_wall_ns']
 assert user['physical_devices']==go['physical_devices']and user['shared_admission']==go['shared_admission']
 return validate_grant_values(go,load('CORE_BUILD_CONTRACT.json'),load('PHASE_BUDGET.json'),sha(P/'RUN_MANIFEST.json'),sha(P/'PERMISSION_REQUEST.json'),sha(P/'USER_AUTHORIZATION.json'),time.time_ns(),require_full_window)

def full_cache_preservation():
 bc=P.parent/'b-bcaf-47a-current-phase-request-20261212';sp=importlib.util.spec_from_file_location('prior_stage_readonly_cache_checks',bc/'packet_checks.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);result=m.full_cache_preservation()
 for row in load('PRESERVED_PRIOR_CORES.json'):
  assert sha(row['path'])==row['sha256'],row['path']
 extra=load('EXTRA_PRESERVED_CACHE_INPUTS.json');counts={}
 for name in ('B1','bcaf'):
  item=extra[name];expected={r['path']:(r['bytes'],r['sha256'])for r in item['files']}
  actual={str(p):(p.stat().st_size,sha(p))for root in item['roots']for p in pathlib.Path(root).rglob('*')if p.is_file()}
  assert actual==expected,'unrelated preserved '+name+' cache changed; no automatic reseal'
  counts[name]=len(actual)
 result['additional_preserved_caches']=counts
 return result

def protected():
 rows=load('PRESERVED_PRIOR_CORES.json')
 for row in rows:assert sha(row['path'])==row['sha256']
 return rows

def project_proxies(env):
 for k in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
  if k in os.environ:env[k]=os.environ[k]
 env.update(NO_PROXY='localhost,127.0.0.1,::1',no_proxy='localhost,127.0.0.1,::1',no_grpc_proxy='localhost,127.0.0.1,::1')
 return env


def qualified():
 c=load('CORE_BUILD_CONTRACT.json');path=pathlib.Path(c['qualified_receipt']);receipt=json.loads(path.read_text())
 assert sha(path)==load('QUALIFIED_CACHE_BASELINE.json')['source_receipt']['sha256']
 assert receipt['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY' and receipt['fallback_final']==0
 assert receipt['actual_sdk_mapping']==dict(user_device=0,logical_device=0,physical_device=0,reciprocal=True)
 core=receipt['core'];assert core['source_current'] is True and core['source_commit']==c['framework_commit']
 assert core['sha256']=='1730853857164364beb1a04cbd3aa998fd64eece6e619e92771b736c5606dc02'
 assert sha(core['path'])==core['sha256'] and sha(core['stamp_path'])==core['stamp_sha256']
 return receipt

def qualified_cache_before():
 baseline=load('QUALIFIED_CACHE_BASELINE.json')['files'];root=pathlib.Path(load('ENVIRONMENT.json')['JITTOR_HOME'])
 assert {str(p) for p in root.rglob('*') if p.is_file()}=={r['path'] for r in baseline},'qualified cache membership changed before execution'
 for row in baseline:assert pathlib.Path(row['path']).stat().st_size==row['bytes'] and sha(row['path'])==row['sha256'],row['path']
 return dict(status='PASS_EXACT_GENUINE_BOOTSTRAP_CACHE_INHERITED',files=len(baseline),new_whitelist=False)

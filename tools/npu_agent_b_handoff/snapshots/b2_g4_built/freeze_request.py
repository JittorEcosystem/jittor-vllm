"""Freeze reviewed Host-only controller inputs; this never issues execution authority."""
from pathlib import Path
import hashlib,json,time
D=Path(__file__).resolve().parent;S=D.parent;F=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/lib/python3.11/site-packages');TARGET=D/'site'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def pin(p):
 p=Path(p);assert p.is_file();return dict(path=str(p),realpath=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
# Prior draft evidence stays intact, its unfinished claim is explicitly superseded.
save(D/'FORMAL_REPLACES_PROPOSAL.json',dict(status='FORMAL_CONTROLLER_NOW_IMPLEMENTED_DRAFT_HISTORY_RETAINED',prior_drafts=[pin(Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214')/x)for x in('RUN_MANIFEST.json','PERMISSION_REQUEST.json','FINAL_FREEZE.json')],replacement_entry=str(D/'phase_controller.py'),history_never_authority=True))
files={}
def add(p):
 row=pin(p);files[row['path']]=row
for p in D.glob('*.py'):add(p)
for name in ['CORE_BUILD_CONTRACT.json','PHASE_BUDGET.json','DEVICE_BINDINGS.json','ENVIRONMENT.json','BOOTSTRAP_BINDING.json','HTTP60_BINDING.json','PRESERVED_PRIOR_CORES.json','INDEPENDENT_ENV_LAYOUT.json','SPAWN_PURPOSE_INPUTS.json','PREFLIGHT_SOURCE_PINS.json']:
 add(D/name)
for directory in ('compiler-candidate','lease_site','http-tools','metadata','prepare'):
 for p in(D/directory).rglob('*'):
  if p.is_file()and '__pycache__'not in p.parts and not p.name.endswith(('.stdout','.stderr')):add(p)
for row in load(D/'prepare/STATIC_SOURCE_INPUTS.json')['files']:add(row['path'])
# Genuine complete vLLM installation, torch shim and all actual Adapter Python source.
for directory in ('vllm','torch','jittor-2.0.2.dist-info','jittor_compat-2.0.2.dist-info'):
 for p in(F/directory).rglob('*'):
  if p.is_file()and '__pycache__'not in p.parts:add(p)
for p in TARGET.rglob('*'):
 if p.is_file()and '__pycache__'not in p.parts:add(p)
for p in(F).glob('vllm-*.dist-info/*'):
 if p.is_file():add(p)
add(D/'VERSIONED_RECEPTION_PLAN.json')
add(S/'a-screening-failure-20261213/g55-singleton-source-binding-attribution-20261214/HTTP_SOURCE_PROFILE_READY.json')
add(S/'a-screening-failure-20261213/g55-singleton-source-binding-attribution-20261214/http-artifacts/jittor_vllm-2.0.0.dev6-py3-none-any.whl')
for row in load(D/'PRESERVED_PRIOR_CORES.json'):add(row['path'])
for row in load(D/'compiler-candidate/TOOLCHAIN.json').values():
 if isinstance(row,dict)and isinstance(row.get('path'),str)and Path(row['path']).is_file():add(row['path'])
c=load(D/'CORE_BUILD_CONTRACT.json');add(c['sdk']['set_env_path']);add(c['V2_B_binding']);add(c['V2_lock'])
bc=S/'b-bcaf-47a-current-phase-request-20261212';add(bc/'packet_checks.py');add(bc/'CORE_BUILD_CONTRACT.json')
for name in ('full_cache_baseline','full_cache_bridge_audit'):
 p=load(bc/'CORE_BUILD_CONTRACT.json').get(name)
 if p and Path(p).is_file():add(p)
p=S/'agent-b-simt-admission-reused-20261118/executor/tools/npu_simt_packet.py';add(p)
base=S/'b2-g55-sodium-holder-corrected-20261214/PROSPECTIVE_EXACT_CACHE_POLICY.json'
if not base.exists():base=S/'b2-g55-main-continuation-20261214/PROSPECTIVE_EXACT_CACHE_POLICY.json'
add(base);bp=load(base)
for k in('auditor_source','holder_auditor','strict_holder_auditor'):add(bp[k]['path'])
# Every source/tool pinned in the real Host sodium metadata proof.
import ast
node=next(n for n in ast.parse((D/'sodium_purpose.py').read_text()).body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='PINS'for t in n.targets))
for row in ast.literal_eval(node.value).values():add(row['path'])
h=load(D/'HTTP60_BINDING.json');add(h['original_client']['path']);add(S/'agent-b-simt-admission-reused-20261118/executor/upstream/vllm/examples/template_alpaca.jinja')
for p in [S/'b2-http955e-host-reception-20261214/ROOT_HANDOFF.json',S/'b2-http955e-host-reception-20261214/EXACT_THREE_WHEEL_RECEPTION.json']:add(p)
# Preserve original exact model identity metadata, no download or expensive weights copy.
model=Path(h['public_argv'][1]);assert model.is_dir()
for p in model.rglob('*.json'):add(p)
b=load(D/'PHASE_BUDGET.json')
m=dict(schema='HTTP955E_SINGLETON_EXECUTABLE_FINITE_PHASE_MANIFEST_V1',status='HOST_VERIFIED_PENDING_NEW_DIRECT_APPROVAL_AND_TOOL_REVIEW',framework_commit=c['framework_commit'],adapter_commit=c['adapter_commit'],root=str(D),controller=pin(D/'phase_controller.py'),budgets=b,Core_current_qualification_required=True,private_cache_name=c['private_cache_name'],physical_variants=[0,1],V2_contract=pin(c['V2_lock']),prior_Core_preservation=pin(D/'PRESERVED_PRIOR_CORES.json'),files=sorted(files.values(),key=lambda r:r['path']),dynamic_binding='Only actual new public-bootstrap receipt can bind new Core path/SHA/stamp/source-current and reciprocal SDK ordinal. No preexisting Core is relabelled. After qualification derive HTTP exact RUN_CONFIG and prospective <=64 JITgroups closure before API start.',source_identity_policy='All fixed listed bytes/SHA required; physical realpaths captured for review but runtime source-specific realpath contracts stay active; no synthetic metadata or modules.',receiver_scope=dict(original_httpx_timeout_seconds=60,original_requests=5,original_conversations=9,max_request_tokens_override=False,original_warmup=True,original_shutdown_seconds=60,diagnostic_only=True,counts_as_formal_Support_PASS=False),cache_policy=dict(private_Core_build_only_in_qualification=True,HTTP_Core_builds=0,HTTP_auxiliary_builds=0,prospective_policy_base=pin(base),new_JIT_groups_max=64,new_JIT_bytes_max=134217728,unknown_mutations_rejected=True,no_post_HTTP_dependency_extension=True,temporary_filestore='Only unchanged original exact FileStore/zero model-lock contract; all old short-TMP files protected'),no_execution_authority_embedded=True)
save(D/'RUN_MANIFEST.json',m)
r=dict(schema='HTTP955E_SINGLETON_NEW_CORE_ORIGINAL_HTTP60_PERMISSION_REQUEST_V1',status='PENDING_NEW_DIRECT_USER_APPROVAL_AND_TOOL_REVIEW_NOT_EXECUTED',created_wall_ns=time.time_ns(),manifest=pin(D/'RUN_MANIFEST.json'),framework_commit=c['framework_commit'],adapter_commit=c['adapter_commit'],requested_budgets=b,physical_variants=[0,1],shared_admission=dict(minimum_free_mib=49152,own_reported_memory_watch_mib=24576,external_cpu_fraction_limit=.1,allowed_idle_contexts='Exact fresh UID/start/command/memory observation must be recorded in new USER_AUTHORIZATION and identical ROOT_GO; unknown/active/conflicting/faulted contexts rejected'),scope=['One fresh private ACL public bootstrap transaction and exact original arithmetic probe; one source/current/stamp/ABI/SDK qualification.','One original unchanged five-request/nine-conversation HTTP60 flow and passive source-current timing; original warmup/shutdown and source-bound API/Engine lifecycle.','No QKV/RMS/Generator/extra models/stress tests, no old successful environment writes, no repeated Runtime qualification or workflow.'],budget_basis='1500 build +1080 HTTP envelope=2580s; HTTP600startup+5*60requests+60shutdown=960worker, +60controller +60devicecloseout. Old9360 is B receiver hardcoded outer budget, not official product latency contract.',Core_import_equation='At most2 original bootstrap probe children +1 qualification validator +1 HTTP API +1 EngineCore =5; no registry process; auxiliaryjit_utils at most1 separate during qualification only.',entry=['/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/bin/python','-I','-B',str(D/'phase_controller.py'),'--execute','--root-go',str(D/'ROOT_GO.json')],host_check=['/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/bin/python','-I','-B',str(D/'phase_controller.py'),'--check-only'],authority='No old GO reused. New direct approval recording message receipt time and <=24h expiry, exact M/R SHA and selected physical variant required; formal tool approval and current resource/V2/cache admission mandatory.',stop=['Binding mismatch/expiry/budget exhausted','Shared safety change/unknown external task/low resource or lock identity mismatch','Core build/source-current/SDK/ABI failure','First real workflow error or evidence/cache failure; preserve all receipts, no retry'],actual_Core_builds=0,actual_Core_imports=0,actual_NPU_calls=0)
save(D/'PERMISSION_REQUEST.json',r)
print(json.dumps(dict(manifest_sha256=sha(D/'RUN_MANIFEST.json'),request_sha256=sha(D/'PERMISSION_REQUEST.json'),files=len(files),controller=str(D/'phase_controller.py'))))

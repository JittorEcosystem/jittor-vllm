"""Bind original HTTP60 receiver to one freshly qualified exact Core. Host only."""
from pathlib import Path
import copy,hashlib,json,os,shutil,time
D=Path(__file__).resolve().parent;S=D.parent;O=S/'b2-http955e-bootstrap-corrected-request-20261214';F=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/lib/python3.11/site-packages');T=D/'http-tools';TARGET=O/'site'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def pin(p):p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
def save(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def bind_core(receipt,physical):
 assert physical == 0 and receipt['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY'
 assert receipt['framework_commit']=='955e57ffac13514a4523bb3ee8df35029fc0f1ac'and receipt['fallback_final']==0
 core=receipt['core'];p=Path(core['path']);assert p.resolve().is_relative_to((O/'private/jittor-home').resolve())
 assert core['source_commit']==receipt['framework_commit']and core['source_current']is True
 assert sha(p)==core['sha256']and sha(core['stamp_path'])==core['stamp_sha256']
 mapping=receipt['actual_sdk_mapping'];assert mapping['physical_device']==physical and mapping['user_device']==0 and mapping['reciprocal']is True
 return core,mapping

def make_config(physical,core,mapping,go=None):
 original=S/'b2-existing-http-diagnostic-reception-20261214/packet-v1/RUN_CONFIG.json';c=read(original);oldframework=Path(c['framework_directory']).parent;oldtarget=c['installed_product_target'];oldtools=Path(c['executor_source'])/'tools'
 def mapped(v):
  if isinstance(v,list):return[mapped(x)for x in v]
  if isinstance(v,dict):return{k:mapped(x)for k,x in v.items()}
  if isinstance(v,str):
   return v.replace(str(oldframework),str(F)).replace(oldtarget,str(F)).replace(str(oldtools),str(T)).replace(str(F/'jittor_vllm'),str(TARGET/'jittor_vllm'))
  return v
 c=mapped(c);out=D/'http-packet';private=O/'private'
 v2=read(read(D/'CORE_BUILD_CONTRACT.json')['V2_lock']);c['kernel_lock']=dict(path=v2['lock']['path'],**v2['lock']['proposed_identity'])
 c.update(run_id='http955e-qualified-zero-build-http60-continuation-20261215',product_commit='29a074a2f9c8ef882080d850f2a7f702231c6b20',framework_commit='955e57ffac13514a4523bb3ee8df35029fc0f1ac',executor_source=str(T),installed_product_directory=str(TARGET/'jittor_vllm'),installed_product_target=str(TARGET),framework_directory=str(F/'jittor'),output=str(out/'execution'),physical_device=physical,physical_pci={0:'0000:C1:00.0',1:'0000:C2:00.0'}[physical],user_device=0,expected_logical_device=mapping['logical_device'],core_file=core['path'],core_sha256=core['sha256'],core_stamp=core['stamp_path'],core_stamp_sha256=core['stamp_sha256'],Core_builds=0,Core_loads_max=2,worker_timeout_seconds=960,controller_timeout_seconds=1020,device_phase_timeout_seconds=1080,http_client_timeout_seconds=300,http_shutdown_reserve_seconds=60,http_startup_timeout_seconds=600,management_queries_max=224,management_query_interval_seconds=5,http_time_profile='SUPPORT4_ORIGINAL_HTTPX60_OUTER300_WORKER960_V2',host_helpers=str(T/'supervision_lifecycle.py'),temporary_output_policy=dict(c['temporary_output_policy'],root='/tmp/http955e-bpf-1214'))
 c['host_helpers_sha256']=sha(c['host_helpers']);c['product_payload']={str(p.relative_to(TARGET/'jittor_vllm')):sha(p)for p in sorted((TARGET/'jittor_vllm').rglob('*.py'))}
 env=read(D/'ENVIRONMENT.json');env.pop('JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY',None);env.update(ASCEND_RT_VISIBLE_DEVICES=str(physical),ASCEND_DEVICE_ID='0',JITTOR_VLLM_ACL_PHYSICAL_DEVICES=str(physical),B_ALLOCATED_NPU=str(physical),JITTOR_TORCH_RUNTIME_ROOT=str(private/'shim'),B2_ENGINE_SOURCE_CONFIG=str(out/'RUN_CONFIG.json'),PYTHONPATH=str(TARGET)+':'+str(T/'engine_subprocess_site')+':'+str(F),JT_BUILD_NVCC_FLAGS='',JT_HCCL_LOCAL_RANK='0')
 # Existing qualified runtime paths and safe declared non-secret settings only.
 oldenv=read(original)['environment']
 env.update(HF_HUB_CACHE=oldenv['HF_HUB_CACHE'],B2_WORKFLOW_KIND='http',JITTOR_VLLM_SERVE_EVIDENCE=str(out/'execution'/Path(oldenv['JITTOR_VLLM_SERVE_EVIDENCE']).name),JITTOR_VLLM_SERVE='0',TMPDIR='/tmp/http955e-bpf-1214')
 for key in ('SHELL','LANG','LC_ALL','LD_LIBRARY_PATH','ASCEND_HOME_PATH','ASCEND_TOOLKIT_HOME','ASCEND_OPP_PATH','ASCEND_AICPU_PATH','VLLM_NO_USAGE_STATS','JITTOR_TORCH_DEPLOY_OPTIONAL_STUBS','JITTOR_TORCH_SKIP_EXT_BUILD','VLLM_CACHE_ROOT','PYTHONUNBUFFERED'):
  if key in oldenv and key not in env:env[key]=oldenv[key]
 libs=S/'b2-support68-9d21-host-reception-20261203/lib';env['LD_LIBRARY_PATH']=str(libs)+':'+env.get('LD_LIBRARY_PATH','');c['environment']=env
 c['http_receiver_hook']['path']=str(T/'engine_subprocess_site/sitecustomize.py');c['http_receiver_hook']['sha256']=sha(c['http_receiver_hook']['path'])
 c['worker_command']=['/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/bin/python','-B',str(T/'received_engine_worker.py'),'--config',str(out/'RUN_CONFIG.json')]
 c['received_entry']=str(T/'run_public_tensorizer.py');c['received_entry_sha256']=sha(c['received_entry']);c['public_launcher_source']=str(TARGET/'jittor_vllm/acl_upstream.py');c['public_launcher_sha256']=sha(c['public_launcher_source'])
 c['http_process_contract']['acl_async_source']=str(TARGET/'jittor_vllm/acl_async.py')
 for row in c['http_process_contract']['lifecycle_sources']:row.update(sha256=sha(row['path']))
 for row in c['group4_contract_sources']:row.update(sha256=sha(row['path']))
 c['classified_shared_admission']=dict(c['classified_shared_admission'],physical_device=physical,physical_pci=c['physical_pci'],user_device=0)
 c['classified_shared_admission']['allowed_idle_contexts']=copy.deepcopy(go['shared_admission']['allowed_idle_contexts'])if go else{}
 c['http_receiver_hook']['sha256']=sha(c['http_receiver_hook']['path'])
 c['core_current_passive_counter']['source_path']=str(F/'jittor/build/compiler.py');c['core_current_passive_counter']['source_sha256']=sha(F/'jittor/build/compiler.py')
 # Rebind counter module's existing strict source record recursively.
 def refresh(v):
  if isinstance(v,dict):
   if isinstance(v.get('path'),str)and 'sha256'in v and Path(v['path']).is_file():v['sha256']=sha(v['path']);v.update(bytes=Path(v['path']).stat().st_size)if'bytes'in v else None
   for x in v.values():refresh(x)
  elif isinstance(v,list):
   for x in v:refresh(x)
 refresh(c)
 c['registry_preexisting_modelinfo']['path']=str(private/'vllm-cache/modelinfos/vllm-model_executor-models-opt-OPTForCausalLM.json')
 c['compiler_lock_file']=str(Path(core['path']).parents[2]/'jittor.lock');c['cache_roots']=[str(private/'jittor-home'),'/tmp/http955e-bpf-1214']
 c['allowed_new_cache_roots']=[str(Path(core['path']).parent/'jit')]
 c['official_shim_files']=[]
 return c

def materialize(receipt,physical,go=None):
 core,mapping=bind_core(receipt,physical);c=make_config(physical,core,mapping,go);out=D/'http-packet';out.mkdir(exist_ok=False)
 # Original genuine registry cache bytes, validated against the exact original cached file.
 original=read(S/'b2-existing-http-diagnostic-reception-20261214/packet-v1/RUN_CONFIG.json')['registry_preexisting_modelinfo'];src=Path(original['path']);assert sha(src)==original['sha256'];dst=Path(c['registry_preexisting_modelinfo']['path']);dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert sha(dst)==original['sha256'],'existing genuine registry cache differs'
 else:shutil.copy2(src,dst)
 save(out/'RUN_CONFIG.json',c)
 return c,out

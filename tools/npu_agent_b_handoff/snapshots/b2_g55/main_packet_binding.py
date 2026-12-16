"""Bind one original G55 workflow to the newly qualified private Core; no Runtime import."""
from pathlib import Path
import copy,hashlib,json
D=Path(__file__).resolve().parent;M=D/'main-tools';F=D/'env/lib/python3.11/site-packages'
OLD=D.parent/'b2-g55-80ce-checkpoint-retest-20261214'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def save(p,v):
 with Path(p).open('x')as stream:json.dump(v,stream,indent=2);stream.write('\n')
def pin(p):return dict(path=str(p),sha256=sha(p))
def prepare(qualified,go):
 assert qualified['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY'and qualified['framework_commit']==read(D/'CORE_BUILD_CONTRACT.json')['framework_commit']
 core=qualified['core'];root=Path(core['path']).parent;assert root.resolve().is_relative_to((D/'private/jittor-home').resolve())
 assert sha(core['path'])==core['sha256']and sha(core['stamp_path'])==core['stamp_sha256']and qualified['fallback_final']==0
 assert qualified['BLAS_qualification']['status']=='PASS'
 c=read(OLD/'RUN_CONFIG.json');oldF=str(Path(c['framework_directory']).parent);oldProduct=str(Path(c['installed_product_directory']).parent);oldCore=str(Path(c['core_file']).parent);oldPhase=c['qualified_phase_root'];oldCache=c['environment']['JITTOR_HOME']
 mapping={oldProduct:str(F),oldF:str(F),str(OLD):str(M),oldCore:str(root),oldPhase:str(D),oldCache:str(D/'private/jittor-home')}
 def mapped(v):
  if isinstance(v,str):
   for a,b in mapping.items():v=v.replace(a,b)
   return v
  if isinstance(v,list):return[mapped(x)for x in v]
  if isinstance(v,dict):return{k:mapped(x)for k,x in v.items()}
  return v
 c=mapped(c);physical=go['physical_devices'][0];contract=read(D/'CORE_BUILD_CONTRACT.json');c.update(run_id='g55-21db-offline-main-20261214',framework_commit=contract['framework_commit'],product_commit=contract['adapter_commit'],adapter_commit=contract['adapter_commit'],qualified_phase_root=str(D),core_file=core['path'],core_sha256=core['sha256'],core_stamp=core['stamp_path'],core_stamp_sha256=core['stamp_sha256'],qualified_Core=core,physical_device=physical,output=str(M/'execution/main'),installed_product_directory=str(F/'jittor_vllm'),installed_product_target=str(F),framework_directory=str(F/'jittor'),prepared_evidence=str(D/'execution/qualification/CORE_VALIDATION_RESULT.json'),config_status='DYNAMIC_ACTUAL_NEW_CORE_QUALIFICATION_AND_BLAS_BEFORE_MAIN',previous_cache_after=None,previous_result=None)
 c['environment']=dict(c['environment'],**read(D/'ENVIRONMENT.json'))
 c['environment'].update(ASCEND_RT_VISIBLE_DEVICES=str(physical),ASCEND_DEVICE_ID='0',JITTOR_VLLM_ACL_PHYSICAL_DEVICES=str(physical),B_ALLOCATED_NPU=str(physical),G55_PROCESS_ROLE='main',B2_ENGINE_SOURCE_CONFIG=str(M/'RUN_CONFIG.json'),G55_CONFIG=str(M/'RUN_CONFIG.json'),JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY='0',JITTOR_VLLM_ACL_BASIC_ENGINE='0',VLLM_ENABLE_V1_MULTIPROCESSING='0',JITTOR_VLLM_ACL_POOLING_ENGINE='0',JITTOR_VLLM_ACL_JINA_ENGINE='0',PYTHONPATH=str(M/'lease_site')+':'+str(F),TMPDIR='/tmp/g55-21db-1214')
 c['main_command']=[str(D/'env/bin/python'),'-B',str(M/'g55_worker.py'),'--mode','main'];c['worker_command']=c['main_command'];c['received_entry']=str(M/'run_official_embed.py');c['received_entry_sha256']=sha(c['received_entry']);c['product_payload']={str(p.relative_to(F/'jittor_vllm')):sha(p)for p in sorted((F/'jittor_vllm').rglob('*.py'))}
 c['registry_source']=str(F/'vllm/model_executor/models/registry.py');c['registry_source_sha256']=sha(c['registry_source'])
 for key in ['original_score_processor','original_pooling_offline','original_maxsim_source']:c[key]=mapped(read(OLD/'RUN_CONFIG.json')[key])
 for row in c['observer_runtime_sources'].values():row['sha256']=sha(row['path'])
 policy=mapped(read(OLD/'PROSPECTIVE_EXACT_CACHE_POLICY.json'));policy['Framework']=c['framework_commit'];policy['Adapter']=c['adapter_commit'];policy['Core']=pin(core['path']);policy['stamp']=pin(core['stamp_path']);policy['jit_directory']=str(root/'jit')
 policy['compiler']=pin(D/'compiler-candidate/lease-g++')
 for k in ['toolchain','frozen_generators','BLAS_sources']:
  for row in policy[k]:row['sha256']=sha(row['path'])
 policy['BLAS_library']=pin(c['environment']['JT_BUILD_BLAS_LIB_PATH'])
 helpers=list(root.glob('jit_utils_core.*.so'));assert len(helpers)==1;policy['Core_jit_utils']=[pin(helpers[0])]
 original=read(OLD/'PROSPECTIVE_EXACT_CACHE_POLICY.json');deps={}
 for old,expected in original['dependency_sha256'].items():
  new=mapped(old);p=Path(new)
  if p.is_relative_to(root):
   # Only actual, already source-qualified build/BLAS products may seed the PRE-main baseline.
   assert p.is_file()and p.stat().st_uid==10028 and not p.is_symlink();deps[new]=sha(p)
  else:assert p.is_file()and sha(p)==expected,'fixed prebound dependency changed: '+new;deps[new]=expected
 for p in root.rglob('*'):
  if p.is_file():assert not p.is_symlink()and p.stat().st_uid==10028;deps[str(p)]=sha(p)
 policy['G55_prebound_provenance']={'original_policy':pin(OLD/'PROSPECTIVE_EXACT_CACHE_POLICY.json'),'actual_new_qualification':pin(D/'execution/qualification/CORE_VALIDATION_RESULT.json'),'binding_scope':'New products prebound before main only, never post-run extension'}
 policy['dependency_sha256']=deps;policy['status']='ACTUAL_QUALIFIED_CORE_BLAS_PRE_MAIN_EXACT_POLICY_NO_POST_EXTENSION';policy['enabled']=False;policy['prospective_reception']={'qualification':pin(D/'execution/qualification/CORE_VALIDATION_RESULT.json'),'scope':'Only actual source-current newCore/BLAS and prebound fixed system/source files frozen before main; no post-main extension','full_actual_stage_approval_required':True}
 save(M/'PROSPECTIVE_EXACT_CACHE_POLICY.json',policy);c['cache_policy']=pin(M/'PROSPECTIVE_EXACT_CACHE_POLICY.json');save(M/'RUN_CONFIG.json',c)
 return c

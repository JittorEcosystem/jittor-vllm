"""Versioned parent-derived exact grant bridge. No user authority is created here.

Production only enters through activate()/validate_derived(), which require an
actual directly approved finite parent. Pure structural helpers are Host-testable
but their results are not accepted as authority by the production controller.
"""
from pathlib import Path
import fcntl, hashlib, importlib.util, json, os, sqlite3, time
HERE=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b1-parent-producer-refill-v4-20261215')
spec=importlib.util.spec_from_file_location('preserved_parent_bridge',HERE/'legacy_parent_derived_binding.py')
bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
need=bridge.need;digest=bridge.digest;canonical=bridge.canonical
def require_production_readiness(parent=None,parent_sha=None):
 need(parent is not None and parent_sha is not None,'PRODUCTION_NOT_GRANTED: genuine finite parent qualification-trial binding required')
 request=read(parent['request']['path']);trial=request.get('qualification_trial')
 need(trial=={'allowed':True,'formal_pass':False,'scope':'finite reviewed original nodes only','Core_builds':0,'requires_Root_Host_review':True,'requires_tool_approval':True},'qualification trial not explicitly approved in exact Request')
 receipt=read(exact_pin(parent['root_qualification_receipt']))
 need(receipt.get('schema')=='ROOT_REVIEWED_SCREENING_PARENT_QUALIFICATION_TRIAL_V1'and receipt.get('request_sha256')==parent['request']['sha256']and receipt.get('manifest_sha256')==parent['manifest']['sha256']and receipt.get('Host_gates')=='PASS'and receipt.get('source_review')=='PASS','Root qualification receipt absent/different')
 for item in receipt['Host_evidence']:exact_pin(item)

def read(p):return json.loads(Path(p).read_text())
def pin(p):return {'path':str(Path(p).resolve(strict=True)),'sha256':digest(p)}
def exact_pin(row):
 p=Path(row['path']);need(p.is_absolute()and p.resolve(strict=True)==p and not p.is_symlink()and p.stat().st_uid==os.getuid()and digest(p)==row['sha256'],'binding identity differs');return p

def validate_parent(parent_path):
 parent,parent_sha=bridge.validate_parent(parent_path)
 request=read(parent['request']['path']);manifest=read(parent['manifest']['path'])
 need(parent.get('base_config')==manifest['pins'][0],'parent base config not Manifest-bound')
 need(parent['physical_devices']==request['physical_devices']==[0,1]and type(parent.get('selected_physical_device'))is int and parent['selected_physical_device']in parent['physical_devices'],'parent physical binding differs')
 paths=request['derived_state_paths']
 need(parent['stage_output']==paths['stage_output']and parent['cumulative_ledger_path']==paths['cumulative_ledger_path'],'parent persistent state path differs')
 frozen={p['path']:p['sha256']for p in manifest['pins']}
 for row in parent['scheduler_sources']:
  exact_pin(row);need(frozen.get(row['path'])==row['sha256'],'parent scheduler source not Manifest bound')
 for name in ('continuous_parent.py','parent_controller_adapter.py','legacy_parent_derived_binding.py','child_source_contract.py','produce_child_drafts.py'):
  need(any(r['path']==str(HERE/name)for r in parent['scheduler_sources']),'required scheduler source missing')
 return parent,parent_sha

def legacy_fields(cfg,config_path):
 return dict(schema='GENERIC_NPU_SCREENING_GRANT_V1',config_sha256=digest(config_path),execution_authorized=True,
  Core_builds=0,max_nodes=cfg['max_nodes'],max_batches=cfg['max_batches'],max_core_imports=cfg['max_core_imports'],
  physical_devices=cfg['physical_devices'],device_seconds=cfg['device_seconds'])

def validate_child_scope(parent,parent_sha,draft_path):
 """Structure-only half of integration; parent authorization is the caller's job."""
 d=read(draft_path);cfg,request=bridge.validate_draft(d)
 need(d['candidate']==parent['candidate']and d['Core']==parent['Core'],'parent candidate/Core mismatch')
 need(d['parent_request']==parent['request'],'wrong parent Request')
 request=read(parent['request']['path'])
 need(set(d['nodes'])<=set(request['initial_source_reviewed_new_nodes']),'child outside approved finite inventory scope')
 allowed=request['parent_derived_child_policy']['source_review_pins']
 need(cfg['parent_review_inputs']and all(r in allowed for r in cfg['parent_review_inputs']),'child review not approved source scope')
 if request['parent_derived_child_policy'].get('derived_descriptor_mode')!='DETERMINISTIC_REVIEWED_REFILL_V4':
  need(digest(draft_path)in parent['qualified_descriptor_sha256'],'child not in exact approved descriptor list')
 need(cfg['worker_seconds']<=parent['limits']['max_worker_seconds'],'child worker widened')
 need(cfg['max_batches']==cfg['max_core_imports']==1 and cfg['device_seconds']<=3600,'child budget widened')
 need(cfg['physical_devices'][0]in parent['physical_devices'],'unapproved physical device')
 need(type(parent.get('selected_physical_device'))is int and d['physical_device']==parent['selected_physical_device'],'child differs from parent selected physical device')
 need(cfg['prelaunch_wait']['max_wait_seconds']<=parent['limits']['max_resource_wait_seconds_total'],'child wait widened')
 need(d['source_qualification']==cfg['parent_child_source_review'],'child source review mismatch')
 # Freeze the executable/bootstrap boundary too: source-approved node IDs alone
 # must not authorize a substituted Python executable or arbitrary child entry.
 manifest=read(parent['manifest']['path']);base_item=manifest['pins'][0];exact_pin(base_item);base=read(base_item['path'])
 for key in ('python','executor','executor_commit','snapshot','tools','framework_directory','Core','stamp','cached_helper','kernel_lock','lock_binding','lock_contract_sha256','cache_roots','native_cache_roots','runtime_jit_contract','uid','host','host_pid_namespace'):
  need(cfg[key]==base[key],'child changes frozen execution field: '+key)
 child_root=Path(d['config']['path']).parents[1]
 layout=request['derived_state_paths'];expected=Path(layout['child_directory_parent'])/(layout['child_directory_prefix']+('%0*d'%(layout['ordinal_width'],d['parent_packet_ordinal'])))
 need(child_root==HERE or child_root==expected,'child output root outside finite Request producer layout')
 need(cfg['output']==str(child_root/('physical%d'%d['physical_device'])/'run'),'child output suffix differs')
 need(cfg['parent_legacy_entry']==pin_with_bytes(HERE/'runtime/host_check_entry.py'),'child substitutes shared Manifest-bound legacy entry')
 frozen={r['path']:r['sha256']for r in manifest['pins']}
 for source in (child_root/'runtime').glob('*.py'):
  shared=HERE/'runtime'/source.name
  need(frozen.get(str(shared))==digest(source)==digest(shared),'unbound or changed shared Controller/Worker runtime source')
 actual={r['path']:r['sha256']for r in cfg['pins']}
 need(all(actual.get(r['path'])==r['sha256']for r in base['pins']),'base immutable pins omitted')
 expected_env=dict(base['environment'])
 for k in ('ASCEND_RT_VISIBLE_DEVICES','JITTOR_VLLM_ACL_PHYSICAL_DEVICES','B_ALLOCATED_NPU'):expected_env[k]=str(d['physical_device'])
 need(cfg['environment']==expected_env,'unreviewed environment change')
 expected_shared=dict(base['classified_shared_admission']);expected_shared['physical_device']=d['physical_device'];expected_shared['physical_pci']={0:'0000:C1:00.0',1:'0000:C2:00.0'}[d['physical_device']]
 need(cfg['classified_shared_admission']==expected_shared,'unapproved shared admission change')
 if cfg.get('parent_cache_transition'):validate_cache_transition(cfg)
 else:need(cfg['baseline']==base['baseline']and cfg['cache_receipt']==base['cache_receipt'],'unapproved cache baseline change')
 from child_source_contract import proof_for
 proof_for(cfg)

 return d,cfg,request

def ledger_context(parent,parent_sha):
 path=Path(parent['cumulative_ledger_path']);need(path.is_absolute()and path.parent.resolve(strict=True)==path.parent and path.parent.stat().st_uid==os.getuid(),'parent ledger path invalid')
 if path.exists():need(path.resolve()==path and not path.is_symlink()and path.stat().st_uid==os.getuid(),'foreign ledger')
 return path

def reserve_and_bind(parent,parent_sha,draft_path,ledger_path):
 """Requires already authenticated parent; returns exact legacy fields, not a GO.

 Used by activate() after public validate_parent. Host tests use explicit
 HOST_TEST_NOT_AUTHORITY contexts and never serialize a production grant.
 """
 d,cfg,request=validate_child_scope(parent,parent_sha,draft_path)
 need(str(ledger_path)==str(ledger_context(parent,parent_sha)),'alternate cumulative ledger')
 need(time.time()+cfg['device_seconds']<parent['expires'],'insufficient parent wall remaining')
 reservation=bridge.reserve_accounting_only(ledger_path,parent_sha,parent['limits'],ordinal=d['parent_packet_ordinal'],nodes=d['nodes'],candidate=d['candidate'],core_sha=d['Core']['sha256'],physical=d['physical_device'],seconds=cfg['device_seconds'],wait_seconds=cfg['prelaunch_wait']['max_wait_seconds'])
 grant=legacy_fields(cfg,d['config']['path']);grant.update(request_sha256=d['request']['sha256'],
  not_before=parent['not_before'],expires=parent['expires'],user_authority_evidence=parent['direct_user_approval'],
  parent_derived={'schema':'EXACT_PARENT_DERIVED_LEGACY_BINDING_V3','parent_sha256':parent_sha,
  'draft':pin(draft_path),'ledger_path':str(ledger_path),'reservation_key':reservation['child_key'],
  'candidate':cfg['candidate'],'Core':cfg['Core']})
 return grant,reservation

def validate_reservation(parent,parent_sha,grant,cfg,config_path):
 """Revalidate immutable grant and transactional reservation; never reserve twice."""
 b=grant['parent_derived'];dpath=exact_pin(b['draft']);d,c,_=validate_child_scope(parent,parent_sha,dpath)
 need(c=={k:v for k,v in cfg.items()if not k.startswith('_')}and d['config']==pin_with_bytes(config_path),'different child config')
 need(b['parent_sha256']==parent_sha and b['candidate']==cfg['candidate']and b['Core']==cfg['Core'],'derived identity changed')
 need(all(canonical(grant.get(k))==canonical(v)for k,v in legacy_fields(cfg,config_path).items()),'legacy exact fields differ')
 need(grant['request_sha256']==d['request']['sha256']and grant['user_authority_evidence']==parent['direct_user_approval'],'grant Request/authority mismatch')
 need(grant['not_before']==parent['not_before']and grant['expires']==parent['expires'],'child expiry widened')
 path=ledger_context(parent,parent_sha);need(b['ledger_path']==str(path),'ledger reset attempt')
 con=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
 try:
  row=con.execute('SELECT sha,limits FROM parent_identity WHERE singleton=1').fetchone();need(row==(parent_sha,canonical(parent['limits'])),'parent ledger identity differs')
  row=con.execute('SELECT ordinal,nodes,physical,seconds,wait,imports FROM reservations WHERE key=?',(b['reservation_key'],)).fetchone()
  expected=(d['parent_packet_ordinal'],canonical(d['nodes']),d['physical_device'],cfg['device_seconds'],cfg['prelaunch_wait']['max_wait_seconds'],1)
  need(row==expected,'exact reservation missing/altered')
 finally:con.close()
 return {'parent_sha256':parent_sha,'reservation_key':b['reservation_key'],'exact_legacy_validation':True}

def pin_with_bytes(p):
 r=pin(p);r['bytes']=Path(p).stat().st_size;return r

def load_exact_cache_validator(binding):
 """One actual path+SHA-qualified module instance for recursive chain guards."""
 import sys,importlib.util
 path=exact_pin(binding);key='_b1_exact_cache_transition_'+hashlib.sha256((str(path)+'\0'+binding['sha256']).encode()).hexdigest()
 if key in sys.modules:
  module=sys.modules[key]
  need(Path(module.__file__).resolve(strict=True)==path and module.__spec__.origin==str(path)and digest(path)==binding['sha256'],'cached validator origin/source changed')
  method=getattr(module,'verify_transition',None)
  need(callable(method)and Path(method.__code__.co_filename).resolve(strict=True)==path,'cached validator callable origin changed')
  return module
 spec=importlib.util.spec_from_file_location(key,path);module=importlib.util.module_from_spec(spec);sys.modules[key]=module
 try:spec.loader.exec_module(module)
 except BaseException:
  sys.modules.pop(key,None);raise
 need(digest(path)==binding['sha256'],'validator changed during load')
 return module

def validate_cache_transition(cfg):
 import importlib.util
 item=cfg['parent_cache_transition'];policy=exact_pin(item['policy']);validator=exact_pin(item['validator'])
 bound=item['parent_binding'];parent,parent_sha=validate_parent(exact_pin(bound['parent']))
 request=read(parent['request']['path'])
 need(request.get('cache_transition_policy')==item['policy']and request.get('cache_transition_validator')==item['validator'],'cache policy/validator not Request-bound')
 module=load_exact_cache_validator(item['validator'])
 actual=module.verify_transition(str(policy),item['policy']['sha256'],bound,item['previous_safe_cache_info'])
 need(actual==item['verified_response']==read(exact_pin(item['receipt'])),'cache receipt differs from independent original audit')
 need(actual.get('activation_allowed')is True and actual.get('schema')=='PARENT_VALIDATED_SAFE_CHILD_POST_CACHE_V1'and actual.get('current_parent_sha')==parent_sha,'cache transition not activated')
 need(cfg['baseline']==actual['new_baseline']and cfg['cache_receipt']==item['receipt'],'config cache transition fields differ')
 return actual

def activate(parent_path,draft_path,grant_path):
 parent,parent_sha=validate_parent(parent_path)
 require_production_readiness(parent,parent_sha)
 need(parent.get('schema')=='APPROVED_FINITE_SCREENING_PARENT_DERIVATION_V2','genuine parent required')
 parent_pin=pin(parent_path)
 # O_EXCL prevents a second physical variant or overwritten binding. Reservation
 # is conservative: errors after reservation never release/retry the budget.
 out=Path(grant_path);need(not out.exists(),'derived binding already exists')
 grant,reservation=reserve_and_bind(parent,parent_sha,draft_path,ledger_context(parent,parent_sha))
 grant['parent_derived']['parent']=parent_pin
 fd=os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 with os.fdopen(fd,'w')as f:json.dump(grant,f,indent=2);f.flush();os.fsync(f.fileno())
 return grant,reservation

def validate_derived(cfg,config_path,grant):
 b=grant.get('parent_derived');need(isinstance(b,dict),'parent-derived grant required')
 p=exact_pin(b['parent']);parent,parent_sha=validate_parent(p)
 require_production_readiness(parent,parent_sha)
 return validate_reservation(parent,parent_sha,grant,cfg,config_path)

def check_running(grant_path,expected_sha):
 need(digest(grant_path)==expected_sha,'running derived grant changed')
 grant=read(grant_path);b=grant['parent_derived'];d=read(exact_pin(b['draft']));cfg=read(exact_pin(d['config']))
 return validate_derived(cfg,d['config']['path'],grant)

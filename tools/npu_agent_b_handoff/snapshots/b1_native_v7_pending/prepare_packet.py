"""Exact Native dependency-only recovery draft. No GO, Runtime or device work."""
from pathlib import Path
import json,hashlib,ast,difflib
NEW=Path(__file__).resolve().parent;BASE=NEW.parent;ST=BASE.parent;OLD=BASE/'native-runner-v6';REVIEW=BASE/'native-v6-terminal-review-20261214';GRAMMAR=REVIEW/'llguidance-reception'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p):p=Path(p);return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
def save(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2)+'\n')
old=read(OLD/'unpack-mistral-physical0/CONFIG.json');receipt=read(GRAMMAR/'VERIFIED_GRAMMAR_RECEPTION.json');handoff=read(REVIEW/'ROOT_HANDOFF.json')
for path,expected in handoff['evidence'].items():assert sha(path)==expected,path
files=[r for wheel in receipt['wheels']for r in wheel['installed_records']];assert len(files)==329
for row in files:assert sha(row['path'])==row['sha256']
pins=dict(old['pins'])
for p,expected in pins.items():assert sha(p)==expected,p
for row in files:pins[row['path']]=row['sha256']
for wheel in receipt['wheels']:
 r=wheel['source_wheel'];assert sha(r['path'])==r['sha256'];pins[r['path']]=r['sha256']
for p in [REVIEW/'ROOT_HANDOFF.json',GRAMMAR/'VERIFIED_GRAMMAR_RECEPTION.json',GRAMMAR/'ACTUAL_HOST_IMPORT.json',GRAMMAR/'ACTUAL_XGRAMMAR_HOST_IMPORT.json',GRAMMAR/'ACTUAL_XGRAMMAR_BINDING_PROVENANCE.json',receipt['official_no_compile_switch_source']['path']]:pins[str(p)]=sha(p)
for p in NEW.glob('*.py'):ast.parse(p.read_text());pins[str(p)]=sha(p)
pins[str(NEW/'HOST_READ_CONTRACT.json')]=sha(NEW/'HOST_READ_CONTRACT.json')
for card in(0,1):
 c=json.loads(json.dumps(old));phase=NEW/('physical'+str(card));c['physical_device']=card;c['physical_pci']={0:'0000:C1:00.0',1:'0000:C2:00.0'}[card];c['output']=str(phase/'run');c['status']='V7_GENUINE_GRAMMAR_OVERLAY_RECEIVED_NATIVE_RUNTIME_NOT_RUN';c['pins']=pins;c['environment']['TVM_FFI_DISABLE_TORCH_C_DLPACK']='1';c['max_worker_log_bytes']=16777216
 c['native_host_overlay']={'path':receipt['target'],'receipt':pin(GRAMMAR/'VERIFIED_GRAMMAR_RECEPTION.json'),'files':files,'full_original_collect':'NOT_RUN_REQUIRES_NATIVE_RUNTIME','actual_genuine_Host_symbols':'INHERIT_PREVIOUS_VERIFIED_EVIDENCE_NOT_RERUN','original_v6_unchanged':True}
 for key in ('HOME','XDG_CACHE_HOME','TMPDIR','TORCHINDUCTOR_CACHE_DIR','ASCEND_WORK_PATH','ASCEND_CACHE_PATH','ASCEND_PROCESS_LOG_PATH'):
  p=phase/'private'/key.lower();p.mkdir(parents=True,exist_ok=True);c['environment'][key]=str(p)
 c['readonly_host_process_contract']['path']=str(NEW/'HOST_READ_CONTRACT.json');c['readonly_host_process_contract']['sha256']=sha(NEW/'HOST_READ_CONTRACT.json')
 cp=phase/'CONFIG.json';save(cp,c);save(phase/'PROPOSED_REQUEST.json',{'schema':'ONE_ORIGINAL_NATIVE_ACTIVATION_REQUEST_V1','config_sha256':sha(cp),'node_id':c['node_id'],'physical_device':card,'runs':1,'core_builds':0,'retries':0,'worker_seconds':600,'device_seconds':900})
reception={'schema':'NATIVE_V7_GRAMMAR_OVERLAY_RECEPTION_V1','status':'BOUND_EXISTING_HOST_EVIDENCE_NO_NEW_RUNTIME','original_v6_HANDOFF':pin(REVIEW/'ROOT_HANDOFF.json'),'overlay_receipt':pin(GRAMMAR/'VERIFIED_GRAMMAR_RECEPTION.json'),'overlay_installed_files_verified':329,'old_v6_pins_verified_unchanged':len(old['pins']),'source_wheels':[w['source_wheel']for w in receipt['wheels']],'original_first_error_preserved':'llguidance missing; v6 worker1508456 exit4; originalCALL0','old_GO_consumed':True,'new_GO_generated':False,'full_original_collect':'NOT_RUN_AFTER_OVERLAY_REQUIRES_TORCH_NPU_RUNTIME','independent_Native_version_conflicts_inherited':handoff['version_conflicts_not_changed'],'remaining_distribution_metadata_missing':handoff['declared_metadata_with_isolated_overlay_counts']['missing'],'missing_not_all_proven_reachable_by_Unpack':True,'original_Node':old['node_id'],'new_Core_builds':0,'new_Runtime_calls':0,'new_NPU_executions':0,'Native_fallback_proof':'UNKNOWN','strict_pair_eligible':False,'no_new_download_install_or_whole_environment_copy':True}
save(NEW/'RECEPTION.json',reception)
# Exact original counterpart evidence: no current formal PASS and no complete Jittor receipt.
ledger_path=ST/'npu-test-coordination-20261118/OFFICIAL_NODE_RESULTS.json';formal=read(ledger_path);node=old['node_id'];matches=[{'section':key,'row':row}for key in('current_NPU_results','results','revalidations')for row in formal.get(key,[])if row.get('node',row.get('node_id'))==node];assert not matches
j=ST/'b1-bounded-resource-resume-20261213/device-variants/jittor-post-aiohttp-physical0/run';state=read(j/'state.json')
comparison={'schema':'EXACT_UNPACK_NATIVE_JITTOR_PAIR_READINESS_V1','node_id':node,'official_source':pin(Path(old['official_root'])/node.split('::')[0]),'formal_ledger':pin(ledger_path),'formal_matches':matches,'Jittor_original_source_qualified':pin(ST/'b1-unpack-source-qualified-20261213/phase-001/SOURCE_ONLY_READINESS.json'),'Jittor_history_state':pin(j/'state.json'),'Jittor_current_status':state['status'],'Jittor_result_exists':(j/'batch-001/execution/result.json').is_file(),'Jittor_actual_original_CALL':'UNPROVEN_MISSING_RESULT','same_physical_possible':0,'independent_Native_current_result':'NOT_RUN','strict_pair_eligible':False,'reasons':['Native new original collect/actual CALL remains NOT_RUN','Native actual ACL attribution and zero-fallback proof incomplete; no warning is not zero','Jittor corresponding old attempt lacks result/safe complete original CALL evidence'],'no_Jittor_reexecution_authorized_by_this_request':True,'does_not_inherit_different_device_or_parameters':True,'original_test_semantics_note':'Original contiguous/view/split/zero_/allclose assertion is preserved. Its name does not prove cloned independent storage; packed may also alias original. No additional storage-independence claim.'}
save(NEW/'PAIR_READINESS.json',comparison)
diffs=[]
for p in sorted(NEW.glob('native_*.py')):
 before=(OLD/p.name).read_text().splitlines(keepends=True)if(OLD/p.name).exists()else[];diffs.extend(difflib.unified_diff(before,p.read_text().splitlines(keepends=True),fromfile=str(OLD/p.name),tofile=str(p)))
(NEW/'RECEIVER.diff').write_text(''.join(diffs))
print('NATIVE_V7_EXACT_OVERLAY_BOUND_NO_GO_NO_RUNTIME')

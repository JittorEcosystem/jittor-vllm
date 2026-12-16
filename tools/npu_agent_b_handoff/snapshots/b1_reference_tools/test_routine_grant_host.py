"""Run the actual grant validator on frozen real tail15 grants, without launching or lease admission."""
import ast,copy,hashlib,json,sys
from pathlib import Path
T=Path(__file__).resolve().parent;OLD=T.parents[2]/'routine-shared-resume-tail15-20261207'
def audit(event,args):
 if event=='import'and str(args[0]).split('.')[0]in {'jittor','jittor_core','torch','vllm','acl','torch_npu'}:raise RuntimeError(('FORBIDDEN_RUNTIME',args[0]))
 if event=='subprocess.Popen':raise RuntimeError('Grant Host regression must not execute subprocess')
sys.addaudithook(audit);sys.path.insert(0,str(T));import projector_packet as entry
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=json.loads((OLD/'RUN_CONFIG.json').read_text());digest=sha(OLD/'RUN_MANIFEST.json');badp=OLD/'prepare/HISTORICAL_GRANT_COUNT_MISMATCH_ROOT_GO.json';goodp=OLD/'ROOT_GO.json';bad=json.loads(badp.read_text());good=json.loads(goodp.read_text());entry.HERE=OLD
# Only the immutable packet root for the actual historical data is selected; no validator is replaced.
negative=[]
try:entry.validate_grant(cfg,digest,bad)
except AssertionError:negative.append('actual_historical_tail15_bad_counts')
else:raise AssertionError('real bad grant accepted')
entry.validate_grant(cfg,digest,good)
for field in ('core_load_attempts','batch_worker_attempts','pooler_worker_attempts','manifest_sha256','permission_request_sha256'):
 changed=copy.deepcopy(good);changed[field]=16 if field.endswith('attempts')else '0'*64
 try:entry.validate_grant(cfg,digest,changed)
 except AssertionError:negative.append('wrong_'+field)
 else:raise AssertionError(field+' accepted')
assert good['permission_request_sha256']==sha(OLD/'PERMISSION_REQUEST.json')
tree=ast.parse((T/'projector_packet.py').read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main');branch=next(n for n in main.body if isinstance(n,ast.If)and ast.unparse(n.test)=='args.check_only');calls=[ast.unparse(n.func)for n in ast.walk(branch)if isinstance(n,ast.Call)]
assert 'verify'in calls and 'validate_grant'in calls and 'device'not in calls and not any('guarded_check'in x or 'acquire'in x or 'write_once'in x for x in calls)
assert next(i for i,n in enumerate(branch.body)if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)=='verify')<next(i for i,n in enumerate(branch.body)if isinstance(n,ast.If)and any(isinstance(c,ast.Call)and ast.unparse(c.func)=='validate_grant'for c in ast.walk(n)))
print(json.dumps(dict(status='PASS_REAL_GRANT_RED_GREEN_AND_NEGATIVES_HOST_ONLY',historical_bad_grant=dict(path=str(badp),sha256=sha(badp),result='REJECTED'),actual_corrected_grant=dict(path=str(goodp),sha256=sha(goodp),result='PASS_EXACT_HOST_GRANT_CONTRACT'),config=dict(path=str(OLD/'RUN_CONFIG.json'),sha256=sha(OLD/'RUN_CONFIG.json')),manifest_sha256=digest,request_sha256=sha(OLD/'PERMISSION_REQUEST.json'),rejected=negative,actual_entry_uses_same_grant_function_after_verify=True,fresh_resource_admission_checked=False,execution_consumed=False,Core_loads=0,Core_builds=0,ACL_Runtime_calls=0,V2_lock_calls=0),indent=2))

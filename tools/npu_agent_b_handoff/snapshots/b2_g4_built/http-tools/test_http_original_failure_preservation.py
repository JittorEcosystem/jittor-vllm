"""Replay saved real client failures. No HTTP, Framework, Runtime or fake modules."""
import ast,copy,importlib.util,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
BASE=P.parents[2]
STATE=BASE/'_state/b2-backup-recovery-20261207'
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 assert sys.flags.isolated and sys.dont_write_bytecode
 def deny(event,args):
  if event=='import' and args and args[0].split('.')[0] in {'torch','jittor','jittor_core','vllm','acl'}:raise RuntimeError('Host test forbids Runtime import')
  if event in {'socket.connect','socket.bind','subprocess.Popen','os.kill'}:raise RuntimeError('Host test forbids device/service/process calls')
 sys.addaudithook(deny)
 rows=[]
 g4=json.loads((STATE/'group4-original-http-physical4-20261209/execution/ORIGINAL_HTTP_CLIENT_FAILURE_BEFORE_SHUTDOWN.json').read_text())
 g3=json.loads((STATE/'group3-guard-timeout-reception-20261209/execution/ORIGINAL_HTTP_CLIENT_FAILURE_BEFORE_SHUTDOWN.json').read_text())
 old=load(BASE/'worktrees/agent-b-group4-original-http-20261209/tools/group4_http_workflow.py','original_frozen_g4')
 try:old.validate_complete({},None,{},g4)
 except KeyError as e:assert e.args==('received',);rows.append(dict(case='RED_REAL_G4_MISSING_RECEIVED',status='REPRODUCED'))
 else:raise AssertionError('old actual bug not reproduced')
 for n in ('support68_http_workflow','group3_http_workflow','group4_http_workflow','group12_http_workflow','group18_http_workflow','group62_http_workflow'):
  m=load(P/(n+'.py'),'new_'+n)
  base=m if n=='support68_http_workflow' else m.base
  for label,record in [('real_g3_sdk_timeout',g3),('real_g4_httpx60',g4)]:
   try:m.validate_complete({},None,{},record)
   except base.OriginalHTTPClientFailure as e:
    assert e.evidence['error']==record['error'] and e.evidence['traceback']==record['traceback']
    if label=='real_g4_httpx60':assert e.evidence['original_exception']=={'type':'ReadTimeout','error':'timed out'} and e.evidence['HTTPX_timing']['records'][0]['post_inclusive_ns']==60308251750
    rows.append(dict(case=n+'_'+label,status='PASS_EXACT_ORIGINAL_FAILURE_REJECTED'))
   else:raise AssertionError(n+' masked original failure')
  for label,record in [('missing',{}),('non_object',None),('unknown_status',{'status':'UNKNOWN'}),('contradictory_exit',{'status':'ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED','client_exit_code':1})]:
   try:m.validate_complete({},None,{},record)
   except AssertionError:rows.append(dict(case=n+'_'+label,status='PASS_EXPECTED_REJECT'))
   else:raise AssertionError('invalid receipt accepted')
  # A claimed success marker alone never satisfies the existing detailed gates.
  try:m.validate_complete({},Path('/missing-host-only'),{},dict(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED',client_exit_code=0))
  except (AssertionError,KeyError,FileNotFoundError,TypeError):rows.append(dict(case=n+'_no_source_response_lifecycle',status='PASS_EXPECTED_REJECT'))
  else:raise AssertionError('success marker replaced real proof')
  base.require_completed_client(dict(status='ORIGINAL_CLIENT_COMPLETE_SIGINT_REQUESTED'))
  rows.append(dict(case=n+'_metadata_guard_accepts_original_group3_shape_only',status='PASS_HOST_SCHEMA_ONLY_NOT_ACCEPTANCE'))
 t=ast.parse((P/'received_engine_packet.py').read_text())
 execute=next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='execute')
 assert any(isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='client_record' for y in x.targets) and isinstance(x.value,ast.Constant) and x.value.value is None for x in execute.body)
 assert "status['original_http_client_failure'] = client_record" in (P/'received_engine_packet.py').read_text()
 rows.append(dict(case='controller_initialization_and_original_failure_persistence',status='PASS'))
 assert not any(x in sys.modules for x in ('torch','jittor','jittor_core','vllm','acl'))
 output=Path(sys.argv[1]);output.write_text(json.dumps(dict(status='PASS_SAVED_REAL_FAILURE_RED_GREEN_AND_NEGATIVES',checks=len(rows),records=rows,Core_loads=0,Core_builds=0,HTTP_requests=0,device_calls=0,historical_result_changed=False),indent=2)+'\n')
 print(json.dumps(dict(status='PASS_SAVED_REAL_FAILURE_RED_GREEN_AND_NEGATIVES',checks=len(rows))))
if __name__=='__main__':main()

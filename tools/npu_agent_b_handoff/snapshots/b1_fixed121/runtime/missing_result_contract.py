"""Host-only exact clean-resource-abort classification; not a product PASS."""
def resource_abort_without_result(process,nodes,uid):
 abort=process.get('shared_resource_abort')
 if not isinstance(abort,dict)or abort.get('type')!='SharedResourceConflict'or not isinstance(abort.get('error'),str)or not abort['error']:return None
 if abort.get('signal')is not None or process.get('timed_out')is not False:return None
 if process.get('forced_signals')!=['SIGTERM_OWN_PROCESS_GROUP_SHARED_RESOURCE_ABORT']or process.get('process_exit_code')!=-15:return None
 ident=process.get('process',{})
 if ident.get('uid')!=uid or type(ident.get('pid'))is not int or ident['pid']<=0 or type(ident.get('start_ticks'))is not int or ident['start_ticks']<=0:return None
 identities=process.get('observed_session_identities')
 if not isinstance(identities,list)or not identities:return None
 if not any(all(i.get(k)==ident[k]for k in ('pid','uid','start_ticks'))for i in identities):return None
 if any(i.get('uid')!=uid or type(i.get('pid'))is not int or type(i.get('start_ticks'))is not int or i['pid']<=0 or i['start_ticks']<=0 or type(i.get('group'))is not int or i['group']<=0 for i in identities):return None
 close=process.get('session_closeout',{})
 if close.get('session_id')!=ident['pid']or any(close.get(k)!=[]for k in ('remaining_live_processes','forced_groups','observed_leftovers')):return None
 if type(process.get('started_ns'))is not int or type(process.get('finished_ns'))is not int or process['finished_ns']<process['started_ns']:return None
 return {'schema':'VERIFIED_RESOURCE_ABORT_BEFORE_RESULT_V1','status':'BLOCKED_RESOURCE_BEFORE_RESULT','nodes':nodes,'official_function_entry':'UNKNOWN_NO_WORKER_RESULT','actual_Core_loads':'UNKNOWN_NO_WORKER_RESULT','product_FAIL':False,'formal_PASS':False,'fallback':'UNKNOWN_NO_WORKER_RESULT','primary_error':abort,'worker_identity':ident,'owned_session_clean':True,'process_exit_code':-15,'natural_exit':False,'automatic_retry':False,'cache_baseline_accepted':False}


def resource_attempt_record(node,decision):
 if decision.get('status')!='BLOCKED_RESOURCE_BEFORE_RESULT'or node not in decision.get('nodes',[]):raise ValueError('wrong resource decision/node')
 return {'status':'SCREENING_BLOCKED_RESOURCE','formal_pass':False,'node_id':node,'resource_classification':decision,'official_function_entered':'UNKNOWN_NO_WORKER_RESULT','actual_Core_loads':'UNKNOWN_NO_WORKER_RESULT','fallback':'UNKNOWN_NO_WORKER_RESULT','automatic_retry':False,'product_FAIL':False}

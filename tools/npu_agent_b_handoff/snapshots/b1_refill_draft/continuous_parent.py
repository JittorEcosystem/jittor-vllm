#!/usr/bin/env python3
"""Finite reviewed-inbox lifecycle over the unchanged supervised legacy Worker.

Production 'run' first requires genuine user-approved parent. No parent/GO is
supplied by this package. run_lifecycle is a testable control primitive; it cannot
itself execute commands or authenticate a parent.
"""
from pathlib import Path
import argparse,fcntl,json,os,signal,sqlite3,subprocess,time
import parent_controller_adapter as a
HERE=Path(__file__).resolve().parent

def save(path,value):
 p=Path(path);tmp=p.with_name(p.name+'.%d.tmp'%os.getpid())
 with tmp.open('x')as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)

def run_lifecycle(items,*,authorize,claim,execute,terminal,persist,stop_requested):
 """Shared lifecycle; commands and real authorization are supplied separately.
 Safe assertion FAIL is a result, not a lifecycle stop. Unknown safety refuses.
 """
 completed=[];seen=set()
 while True:
  authorize()
  available=items()if callable(items)else items
  remaining=[d for d in available if d['parent_packet_ordinal']not in seen]
  if not remaining:return {'status':'QUALIFIED_INBOX_EXHAUSTED','completed':completed}
  item=remaining[0]
  if stop_requested():return {'status':'USER_STOP','completed':completed}
  action=claim(item);seen.add(item['parent_packet_ordinal'])
  if action.get('already_finished'):
   completed.append(action['terminal']);continue
  persist({'status':'CHILD_RUNNING','ordinal':item['parent_packet_ordinal']})
  result=execute(item,action)
  terminal(item,action,result);completed.append(result)
  persist({'status':'CHILD_FINISHED','completed':completed})
  if result.get('safe_to_continue')is not True:
   return {'status':'SAFETY_STOP','completed':completed,'automatic_retry':False}

def inspect_terminal(cfg,returncode):
 root=Path(cfg['output']);p=root/'state.json'
 if not p.is_file():return {'status':'MISSING_CHILD_STATE','safe_to_continue':False,'returncode':returncode}
 state=a.read(p)
 safe=(returncode==0 and state.get('status')in('QUEUE_EXHAUSTED','STOPPED')and
       (state.get('last_cache')or{}).get('safe')is True and not(root/'SAFETY_STOP.json').exists())
 # Never interpret a resource/auth stop with an unexecuted batch as a safe
 # product outcome. It requires fresh user/Root disposition, not automatic retry.
 safe=safe and state.get('stop_reason')not in('DEVICE_BUDGET','RESOURCE_WAIT_BUDGET_EXHAUSTED','USER_STOP')
 return {'status':state.get('status'),'safe_to_continue':safe,'returncode':returncode,
  'counts':state.get('counts',{}),'state':a.pin(p),'formal_pass':False}

def run(parent_path):
 parent,parent_sha=a.validate_parent(parent_path)
 a.require_production_readiness(parent,parent_sha)
 a.need(any(r['path']==str(HERE/'continuous_parent.py')and r['sha256']==a.digest(HERE/'continuous_parent.py')for r in parent['scheduler_sources']),'scheduler not parent source-bound')
 root=Path(parent['stage_output']);a.need(root.is_absolute()and root.parent.resolve()==root.parent,'noncanonical stage output');root.mkdir(exist_ok=True)
 # A single controller holds this lock for the entire parent, including waits.
 lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 ledger=a.ledger_context(parent,parent_sha)
 from auto_refill import initialize_parent_ledger
 initialize_parent_ledger(ledger,parent_sha,parent['limits'])
 con=sqlite3.connect(ledger,timeout=5)
 con.execute('CREATE TABLE IF NOT EXISTS child_launches(ordinal INTEGER PRIMARY KEY,key TEXT UNIQUE,state TEXT,grant TEXT,terminal TEXT)');con.commit()
 last_refill_status={'status':None}
 def selected_items():
  # Refill from real inventory/reviews and cumulative SQL after each completed
  # child, rather than consuming a startup snapshot or a prebuilt inbox only.
  from auto_refill import refill_next_child
  request=a.read(parent['request']['path'])
  review_paths=[x['path']for x in request['parent_derived_child_policy']['source_review_pins']]
  previous=None
  rows=con.execute('SELECT grant,terminal FROM child_launches WHERE state=? ORDER BY ordinal DESC LIMIT 1',('FINISHED',)).fetchall()
  if rows:
   old_grant,encoded=rows[0];last=json.loads(encoded)
   a.need(last.get('safe_to_continue')is True,'unsafe previous child cannot refill')
   old=a.read(old_grant);d=a.read(old['parent_derived']['draft']['path']);cfg=a.read(d['config']['path'])
   previous={'parent_sha256':parent_sha,'previous_child_key':old['parent_derived']['reservation_key'],'ordinal':d['parent_packet_ordinal'],'config':d['config'],'grant':a.pin(old_grant),'state':a.pin(Path(cfg['output'])/'state.json')}
  result=refill_next_child(parent_request=parent['request'],reviews=review_paths,base_config=parent['base_config']['path'],ledger_path=ledger,output_root=HERE,
   physical=parent['selected_physical_device'],batch_size=request['refill_batch_size'],previous_safe_cache_info=previous,
   cache_transition_policy=request.get('cache_transition_policy'),cache_transition_validator=request.get('cache_transition_validator'),
   parent_binding={'parent':a.pin(parent_path),'validator':a.pin(HERE/'parent_controller_adapter.py')},parent_budget_sha=parent_sha)
  last_refill_status['status']=result['status']
  if result['status']in('SOURCE_REVIEWED_INVENTORY_EXHAUSTED','FINITE_PARENT_BUDGET_EXHAUSTED'):return[]
  d=a.read(result['descriptor']['path']);d['_draft_path']=result['descriptor']['path'];return[d]
 def authorize():
  p,sha=a.validate_parent(parent_path);a.need(sha==parent_sha and p==parent,'parent changed during lifecycle')
  a.need(not(root/'SAFETY_STOP.json').exists(),'parent safety stop retained')
 def claim(d):
  old=con.execute('SELECT key,state,grant,terminal FROM child_launches WHERE ordinal=?',(d['parent_packet_ordinal'],)).fetchone()
  if old:
   a.need(old[1]=='FINISHED'and json.loads(old[3]).get('safe_to_continue')is True,'unresolved/unsafe child cannot be relaunched')
   return {'already_finished':True,'terminal':json.loads(old[3])}
  gp=root/('child-%03d.binding.json'%d['parent_packet_ordinal'])
  grant,reservation=a.activate(parent_path,d['_draft_path'],gp)
  con.execute('INSERT INTO child_launches VALUES(?,?,?,?,NULL)',(d['parent_packet_ordinal'],reservation['child_key'],'RESERVED',str(gp)));con.commit()
  return {'grant_path':str(gp),'reservation_key':reservation['child_key']}
 def execute(d,action):
  a.require_production_readiness(parent,parent_sha)
  cfg=a.read(d['config']['path']);config_path=Path(d['config']['path']);gp=Path(action['grant_path'])
  a.validate_derived(cfg,config_path,a.read(gp))
  # No outer Controller subprocess/session or killpg. The existing exact
  # Controller owns its Worker supervision, OFD/lease and finally closeout.
  import sys,importlib.util
  sys.path.insert(0,str(HERE/'runtime'))
  spec=importlib.util.spec_from_file_location('parent_bound_legacy_controller',HERE/'runtime/screening_controller.py')
  controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
  con.execute('UPDATE child_launches SET state=?WHERE ordinal=?',('RUNNING',d['parent_packet_ordinal']));con.commit()
  rc=controller.run(cfg,config_path,gp,False)
  return inspect_terminal(cfg,rc)
 def terminal(d,action,result):
  con.execute('UPDATE child_launches SET state=?,terminal=?WHERE ordinal=?',('FINISHED',a.canonical(result),d['parent_packet_ordinal']));con.commit()
  if not result.get('safe_to_continue'):save(root/'SAFETY_STOP.json',result)
 def persist(v):save(root/'STATE.json',dict(v,parent_sha256=parent_sha,formal_pass=False,actual_device_compute='ONLY_CHILD_EVIDENCE_CAN_ESTABLISH'))
 try:
  result=run_lifecycle(selected_items,authorize=authorize,claim=claim,execute=execute,terminal=terminal,persist=persist,stop_requested=lambda:(root/'STOP').exists())
  if result['status']=='QUALIFIED_INBOX_EXHAUSTED'and last_refill_status['status']=='FINITE_PARENT_BUDGET_EXHAUSTED':result['status']='FINITE_PARENT_BUDGET_EXHAUSTED'
  persist(result);return result
 finally:con.close();lock.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['run']);p.add_argument('--parent',required=True,type=Path)
 args=p.parse_args();print(json.dumps(run(args.parent),indent=2))
if __name__=='__main__':main()

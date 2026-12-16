"""Exact recovery of selectors collected but never started by an old worker.
Not a retry allowance for an executed test; original history remains untouched.
"""
import json,sqlite3
from pathlib import Path
from screening_common import pins,read,require,sha

def recover_previous_unentered(cfg,formal_protected,events):
 item=cfg.get('unentered_generic_recovery')
 if not item:return set()
 pins([item]);frozen={p['path']:p['sha256']for p in cfg['pins']};require(frozen.get(item['path'])==item['sha256'],'unentered recovery not frozen')
 proof=read(item['path']);require(proof['schema']=='EXACT_COLLECTED_UNENTERED_GENERIC_RECOVERY_V1'and proof['historical_rows_modified']is False and proof['formal_pass']is False,'unentered recovery scope differs')
 evidence=[proof[k]for k in ('old_config','old_result','old_process','old_database','post_cache_receipt')];pins(evidence)
 for p in evidence:require(frozen.get(p['path'])==p['sha256'],'unentered recovery evidence not config-frozen')
 old=read(proof['old_config']['path']);raw=read(proof['old_result']['path']);proc=read(proof['old_process']['path']);receipt=read(proof['post_cache_receipt']['path'])
 require(old['candidate']==cfg['candidate']and old['Core']==cfg['Core']and old['stamp']==cfg['stamp'],'unentered recovery cohort differs')
 require(receipt['status']=='PASS_ROOT_EXACT_TERMINAL_POST_RECEIVED_FOR_NEXT_WORKFLOW'and receipt['official_CALLs']==0,'previous closeout not safe')
 require(proc['process']['pid']==raw['worker_pid']and proc['process']['uid']==cfg['uid']and not proc['forced_signals']and not proc['timed_out']and not proc['session_closeout']['remaining_live_processes']and not proc['session_closeout']['forced_groups'],'old worker closeout incomplete')
 require(raw['requested']==raw['collected']and not raw['collection_errors']and not raw['collection_skips']and raw['reports']==[],'old collection/report proof differs')
 # Bind the genuine prior observer failure; do not treat arbitrary unsafe errors as harmless.
 failed=[(n,r)for n,r in raw['nodes'].items()if r.get('status')=='SCREENING_BLOCKED_UNSAFE']
 require(len(failed)==1 and failed[0][1].get('error')=="RuntimeError('Pooler evidence refused: loaded context module jittor.compat.torch.types')",'wrong prior failure/recovery basis')
 old_db=Path(proof['old_database']['path']);require(old_db==Path(old['output'])/'screening.sqlite3','old database location differs')
 recovered=set(proof['nodes']);require(recovered and len(recovered)==len(proof['nodes'])and recovered==set(cfg['nodes']),'exact recovered node scope differs')
 for n in recovered:
  require(n not in formal_protected and not any(e['node_id']==n for e in events),'formal/history observation cannot recover')
  row=raw['nodes'].get(n,{});require(row=={'status':'SCREENING_NOT_RUN','formal_pass':False}and n in raw['collected'],'selector already started or unknown')
  for prior in cfg.get('prior_screening_databases',[]):
   con=sqlite3.connect(Path(prior).resolve().as_uri()+'?mode=ro',uri=True)
   try:
    rows=con.execute('SELECT node FROM attempts WHERE node=?',(n,)).fetchall()
    require(not rows or Path(prior)==old_db,'another attempt cannot be recovered')
   finally:con.close()
 return recovered

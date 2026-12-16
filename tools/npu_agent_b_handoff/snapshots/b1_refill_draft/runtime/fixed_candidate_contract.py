"""Exact Adapter9456 revalidation and conditional family release; Host-only policy.
This never edits a formal ledger, clears history, supplies Tensor values, or changes pytest.
"""
from pathlib import Path
import json,sqlite3
from screening_common import require,pins,read,sha
COHORT={'framework_compat':'f2b5739f149f80c13d696f45f6c282bcee115296','adapter':'9456fed63b973ebd082163bb52016c11a1cf1c0e'}
REP='tests/kernels/ir/test_layernorm.py::TestFusedAddRMSNorm::test_inplace_semantics[vllm_c-1e-05-2048-1-dtype1]'
MERGE='tests/kernels/attention/test_merge_attn_states.py::test_merge_attn_states_both_empty[output_dtype0-merge_attn_states0]'
WHEEL_SHA='e4abd88dc2afdacb947a07b9436b47545bbc5543f94c35091680fcc4752419b1'
STAGE_LIMITS={'batches':5,'new_groups':320,'new_bytes':671088640,'native_log_bytes':83886080}

def current_history(proof):
 nodes=proof['nodes'];result={n:[]for n in nodes}
 for receipt in proof['history_databases']:
  path=receipt['path'];con=sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=True);con.row_factory=sqlite3.Row
  try:
   tables={r[0]for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
   if 'nodes'in tables:
    for n in nodes:result[n].extend({'database':path,'table':'nodes','row':dict(r)}for r in con.execute('SELECT node_id,status FROM nodes WHERE node_id=?',(n,)))
   for table in ('attempts','external_observations'):
    if table not in tables:continue
    cols=[r[1]for r in con.execute('PRAGMA table_info('+table+')')]
    if 'node'in cols:
     for n in nodes:result[n].extend({'database':path,'table':table,'row':dict(r)}for r in con.execute('SELECT *FROM '+table+' WHERE node=?',(n,)))
    elif 'node_results'in cols:
     for r in con.execute('SELECT rowid,node_results FROM '+table+' WHERE node_results IS NOT NULL'):
      value=json.loads(r['node_results']);items=value.items()if isinstance(value,dict)else((v.get('node_id',v.get('node')),v)for v in value)
      for n,v in items:
       if n in result:result[n].append({'database':path,'table':table,'rowid':r['rowid'],'observed':v})
   if 'formal_history'in tables:
    for n in nodes:result[n].extend({'database':path,'table':'formal_history','row':dict(r)}for r in con.execute('SELECT *FROM formal_history WHERE node_id=?',(n,)))
  finally:con.close()
 return result

def proof_for(cfg,check_history=True):
 if cfg.get('parent_child_source_review'):
  from child_source_contract import proof_for as child_proof
  return child_proof(cfg)
 item=cfg['fixed_candidate_review'];pins([item]);proof=read(item['path']);frozen={p['path']:p['sha256']for p in cfg['pins']}
 require(frozen.get(item['path'])==item['sha256'],'fixed-candidate source review not frozen')
 require(proof['schema']=='EXACT_9456_FIXED_CANDIDATE_CONDITIONAL_SCREENING_V1'and proof['formal_pass']is False,'wrong fixed-candidate review contract')
 require(cfg['candidate']==proof['candidate']==COHORT and proof['Core']==cfg['Core']and proof['stamp']==cfg['stamp'],'reviewed candidate/Core differs')
 require(proof['representative']==REP and proof['independent_merge']==MERGE and proof['known_fixed_revalidation']==[REP,MERGE],'unknown revalidation exception')
 require(proof['nodes']==[REP,MERGE]+proof['held_nodes']and len(proof['held_nodes'])==119 and len(set(proof['nodes']))==121 and cfg['nodes']==proof['nodes'],'conditional exact nodes differ')
 require(cfg['Core_builds']==cfg['retries']==0 and cfg['max_nodes']==121 and cfg['max_batches']==cfg['max_core_imports']==5 and cfg['batch_sizes']==[1,1,50,50,19],'unreviewed finite stage budget')
 require(cfg['runtime_stage_limits']==STAGE_LIMITS,'stage aggregate JIT/log budget differs')
 require(cfg['worker_seconds']==600 and cfg['device_seconds']==3600 and cfg['physical_devices']in([0],[1]),'unreviewed finite time/device scope')
 hold=proof['inherited_hold'];pins([hold]);require(read(hold['path'])['historical_failed_node']==REP and [r['node_id']for r in read(hold['path'])['nodes']]==proof['held_nodes'],'old held family differs')
 require(proof['adapter_wheel']['sha256']==WHEEL_SHA,'wrong formal wheel');pins([proof['adapter_wheel']])
 for row in proof['source_pins']+[hold,proof['inherited_source_review']]+proof['original_collection']+proof['runtime_files']:
  require(frozen.get(row['path'])==row['sha256'],'source/fixture/install/collection missing from Manifest');pins([row])
 require(proof['same_candidate_collect']=='NOT_RUN_REAL_WORKER_REQUIRED','Host review falsely claims actual collection')
 cached_collections={r['path']:read(r['path'])for r in proof['original_collection']}
 for node in proof['nodes']:
  require(proof['collection_items'].get(node),'original selector lacks real historical collect evidence')
  for evidence in proof['collection_items'][node]:
   actual=cached_collections[evidence['collection']['path']];require(actual['collectonly']is True and evidence['item']in actual['items']and evidence['item']['nodeid']==node,'original collect membership differs')
 if check_history:
  require(current_history(proof)==proof['current_history'],'node history changed after exact fixed-candidate review')
  formal=read(cfg['formal_ledger']);records=[{'section':section,'row':row}for section in ('current_NPU_results','results','revalidations')for row in formal.get(section,[])if isinstance(row,dict)and row.get('node',row.get('node_id'))in proof['nodes']]
  require(records==proof['formal_node_records']and not any(x['row'].get('status')=='PASS'for x in records),'formal history changed or already PASS')
 return proof

def history_exceptions(cfg,seen):
 if cfg.get('parent_child_source_review'):proof_for(cfg);return set()
 proof=proof_for(cfg);require(REP in seen and MERGE in seen,'fixed revalidation history missing')
 return {REP,MERGE}

def source_candidates(cfg,seen):
 proof=proof_for(cfg)
 return[n['node_id'] if isinstance(n,dict)else n for n in proof['nodes']if (n['node_id']if isinstance(n,dict)else n)not in seen]

def success_record(row):
 reports=row.get('reports',[])
 return(row.get('status')=='SCREENING_ASSERTIONS_PASS_ACL_WINDOW'and row.get('safe_to_continue')is True and row.get('state_restored')is True and row.get('acl_window_advanced')is True and row.get('fallback_before')==row.get('fallback_after')==0 and len(reports)==3 and {r.get('phase')for r in reports}=={'setup','call','teardown'}and all(r.get('outcome')=='passed'and r.get('xfail')is None for r in reports))

def select_available(cfg,db,available,used):
 """Run alias representative, independent merge, then safe released held family.
 A failed/skipped representative never releases held selectors. Independent merge
 remains eligible after an ordinary safe assertion failure. After release, ordinary
 safe failures are recorded and do not revoke unrelated remaining selectors.
 """
 if cfg.get('parent_child_source_review'):proof_for(cfg);return available
 proof=proof_for(cfg);held=set(proof['held_nodes']);records={n:json.loads(raw)if raw else{}for n,raw in db.execute('SELECT node,record FROM attempts')}
 if REP not in records:return available
 # This path only follows a complete safe batch audit saved before results commit.
 safe=(used.get('last_cache')or{}).get('safe')is True
 require(safe,'unsafe batch checkpoint cannot release or continue any family')
 decision=safe and success_record(records[REP])
 if not decision:
  used['conditional_family_hold']={'status':'HELD_NOT_ATTEMPTED','nodes':[n for n in available if n in held],'reason':'representative/family did not satisfy full source-and-safety release contract','representative':REP,'formal_PASS':False}
  return[n for n in available if n not in held]
 used['conditional_family_release']={'status':'SOURCE_QUALIFIED_SCREENING_ONLY','representative':REP,'safe_cache_checkpoint':used['last_cache'],'formal_PASS':False}
 return available


def advance_runtime_usage(used,*,groups,added_bytes,log_bytes):
 """Conservative aggregate persistence, distinct from each strict64-group audit."""
 current={k:used.get(k,0)for k in STAGE_LIMITS}
 require(all(type(v)is int and v>=0 for v in current.values()),'invalid persisted stage JIT counters')
 increments={'batches':1,'new_groups':groups,'new_bytes':added_bytes,'native_log_bytes':log_bytes}
 require(all(type(v)is int and v>=0 for v in increments.values()),'invalid observed stage JIT counters')
 result={k:current[k]+increments[k]for k in STAGE_LIMITS}
 require(all(result[k]<=STAGE_LIMITS[k]for k in STAGE_LIMITS),'total stage JIT/log budget exhausted')
 return result

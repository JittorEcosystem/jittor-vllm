"""Host-only generic screening contracts; never imports an accelerator runtime."""
import hashlib,importlib.util,json,os,sqlite3,time
from pathlib import Path
UPSTREAM='98dff2a81d747d1dba01a47f939f48c3526d4206'
FORBIDDEN={'torch','jittor','jittor_core','vllm'}
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.%d.tmp'%os.getpid())
 with tmp.open('x')as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def pins(rows):
 require(len({x['path']for x in rows})==len(rows),'duplicate pins')
 for r in rows:require(Path(r['path']).is_absolute()and sha(r['path'])==r['sha256'],'source pin changed: '+r['path'])
def selector(node,snapshot):
 require(isinstance(node,str)and node.startswith('tests/')and'::'in node and'\n'not in node,'invalid selector')
 rel=node.split('::',1)[0];p=Path(rel);require(p.suffix=='.py'and'..'not in p.parts,'invalid selector path')
 source=(Path(snapshot)/p).resolve(strict=True);require(source.is_relative_to(Path(snapshot).resolve()),'snapshot escape');return source
def history_events(con):
 events=[]
 for table in ('attempts','external_observations'):
  for rid,raw in con.execute('SELECT rowid,node_results FROM '+table+' WHERE node_results IS NOT NULL'):
   value=json.loads(raw)
   rows=value.items()if isinstance(value,dict)else((x.get('node_id',x.get('node')),x.get('status'))for x in value)
   digest=hashlib.sha256(raw.encode()).hexdigest()
   for node,status in rows:
    if isinstance(status,dict):status=status.get('status')
    events.append(dict(table=table,rowid=rid,node_id=node,observed_status=status,node_results_sha256=digest))
 return events

def recover_unentered_not_run(cfg,con,events,protected):
 # No blanket NOT_RUN pardon: every historical observation needs exact raw proof,
 # source review and explicit new frozen recovery record. Old database is read-only.
 recovered=set();frozen={p['path']:p['sha256']for p in cfg.get('pins',[])}
 for item in cfg.get('not_run_recovery',[]):
  pins([item]);proof=read(item['path']);require(frozen.get(item['path'])==item['sha256'],'recovery record not frozen')
  require(proof['schema']=='EXACT_UNENTERED_NOT_RUN_RECOVERY_V1'and proof['formal_pass']is False and proof['historical_queue_changed']is False,'invalid recovery scope')
  node=proof['node_id'];require(node not in recovered,'duplicate recovery')
  if node in protected:continue # Formal/real generic attempts are never cleared.
  row=con.execute('SELECT status FROM nodes WHERE node_id=?',(node,)).fetchone()
  require(row and row[0]=='NOT_RUN','recovery requires current original NOT_RUN')
  source=selector(node,cfg['snapshot']);require(proof['official_source']=={'path':str(source),'sha256':sha(source)},'recovery source changed')
  pins(proof['required_sources'])
  for pin in proof['required_sources']:require(frozen.get(pin['path'])==pin['sha256'],'recovery dependency not frozen')
  actual=[e for e in events if e['node_id']==node]
  expected=[x['event']for x in proof['observations']]
  require(actual and actual==expected,'recovery history changed or incomplete')
  for obs in proof['observations']:
   require(obs['event']['observed_status']in('NOT_RUN','UNKNOWN'),'actual attempt or explicit blocker cannot recover')
   for name in ('qualification','raw_batch'):
    pin=obs[name];pins([pin]);require(frozen.get(pin['path'])==pin['sha256'],'recovery evidence not frozen')
   qual=read(obs['qualification']['path']);rows=[r for r in qual['nodes']if r['node_id']==node]
   require(len(rows)==1 and rows[0]['status']=='NOT_RUN'and rows[0]['official_function_entered']is False,'qualified result says function entered/blocked')
   batch=read(obs['raw_batch']['path'])
   require(node in batch['collected']and node in batch['pooled_not_run']and node not in batch['pooled_nodes'],'raw batch does not prove unentered collected node')
   require(not any(r.get('nodeid',r.get('node_id'))==node for r in batch.get('reports',[])),'raw report contradicts unentered recovery')
  recovered.add(node)
 return recovered

def validate_current_phase_history(cfg,con):
 # Qualification may ignore ONLY this same, fully bound local phase's history.
 # Execution still skips all local attempts and carries the persisted budgets.
 path=Path(cfg['output'])/'screening.sqlite3';config_path=Path(cfg['_config_path'])
 require(cfg['uid']==os.getuid()and path.is_file()and path.resolve()==path and not path.is_symlink()and path.stat().st_uid==cfg['uid'],'current phase database identity differs')
 require(config_path.is_file()and config_path.resolve()==config_path and config_path.stat().st_uid==cfg['uid']and config_path.parent==path.parents[1],'current phase config identity differs')
 original=read(config_path);require(original=={k:v for k,v in cfg.items()if not k.startswith('_')}and original['schema']=='GENERIC_NPU_SCREENING_CONFIG_V1'and original['output']==str(path.parent),'current phase configuration differs')
 require(con.execute('PRAGMA quick_check').fetchall()==[('ok',)],'current phase database corrupt')
 expected=[(0,'node','TEXT',0,None,1),(1,'status','TEXT',1,None,0),(2,'batch','TEXT',0,None,0),(3,'record','TEXT',0,None,0),(4,'started','REAL',1,None,0),(5,'ended','REAL',0,None,0)]
 require(con.execute('PRAGMA table_info(attempts)').fetchall()==expected,'current phase attempts schema differs')
 require({r[0]for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'AND name NOT LIKE 'sqlite_%'")}=={'attempts'},'current phase unknown tables')
 require(not con.execute('SELECT 1 FROM attempts WHERE ended IS NULL').fetchone(),'unresolved current phase attempt requires independent review')
 rows={r[0]for r in con.execute('SELECT node FROM attempts')};require(rows<=set(cfg['nodes']),'current phase contains unbound node')
 root=path.parent;require(not(root/'SAFETY_STOP.json').exists(),'current phase safety stop requires new reviewed phase')
 state=root/'state.json'
 if state.exists():
  require(state.resolve()==state and state.stat().st_uid==cfg['uid'],'current phase state identity differs');saved=read(state)
  require(saved.get('schema')=='GENERIC_NPU_SCREENING_STATE_V1'and saved.get('config_sha256')==sha(config_path),'current phase state/config binding differs')
  require(saved.get('status')in('RUNNING','WORKER_RUNNING','BATCH_FINISHED','STOPPED','WAITING_RESOURCE','WAITING_B2','QUEUE_EXHAUSTED','BLOCKED_AUTHORIZATION'),'current phase state not safely resumable')
 else:require(not rows,'nonempty current phase missing state')
 return rows

def historic(cfg):
 c=sqlite3.connect(Path(cfg['historical_queue']).resolve().as_uri()+'?mode=ro',uri=True)
 try:
  protected={r[0]for r in c.execute('SELECT DISTINCT node_id FROM formal_history')}
  if cfg.get('formal_ledger'):
   formal=read(cfg['formal_ledger']);protected.update(r['node']for r in formal['current_NPU_results'])
   for key in ('results','revalidations'):
    protected.update(r['node']for r in formal.get(key,[])if isinstance(r,dict)and r.get('backend')=='Jittor ACL'and r.get('node'))
  formal_protected=set(protected)
  for prior in cfg.get('prior_screening_databases',[]):
   other=sqlite3.connect(Path(prior).resolve().as_uri()+'?mode=ro',uri=True)
   try:
    current=Path(cfg['output'])/'screening.sqlite3'if cfg.get('output')else None
    if current is not None and Path(prior).resolve()==current.resolve():
     require(Path(prior)==current,'current phase database alias not permitted');validate_current_phase_history(cfg,other)
    else:protected.update(r[0]for r in other.execute('SELECT node FROM attempts'))
   finally:other.close()
  events=history_events(c);seen=protected|{e['node_id']for e in events}
  from unentered_recovery import recover_previous_unentered
  from fixed_candidate_contract import history_exceptions
  return seen-recover_unentered_not_run(cfg,c,events,protected)-recover_previous_unentered(cfg,formal_protected,events)-history_exceptions(cfg,seen)
 finally:c.close()

def candidates(cfg):
 seen=historic(cfg);c=sqlite3.connect(Path(cfg['historical_queue']).resolve().as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
 try:
  result=[]
  for r in c.execute("SELECT node_id,status,metadata FROM nodes ORDER BY rowid"):
   if r['node_id']in seen or r['status']!='NOT_RUN':continue
   # Eligibility is scoped by exact reviewed source files; UNKNOWN/BLOCKED untouched.
   if r['node_id'].split('::',1)[0]not in cfg['screenable_files']:continue
   selector(r['node_id'],cfg['snapshot']);result.append(r['node_id'])
  for node in overlay_candidates(cfg,seen):
   if node not in result:result.append(node)
  from source_only_contract import source_only_candidates
  for node in source_only_candidates(cfg,seen):
   if node not in result:result.append(node)
  return result
 finally:c.close()
def overlay_candidates(cfg,seen):
 item=cfg.get('candidate_overlay')
 if item is None:return[]
 pins([item]);overlay=read(item['path']);require(overlay['schema']=='FINITE_AUTOMATIC_SCREENING_CLASSIFICATION_V1'and overlay['historical_queue_changed']is False and overlay['official_ledger_changed']is False,'wrong classification overlay')
 ready=[r for r in overlay['nodes']if r['screening_readiness']=='READY_FOR_SCREENING'];require([r['node_id']for r in ready]==overlay['ready_nodes'],'overlay readiness partition mismatch')
 con=sqlite3.connect(Path(cfg['historical_queue']).resolve().as_uri()+'?mode=ro',uri=True);result=[]
 try:
  for r in ready:
   node=r['node_id']
   if node in seen:continue
   current=con.execute('SELECT status FROM nodes WHERE node_id=?',(node,)).fetchone();require(current and current[0]==r['prior_queue_status']and current[0]in('UNKNOWN','BLOCKED','NOT_RUN'),'overlay prior state changed')
   source=selector(node,cfg['snapshot']);require(r['source']['path']==str(source)and sha(source)==r['source']['sha256'],'overlay source differs')
   dep=r['readiness_dependency_overlay'];frozen={p['path']:p['sha256']for p in cfg['pins']};require(str(dep)in frozen and sha(dep)==frozen[dep],'readiness dependency not frozen')
   proof=read(dep);require(proof['schema']=='SOURCE_REVIEWED_SCREENING_OVERLAY_V1'and proof['node_id']==node and proof['official_source']==r['source']and proof['old_queue_changed']is False and proof['formal_ledger_changed']is False,'overlay exact source/scope proof differs')
   require(proof['screening_readiness']=='SOURCE_REVIEWED_FOR_BOUNDED_NPU_SCREENING'and proof['formal_pass']is False,'overlay exceeds screening scope');pins(proof['required_sources'])
   for p in proof['required_sources']:require(frozen.get(p['path'])==p['sha256'],'overlay dependency not manifest frozen')
   require(proof['collection'],'real original collection required')
   for collect in proof['collection']:
    pins([collect]);require(frozen.get(collect['path'])==collect['sha256'],'collection proof not frozen');actual=read(collect['path']);require(actual['collectonly']is True and sum(x['nodeid']==node for x in actual['items'])==1,'node not in actual original collection')
   result.append(node)
  return result
 finally:con.close()

def queue_db(root):
 c=sqlite3.connect(Path(root)/'screening.sqlite3',timeout=10)
 c.execute('CREATE TABLE IF NOT EXISTS attempts(node TEXT PRIMARY KEY,status TEXT NOT NULL,batch TEXT,record TEXT,started REAL NOT NULL,ended REAL)');c.commit();return c
def classify(reports,safe,history):
 if not safe:return'SCREENING_BLOCKED_UNSAFE'
 if any(r['outcome']=='failed'for r in reports):return'SCREENING_ASSERTION_FAIL'
 if any(r['outcome']=='skipped'or r.get('xfail')is not None for r in reports):return'SCREENING_SKIP'
 if len(reports)==3 and {r['phase']for r in reports}=={'setup','call','teardown'}and all(r['outcome']=='passed'for r in reports):
  return'SCREENING_ASSERTIONS_PASS_ACL_WINDOW'if history else'SCREENING_ASSERTIONS_PASS_NO_TARGET_PROOF'
 return'SCREENING_UNKNOWN'

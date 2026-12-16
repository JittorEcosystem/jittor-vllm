"""Host-safe real inventory -> producer refill. Never reserves or authorizes.

A Runtime caller must separately authenticate parent and reserve atomically using
its approved parent validator. Producing an unsigned child is not an execution.
"""
from pathlib import Path
import hashlib,importlib.util,json,os,sqlite3
HERE=Path(__file__).resolve().parent
ST=HERE.parent

def need(ok,msg):
 if not ok:raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(path):
 p=Path(path).resolve(strict=True);return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
def check_pin(row):
 p=Path(row['path']);need(p.is_absolute()and p.resolve(strict=True)==p and not p.is_symlink()and p.stat().st_uid==os.getuid()and sha(p)==row['sha256'],'input identity changed');return p

_PARENT_TABLES={
 'parent_identity':'CREATE TABLE parent_identity(singleton INTEGER PRIMARY KEY CHECK(singleton=1),sha TEXT NOT NULL,limits TEXT NOT NULL)',
 'reservations':'CREATE TABLE reservations(key TEXT PRIMARY KEY,ordinal INTEGER UNIQUE,nodes TEXT,physical INTEGER,seconds INTEGER,wait INTEGER,imports INTEGER)',
 'attempted_nodes':'CREATE TABLE attempted_nodes(node TEXT PRIMARY KEY,packet TEXT NOT NULL)',
 'child_launches':'CREATE TABLE child_launches(ordinal INTEGER PRIMARY KEY,key TEXT UNIQUE,state TEXT,grant TEXT,terminal TEXT)'}

def initialize_parent_ledger(ledger_path,parent_sha,limits):
 """Same exact persistent schema as bridge, no claim/import/node consumption.
 Production caller must authenticate its parent first. This data primitive is
 also exercised on an explicitly marked Host-only fixture, never as authority.
 """
 p=Path(ledger_path);need(p.is_absolute()and p.parent.resolve(strict=True)==p.parent and p.parent.stat().st_uid==os.getuid(),'invalid ledger parent')
 need(type(parent_sha)is str and len(parent_sha)==64 and all(c in '0123456789abcdef'for c in parent_sha),'invalid parent identity')
 new=not p.exists()
 if new:
  fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
 else:need(p.resolve(strict=True)==p and not p.is_symlink()and p.stat().st_uid==os.getuid(),'invalid existing ledger identity')
 con=sqlite3.connect(p,timeout=5)
 canonical=lambda value:json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
 try:
  con.execute('BEGIN IMMEDIATE')
  if new:
   for sql in _PARENT_TABLES.values():con.execute(sql)
   con.execute('INSERT INTO parent_identity VALUES(1,?,?)',(parent_sha,canonical(limits)))
  rows=dict(con.execute("SELECT name,sql FROM sqlite_master WHERE type='table'"))
  normalize=lambda sql:''.join(sql.lower().split())
  need(set(rows)==set(_PARENT_TABLES)and all(normalize(rows[k])==normalize(v)for k,v in _PARENT_TABLES.items()),'existing parent ledger schema is incomplete/unknown')
  need(con.execute('SELECT sha,limits FROM parent_identity WHERE singleton=1').fetchall()==[(parent_sha,canonical(limits))],'existing parent identity/budget mismatch')
  need(con.execute('PRAGMA quick_check').fetchall()==[('ok',)],'existing parent ledger corrupt')
  con.commit()
  return {'schema':'EXACT_PARENT_LEDGER_INITIALIZED_NO_RESERVATION_V4','parent_sha256':parent_sha,'new':new,'reservations_added':0,'Core_imports_reserved':0,'authority_created':False}
 except BaseException:con.rollback();raise
 finally:con.close()

def cumulative_snapshot(ledger_path,expected_parent_sha):
 p=Path(ledger_path)
 need(p.is_absolute()and p.parent.resolve(strict=True)==p.parent and p.parent.stat().st_uid==os.getuid(),'noncanonical cumulative ledger parent')
 if not p.exists():return {'parent_sha256':expected_parent_sha,'reservations':[],'attempted_nodes':[],'next_ordinal':0,'counts':{'batches':0,'nodes':0,'imports':0,'seconds':0,'wait_seconds':0}}
 need(p.resolve(strict=True)==p and not p.is_symlink()and p.stat().st_uid==os.getuid(),'foreign cumulative ledger')
 con=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True);con.row_factory=sqlite3.Row
 try:
  need(con.execute('PRAGMA quick_check').fetchone()[0]=='ok','cumulative ledger corrupt')
  tables={r[0]for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
  need(set(_PARENT_TABLES)==tables,'cumulative ledger schema missing/unknown')
  identity=con.execute('SELECT sha,limits FROM parent_identity WHERE singleton=1').fetchone();need(identity and identity['sha']==expected_parent_sha,'different parent budget identity')
  reservations=[dict(r)for r in con.execute('SELECT *FROM reservations ORDER BY ordinal')]
  attempted=[r[0]for r in con.execute('SELECT node FROM attempted_nodes ORDER BY node')]
  if reservations:
   need('child_launches'in tables,'reservation without terminal lifecycle cannot refill')
   terminal={r['ordinal']:dict(r)for r in con.execute('SELECT ordinal,key,state,terminal FROM child_launches')}
   for row in reservations:
    t=terminal.get(row['ordinal']);need(t and t['key']==row['key']and t['state']=='FINISHED'and json.loads(t['terminal']).get('safe_to_continue')is True,'unresolved/unsafe child forbids refill')
  need(len({r['ordinal']for r in reservations})==len(reservations),'duplicate ordinal')
  need(sorted(attempted)==sorted(n for r in reservations for n in json.loads(r['nodes'])),'attempted/reservation set differs')
  return {'parent_sha256':expected_parent_sha,'limits':json.loads(identity['limits']),'reservations':reservations,'attempted_nodes':attempted,
   'next_ordinal':max((r['ordinal']for r in reservations),default=-1)+1,'counts':{'batches':len(reservations),'nodes':len(attempted),'imports':sum(r['imports']for r in reservations),'seconds':sum(r['seconds']for r in reservations),'wait_seconds':sum(r['wait']for r in reservations)}}
 finally:con.close()

def verified_cache_response(previous_safe_cache_info,parent_binding,validator,policy):
 if previous_safe_cache_info is None:return None
 need(parent_binding is not None and validator is not None and policy is not None,'cache transition lacks exact bound validator/policy/parent')
 check_pin(validator);check_pin(policy)
 from parent_controller_adapter import load_exact_cache_validator
 module=load_exact_cache_validator(validator)
 receipt=module.verify_transition(policy['path'],policy['sha256'],parent_binding,previous_safe_cache_info)
 need(receipt.get('schema')=='PARENT_VALIDATED_SAFE_CHILD_POST_CACHE_V1'and receipt.get('status')=='VERIFIED_PROSPECTIVE_POST_CACHE_NOT_CURRENT_ADMISSION'and receipt.get('activation_allowed')is True,'cache transition NOT_ACTIVATED')
 return receipt

def next_child_fits(counts,limits):
 """Exact proposed child cfg reserves600s total phase and120s wait."""
 requirements={'batches':(1,'max_batches'),'nodes':(1,'max_new_nodes'),'imports':(1,'max_core_imports'),'seconds':(600,'total_wall_seconds'),'wait_seconds':(120,'max_resource_wait_seconds_total')}
 need(all(type(counts[k])is int and counts[k]>=0 for k in requirements),'invalid cumulative counters')
 return all(counts[k]+amount<=limits[limit]for k,(amount,limit)in requirements.items())

def refill_next_child(*,parent_request,reviews,base_config,ledger_path,output_root,physical,batch_size,
 previous_safe_cache_info=None,cache_transition_validator=None,cache_transition_policy=None,parent_binding=None,parent_budget_sha=None):
 """Generate next unsigned original-node packet using the existing real producer.
 parent_budget_sha must be actual parent SHA for production; pending Host proposals
 may use the exact pending Request SHA but can never create a launch grant.
 """
 check_pin(parent_request);request=read(parent_request['path']);base_config=Path(base_config);base=read(base_config)
 need(request['candidate']==base['candidate']and request['Core']==base['Core'],'candidate/Core differs from finite Request')
 need(type(physical)is int and physical in request['physical_devices'],'physical device outside finite Request')
 need(type(batch_size)is int and 1<=batch_size<=request['refill_batch_size']<=100,'invalid bounded batch size')
 root=Path(output_root);need(root.parent==ST and root.resolve(strict=True)==root,'output root must be this versioned direct_state directory')
 allowed=request['parent_derived_child_policy']['source_review_pins']
 for path in reviews:need(pin(path)in allowed,'review not in exact parent finite source scope')
 budget_sha=parent_budget_sha or parent_request['sha256'];snap=cumulative_snapshot(ledger_path,budget_sha);limits=request['limits']
 if snap.get('limits')is not None:need(snap['limits']==limits,'ledger limits differ from finite Request')
 if not next_child_fits(snap['counts'],limits):
  return {'status':'FINITE_PARENT_BUDGET_EXHAUSTED','execution_authorized':False,'ROOT_GO_created':False}
 need(snap['next_ordinal']<limits['max_batches'],'ordinal outside parent')
 spec=importlib.util.spec_from_file_location('existing_refill_producer',HERE/'produce_child_drafts.py');producer=importlib.util.module_from_spec(spec);spec.loader.exec_module(producer)
 eligible=[]
 for path in reviews:
  nodes,_,_=producer.qualified_rows(read(path),base);eligible.extend(nodes)
 need(len(set(eligible))==len(eligible),'duplicate node across source-reviewed functions')
 need(set(eligible)<=set(request['initial_source_reviewed_new_nodes']),'inventory expands approved finite scope')
 remaining=sorted(set(eligible)-set(snap['attempted_nodes']))
 if not remaining:return {'status':'SOURCE_REVIEWED_INVENTORY_EXHAUSTED','execution_authorized':False,'ROOT_GO_created':False,'excluded_parent_nodes':snap['attempted_nodes']}
 count=min(batch_size,limits['max_new_nodes']-snap['counts']['nodes']);need(count>0,'node budget exhausted')
 receipt=verified_cache_response(previous_safe_cache_info,parent_binding,cache_transition_validator,cache_transition_policy)
 layout=request['derived_state_paths'];need(layout['child_directory_parent']==str(ST)and layout['ordinal_width']==3 and layout['child_output_suffix']=='physical{selected}/run','unreviewed child output layout')
 prefix=layout['child_directory_prefix'];need(type(prefix)is str and prefix.startswith(root.name+'-')and '/'not in prefix and '..'not in prefix,'unbound child prefix')
 target=ST/(prefix+('%03d'%snap['next_ordinal']))
 if target.exists():
  done=target/'REFILL_RESULT.json';need(done.is_file(),'partial prior child draft requires review')
  saved=read(done);need(saved['parent_request']==parent_request and saved['cumulative_snapshot']==snap and saved['selected_nodes']==remaining[:count],'existing draft identity/selection differs')
  for name in('descriptor','config','request'):check_pin(saved[name])
  return saved
 target.mkdir()
 # Root receipt is persisted as its own schema, never forged to PASS_ROOT.
 cache_args=None
 if receipt is not None:
  receipt_path=target/'PARENT_CACHE_TRANSITION.json';receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
  cache_args={'receipt':pin(receipt_path),'verified_response':receipt,'validator':cache_transition_validator,'policy':cache_transition_policy,'parent_binding':parent_binding,'previous_safe_cache_info':previous_safe_cache_info}
 result=producer.prepare(reviews,base_config,target,HERE/'runtime',snap['next_ordinal'],parent_request_override=parent_request,
  excluded_parent_nodes=snap['attempted_nodes'],batch_size=count,selection_context=snap,cache_transition_receipt=cache_args)
 dpath=target/('physical%d/DESCRIPTOR_DRAFT.json'%physical);d=read(dpath)
 need(d['parent_request']==parent_request and d['nodes']==remaining[:count]and d['parent_packet_ordinal']==snap['next_ordinal'],'producer parent/node/ordinal binding differs')
 saved={'schema':'ACTUAL_REAL_PRODUCER_REFILL_UNSIGNED_CHILD_V4','status':'UNSIGNED_CHILD_DRAFT_CREATED_NOT_EXECUTABLE','parent_request':parent_request,
  'candidate':base['candidate'],'Core':base['Core'],'physical':physical,'ordinal':snap['next_ordinal'],'selected_nodes':d['nodes'],'cumulative_snapshot':snap,
  'descriptor':pin(dpath),'config':d['config'],'request':d['request'],'cache_transition':'ACTUAL_ROOT_VALIDATED_PROSPECTIVE_RECEIPT'if receipt else'BASELINE_UNCHANGED_NO_TRANSITION_ACTIVATED',
  'production_permission':False,'ROOT_GO_created':False,'Core_builds':0,'Core_imports':0,'NPU_calls':0}
 (target/'REFILL_RESULT.json').write_text(json.dumps(saved,indent=2)+'\n')
 return saved

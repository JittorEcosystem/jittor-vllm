"""Finite Host-only regression using real saved metadata and private owned fixture lock."""
import ast,copy,fcntl,hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
TOOLS=Path(__file__).resolve().parent
sys.path.insert(0,str(TOOLS))
def audit(event,args):
 if event=='import' and str(args[0]).split('.')[0] in {'jittor','jittor_core','torch','torch_npu','acl','vllm'}:raise RuntimeError(('FORBIDDEN_RUNTIME',args[0]))
 if event=='subprocess.Popen':
  argv=args[1]
  assert isinstance(argv,list) and argv[0]==sys.executable and argv[1:4]==['-I','-S','-B'] and str(Path(__file__).resolve()) in argv,'only exact Host regression child allowed'
sys.addaudithook(audit)
import basic_batch,classified_shared_admission as guard,routine_shared_runtime as glue,routine_host_lifecycle as life
if len(sys.argv)>1 and sys.argv[1] in ('--lease-child','--lease-grandchild'):
 fd,w=glue.attach_lease()
 assert not w.stop.is_set()
 if sys.argv[1]=='--lease-child':
  env=glue.child_lease(os.environ,fd)
  r=subprocess.run([sys.executable,'-I','-S','-B',str(Path(__file__).resolve()),'--lease-grandchild'],env=env,pass_fds=(fd,),capture_output=True,text=True,timeout=3)
  assert r.returncode==0,r.stderr
 w.close();print('SAME_OWNED_HOST_OFD_PARENT_AND_GRANDCHILD_PASS');raise SystemExit(0)
if len(sys.argv)>1 and sys.argv[1]=='--lease-reject':
 try:glue.attach_lease()
 except (AssertionError,ValueError):print('REJECTED_BAD_HOST_LEASE');raise SystemExit(0)
 raise AssertionError('bad lease accepted')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=TOOLS.parents[1]
proof=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/npu-test-coordination-20261118/b1-routine-resume-20261207/INITIAL_DEVICE1_CLASSIFIED_SHARED_PROOF.json')
v=json.loads(proof.read_text());obs=v['observations'][-1];cfg=v['shared_contract'];snap=obs['snapshot'];ident={x['pid']:x['identity'] for x in obs['external_idle']};pid=snap['processes'][0]['pid']
assert sha(TOOLS/'classified_shared_admission.py')==v['guard_source_sha256']
nodes=json.loads((base/'SELECTED_NODES.json').read_text())['nodes'];assert basic_batch.validate_routine_fullhead_scope(nodes);basic_batch.check_sources()
results={};guard.evaluate(copy.deepcopy(snap),cfg,copy.deepcopy(ident),{},prelaunch=True);results['recorded_idle_context']='PASS_OFFLINE_ONLY_NOT_CURRENT_ADMISSION'
def reject(name,mutate):
 s=copy.deepcopy(snap);i=copy.deepcopy(ident);c=copy.deepcopy(cfg);previous={pid:dict(cpu_ticks=ident[pid]['cpu_ticks'],observed_monotonic=time.monotonic()-1)};own={};mutate(s,i,c,previous,own)
 try:guard.evaluate(s,c,i,previous,own,prelaunch=True)
 except (AssertionError,ValueError):results[name]='REJECTED';return
 raise AssertionError(name+' accepted')
reject('unknown_pid',lambda s,i,c,p,o:s['processes'].append(dict(pid=99999991,name='unknown',memory_mib=1)))
reject('external_uid_changed',lambda s,i,c,p,o:i[pid].update(uid=1))
reject('external_start_reused',lambda s,i,c,p,o:i[pid].update(start_ticks=1))
reject('external_command_active',lambda s,i,c,p,o:i[pid].update(command='ray::compute'))
reject('external_state_changed',lambda s,i,c,p,o:i[pid].update(state='D'))
reject('external_memory_increase',lambda s,i,c,p,o:s['processes'][0].update(memory_mib=178))
reject('external_cpu_active',lambda s,i,c,p,o:i[pid].update(cpu_ticks=i[pid]['cpu_ticks']+1000))
reject('external_invisible',lambda s,i,c,p,o:i.update({pid:None}))
reject('insufficient_hbm',lambda s,i,c,p,o:s.update(free_mib=49151))
reject('wrong_device',lambda s,i,c,p,o:s.update(physical=0))
reject('wrong_pci',lambda s,i,c,p,o:s.update(pci='0000:00:00.0'))
reject('prelaunch_compute',lambda s,i,c,p,o:s.update(AICore_pct=100))
# Real current Host PID identity is used solely as a metadata fixture; no device query or claim.
me=life.identity(os.getpid());ownrow=dict(pid=os.getpid(),name='host-fixture',memory_mib=1);s=copy.deepcopy(snap);s['processes'].append(ownrow);s['AICore_pct']=100;i=copy.deepcopy(ident);i[me['pid']]=dict(uid=me['uid'],start_ticks=me['start']);own={me['pid']:dict(uid=me['uid'],start_ticks=me['start'])}
guard.evaluate(s,cfg,i,{},own,prelaunch=False);results['verified_own_compute_metadata']='PASS_OFFLINE_ONLY'
i[me['pid']]['start_ticks']+=1
try:guard.evaluate(s,cfg,i,{},own,prelaunch=False)
except AssertionError:results['own_pid_reused']='REJECTED'
else:raise AssertionError('own PID reuse accepted')
import pooler_batch
try:pooler_batch.validate_card4_snapshot({},'',cfg['physical_pci'])
except RuntimeError:results['legacy_empty_device_gate']='REJECTED_DIRECT_USE'
else:raise AssertionError('legacy gate active')
projector=ast.parse((TOOLS/'projector_packet.py').read_text());called={n.func.attr for n in ast.walk(projector)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)}
assert not called.intersection({'parse_snapshot','card4_excerpt','validate_card4_snapshot'})
assert {'guarded_check','own_sessions','run_bounded'}.issubset(called)
results['actual_controller_no_legacy_empty_device_calls']='PASS'
# A new fixture lock only; never touch the real V2 lock or device.
with tempfile.TemporaryDirectory(prefix='owned-host-lease-',dir=base)as d:
 lock=Path(d)/'fixture.lock';lock.touch(mode=0o600);fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  b=dict(schema='B1_ROUTINE_SHARED_EXISTING_OFD_V1',parent=me,deadline=time.monotonic()+10,lock_path=str(lock),metadata=life.lock_metadata(fd));env=dict(os.environ,B1_ROUTINE_LIFETIME_FD=str(fd),B1_ROUTINE_LIFETIME_LEASE=json.dumps(b))
  r=subprocess.run([sys.executable,'-I','-S','-B',str(Path(__file__).resolve()),'--lease-child'],env=env,pass_fds=(fd,),capture_output=True,text=True,timeout=5);assert r.returncode==0,r.stderr;results['actual_two_generation_same_owned_host_fd']='PASS'
  for name,change in [('wrong_parent',lambda q:q['parent'].update(pid=1)),('expired_deadline',lambda q:q.update(deadline=time.monotonic()-1)),('wrong_lock_metadata',lambda q:q['metadata'].update(st_ino=0))]:
   q=copy.deepcopy(b);change(q);e=dict(env,B1_ROUTINE_LIFETIME_LEASE=json.dumps(q));r=subprocess.run([sys.executable,'-I','-S','-B',str(Path(__file__).resolve()),'--lease-reject'],env=e,pass_fds=(fd,),capture_output=True,text=True,timeout=3);assert r.returncode==0,r.stderr;results[name]='REJECTED_REAL_HOST_CHILD'
 finally:os.close(fd)
print(json.dumps(dict(status='PASS_HOST_ONLY',selected_original_nodes=16,source_proof=str(proof),source_proof_sha256=sha(proof),guard_sha256=sha(TOOLS/'classified_shared_admission.py'),results=results,Core_loads=0,Core_builds=0,ACL_Runtime_calls=0,real_V2_lock_calls=0,current_resource_admission=False),indent=2))

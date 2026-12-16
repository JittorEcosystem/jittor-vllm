"""Reuse strict source-qualified JIT and holder auditors for a prospective HTTP phase."""
import copy,hashlib,importlib.util,json,pathlib,shlex,stat
D=pathlib.Path(__file__).resolve().parent;S=D.parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def prepare(c):
 src=S/'b2-g55-sodium-holder-corrected-20261214/PROSPECTIVE_EXACT_CACHE_POLICY.json'
 if not src.exists():src=S/'b2-g55-main-continuation-20261214/PROSPECTIVE_EXACT_CACHE_POLICY.json'
 p=json.loads(src.read_text());oldcore=pathlib.Path(p['Core']['path']);core=pathlib.Path(c['core_file']);oldframework=next(x[2:]for x in p['command_templates'][0]if x.startswith('-I')and x.endswith('/jittor/src'))[:-4]
 oldcompiler=pathlib.Path(p['compiler']['path']);newcompiler=pathlib.Path(c['environment']['JT_BUILD_CC_PATH'])
 oldstage=oldcompiler.parent.parent
 def mapped(v):return v.replace(str(oldcore.parent),str(core.parent)).replace(oldframework,c['framework_directory']).replace(str(oldcompiler.parent),str(newcompiler.parent)).replace(str(oldstage),str(S/'b2-http955e-bootstrap-corrected-request-20261214'))
 def pin(path):return dict(path=str(path),sha256=sha(path))
 q=copy.deepcopy(p);q.update(schema='HTTP955E_SOURCE_BOUND_PROSPECTIVE_JIT_POLICY_V1',Core=pin(core),stamp=pin(c['core_stamp']),compiler=pin(c['environment']['JT_BUILD_CC_PATH']),Framework=c['framework_commit'],Adapter=c['product_commit'],jit_directory=str(core.parent/'jit'),max_new_groups=64,max_new_bytes=128*1024**2)
 q['command_templates']=[[mapped(x)for x in row]for row in p['command_templates']];q['frozen_generators']=[pin(mapped(x['path']))for x in p['frozen_generators']];q['toolchain']=[pin(mapped(x['path']))for x in p['toolchain']]
 deps={};auditor=load(q['auditor_source']['path'],'old_strict_jit_parser')
 for path in p['dependency_sha256']:
  target=pathlib.Path(mapped(path))
  if target.is_file():deps[str(target)]=sha(target)
 for key in sorted(core.parent.rglob('*.key')):
  try:command,rows=auditor.key_file(key.read_bytes())
  except(ValueError,UnicodeError):continue
  for path,digest in rows:
   if pathlib.Path(path).is_file()and sha(path)==digest:deps[path]=digest
 q['dependency_sha256']=deps;q['no_post_HTTP_dependency_extension']=True;q['established_after_qualification_before_HTTP']=True
 for key in ('auditor_source','holder_auditor','strict_holder_auditor'):assert sha(q[key]['path'])==q[key]['sha256']
 out=D/'http-packet/PROSPECTIVE_RUNTIME_CACHE_POLICY.json';out.write_text(json.dumps(q,indent=2)+'\n');return q

def snapshot(c):
 rows={}
 for f in sorted(list(pathlib.Path(c['environment']['JITTOR_HOME']).rglob('*'))+list(pathlib.Path(c['temporary_output_policy']['root']).rglob('*'))):
  if f.is_file():
   st=f.lstat();assert stat.S_ISREG(st.st_mode)and not f.is_symlink()and st.st_uid==c['uid'];rows[str(f)]=dict(path=str(f),bytes=st.st_size,sha256=sha(f))
 return rows

def actors(c,process,out):
 result=[dict(pid=process['process']['pid'],command=process['command'],first_ns=process['started_ns'],last_ns=process['finished_ns'])]
 for f in out.glob('lifecycle-engine-*.lease.json'):
  row=json.loads(f.read_text());child=row['child'];api=row['api'];assert child['ppid']==api['pid']==process['process']['pid']and child['uid']==api['uid']==c['uid']
  assert api['start']==process['process']['start_ticks'];start=json.loads((out/('engine-spawn-%s.startup.json'%child['pid'])).read_text());assert start['pid']==child['pid']and start['uid']==child['uid']and start['start_ticks']==child['start']
  command=[x.decode()for x in bytes.fromhex(child['argv']).split(b'\0')if x];assert command[0]==c['worker_command'][0]and 'multiprocessing.spawn'in ' '.join(command)
  result.append(dict(pid=child['pid'],command=command,first_ns=max(process['started_ns'],f.stat().st_mtime_ns),last_ns=process['finished_ns']))
 assert len(result)<=2;return result

def audit(c,before,after,process,out):
 out=pathlib.Path(out);p=json.loads((out.parent/'PROSPECTIVE_RUNTIME_CACHE_POLICY.json').read_text());assert p['Core']['path']==c['core_file']and p['Core']['sha256']==c['core_sha256']and sha(c['core_file'])==c['core_sha256']and sha(c['core_stamp'])==c['core_stamp_sha256']
 assert not set(before)-set(after),'missing old cache files';lock=str(pathlib.Path(c['core_file']).parents[2]/'jittor.lock');changed=[f for f in before if before[f]!=after[f]];assert set(changed)<={lock},'unknown existing mutation';members=actors(c,process,out)
 holder=[]
 if changed:
  h=load(p['holder_auditor']['path'],'same_exact_holder');strict=load(p['strict_holder_auditor']['path'],'same_native_holder');errors=[]
  for actor in members:
   cfg=dict(Core={'path':c['core_file']},framework_directory=c['framework_directory'],worker_command=actor['command'],worker_seconds=c['worker_timeout_seconds']);pr=dict(process,process={'pid':actor['pid']},command=actor['command']);imports=dict(worker_pid=actor['pid'],worker_entry_wall_ns=actor['first_ns'],worker_exit_observation_wall_ns=actor['last_ns'])
   try:holder.append(h.holder(cfg,{'worker_process':pr},imports,after[lock],strict));break
   except(ValueError,strict.CacheIntegrityError)as e:errors.append(str(e))
  assert holder,'unqualified final holder: '+str(errors)
 added=set(after)-set(before);temporary=[]
 temp=load(D/'http-tools/received_engine_temporary.py','original_HTTP_temporary_contract')
 for f in list(added):
  if pathlib.Path(f).parent==pathlib.Path(c['temporary_output_policy']['root']):
   if pathlib.Path(f).name==c['model_download_lock_policy']['basename']:temporary.append(temp.validate_exact_model_download_lock(f,c['model_download_lock_policy'],c['uid']))
   else:temporary.append(temp.validate_new_filestore(f,c['temporary_output_policy'],c['uid']))
   added.remove(f)
 assert sum(after[f]['bytes']for f in added)<=p['max_new_bytes'];groups={};jit=pathlib.Path(c['core_file']).parent/'jit'
 for f in added:
  path=pathlib.Path(f);suffix=next((x for x in('.so.key','.so.d','.so','.cc')if f.endswith(x)),None);assert path.parent==jit and suffix,'unknown new cache artifact';groups.setdefault(f[:-len(suffix)],{})[suffix]=f
 assert len(groups)<=64 and all(set(x)=={'.cc','.so','.so.d','.so.key'}for x in groups.values())
 logs=[out/'engine.stdout',out/'engine.stderr'];assert sum(f.stat().st_size for f in logs)<=p['max_log_bytes'];transcript=b'\n'.join(f.read_bytes()for f in logs);aud=load(p['auditor_source']['path'],'actual_strict_runtime_jit');qualified=[]
 for files in groups.values():
  found=[]
  for actor in members:
   try:found.append(aud.audit_group(p,files,dict(uid=c['uid'],worker_pid=actor['pid'],first_ns=actor['first_ns'],last_ns=actor['last_ns'],post_files=after),transcript))
   except(ValueError,AssertionError):pass
  assert len(found)==1,'JIT source/actor unavailable or ambiguous';qualified+=found
 return dict(status='PASS_EXACT_HTTP_PRIVATE_CACHE_ONLY',new_groups=len(groups),runtime_JIT=qualified,temporary=temporary,holder=holder,old_files_unchanged_except_proven_holder=True,unknown_changes_allowed=False,Core_and_stamp_unchanged=True)

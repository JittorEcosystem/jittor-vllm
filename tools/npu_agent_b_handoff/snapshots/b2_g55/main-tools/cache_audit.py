"""G55 adapter to existing exact Runtime-JIT and holder auditors, not a broad whitelist."""
import hashlib,importlib.util,json,os,pathlib,re,shlex,stat,subprocess
D=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def config_value(config):return json.loads((D/'RUN_CONFIG.json').read_text())if config is None else config
def policy_value(c):
 p=c['cache_policy'];assert sha(p['path'])==p['sha256'];v=json.loads(pathlib.Path(p['path']).read_text())
 for row in [v['compiler'],v['Core'],v['stamp'],v['BLAS_library']]+v['frozen_generators']+v['toolchain']+v['BLAS_sources']+v['Core_jit_utils']+[v['auditor_source'],v['holder_auditor'],v['strict_holder_auditor']]:assert sha(row['path'])==row['sha256'],row['path']
 return v

def snapshot(config=None):
 c=config_value(config);root=pathlib.Path(c['environment']['JITTOR_HOME']);result={}
 for path in sorted(root.rglob('*')):
  if path.is_file():
   st=path.lstat();assert stat.S_ISREG(st.st_mode)and not path.is_symlink()and st.st_uid==c['uid'],'noncanonical private cache object'
   result[str(path)]={'path':str(path),'bytes':st.st_size,'sha256':sha(path)}
 return result

def classify_added(c,added,policy):
 core=pathlib.Path(c['core_file']);jit=core.parent/'jit';custom=core.parent/'custom_ops';obj=core.parent/'obj_files';stem='gen_ops_blas_batched_matmul_blas_matmul';suffix='.cpython-311-aarch64-linux-gnu.so'
 aux={str(custom/(stem+x))for x in('.cc','.h',suffix,suffix+'.key',suffix+'.build_stamp.json')}
 for name in(stem,'blas_batched_matmul_op','blas_matmul_op','blas_runtime'):
  aux.update(str(obj/(name+'.cc.o'+ext))for ext in('','.d','.key'))
 groups={};auxnew=set()
 for path in added:
  p=pathlib.Path(path)
  if p.parent==jit:
   ending=next((x for x in('.so.key','.so.d','.so','.cc')if path.endswith(x)),None);assert ending,'unknown JIT extension'
   groups.setdefault(path[:-len(ending)],{})[ending]=path
  else:assert path in aux,'unknown new private cache file: '+path;auxnew.add(path)
 assert len(groups)<=policy['max_new_groups']and len(auxnew)<=17
 assert all(set(x)=={'.cc','.so','.so.d','.so.key'}for x in groups.values()),'incomplete Runtime-JIT group'
 return groups,auxnew,aux

def prebound_dependency_digest(dep,policy,allowed,post):
 # BLAS shared library was frozen before execution, distinct from generic JIT headers.
 if dep==policy['BLAS_library']['path']:
  return policy['BLAS_library']['sha256']
 return post[dep]['sha256']if dep in allowed and dep in post else policy['dependency_sha256'].get(dep)

def auxiliary(c,policy,files,allowed,post,directory,process):
 if not files:return {'new_files':0,'new_helper':False}
 assert directory.name in('prepare','qualification'),'BLAS generated outside single public prepare/qualification'
 if directory.name=='qualification':
  qualified=json.loads((directory/'CORE_VALIDATION_RESULT.json').read_text());assert qualified['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY';r=qualified['BLAS_qualification']
 else:r=json.loads((directory/'G55_WORKER_RESULT.json').read_text())
 assert r['status']=='PASS'
 call=r['actual_public_BLAS_compile_call'];assert len(call)==1 and call[0]['backend']=='cpu'and call[0]['return_module']is True
 assert call[0]['filenames']==[x['path']for x in policy['BLAS_sources']]
 for row in policy['BLAS_sources']:assert sha(row['path'])==row['sha256']
 lib=pathlib.Path(r['actual_BLAS_artifact']['path']);assert str(lib)in allowed and sha(lib)==r['actual_BLAS_artifact']['sha256']
 record=json.loads(pathlib.Path(str(lib)+'.build_stamp.json').read_text());core=pathlib.Path(c['core_file']);st=core.stat();assert record['stamp_version']==1
 assert record['ingredients']['cc_path']==c['environment']['JT_BUILD_CC_PATH']and record['ingredients']['backend']=='cpu'
 assert record['ingredients']['core_output']==[st.st_mtime_ns,st.st_size]
 expected={x['path']:[pathlib.Path(x['path']).stat().st_mtime_ns,pathlib.Path(x['path']).stat().st_size]for x in policy['BLAS_sources']};assert record['sources']['files']==expected
 ext=record['ingredients']['extra_flags'];assert policy['BLAS_library']['path']in shlex.split(ext),'wrong source CBLAS linkage'
 compiler_records=[json.loads(x.read_text())for x in directory.glob('compiler-timeout-*.json')];assert compiler_records,'missing inherited-lock compiler audit'
 used=[]
 for name in files:
  f=pathlib.Path(name);st=f.lstat();assert stat.S_ISREG(st.st_mode)and not f.is_symlink()and st.st_uid==c['uid']
  assert process['started_ns']//10**9<=st.st_mtime_ns//10**9<=process['finished_ns']//10**9
  if name.endswith('.key'):
   audit=load(policy['auditor_source']['path'],'g55_reused_key_parser');command,rows=audit.key_file(f.read_bytes());argv=shlex.split(command);assert argv[0]==policy['compiler']['path']and argv.count('-o')==1
   out=argv[argv.index('-o')+1];assert out in allowed,'auxiliary command escaped exact artifact set'
   for dep,digest in rows:
    expected_digest=prebound_dependency_digest(dep,policy,allowed,post)
    assert expected_digest==digest and sha(dep)==digest,'unbound auxiliary dependency: '+dep
   candidates=[x for x in compiler_records if any(v==out or v.startswith(out+'.tmp.')for v in x['argv'])]
   assert candidates,'no actual bounded compiler output command for '+out
   for proof in candidates:
    assert proof['deadline']>0 and proof['duration']>0 and proof['kill_after']>0
   used.append({'key':name,'sha256':sha(name),'bounded_compiler_PIDs':[x['pid']for x in candidates]})
 summary=subprocess.run([policy['readelf']['path'],'-d','-Ws',str(lib)],capture_output=True,text=True,check=True).stdout
 assert 'PyInit_gen_ops_blas_batched_matmul_blas_matmul'in summary and 'PyInit_jittor_core'not in summary
 needed=re.findall(r'\(NEEDED\).*?\[([^]]+)\]',summary);permitted=set(policy['elf_links']['CPU_WITH_CORE']['needed'])|{pathlib.Path(policy['BLAS_library']['path']).name}
 assert set(needed)<=permitted,'unknown auxiliary ELF dependency'
 return {'new_helper':True,'files':[post[x]for x in sorted(files)],'source_bound_public_call':call,'compiler_proofs':used,'library_needed':needed,'Core_builds':0}

def registry_holder(c,process,directory,row,h,strict):
 """Only a genuinely admitted direct registry child can explain its saved holder."""
 leases=list(directory.glob('LEASE_registry_*.json'));assert len(leases)==1,'expected exactly one admitted registry actor'
 f=leases[0];lease=json.loads(f.read_text());who=lease['identity'];pid=who['pid'];binding=lease['binding'];parent=process['process']
 assert who['uid']==c['uid'] and who['ppid']==parent['pid'] and who['start']>=parent['start_ticks'],'foreign registry ancestry'
 actualparent=binding['parent'];assert actualparent['pid']==parent['pid'] and actualparent['start']==parent['start_ticks']and actualparent['uid']==parent['uid']
 assert binding['schema']=='F2B_PRIVATE_BOOTSTRAP_HOST_LEASE_V1'and binding['stage_role']=='support55'and binding['mode']=='registry'and binding['g55_task_id']==c['run_id']and binding['enforce_source_purpose']is True
 assert lease['lease']['pid']==pid and lease['lease']['parent']==actualparent and lease['lease']['metadata']==binding['metadata']and lease['lease']['Framework_imports_before_lease']==[]
 mainlease=json.loads((directory/('LEASE_main_%d.json'%parent['pid'])).read_text());assert mainlease['identity']==actualparent and mainlease['binding']['metadata']==binding['metadata']and mainlease['binding']['deadline']==binding['deadline']
 command=[c['main_command'][0],'-m','vllm.model_executor.models.registry'];assert bytes.fromhex(who['argv']).split(b'\0')[:-1]==[os.fsencode(x)for x in command],'registry actual argv differs'
 observed=[x for x in process['observed_session_identities']if x['pid']==pid];assert len(observed)==1 and observed[0]['uid']==who['uid']and observed[0]['start_ticks']==who['start'],'unobserved child identity'
 admission=json.loads((directory.parent/'REGISTRY_ADMISSION.json').read_text());source=pathlib.Path(c['installed_product_target'])/'vllm/model_executor/models/registry.py'
 assert admission=={'command':command,'parent_pid':parent['pid'],'role':'registry','original_source':str(source)}
 import ast
 code=ast.parse((pathlib.Path(c['installed_product_directory'])/'acl_async.py').read_text());sources=next(ast.literal_eval(x.value)for x in code.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='SOURCES'for t in x.targets));assert sha(source)==sources['vllm/model_executor/models/registry.py'],'registry source changed'
 core=json.loads((directory/('CORE_IMPORT_registry_%d.json'%pid)).read_text());assert core=={'path':c['core_file'],'sha256':c['core_sha256'],'pid':pid,'role':'registry'}
 exitpath=directory/('REGISTRY_EXIT_%d.json'%pid);exitrow=json.loads(exitpath.read_text());assert exitrow['process']==who and exitrow['admission']=={'kind':'g55-registry'}and type(exitrow['returncode'])is int and exitrow['returncode']>=0,'child signal/unknown exit'
 first=f.stat().st_mtime_ns;last=exitpath.stat().st_mtime_ns;assert process['started_ns']<=first<=last<=process['finished_ns']and (directory/('CORE_IMPORT_registry_%d.json'%pid)).stat().st_mtime_ns>=first
 cfg={'Core':{'path':c['core_file']},'framework_directory':c['framework_directory'],'worker_command':command,'worker_seconds':process['timeout_seconds']}
 child=dict(process,process={'pid':pid,'uid':who['uid'],'start_ticks':who['start']},command=command,started_ns=first,finished_ns=last)
 result=h.holder(cfg,{'worker_process':child},{'worker_pid':pid,'worker_entry_wall_ns':first,'worker_exit_observation_wall_ns':last},row,strict)
 result['qualified_actor']={'role':'registry','pid':pid,'parent_pid':parent['pid'],'actual_exitcode':exitrow['returncode'],'workflow_PASS_claimed':False,'entry_wall_ns':first,'exit_observation_wall_ns':last,'source':str(source),'source_sha256':sha(source)}
 return result

def audit(before,after,mode,process,config=None,directory=None):
 c=config_value(config);p=policy_value(c);directory=pathlib.Path(directory)if directory else D/'execution'/mode
 assert mode in('prepare','main')and directory==D/'execution'/mode
 missing=set(before)-set(after);assert not missing,'private cache removal: '+str(sorted(missing)[:3])
 changed=[x for x in before if before[x]!=after[x]];lock=str(pathlib.Path(c['core_file']).parents[2]/'jittor.lock');assert set(changed)<={lock},'private cache mutation: '+str(changed[:3])
 # Preserve exact existing source-bound native/Python holder validators.
 holders=[]
 if changed:
  h=load(p['holder_auditor']['path'],'g55_exact_holder');strict=load(p['strict_holder_auditor']['path'],'g55_exact_native_holder')
  cfg={'Core':{'path':c['core_file']},'framework_directory':c['framework_directory'],'worker_command':process['command'],'worker_seconds':process['timeout_seconds']}
  raw={'worker_process':process};imports={'worker_pid':process['process']['pid'],'worker_entry_wall_ns':process['started_ns'],'worker_exit_observation_wall_ns':process['finished_ns']}
  try:holders.append(h.holder(cfg,raw,imports,after[lock],strict))
  except (ValueError,strict.CacheIntegrityError):
   if mode!='main':raise
   holders.append(registry_holder(c,process,directory,after[lock],h,strict))
 added=set(after)-set(before);assert sum(after[x]['bytes']for x in added)<=p['max_new_bytes'],'finite private cache additions exceeded'
 groups,auxfiles,auxallowed=classify_added(c,added,p)
 audits=[]
 if groups:
  assert process['normal_exit']and not process['forced_signals'],'new JIT cannot qualify after unsafe/non-natural worker'
  logs=[directory/(mode+'.stdout'),directory/(mode+'.stderr')];assert sum(x.stat().st_size for x in logs)<=p['max_log_bytes']
  transcript=b'\n'.join(x.read_bytes()for x in logs);m=load(p['auditor_source']['path'],'g55_exact_runtime_jit')
  context={'uid':c['uid'],'worker_pid':process['process']['pid'],'first_ns':process['started_ns'],'last_ns':process['finished_ns'],'post_files':after}
  audits=[m.audit_group(p,files,context,transcript)for files in groups.values()]
 result={'schema':'G55_EXACT_PRIVATE_CACHE_DELTA_V1','mode':mode,'before_files':len(before),'after_files':len(after),'missing':[],'Core_and_stamp_unchanged':sha(c['core_file'])==c['core_sha256']and sha(c['core_stamp'])==c['core_stamp_sha256'],'runtime_JIT':audits,'BLAS':auxiliary(c,p,auxfiles,auxallowed,after,directory,process),'holder':holders,'unknown_changes_allowed':False}
 assert result['Core_and_stamp_unchanged'];return result

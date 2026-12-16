"""Proposed Host-only Runtime-JIT contract; not imported/activated by any runner.
Full compiler execve is not observed: native Generate/Run-cmd transcript plus
frozen compiler/dependencies/worker identity is the proposed provenance boundary.
"""
import hashlib,json,os,re,shlex,stat,struct,subprocess
from pathlib import Path

def need(ok,msg):
 if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def pin(p):return dict(path=str(p),sha256=sha(p))
def normalized(argv,source,output):
 need(argv.count(source)==1 and argv.count(output)==1,'source/output not unique')
 return ['$SOURCE'if a==source else '$OUTPUT'if a==output else a for a in argv]
def dependency_file(data):
 text=data.decode().replace('\\\n','');target,sep,rest=text.partition(':');need(sep==':','invalid dependency file');return target.strip(),shlex.split(rest)
def key_file(data):
 lines=data.decode().splitlines();need(lines,'empty key');rows=[]
 for line in lines[1:]:
  m=re.fullmatch(r'# (.+): ([0-9a-f]{64})',line);need(m is not None,'missing/invalid dependency digest');rows.append(m.groups())
 need(len({x[0]for x in rows})==len(rows),'duplicate key dependency');return lines[0],rows

def output_depfile(argv,out,pid):
 need(argv.count('-MF')==1,'missing/duplicate depfile flag')
 value=argv[argv.index('-MF')+1]
 need(re.fullmatch(re.escape(out)+r'\.d\.tmp\.'+str(pid)+r'\.(?:0|[1-9][0-9]*)',value)is not None,'depfile worker PID/counter differs')
 return value

def validate_native_transcript(data,source,source_bytes,command,worker_pid):
 # Test fixtures are explicitly Host parser fixtures, never claimed native run output.
 # No arbitrary regexp matching of C++ content: exact bytes emitted by frozen Generate.
 text=re.sub(rb'\x1b\[[0-9;]*m',b'',data)
 generated=b'Generate '+os.fsencode(source)+b'\n'+source_bytes
 need(generated in text,'native Generate exact source transcript missing')
 argv=shlex.split(command);out=argv[argv.index('-o')+1];insertion=command.rfind(' -o ');need(insertion>=0,'missing original -o')
 matches=[]
 for line in text.decode(errors='strict').splitlines():
  if 'Run cmd: 'not in line:continue
  prefix,cmd=line.split('Run cmd: ',1)
  if 'cache_compile.cc:583'not in prefix:continue
  actual=shlex.split(cmd);base=shlex.split(command)
  if source not in actual or out not in actual:continue
  pos=base.index('-o');mf=output_depfile(actual,out,worker_pid)
  expected=base[:pos]+['-MD','-MF',mf]+base[pos:]
  if actual==expected:matches.append(line)
 need(len(matches)==1,'native exact Run cmd event missing/duplicate/wrong origin')
 # Generate must come from the pinned source logger's expected line, not arbitrary test output.
 pos=text.index(generated);prefix=text[:pos].split(b'\n')[-1]
 need(b'jit_compiler.cc:990'in prefix,'native Generate source location mismatch')
 return dict(native_generate_byte_match=True,native_compile_command_match=True,compiler_execve_claimed=False)

def validate_elf_header(elf):
 need(len(elf)>=64 and elf[:7]==b'\x7fELF\x02\x01\x01','bad ELF')
 need(struct.unpack_from('<HH',elf,16)==(3,183),'wrong ELF ABI/type')

def audit_group(policy,files,context,transcript=None):
 need(set(files)=={'.cc','.so','.so.d','.so.key'},'incomplete four-file JIT group')
 data={s:Path(p).read_bytes()for s,p in files.items()};source=files['.cc'];output=files['.so'];root=Path(policy['jit_directory']);stem=source[:-3]
 need(re.fullmatch(r'[A-Za-z0-9_]+_op',Path(stem).name)is not None,'unexpected JIT basename')
 for suffix,p in files.items():
  p=Path(p);need(str(p)==stem+suffix and p.parent==root and p.resolve()==p,'JIT path/group escape')
  row=context['post_files'][str(p)];need(sha(p)==row['sha256']and p.stat().st_size==row['bytes'],'artifact differs from full post snapshot');st=p.lstat();need(stat.S_ISREG(st.st_mode)and not p.is_symlink(),'noncanonical JIT file')
  need(st.st_uid==context['uid']and context['first_ns']//10**9<=st.st_mtime_ns//10**9<=context['last_ns']//10**9 and context['first_ns']//10**9<=st.st_ctime_ns//10**9<=context['last_ns']//10**9,'JIT UID/filesystem-second window outside owned worker')
 for item in [policy['compiler'],policy['readelf']]+policy['toolchain']+policy['frozen_generators']+[policy['Core'],policy['stamp']]:need(sha(item['path'])==item['sha256'],'frozen compiler/generator/Core/stamp mismatch')
 command,rows=key_file(data['.so.key']);need(not any(c in command for c in (';','&&','||','`','$(','\n')),'unapproved shell syntax')
 argv=shlex.split(command);need(argv[0]==policy['compiler']['path']and argv.count('-o')==1 and argv[argv.index('-o')+1]==output,'compiler/output mismatch')
 template=normalized(argv,source,output);need(template in policy['command_templates'],'compiler flags/include/link template mismatch')
 target,deps=dependency_file(data['.so.d']);need(re.fullmatch(re.escape(output)+r'\.tmp\.'+str(context['worker_pid'])+r'\.(?:0|[1-9][0-9]*)',target)is not None,'worker PID temporary target mismatch')
 expected=[]
 for p in [source]+deps:
  if p and p!='dynamic_lookup'and p not in expected and not p.endswith('b'):expected.append(p)
 need([p for p,h in rows]==expected,'key dependency order/set mismatch')
 dep_pins=policy['dependency_sha256'];new_source_digest=hashlib.sha256(data['.cc']).hexdigest()
 for p,h in rows:
  need(Path(p).is_absolute()and '..'not in Path(p).parts,'dependency path escape')
  need(h==(new_source_digest if p==source else dep_pins.get(p)),'dependency absent from frozen input set/digest mismatch')
  need(sha(p)==h,'actual dependency bytes changed')
 elf=data['.so'];validate_elf_header(elf)
 summary=subprocess.run([policy['readelf']['path'],'-d','-Ws',output],capture_output=True,text=True,check=True).stdout
 need('PyInit_'not in summary,'complete Core/Python extension is not runtime JIT')
 need(re.search(r'_ZN6jittor\d+(?:Fused|Random|Code)Op7jit_runEv',summary)is not None,'unreviewed operator symbol family')
 needed=re.findall(r'\(NEEDED\).*?\[([^]]+)\]',summary);rpath=re.findall(r'\((?:RUNPATH|RPATH)\).*?\[([^]]+)\]',summary)
 mode='CPU_WITH_CORE'if '-l:jittor_core.cpython-311-aarch64-linux-gnu.so'in argv else'ACL_CODE_CANN_ONLY'
 need(set(needed)<=set(policy['elf_links'][mode]['needed'])and rpath==policy['elf_links'][mode]['rpath'],'ELF dependency/Core linkage mismatch')
 if mode=='CPU_WITH_CORE':need(Path(policy['Core']['path']).name in needed,'actual Core link missing')
 result=dict(filesystem_time_contract='BEEGFS_SECONDS_PLUS_NATIVE_DEPFILE_AND_RUN_CMD_PID_NOT_TIME_ALONE',actual_stat_times_ns={s:dict(mtime_ns=Path(p).stat().st_mtime_ns,ctime_ns=Path(p).stat().st_ctime_ns)for s,p in files.items()},group=stem,files=[pin(p)for p in files.values()],dependency_count=len(rows),mode=mode,structural_validation='PASS',Core_build=False)
 if transcript is None:result.update(provenance='BLOCKED_MISSING_NATIVE_TRANSCRIPT',activation_allowed=False)
 else:result.update(provenance=validate_native_transcript(transcript,source,data['.cc'],command,context['worker_pid']),activation_allowed=True)
 return result

def partition_added(policy,before,after):
 need(not(set(before)-set(after)),'protected cache removal');need(not any(before[p]!=after[p]for p in set(before)&set(after)),'protected cache mutation');added=set(after)-set(before);root=Path(policy['jit_directory']);groups={}
 for p in added:
  path=Path(p);need(path.parent==root,'not an approved runtime JIT group; caller must separately audit exact shims/holder')
  suffix=next((s for s in('.so.key','.so.d','.so','.cc')if p.endswith(s)),None);need(suffix is not None,'extra non-group JIT file')
  stem=p[:-len(suffix)];groups.setdefault(stem,{})[suffix]=p
 need(len(groups)<=policy['max_new_groups']and sum(after[p]['bytes']for p in added)<=policy['max_new_bytes'],'finite JIT budget exceeded')
 need(all(set(g)=={'.cc','.so','.so.d','.so.key'}for g in groups.values()),'missing four-file group member')
 return groups


def audit_runtime_groups(cfg,previous,after,raw,process,policy):
 need(raw['worker_pid']==process['process']['pid'],'supervised worker PID differs')
 need(process['command'][0]==cfg['python']and process['command'][2]==str(Path(__file__).parent/'screening_worker.py'),'supervised worker command differs')
 directory=Path(raw['_evidence_output']);need(directory.is_absolute()and directory.resolve()==directory,'noncanonical transcript directory')
 paths=[directory/'worker.stdout',directory/'worker.stderr'];total=0
 for path in paths:
  st=path.lstat();need(stat.S_ISREG(st.st_mode)and not path.is_symlink()and st.st_uid==cfg['uid'],'transcript source identity differs');total+=st.st_size
 need(total<=policy['max_log_bytes'],'finite native log byte budget exceeded')
 transcript=b'\n'.join(p.read_bytes()for p in paths)
 root=Path(policy['jit_directory']);old={p:r for p,r in previous.items()if Path(p).parent==root};new={p:r for p,r in after.items()if Path(p).parent==root}
 groups=partition_added(policy,old,new);need(not(groups)or process['process_exit_code']==0 and not process['forced_signals'],'cannot qualify JIT from non-natural worker')
 context=dict(uid=cfg['uid'],worker_pid=raw['worker_pid'],first_ns=raw['worker_entry_wall_ns'],last_ns=raw['worker_exit_observation_wall_ns'],post_files=after)
 results=[audit_group(policy,files,context,transcript)for files in groups.values()]
 return dict(schema='ACTUAL_BOUND_RUNTIME_JIT_DELTA_V1',groups=results,added_files=sum(len(x)for x in groups.values()),native_log_paths=[pin(p)for p in paths],native_log_bytes=total,Core_builds=0,filesystem_time_contract='FLOOR_SECONDS_PLUS_SUPERVISED_PID_NATIVE_TRANSCRIPT_DEPFILE_NOT_TIME_ALONE',formal_pass=False,does_not_promote_old_failures=True)

def verify_policy_binding(cfg):
 item=cfg['runtime_jit_contract'];need(item['mode']=='ROOT_BOUND_RUNTIME_JIT_FOR_THIS_PHASE_ONLY','Runtime-JIT mode not explicitly bound')
 policy=read(item['path']);need(sha(item['path'])==item['sha256'],'Runtime-JIT policy SHA changed')
 need(policy['schema']=='PROPOSED_BOUNDED_RUNTIME_JIT_CONTRACT_V1'and policy['enabled']is False and policy['status']=='PROPOSED_NOT_ACTIVE','unreviewed policy mutated')
 # Root grants bind this exact new phase configuration, not a global activation.
 need(policy['max_new_groups']==64 and policy['max_new_bytes']==134217728 and policy['max_log_bytes']==16777216,'finite reviewed JIT/log bounds changed')
 for key,value in policy['required_environment'].items():
  need((key not in cfg['environment'])if value is None else cfg['environment'].get(key)==value,'native provenance logging environment differs')
 need(policy['Core']==cfg['Core']and policy['stamp']==cfg['stamp'],'JIT policy Core/stamp differs')
 need(Path(policy['jit_directory'])==Path(cfg['Core']['path']).parent/'jit','JIT directory identity differs')
 frozen={r['path']:r['sha256']for r in cfg['pins']}
 need(frozen.get(item['path'])==item['sha256'],'policy not in phase Manifest pins')
 for row in [policy['compiler'],policy['readelf']]+policy['toolchain']+policy['frozen_generators']:
  need(frozen.get(row['path'])==row['sha256'],'JIT compiler/generator input not phase-pinned')
 for path,digest in policy['dependency_sha256'].items():need(frozen.get(path)==digest,'JIT dependency not phase-pinned')
 return policy


def split_new_jit_rows(policy,before,after):
 root=Path(policy['jit_directory']);added={p for p in set(after)-set(before)if Path(p).parent==root}
 # Do not remove any old row, mutation or nested/unknown directory from legacy checking.
 return {p:r for p,r in after.items()if p not in added},added

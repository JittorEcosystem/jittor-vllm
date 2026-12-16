from pathlib import Path
import shutil
new=Path(__file__).resolve().parent;old=new.parent/'native-runner-v6'
for p in old.glob('*.py'):shutil.copyfile(p,new/p.name)
shutil.copyfile(old/'HOST_READ_CONTRACT.json',new/'HOST_READ_CONTRACT.json')
for name in ('native_worker.py','host_preflight.py'):
 p=new/name;s=p.read_text();needle="sys.path[:0]=plugin_paths+[str(reception/'formal-vllm')"if name=='native_worker.py'else"sys.path[:0]=[str(root/'formal-vllm')"
 replacement="sys.path[:0]=[c['native_host_overlay']['path']]+plugin_paths+[str(reception/'formal-vllm')"if name=='native_worker.py'else"sys.path[:0]=[c['native_host_overlay']['path'],str(root/'formal-vllm')"
 assert needle in s;s=s.replace(needle,replacement);p.write_text(s)
p=new/'native_common.py';s=p.read_text();needle="    native_site=ST/'manual-native-npu-20261209/venv/lib/python3.11/site-packages'"
addition="""    overlay=c['native_host_overlay'];expected_overlay=HERE.parent/'native-v6-terminal-review-20261214/llguidance-reception/site'
    require(overlay['path']==str(expected_overlay)and expected_overlay.resolve(strict=True)==expected_overlay and not expected_overlay.is_symlink(),'Exact genuine Host overlay path')
    require(c['environment'].get('TVM_FFI_DISABLE_TORCH_C_DLPACK')=='1'and 'XGRAMMAR_BUILD_DOCS'not in c['environment'],'Official TVM no-JIT policy and genuine grammar bindings required')
    require(c['max_worker_log_bytes']==16777216,'Finite Native stdout/stderr budget')
    require(overlay['full_original_collect']=='NOT_RUN_REQUIRES_NATIVE_RUNTIME','Host metadata is not complete original collection')
    require(len(overlay['files'])==329 and len({r['path']for r in overlay['files']})==329,'Exact installed grammar overlay inventory')
    for row in overlay['files']:
        require(Path(row['path']).is_relative_to(expected_overlay)and c['pins'].get(row['path'])==row['sha256'],'Overlay file omitted from exact config pins')
    require(c['pins'].get(overlay['receipt']['path'])==overlay['receipt']['sha256'],'Formal overlay receipt not frozen')
    require(read(overlay['receipt']['path'])['status']=='PASS_GENUINE_HOST_IMPORT_ONLY','Original Host overlay reception differs')
"""
assert needle in s;s=s.replace(needle,addition+needle);s=s.replace("'HOST_READ_CONTRACT.json','host_preflight.py')", "'HOST_READ_CONTRACT.json','host_preflight.py','native_safety.py')");p.write_text(s)
p=new/'native_controller.py';s=p.read_text();s=s.replace("CPU_FALLBACK_WARNING=re.compile(r'(?:NPU backend[^\\n]{0,300}fall\\s?back to run on the CPU|operator[^\\n]{0,300}fallback to run on the CPU)',re.I)","from native_safety import AuthorizationStop,running_authority,complete_log_audit")
s=s.replace("    if not admission_only:validate_grant(config_path,grant_path)","    if not admission_only:validate_grant(config_path,grant_path)\n    grant_sha=sha(grant_path)if not admission_only else None")
s=s.replace("            while child.poll()is None:\n", "            while child.poll()is None:\n                running_authority(grant_path,grant_sha)\n                if(time.time_ns()-state['started_ns'])/1e9>=c['device_seconds']:raise AuthorizationStop('Native total finite stage wall budget exhausted')\n")
old="""                se.flush(); tail=(root/'worker.stderr').read_text(errors='replace')[-65536:]
                if CPU_FALLBACK_WARNING.search(tail):raise RuntimeError('Actual Native NPU-to-CPU fallback warning observed')"""
newtext="""                se.flush();so.flush();complete_log_audit(root/'worker.stderr',root/'worker.stdout',c['max_worker_log_bytes'])"""
assert old in s;s=s.replace(old,newtext)
needle="        state.update(status='WORKER_EXITED',worker_exit=child.returncode,worker_seconds=time.monotonic()-begin)";assert needle in s;s=s.replace(needle,"        running_authority(grant_path,grant_sha)\n        state['terminal_log_audit']=complete_log_audit(root/'worker.stderr',root/'worker.stdout',c['max_worker_log_bytes'])\n"+needle)
s=s.replace("state.update(status='BLOCKED_RESOURCE'if isinstance(exc,a.SharedResourceConflict)else", "state.update(status='BLOCKED_AUTHORIZATION'if isinstance(exc,AuthorizationStop)else'BLOCKED_RESOURCE'if isinstance(exc,a.SharedResourceConflict)else")
p.write_text(s)
print('INDEPENDENT_NATIVE_RUNTIME_COPY_SOURCE_BOUND_NO_EXECUTION')

"""Pure Host copies and precise source-binding of existing executor mechanisms."""
import pathlib,json,hashlib,shutil
D=pathlib.Path(__file__).resolve().parent;S=D.parent;BC=S/'b-bcaf-47a-current-phase-request-20261212';G4=D.parents[1]/'worktrees/agent-b-g4-core-current-counter-20261212/tools';F=D/'env/lib/python3.11/site-packages';oldF=S/'b-unified-bcaf-47a-reception-20261207/env/lib/python3.11/site-packages';sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest();pin=lambda p:dict(path=str(p),sha256=sha(p));read=lambda p:json.loads(pathlib.Path(p).read_text())
replacements=[(str(oldF),str(F)),(str(BC),str(D)),('bcafc8c508d2608ac03a1d7519400bbbc07f387d','955e57ffac13514a4523bb3ee8df35029fc0f1ac'),('47a94ad6c6b06be182a08ee088b02b42e277cd38','29a074a2f9c8ef882080d850f2a7f702231c6b20')]
def mapped(text):
 for a,b in replacements:text=text.replace(a,b)
 return text
for file in ['host_lifecycle.py','fd_forwarding.py','bootstrap_gate.py','bootstrap_spawn_contract.py','auxiliary_import_guard.py','source_purpose.py','executor_support.py','core_and_minimal_validation.py','supervision_shared.py','shared_admission.py']:(D/file).write_text(mapped((BC/file).read_text()))
(D/'compiler-candidate').mkdir(exist_ok=True)
for file in (BC/'compiler-candidate').iterdir():
 if file.is_file()and file.suffix not in('.pyc',):
  dst=D/'compiler-candidate'/file.name
  if file.suffix in('.py','.json')or file.name.startswith('lease-'):dst.write_text(mapped(file.read_text()));dst.chmod(file.stat().st_mode&0o777)
# readonly-file metadata helper is original source-bound; preserve every file.
shutil.copytree(BC/'metadata',D/'metadata',dirs_exist_ok=True)
for p in (D/'metadata').glob('*.py'):p.write_text(mapped(p.read_text()))
for p in (D/'metadata').glob('lease-*'):p.write_text(mapped(p.read_text()));p.chmod(0o755)
# Runtime/policy inputs use new installed sources and exact public tools.
(D/'prepare').mkdir(exist_ok=True)
static=read(BC/'prepare/STATIC_SOURCE_INPUTS.json');static.update(framework=replacements[2][1],adapter=replacements[3][1],site_packages=str(F));rows=[]
for row in static['files']:
 p=pathlib.Path(mapped(row['path']))
 if p.is_file():rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
static['files']=rows;(D/'prepare/STATIC_SOURCE_INPUTS.json').write_text(json.dumps(static,indent=2)+'\n')
for name in ['SPAWN_PURPOSE_INPUTS.json','PREFLIGHT_SOURCE_PINS.json']:
 v=read(BC/name)
 for key,row in v.items():
  if isinstance(row,dict)and 'path'in row:
   row['path']=mapped(row['path']);row['sha256']=sha(row['path'])
 (D/name).write_text(json.dumps(v,indent=2)+'\n')
# Independent exact HTTP receiver copy, including original protocol helpers.
shutil.copytree(G4,D/'http-tools',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
p=D/'http-tools/group4_contract.py';text=p.read_text();assert text.count('(9120, 9240, 9360)')==1;text=text.replace('(9120, 9240, 9360)','(960, 1020, 1080)').replace('(8400, 90, 600)','(300, 60, 600)').replace('(1880, 5)','(220, 5)').replace('SUPPORT4_ORIGINAL_HTTPX60_OUTER8400_WORKER9120_V1','SUPPORT4_ORIGINAL_HTTPX60_OUTER300_WORKER960_V2');p.write_text(text)
# Before importing Framework, API receives the same real inherited lease.
p=D/'http-tools/received_engine_worker.py';text=p.read_text();needle="def main():";assert needle in text
# The explicit preimport source lease is installed by a separate runpy wrapper.
(D/'http_lease_worker.py').write_text('''"""Source-qualified parent/OFD lease before original HTTP worker imports Runtime."""\nimport os,pathlib,sys,runpy\nD=pathlib.Path(__file__).resolve().parent\nsys.path.insert(0,str(D))\nimport executor_support\nc=os.environ['B2_ENGINE_SOURCE_CONFIG']\nexecutor_support.lease(pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR']))\nsys.argv=[str(D/'http-tools/received_engine_worker.py'),'--config',c]\nrunpy.run_path(sys.argv[0],run_name='__main__')\n''')
print(json.dumps(dict(source_files=len(rows),new_root=str(D),Runtime_imports=0)))

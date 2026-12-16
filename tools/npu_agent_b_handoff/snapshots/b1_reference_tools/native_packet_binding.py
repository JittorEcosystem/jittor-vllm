"""Actual CPU-only import receipt for the single native entry, before lock."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_static(c,s,m):
    root=Path(s['executor_worktree']);script=root/'tools/native_dataview.py'
    assert s==m['source'] and c['executor_commit']==s['executor']
    assert c['runner']==str(script) and script.is_absolute() and script.resolve()==script
    assert c['commands']==[[c['python_executable'],'-B',str(script),'--config',str(Path(c['controller_cwd'])/'RUN_CONFIG.json'),'--native','--grant',str(Path(c['controller_cwd'])/'ROOT_GO.json')]]
    files={r['path']:r['sha256'] for r in m['files']}
    assert subprocess.check_output(['git','--no-optional-locks','-C',str(root),'rev-parse','HEAD'],text=True).strip()==s['executor']
    assert not subprocess.check_output(['git','--no-optional-locks','-C',str(root),'status','--porcelain'],text=True).strip()
    for name in ('native_dataview','native_packet_binding','native_controller'):
        path=root/'tools'/(name+'.py');blob=subprocess.check_output(['git','--no-optional-locks','-C',str(root),'show',s['executor']+':tools/'+name+'.py'])
        assert hashlib.sha256(blob).hexdigest()==sha(path)==files[str(path)]

def verify_startup(c,s,m):
    validate_static(c,s,m)
    command=[c['python_executable'],'-I','-S','-B',c['runner'],'--config',str(Path(c['controller_cwd'])/'RUN_CONFIG.json'),'--receipt-only']
    proc=subprocess.run(command,cwd=c['controller_cwd'],env=c['environment'],capture_output=True,text=True,timeout=30)
    assert proc.returncode==0,proc.stderr
    row=json.loads(proc.stdout)
    assert row==dict(script=c['runner'],sha256=sha(c['runner']),python=c['python_executable'],framework_modules=[],native_called=False)
    return dict(status='PASS_ACTUAL_NATIVE_SCRIPT_IMPORT_BEFORE_LOCK',executor_commit=s['executor'],observations=[row],device_calls=0,Core_loads=0,locks_acquired=0)

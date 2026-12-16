"""CPU-only exact argv, Git blob and real import identity for a fixed batch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sampler_packet_binding import PROBE as BASE_PROBE
from basic_batch import NODES

MODULES=('run_upstream_tests','sampler_evidence','upstream_inventory','support_batch','pooler_batch','basic_batch')
PROBE=BASE_PROBE.replace("('sampler_evidence', 'upstream_inventory')", "('sampler_evidence', 'upstream_inventory', 'support_batch', 'pooler_batch', 'basic_batch')")

def require(ok,message):
    if not ok:raise RuntimeError('Pooler binding refused: '+message)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def command(c,index):
    row=c['nodes'][index]
    return [c['python_executable'],'-B',c['runner'],'--backend','jittor','--device','npu','--physical-device','3',
        '--timeout','180','--evidence',row['evidence'],'--','-q','-x',row['node']]

def validate_static(c,s,manifest):
    b=c['executor_binding'];root=Path(s['executor_worktree']);files={x['path']:x['sha256'] for x in manifest['files']}
    require(s==manifest['source'],'manifest/source mismatch')
    require(c['executor_commit']==s['executor']==b['commit'],'commit declarations')
    require(root.is_absolute() and root.resolve()==root and c['runner']==str(root/'tools/run_upstream_tests.py'),'canonical runner path')
    require([x['node'] for x in c['nodes']]==list(NODES),'exact approved node order')
    require(c['commands']==[command(c,i) for i in range(len(NODES))],'actual launch argv mismatch')
    require(c['worker_cwd']==str(root/'upstream/vllm') and c['controller_cwd']==str(Path(c['nodes'][0]['evidence']).parents[3]),'cwd/evidence scope')
    require(Path(c['python_executable']).is_absolute() and c['environment'].get('PYTHONDONTWRITEBYTECODE')=='1' and 'PYTHONHOME' not in c['environment'],'Python environment')
    require(b['controller_pythonpath']==c['environment'].get('PYTHONPATH','') and b['worker_pythonpath']==os.pathsep.join(filter(None,[b['controller_pythonpath'],str(root/'tools')])),'PYTHONPATH')
    head=subprocess.check_output(['git','--no-optional-locks','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    require(head==s['executor'],'actual Git HEAD')
    require(not subprocess.check_output(['git','--no-optional-locks','-C',str(root),'status','--porcelain'],text=True).strip(),'dirty checkout')
    require(subprocess.run(['git','--no-optional-locks','-C',str(root),'merge-base','--is-ancestor','61476d1e13c12d7506f0a09545eab6793892d937',head],capture_output=True).returncode==0,'reviewed lineage')
    require(set(b['modules'])==set(MODULES),'all imported helpers must be pinned')
    for name in MODULES:
        path=root/'tools'/(name+'.py');row=b['modules'][name]
        require(row==dict(path=str(path),sha256=sha(path)) and files.get(str(path))==row['sha256'],'module path/SHA/manifest: '+name)
        blob=subprocess.check_output(['git','--no-optional-locks','-C',str(root),'show',head+':tools/'+name+'.py'])
        require(hashlib.sha256(blob).hexdigest()==row['sha256'],'Git blob identity: '+name)

def validate_observation(c,o,mode,index=0):
    b=c['executor_binding']
    require(o.get('mode')==mode and o.get('python_executable')==c['python_executable'],'actual Python/mode')
    require(o.get('cwd')==c[mode+'_cwd'] and o.get('pythonpath')==b[mode+'_pythonpath'],'actual cwd/PYTHONPATH')
    require(o.get('modules')==b['modules'],'actual imported module paths/SHA')
    require(o.get('function_code_paths')==dict(execute=c['runner'],main=c['runner']) and o.get('snapshot')==c['worker_cwd'],'function/snapshot source')
    require(o.get('framework_modules')==[] and all(o.get(k)==0 for k in ('device_calls','core_loads','locks_acquired')),'CPU-only import')
    if mode=='controller':
        p=o.get('plan',{});require(p.get('status')=='PREPARED_NOT_EXECUTED' and p.get('framework_imported') is False,'actual prepare-only plan')
        require(p.get('cwd')==c['worker_cwd'] and p.get('command',[None]*5)[4]==c['runner'] and
            p['command'][0]==c['python_executable'] and p['command'][-1]==NODES[index],'actual worker plan')

def verify_startup(c,s,m):
    validate_static(c,s,m);observed={}
    for mode,index in [('controller',i) for i in range(len(NODES))]+[('worker',0)]:
        payload=dict(mode=mode,runner=c['runner'],argv=c['commands'][index])
        env=dict(c['environment'],PYTHONPATH=c['executor_binding'][mode+'_pythonpath'])
        proc=subprocess.run([c['python_executable'],'-B','-u','-c',PROBE,json.dumps(payload)],
            cwd=c[mode+'_cwd'],env=env,capture_output=True,text=True,timeout=30)
        require(proc.returncode==0,'real import failed: '+proc.stderr[-3000:])
        row=json.loads(proc.stdout);validate_observation(c,row,mode,index);observed[mode+str(index)]=row
    return dict(status='PASS_ALL_BATCH_ARGV_AND_ACTUAL_IMPORTS_BEFORE_LOCK',executor_commit=s['executor'],
        runner=c['runner'],observations=observed,device_calls=0,core_loads=0,locks_acquired=0)

def validate_worker_receipt(c,test,receipt):
    return test.get('runner_sha256')==c['executor_binding']['modules']['run_upstream_tests']['sha256'] and \
        receipt.get('command',[None]*5)[4]==c['runner'] and receipt['command'][0]==c['python_executable']

def transition(rows,index,value):
    require(value in ('PASS','FAIL','BLOCKED') and rows[index]['status']=='NOT_RUN','one attempt/status')
    require(all(row['status'] in ('PASS','FAIL','BLOCKED') and row.get('continuation',{}).get('safe_to_continue') is True for row in rows[:index]),'ordered safe-closeout continuation required')
    rows[index]['status']=value
    return value=='PASS'

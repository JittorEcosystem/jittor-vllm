#!/usr/bin/env python3
"""Actual local source/asset/public-CLI controls; never execute the server."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from datetime import datetime, timezone

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--adapter-root', type=Path, default=Path(__file__).resolve().parents[1])
p.add_argument('--environment-config', type=Path, required=True)
p.add_argument('--upstream-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--baseline', action='store_true')
a=p.parse_args()
forbidden=[]; crypto=[]; metadata_queries=[]; writes=[]
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('jittor','torch','vllm','jittor_core','jit_utils_core','acl'):
        forbidden.append(dict(event=event,name=args[0]));raise RuntimeError('Forbidden Runtime import '+args[0])
    if event=='subprocess.Popen' and list(args[1])==['/sbin/ldconfig','-p']:
        metadata_queries.append(list(args[1]))
        return
    if event=='subprocess.Popen':
        command=list(args[1])
        # ctypes.util's public sodium lookup may trace a link with no source
        # or main(). It cannot compile/load a Core. Keep its temporary output
        # inside this task and admit no other compiler invocation.
        if (len(command)==5 and Path(command[0]).name in ('gcc','cc')
                and command[1:3]==['-Wl,-t','-o'] and command[4]=='-lsodium'
                and Path(command[3]).parent==private_tmp):
            metadata_queries.append(command)
            return
        if (command[:2]==['ld','-t'] and command[-3:]==['-o','/dev/null','-lsodium']
                and all(command[i]=='-L' for i in range(2,len(command)-3,2))):
            metadata_queries.append(command)
            return
        if (len(command)==5 and Path(command[0]).name=='objdump'
                and command[1:4]==['-p','-j','.dynamic']
                and Path(command[4]).name.startswith('libsodium.so')):
            metadata_queries.append(command)
            return
    if event in ('subprocess.Popen','os.system','socket.connect','socket.bind','socket.getaddrinfo','socket.sendto'):
        forbidden.append(dict(event=event,command=list(args[1]) if event=='subprocess.Popen' else None));raise RuntimeError('Forbidden Host action '+event)
    if event=='ctypes.dlopen':
        name=str(args[0])
        if args[0] is not None and 'libsodium' not in name:
            forbidden.append(dict(event=event,name=name));raise RuntimeError('Forbidden native library '+name)
        crypto.append(name)
    if event=='open':
        file,mode,flags=args
        if isinstance(file,(str,bytes)) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            path=Path(os.fsdecode(file)).resolve()
            writes.append(dict(path=str(path),mode=mode,flags=flags))
            if path!=Path('/dev/null') and not path.is_relative_to(a.output.parent.resolve()):
                forbidden.append(dict(event=event,path=str(path)))
                raise RuntimeError('Forbidden write outside independent Host evidence directory')
sys.addaudithook(audit)
sys.path.insert(0,str(a.adapter_root.resolve(strict=True)))
config=json.loads(a.environment_config.read_text())
if (config['environment'].get('LD_LIBRARY_PATH')
        and os.environ.get('LD_LIBRARY_PATH')!=config['environment']['LD_LIBRARY_PATH']):
    raise RuntimeError('Launch this interpreter with the exact configured LD_LIBRARY_PATH before startup')
# Retain actual source/model/LD selections, never device-job cache locations.
# ccache may record sodium's no-input link lookup even without a Core build.
cache_keys={'HOME','JITTOR_HOME','XDG_CACHE_HOME','ASCEND_CACHE_PATH','CCACHE_DIR',
            'CCACHE_TEMPDIR','TMPDIR','VLLM_CACHE_ROOT','PYTHONPATH'}
os.environ.update({k:v for k,v in config['environment'].items() if k not in cache_keys})
os.environ.update(PYTHONDONTWRITEBYTECODE='1',JITTOR_NO_BUILD='1')
private=a.output.parent/(a.output.stem+'-host-private')
private.mkdir(parents=True,exist_ok=False)
private_tmp=private/'tmp'
private_tmp.mkdir()
os.environ['TMPDIR']=str(private_tmp)
os.environ['HF_MODULES_CACHE']=str(private_tmp/'hf-modules')
for key,name in [('CCACHE_DIR','ccache'),('CCACHE_TEMPDIR','ccache-tmp'),
                 ('JITTOR_HOME','jittor-home'),('XDG_CACHE_HOME','xdg'),
                 ('ASCEND_CACHE_PATH','ascend-cache'),('VLLM_CACHE_ROOT','vllm-cache')]:
    path=private/name
    path.mkdir()
    os.environ[key]=str(path)
from jittor_vllm.acl_upstream import main
started_utc=datetime.now(timezone.utc).isoformat()
server=a.upstream_root/'examples/applications/api_server/server.py'
client=server.with_name('client.py')
args=['--host-check-only','example',str(server),'--','--model',config['model_path'],
      '--load-format','tensorizer','--dtype','bfloat16','--host','127.0.0.1','--port','8000']
rows=[]
def one(name,argv,expected):
    stdout,stderr=io.StringIO(),io.StringIO();start=time.monotonic()
    with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
        rc=main(argv)
    assert rc==expected,(name,rc,stderr.getvalue())
    report=json.loads(stdout.getvalue()) if rc==0 else None
    rows.append(dict(name=name,argv=argv,expected_return_code=expected,return_code=rc,
                     stdout=stdout.getvalue(),stderr=stderr.getvalue(),seconds=time.monotonic()-start))
    if rc==0:
        assert report['Core_loaded'] is False and report['NPU_probed'] is False
        assert report['preflight']['preflight_ok'] is True
        assert report['original_argv']==argv[2:3]+argv[4:]
    return report
report=one('original_public_entry',args,2 if a.baseline else 0)
if a.baseline:
    assert 'Official Tensorizer example source changed' in rows[-1]['stderr']
else:
    for name,flag,value in [('wrong_dtype','--dtype','float32'),('wrong_loader','--load-format','auto'),('missing_checkpoint','--model','/nonexistent/qualified-opt')]:
        changed=list(args);changed[changed.index(flag)+1]=value;one(name,changed,2)
    with tempfile.TemporaryDirectory(prefix='api-server-source-control-') as temp:
        changed=list(args);path=Path(temp)/'server.py';path.write_bytes(server.read_bytes()+b'\n# changed source control\n')
        changed[2]=str(path);one('changed_source',changed,2)
    changed=list(args);changed[2]=str(client);one('client_cannot_replace_server',changed,2)
    # Original serialize route remains its own source gate, not admitted by
    # the new server branch. Do not run serialization or change its assets.
    from jittor_vllm import acl_upstream,acl_api_server
    tensorizer=a.upstream_root/'examples/features/tensorize_vllm_model.py'
    assert tensorizer.is_file()
    assert not acl_api_server.is_example(['example',str(tensorizer),'--'])
    original_source,original_args=acl_upstream.example_arguments(['example',str(tensorizer),'--','--model','facebook/opt-125m','serialize'])
    assert original_source==tensorizer.resolve() and original_args[-1]=='serialize'
loaded=[n for n in sys.modules if n.split('.')[0] in ('jittor','torch','vllm','jittor_core','jit_utils_core','acl')]
assert not forbidden and not loaded
result=dict(status='PASS_EXPECTED_BASELINE_REFUSAL' if a.baseline else 'PASS_ACTUAL_PUBLIC_HOST_PREFLIGHT_AND_REJECTIONS',
            adapter_root=str(a.adapter_root.resolve()),actual_cli_source=main.__code__.co_filename,
            actual_cli_source_sha256=hashlib.sha256(Path(main.__code__.co_filename).read_bytes()).hexdigest(),
            environment_config_source=str(a.environment_config),environment_config_sha256=hashlib.sha256(a.environment_config.read_bytes()).hexdigest(),
            actual_private_cache_environment={k:os.environ.get(k) for k in sorted(cache_keys-{'HOME','PYTHONPATH'})},
            python=sys.executable,server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),client_sha256=hashlib.sha256(client.read_bytes()).hexdigest(),
            cases=rows,forbidden_actions=forbidden,forbidden_loaded_modules=loaded,actual_host_crypto_libraries=crypto,actual_host_metadata_subprocesses=metadata_queries,actual_Python_write_events=writes,
            pid=os.getpid(),parent_pid=os.getppid(),started_utc=started_utc,finished_utc=datetime.now(timezone.utc).isoformat(),
            scope='Source checkout public CLI over real installed distributions and original local checkpoint. Not a normal-installed candidate or live callback/ACL/HTTP acceptance.',
            Core_imports=0,Runtime_imports=0,NPU_calls=0,HTTP_requests=0,subprocess_starts=len(metadata_queries),service_starts=0)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(status=result['status'],cases=len(rows),output=str(a.output),forbidden=forbidden)))

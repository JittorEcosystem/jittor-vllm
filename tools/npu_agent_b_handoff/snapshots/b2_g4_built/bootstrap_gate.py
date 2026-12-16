"""Actual original bootstrap main/caller/probe gate, no product modification."""
import hashlib,importlib.util,inspect,json,os,pathlib,sys
P=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('f2b_original_bootstrap_contract',P/'bootstrap_spawn_contract.py');contract=importlib.util.module_from_spec(spec);spec.loader.exec_module(contract)
SOURCE=json.loads((P/'prepare/STATIC_SOURCE_INPUTS.json').read_text());OWNER=pathlib.Path(SOURCE['site_packages'])/'jittor/build/utils/bootstrap.py'
EXPECTED=next(r['sha256']for r in SOURCE['files']if r['path']==str(OWNER));ATTEMPTS=[]

def validate_frame(frame,argv,env,private_home):
 info=contract.source_contract(OWNER)
 if info['sha256']!=EXPECTED:raise ValueError('original bootstrap source changed')
 g=frame.f_globals
 if frame.f_code!=info['main_code']or frame.f_code is not g.get('main').__code__:raise ValueError('not exact original main CodeType')
 if pathlib.Path(g.get('__file__','')).resolve()!=OWNER or g.get('_PROBE')!=info['probe']:raise ValueError('foreign original bootstrap globals/source')
 if argv!=[sys.executable,'-c',info['probe']]:raise ValueError('foreign original probe argv')
 required={'JT_BACKEND':'acl','JT_BUILD_USE_ACL':'1','JITTOR_NO_BUILD':'0','JT_BUILD_USE_MPI':'0','JT_AUTO_GRAPH_REPLAY':'0','JITTOR_HOME':str(private_home),'JT_BUILD_CC_PATH':str(P/'compiler-candidate/lease-g++')}
 if any(env.get(k)!=v for k,v in required.items()):raise ValueError('probe build/private/toolchain environment changed')
 if any(env.get(k)for k in('JITTOR_SOURCE_ROOT','JITTOR_TORCH_RUNTIME_ROOT','JITTOR_TORCH_PROJECT_ROOT')):raise ValueError('source override')
 return info

def authorize_probe(argv,env):
 frame=inspect.currentframe().f_back
 while frame is not None and frame.f_code.co_filename!=str(OWNER):frame=frame.f_back
 if frame is None:raise ValueError('no original bootstrap caller')
 binding=json.loads(os.environ['F2B_HOST_LEASE']);private=pathlib.Path(os.environ['JITTOR_HOME'])
 info=validate_frame(frame,argv,env,private)
 if len(ATTEMPTS)>=2:raise ValueError('original two-probe process budget exceeded')
 if env.get('F2B_HOST_LEASE')!=os.environ['F2B_HOST_LEASE']:raise ValueError('absolute deadline binding replaced')
 ATTEMPTS.append(dict(index=len(ATTEMPTS)+1,argv=argv,probe_sha256=info['probe_sha256'],deadline=binding['deadline']))
 out=pathlib.Path(os.environ['F2B_HOST_RECEIPT_DIR'])/('bootstrap-probe-admission-%d.json'%len(ATTEMPTS))
 with out.open('x')as stream:json.dump(ATTEMPTS[-1],stream)
 return ATTEMPTS[-1]


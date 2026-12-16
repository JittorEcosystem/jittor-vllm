"""Reused exact-source lease and current-cohort binding, no module substitution."""
import importlib.util,json,os,pathlib,sys
P=pathlib.Path(__file__).resolve().parent
def local(name):
 s=importlib.util.spec_from_file_location('bcaf_'+name,P/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def lease(output):
 checks=local('packet_checks');checks.verify();m=local('fd_forwarding');intent=checks.load('execution/ONCE_INTENT.json');binding=json.loads(os.environ['F2B_HOST_LEASE'])
 assert intent['controller']==binding['parent']and m.h.same_process(intent['controller'])
 assert intent['manifest_sha256']==checks.sha(P/'RUN_MANIFEST.json')and binding['deadline']<=intent['deadline']
 assert binding.get('enforce_source_purpose')is True
 assert checks.sha(intent['root_go']['path'])==intent['root_go']['sha256']
 go=json.loads(pathlib.Path(intent['root_go']['path']).read_text());checks.validate_grant(go,checks.load('USER_AUTHORIZATION.json'),require_full_window=False)
 h=m.from_environment();c=checks.load('CORE_BUILD_CONTRACT.json');site=json.loads((P.parent/'b2-http955e-bootstrap-corrected-request-20261214/prepare/STATIC_SOURCE_INPUTS.json').read_text())['site_packages']
 sys.path[:0]=[c['pytest_deps'],site]
 with(pathlib.Path(output)/('worker-lease-%d.json'%os.getpid())).open('x')as f:json.dump(dict(h,argv=list(sys.orig_argv)),f)
 return m,h

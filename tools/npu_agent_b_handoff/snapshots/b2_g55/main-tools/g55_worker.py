"""G55 original observer/public BLAS worker; admission is owned by Root."""
import re,argparse,hashlib,importlib.util,json,os,pathlib,runpy,sys,time,traceback
D=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def local(name):
 s=importlib.util.spec_from_file_location('g55_'+name,D/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def run(mode):
 c,out,imports=local('g55_lifecycle').attach(mode);r={'mode':mode,'status':'RUNNING','started_ns':time.time_ns(),'Core_builds':0,'product_changes':'A_21db_5df_weak_scalar_placement'};path=out/'G55_WORKER_RESULT.json'
 def save():path.write_text(json.dumps(r,indent=2)+'\n')
 save()
 try:
  assert os.environ['B2_ENGINE_SOURCE_CONFIG']==str(D/'RUN_CONFIG.json')and os.environ['G55_CONFIG']==str(D/'RUN_CONFIG.json')
  assert mode == 'main', 'Prepared helper must not run again'
  if mode=='prepare':
   calls=[];compile_source=str(pathlib.Path(c['framework_directory'])/'build/compilation.py')
   def observe(frame,event,arg):
    if event=='call'and frame.f_code.co_filename==compile_source and frame.f_code.co_name=='compile_custom_ops':
     fields=frame.f_locals;calls.append({'filenames':list(fields['filenames']),'backend':fields['backend'],'return_module':fields['return_module'],'source':compile_source,'source_sha256':sha(compile_source)})
     r['actual_public_BLAS_compile_call']=calls;save()
   sys.setprofile(observe)
   sys.argv=[c['public_blas_helper'],'--mode','prepare','--out',str(out/'value')]
   try:runpy.run_path(c['public_blas_helper'],run_name='__main__')
   except SystemExit as e:assert e.code in(0,None),'original public BLAS prepare failed'
   finally:sys.setprofile(None)
   receipt=json.loads((out/'value/RESULT.json').read_text());r['public_helper']=receipt
   assert receipt['status']=='PASS'and receipt['Core_and_stamp_unchanged']and receipt['NO_BUILD_restored']
   lib=pathlib.Path(receipt['library']);assert lib.name.startswith('gen_ops_blas_batched_matmul_blas_matmul.')and lib.is_file()
   r['actual_BLAS_artifact']={'path':str(lib),'sha256':sha(lib)}
  else:
   prepared=json.loads(pathlib.Path(c['prepared_evidence']).read_text());assert prepared['status']=='PASS_NEW_PRIVATE_CORE_SOURCE_AND_SDK_MAPPING_ONLY'and prepared['BLAS_qualification']['status']=='PASS'and prepared['core']['sha256']==c['core_sha256']
   sys.argv=[c['received_entry']]
   runpy.run_path(c['received_entry'],run_name='__main__')
   hist=json.loads((out/'OFFICIAL_ACL_HISTORY.json').read_text())['history']
   assert isinstance(hist,str) and '[Recent launch candidates] backend=acl device=0 stream='in hist
   for key in ('unavailable_threads','unrecorded_origin_captures'):
    values=re.findall(r'\b'+key+r'=(\d+)',hist);assert values==['0'],'incomplete native ACL source capture '+key
   qualified=[];site=pathlib.Path(c['installed_product_target'])
   for line in hist.splitlines():
    match=re.fullmatch(r'  seq=(\d+) stream=(\d+) op=(\S+) id=(\d+)(?: fused_ids=\[[^\]]*\])? python=(.+):(\d+)',line)
    if not match or match[3]not in ('code','fused_op'):continue
    source=pathlib.Path(match[5])
    if source.is_file() and (source.is_relative_to(pathlib.Path(c['installed_product_directory'])) or source.is_relative_to(site/'vllm/model_executor')):
     number=int(match[6]);assert 0<number<=len(source.read_text().splitlines())
     qualified.append({'sequence':int(match[1]),'operation':match[3],'source':str(source),'line':number,'source_sha256':sha(source)})
   r['source_qualified_native_ACL_submissions']=qualified;save();assert qualified,'no source-qualified actual model ACL submission'
   jt=sys.modules['jittor'];r['actual_fallback']=int(jt.core.backend_fallback_count());assert r['actual_fallback']==0
   receipt=json.loads((out/'OFFICIAL_REQUEST_OUTPUTS.json').read_text());r['official_summary']={'embedding_requests':7,'MaxSim_pairs':len(receipt['maxsim_calls']),'scores':[v['score']for v in receipt['outputs']]}
  jt=sys.modules['jittor'];assert pathlib.Path(jt.core.__file__).resolve()==pathlib.Path(c['core_file']).resolve()
  assert jt.compiler.core_build_is_current()and jt.compiler.build_config.backend=='acl'
  assert sha(c['core_file'])==c['core_sha256']and sha(c['core_stamp'])==c['core_stamp_sha256']
  assert int(jt.core.backend_fallback_count())==0
  assert len(imports)==1,'exact single main/preparation Core import required'
  r.update(status='PASS',Core_imports=imports,Core_and_stamp_unchanged=True)
 except BaseException as error:
  r.update(status='FAIL',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc());raise
 finally:
  r['finished_ns']=time.time_ns();r['Core_imports_observed']=imports;save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','main'));p.add_argument('--check-only',action='store_true');a=p.parse_args()
 if a.check_only:raise RuntimeError('NOT_RUN_AUTO_REVIEW: full entry requires distinct approval; static source audit only')
 else:
  assert a.mode is not None;run(a.mode)

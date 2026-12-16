"""Run the untouched original six-prompt Matryoshka public example once."""
import hashlib,json,os,sys
from pathlib import Path
from jina_passive_observation import JinaObservation

def main():
    c=json.loads(Path(os.environ['B2_ENGINE_SOURCE_CONFIG']).read_text());output=Path(c['output'])
    assert c['workflow_kind']==os.environ['B2_WORKFLOW_KIND']=='jina_offline'
    assert os.environ['JITTOR_VLLM_ACL_JINA_V3']=='1'and os.environ['JITTOR_NO_BUILD']=='1'
    assert os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']=='0'and os.environ['JITTOR_VLLM_ACL_HTTP']=='0'
    source=Path(c['official_entry']);assert hashlib.sha256(source.read_bytes()).hexdigest()==c['official_entry_sha256']
    from jittor_vllm import acl_upstream
    launcher=Path(acl_upstream.__file__).resolve();assert str(launcher)==c['public_launcher_source']and hashlib.sha256(launcher.read_bytes()).hexdigest()==c['public_launcher_sha256']
    assert c['public_argv']==['example',str(source),'--']+c['official_argv']
    observer=JinaObservation(c).start();result=None
    print(json.dumps(dict(stage='OFFICIAL_JINA_ENTRY_START',pid=os.getpid(),source=str(source),source_sha256=c['official_entry_sha256'],argv=c['public_argv'])),flush=True)
    try:
        result=acl_upstream.main(c['public_argv'])
    finally:
        receipt=observer.finish();jt=sys.modules.get('jittor');fallback=int(jt.core.backend_fallback_count())if jt is not None and getattr(jt,'core',None)is not None else None
        with (output/'OFFICIAL_JINA_PUBLIC_RETURN.json').open('x')as stream:json.dump(dict(public_return=result,fallback=fallback),stream,indent=2)
    assert type(result)is int and result==0,'original Jina public main returned error'
    assert fallback==0
    print(json.dumps(dict(stage='OFFICIAL_JINA_MAIN_RETURNED',pid=os.getpid(),fallback=fallback)),flush=True)

if __name__=='__main__':main()

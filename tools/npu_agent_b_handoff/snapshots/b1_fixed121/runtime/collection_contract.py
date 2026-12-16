"""Pure collection outcome contract: no Runtime, fake modules, or test rewrites."""
def require(ok,message):
 if not ok:raise RuntimeError(message)
def validate_collection(requested,collected,errors,skips):
 require(len(collected)==len(set(collected)),"duplicate actual collected node")
 require(set(collected)<=set(requested),"unexpected collected node")
 require(collected==[n for n in requested if n in collected],"collected order differs")
 require(collected==requested or bool(errors or skips),"unexplained missing selector")
 return True
def finalize_collection(result):
 validate_collection(result['requested'],result['collected'],result['collection_errors'],result['collection_skips'])
 local=bool(result['collection_errors']or result['collection_skips'])
 critical=('out of memory','507033','device lost','device fault','backend fallback','aclrt','allocation failed')
 text='\n'.join(str(x.get('error',''))for x in result['collection_errors']).lower()
 require(not any(x in text for x in critical),"unsafe device-related collection failure")
 exitcode=result['pytest_exit']
 require(exitcode in (0,1)or(local and(exitcode in (2,5)or(exitcode==4 and bool(result['collection_errors'])))),"unsupported pytest terminal status")
 for node in result['requested']:
  if node not in result['nodes']:
   result['nodes'][node]=dict(status='SCREENING_BLOCKED_COLLECTION'if result['collection_errors']else 'SCREENING_SKIP'if result['collection_skips']else 'SCREENING_NOT_RUN',formal_pass=False,started=False,collection_errors=result['collection_errors'],collection_skips=result['collection_skips'])
 result['collection_contract_validated']=True
 return True

def exception_metadata(value):
 cls=type(value)
 return dict(type_name=cls.__qualname__,module=cls.__module__,message=str(value))

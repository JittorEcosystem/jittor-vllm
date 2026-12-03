#!/usr/bin/env python3
"""Bounded original-method asyncio/ZMQ lifecycle replay; no model/Engine/Core.

Only source-qualified upstream methods are compiled. Their constructors are not
called. Host holders provide asyncio queues and real ZMQ sockets, with explicit
renderer/output-recorder boundaries. Controlled thread scheduling demonstrates
an allowed interleaving; it does not prove S120's unique inner socket event.
"""
from pathlib import Path
from types import SimpleNamespace as NS, ModuleType, CodeType, FunctionType
from collections.abc import Callable,Sequence
import ast,asyncio,base64,contextlib,csv,hashlib,importlib.abc,importlib.util,io,json,logging,os,resource,sys,threading,time,traceback,uuid,weakref
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--vllm-site',type=Path,required=True,help='Existing original installed vLLM site-packages; no package import')
parser.add_argument('--compat-source',type=Path,required=True,help='Existing installed pure-Python public compat package')
parser.add_argument('--output',type=Path,required=True,help='Private evidence directory outside the checkout')
parser.add_argument('--rejected-source',type=Path,help='Optional archived rejected pre-drain implementation, for the drain regression only')
args=parser.parse_args()
WORKTREE=Path(__file__).resolve().parents[1]
S=args.output.resolve();S.mkdir(parents=True,exist_ok=True)
if S.is_relative_to(WORKTREE):raise RuntimeError('Evidence must be outside the checkout')
SITE=args.vllm_site.resolve(strict=True)
COMPAT=args.compat_source.resolve(strict=True)
for required in ('transaction.py','module_patcher.py','torch/tensor_state.py'):
 if not(COMPAT/required).is_file():raise RuntimeError('Missing public compat source: '+required)
sys.path.insert(0,str(WORKTREE))
# Explicit opaque Host namespaces, actual installed pure-Python public ledger.
native=ModuleType('jittor');native.__path__=[]
compat=ModuleType('jittor.compat');compat.__path__=[str(COMPAT)]
native.compat=compat;sys.modules['jittor']=native;sys.modules['jittor.compat']=compat
torch_domain=ModuleType('jittor.compat.torch');torch_domain.__path__=[str(COMPAT/'torch')];sys.modules['jittor.compat.torch']=torch_domain
resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
class NoModelRuntime(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if (fullname.split('.')[0] in ('jittor','jittor_core','torch','vllm')
      and not fullname.startswith('jittor.compat.')):
   raise RuntimeError('This lifecycle replay must not import native/model runtimes: '+fullname)
sys.meta_path.insert(0,NoModelRuntime())
import zmq,zmq.asyncio
logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
from jittor.compat import transaction
from jittor_vllm import async_shutdown as patch
from importlib.metadata import PathDistribution
source_rows=[]
source_modules={}
# Real distribution/RECORD, resolved from the existing original wheel only.
info=list(SITE.glob('vllm-*.dist-info'));assert len(info)==1
patch.metadata=NS(distribution=lambda name: PathDistribution(info[0]))
upstream=ModuleType('vllm');sys.modules['vllm']=upstream
os.environ.update(JT_BACKEND='cpu',JITTOR_VLLM_PLATFORM='cpu',JITTOR_VLLM_CPU_POOLING_ENGINE='1',JITTOR_VLLM_ACL_JINA_V3='1',VLLM_WORKER_MULTIPROC_METHOD='spawn')
record_paths=list(SITE.glob('vllm-*.dist-info/RECORD'));assert len(record_paths)==1
record={row[0]:row for row in csv.reader(io.StringIO(record_paths[0].read_text()))}
version_path=SITE/'vllm/_version.py';version_raw=version_path.read_bytes()
version_digest=hashlib.sha256(version_raw).hexdigest();version_record=record['vllm/_version.py']
assert version_record[1]=='sha256='+base64.urlsafe_b64encode(bytes.fromhex(version_digest)).decode().rstrip('=')and int(version_record[2])==len(version_raw)
version_node=next(n for n in ast.parse(version_raw).body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='__version__'for t in n.targets))
upstream.__version__=ast.literal_eval(version_node.value)
source_rows.append({'path':str(version_path),'sha256':version_digest,'RECORD_exact':True,'literal_module_version':upstream.__version__})
G={'asyncio':asyncio,'contextlib':contextlib,'weakref':weakref,'zmq':zmq,'Callable':Callable,'Sequence':Sequence,'Any':object,'EngineCoreOutputs':object,'Task':asyncio.Task,'AbstractEventLoop':asyncio.AbstractEventLoop,'envs':NS(VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=128,VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=0),'_prometheus_multiproc_dir':None,'__name__':'original_upstream_source_only'}
def load(relative,functions=(),classes=(),methods=None):
 p=SITE/relative;raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest();row=record[relative];assert row[1]=='sha256='+base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip('=')and int(row[2])==len(raw)
 tree=ast.parse(raw);nodes=[]
 for n in tree.body:
  if isinstance(n,ast.FunctionDef)and n.name in functions:nodes.append(n)
  elif isinstance(n,ast.ClassDef)and n.name in classes:nodes.append(n)
  elif isinstance(n,ast.ClassDef)and methods and n.name in methods:
   selected=[f for f in n.body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef))and f.name in methods[n.name]]
   assert len(selected)==len(methods[n.name])
   # Preserve original method AST/line numbers; omit constructor and model bases.
   base=[ast.Name(id='MPClient',ctx=ast.Load())]if n.name=='AsyncMPClient'else[]
   wrapper=ast.ClassDef(name=n.name,bases=base,keywords=[],body=selected,decorator_list=[]);ast.copy_location(wrapper,n);nodes.append(wrapper)
 code=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(p),'exec',dont_inherit=True)
 name=relative[:-3].replace('/','.')
 module=ModuleType(name);vars(module).update(G);module.__name__=name;module.__file__=str(p)
 exec(code,vars(module))
 # Retain code objects from compilation of the COMPLETE original source.
 # Partial AST lacks imported-name symbol-table flags (LOAD_ATTR vs LOAD_METHOD).
 # No source guard is weakened and no complete module body is executed.
 full=compile(raw,str(p),'exec',dont_inherit=True)
 def exact_code(parent,code_name):return next(c for c in parent.co_consts if isinstance(c,CodeType)and c.co_name==code_name)
 def bind_exact(owner,function,code):
  old=getattr(owner,function)
  exact=FunctionType(code,vars(module),old.__name__,old.__defaults__,old.__closure__)
  exact.__qualname__=old.__qualname__;exact.__annotations__=old.__annotations__;exact.__kwdefaults__=old.__kwdefaults__
  setattr(owner,function,exact)
 for function in functions:bind_exact(module,function,exact_code(full,function))
 for class_name,names in (methods or{}).items():
  class_code=exact_code(full,class_name)
  for method in names:bind_exact(getattr(module,class_name),method,exact_code(class_code,method))
 source_modules[name]=module;sys.modules[name]=module
 G.update({key:value for key,value in vars(module).items()if key not in ('__name__','__file__','__builtins__')})
 source_rows.append({'path':str(p),'sha256':digest,'RECORD_exact':True,'functions':functions,'whole_classes':classes,'selected_methods':methods})
load('vllm/exceptions.py',classes=('VLLMError','VLLMServerError'))
load('vllm/v1/engine/exceptions.py',classes=('EngineDeadError',))
load('vllm/utils/async_utils.py',functions=('cancel_task_threadsafe','run_in_loop','in_loop'))
load('vllm/utils/network_utils.py',functions=('close_sockets',))
load('vllm/v1/metrics/prometheus.py',functions=('shutdown_prometheus',))
load('vllm/v1/engine/core_client.py',methods={'BackgroundResources':('__call__','validate_alive'),'MPClient':('shutdown','_format_exception'),'AsyncMPClient':('_ensure_output_queue_task','get_output_async')})
load('vllm/v1/engine/output_processor.py',methods={'OutputProcessor':('get_num_unfinished_requests',)})
load('vllm/v1/engine/async_llm.py',methods={'AsyncLLM':('shutdown','_run_output_handler')})
state={}
class Logger:
 def __init__(self):self.actual=logging.getLogger('original-vllm-method-replay')
 def debug_once(self,*a):self.actual.debug(*a)
 def info(self,*a):self.actual.info(*a)
 def info_once(self,message,*args):
  self.actual.info(message,*args)
  if message=='[shutdown] MPClient: complete'and state.get('schedule')in('allow_output_before_late_cancel','delayed_final_response','queued_final_response'):
   assert threading.current_thread()is not threading.main_thread()
   # Deliberate test scheduling point at the existing original log callback.
   # No original lifecycle method, exception handler or order is rewritten.
   assert state['terminal'].wait(2),'original output-handler did not terminate at the controlled scheduling point'
 def exception(self,*a):
  self.actual.exception(*a);state['logged'].append(traceback.format_exc());state['error_observed'].set()
G['logger']=Logger()
for module in source_modules.values():module.logger=G['logger']
class RendererResource:
 mm_processor_cache=None
 def __init__(self):self.closed=0
 def shutdown(self):self.closed+=1
async def one(name):
 state.clear();state.update(schedule=name,error_observed=threading.Event(),terminal=threading.Event(),logged=[],first_chunk=threading.Event(),cleanup_posted=threading.Event(),final_delivered=threading.Event(),manager_calls=[],pending_at_manager_return=None,loop_submissions=[])
 loop=asyncio.get_running_loop();real_submit=loop.call_soon_threadsafe
 def submit(callback,*args,**kwargs):
  result=real_submit(callback,*args,**kwargs)
  state['loop_submissions'].append(getattr(callback,'__name__',str(callback)))
  if getattr(callback,'__name__',None)=='close_sockets_and_tasks':state['cleanup_posted'].set()
  return result
 loop.call_soon_threadsafe=submit
 ctx=zmq.asyncio.Context();socket=ctx.socket(zmq.PAIR);peer=ctx.socket(zmq.PAIR)
 address='inproc://shutdown-'+uuid.uuid4().hex;socket.bind(address);peer.connect(address)
 resources=G['BackgroundResources']();resources.ctx=ctx;resources.engine_manager=None;resources.coordinator=None;resources.output_socket=socket;resources.input_socket=None;resources.first_req_send_socket=None;resources.first_req_rcv_socket=None;resources.stats_update_socket=None;resources.output_queue_task=None;resources.stats_update_task=None;resources.shutdown_path=None;resources.engine_dead=False
 client=G['AsyncMPClient']();client.resources=resources;client.outputs_queue=asyncio.Queue();client.utility_results={};client._finalizer=weakref.finalize(client,resources)
 processor=G['OutputProcessor']();processor.request_states={};processor.errors=[];processor.published=[]
 def propagate_error(error):processor.errors.append(error)
 processor.propagate_error=propagate_error
 def process_outputs(outputs,*args):
  for output in outputs:
   if output.final:
    processor.published.append(output.payload);processor.request_states.pop('request',None);state['final_delivered'].set()
   elif name=='queued_final_response':
    state['first_chunk'].set()
    assert state['cleanup_posted'].wait(2),'manager must return and submit original close while final response is pending'
  return NS(request_outputs=[],reqs_to_abort=[])
 processor.process_outputs=process_outputs;processor.update_scheduler_stats=lambda *args:None
 def decode(frames):
  assert [bytes(f)for f in frames]==[b'final-response',b'original-lifecycle-replay']
  outputs=[NS(final=True,payload='final-response')]
  if name=='queued_final_response':outputs.insert(0,NS(final=False,payload='intermediate'))
  return NS(outputs=outputs,utility_output=None,scheduler_stats=None,timestamp=0,engine_index=0)
 client.decoder=NS(decode=decode)
 llm=G['AsyncLLM']();llm.engine_core=client;llm.output_handler=None;llm.renderer=RendererResource();llm.output_processor=processor;llm.log_stats=False;llm.logger_manager=None
 G['envs'].VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 if name=='queued_final_response'else 128
 llm._run_output_handler();llm.output_handler.add_done_callback(lambda task:state['terminal'].set())
 for _ in range(3):await asyncio.sleep(0)
 assert resources.output_queue_task is not None and not resources.output_queue_task.done()and not llm.output_handler.done()
 if name in('delayed_final_response','queued_final_response'):
  processor.request_states['request']=object()
  class Manager:
   def shutdown(self,timeout=None):
    state['manager_calls'].append(timeout)
    if len(state['manager_calls'])!=1:return
    # Original MPClient calls this in the shutdown executor. Real ZMQ send
    # occurs on the socket's own loop; the response path uses original methods.
    assert threading.current_thread()is not threading.main_thread()
    async def send():
     await asyncio.sleep(.02)
     await peer.send_multipart([b'final-response',b'original-lifecycle-replay'])
    asyncio.run_coroutine_threadsafe(send(),loop).result(timeout=2)
    if name=='queued_final_response':
     assert state['first_chunk'].wait(2),'original handler must consume first chunk'
    else:
     # Rejected pre-drain cancellation deliberately leaves this false. Bounded
     # wait records the loss instead of turning it into an infrastructure hang.
     state['final_delivered'].wait(.25)
    state['pending_at_manager_return']=processor.get_num_unfinished_requests()
  resources.engine_manager=Manager()
 if name in('allow_output_before_late_cancel','delayed_final_response','queued_final_response'):
  await loop.run_in_executor(None,llm.shutdown,7 if'delayed'in name or'queued'in name else 0)
 elif name=='same_loop_cancel_before_output':llm.shutdown(timeout=0)
 elif name=='unexpected_live_transport_cancellation':
  resources.engine_dead=True;resources.output_queue_task.cancel()
  for _ in range(10):
   await asyncio.sleep(0)
   if llm.output_handler.done():break
  assert processor.errors,'unexpected live transport failure must propagate'
  llm.shutdown(timeout=0)
 else:raise AssertionError(name)
 await asyncio.gather(llm.output_handler,resources.output_queue_task,return_exceptions=True)
 errors=[{'type':type(e).__name__,'message':str(e)}for e in processor.errors]
 expected=1 if name in('unexpected_live_transport_cancellation','queued_final_response')else 0
 if mode=='ORIGINAL'and name in('allow_output_before_late_cancel','delayed_final_response'):expected=1
 assert len(errors)==len(state['logged'])==expected,(mode,name,errors,state['logged'])
 assert all(type(e)is G['EngineDeadError']for e in processor.errors)
 if name in('delayed_final_response','queued_final_response'):
  wanted=[]if mode=='REJECTED_PREDRAIN'else['final-response']
  assert processor.published==wanted,(mode,name,processor.published)
  assert state['manager_calls']==[7,0],state['manager_calls']
  if name=='queued_final_response':assert state['pending_at_manager_return']==1
 assert socket.closed and resources.output_queue_task.done()and llm.output_handler.done()and not client._finalizer.alive and llm.renderer.closed==1
 peer.close(linger=0);ctx.term();assert ctx.closed
 llm.shutdown(timeout=0);assert llm.renderer.closed==2
 loop.call_soon_threadsafe=real_submit
 return {'mode':mode,'case':name,'PASS':True,'expected_errors':expected,'propagated_errors':errors,'original_tracebacks':list(state['logged']),'real_ZMQ_socket_closed':socket.closed,'real_ZMQ_context_closed':ctx.closed,'output_queue_task_done':resources.output_queue_task.done(),'output_handler_done':llm.output_handler.done(),'client_finalizer_detached':not client._finalizer.alive,'renderer_cleanup_calls':llm.renderer.closed,'repeated_shutdown':True,'drain_semantics':'FAIL_EXPECTED_REJECTED_CANDIDATE'if mode=='REJECTED_PREDRAIN'else'PASS_IN_THIS_HOST_REPLAY','EngineCore_processes_created':0,'published_final_responses':processor.published,'manager_timeouts':list(state['manager_calls']),'pending_at_manager_return':state['pending_at_manager_return'],'loop_submissions':list(state['loop_submissions'])}
mode='ORIGINAL'
async def main():
 global mode
 names=('same_loop_cancel_before_output','allow_output_before_late_cancel','unexpected_live_transport_cancellation','delayed_final_response','queued_final_response')
 cases=[await one(n)for n in names]
 target=source_modules[patch.TARGET_MODULE];original=target.AsyncLLM.shutdown
 resources_original=G['BackgroundResources'].__call__
 if args.rejected_source:
  spec=importlib.util.spec_from_file_location('jittor_vllm._rejected_shutdown_replay',args.rejected_source.resolve(strict=True))
  rejected=importlib.util.module_from_spec(spec);spec.loader.exec_module(rejected);rejected.metadata=patch.metadata
  with transaction.runtime_hook('archived-rejected-pre-drain')as tx:
   assert rejected.patch_async_shutdown(target);mode='REJECTED_PREDRAIN'
   cases.append(await one('delayed_final_response'));tx.rollback()
  assert target.AsyncLLM.shutdown is original
 with transaction.runtime_hook('actual-source-async-shutdown')as tx:
  assert patch.patch_async_shutdown(target);assert not patch.patch_async_shutdown(target)
  mode='CORRECTED_POST_MANAGER_PENDING_GUARD'
  cases.extend([await one(n)for n in names])
  retained=target.AsyncLLM.shutdown;retained_resources=G['BackgroundResources'].__call__
  tx.rollback()
  assert target.AsyncLLM.shutdown is original and G['BackgroundResources'].__call__ is resources_original and not hasattr(target,patch._MARKER)
  assert patch._SHUTDOWN_SCOPE.get()is None
  for wrapper,holder in((retained,target.AsyncLLM()),(retained_resources,G['BackgroundResources']())):
   try:wrapper(holder)
   except RuntimeError as error:assert'transaction owner'in str(error)
   else:raise AssertionError('retained wrapper must reject after rollback')
 return cases
start=time.monotonic()
try:
 cases=asyncio.run(asyncio.wait_for(main(),timeout=20));assert 'jittor_core'not in sys.modules and 'torch'not in sys.modules
 assert not hasattr(native,'compiler')and not hasattr(native,'Var')
 result={'status':'PASS_SOURCE_GUARDED_ORIGINAL_METHOD_ZMQ_RED_GREEN','cases':cases,'sources':source_rows,'python':sys.executable,'ZMQ':{'version':zmq.__version__,'source':zmq.__file__},'seconds':time.monotonic()-start,'boundaries':['Exact source methods only; original constructors/model bases not executed','Real asyncio queue/tasks, executor thread and inproc ZMQ socket/context cleanup','Manager drain/timeout, renderer and output processing/propagation are explicit Host recorder fixtures; no real EngineCore/model', 'Final responses traverse real ZMQ, original receive/get_output_async/output_handler code and the original pending-count getter; request-state transitions use the explicit Host output recorder','Controlled log-callback scheduling in race case demonstrates an allowed ordering, not proof of the original service unique inner event','ORIGINAL retains original shutdown ordering; corrected mode invokes the production wrappers through the real public rollback ledger', 'No real vllm package bootstrap: source-compiled holders preserve original methods/globals/file paths; metadata resolves the actual wheel RECORD', 'Opaque jittor namespace loads the actual installed public pure-Python transaction; no compiler/Var/torch/model/Core' ],'model_Core_SDK_imports':[],'product_worktree':str(WORKTREE),'adapter_module_sha256':hashlib.sha256(Path(patch.__file__).read_bytes()).hexdigest(),'transaction_source':str(COMPAT/'transaction.py'),'transaction_source_sha256':hashlib.sha256((COMPAT/'transaction.py').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rejected_source_sha256':hashlib.sha256(args.rejected_source.read_bytes()).hexdigest()if args.rejected_source else None}
except BaseException as error:
 result={'status':'FAIL','error':repr(error),'traceback':traceback.format_exc(),'sources':source_rows};(S/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');raise
(S/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'cases':[{'mode':x['mode'],'case':x['case'],'PASS':x['PASS'],'errors':x['expected_errors']}for x in cases],'seconds':result['seconds']}))

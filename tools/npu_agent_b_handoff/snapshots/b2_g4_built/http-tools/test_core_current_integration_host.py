"""Real receiver incremental Host admission; no Framework/Core or substitutes."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,os,sys,tempfile,time
assert sys.flags.isolated and sys.dont_write_bytecode
sys.addaudithook(lambda e,a: (_ for _ in ()).throw(RuntimeError("Host Runtime/network/process forbidden")) if ((e=="import" and a[0].split(".")[0] in {"jittor","jittor_core","jit_utils_core","torch","torch_npu","vllm","acl","transformers"})or e in {"socket.connect","socket.bind","subprocess.Popen","os.fork","os.posix_spawn"}) else None)
lab=Path("/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab");old=lab/"worktrees/agent-b-g4-sdk-logic1-receiver-20261212/tools/engine_subprocess_site/sitecustomize.py";new=Path(__file__).resolve().parent/"engine_subprocess_site/sitecustomize.py";out=lab/"_state/b2-group4-core-current-counter-20261212/prepare/ACTUAL_COUNTER_INTEGRATION_HOST_RESULT_V2.json"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(old)=="f80ee9d139ab1044be8cae439643e4fd5946d496302012b2c48031bc8d22662b"
records=[]
def pos(name,fn):fn();records.append(dict(name=name,result="PASS_ACCEPT"))
def neg(name,fn):
 try:fn()
 except (AssertionError,KeyError,TypeError,ValueError,RuntimeError,FileNotFoundError) as e:records.append(dict(name=name,result="PASS_REJECT",error_type=type(e).__name__,error=str(e)[:512]))
 else:raise AssertionError("negativeaccepted:"+name)
class StripOptional(ast.NodeTransformer):
 def visit_FunctionDef(self,n):
  if n.name in {"load_core_current_counter_module","counter_failure","counter_clock_domain"}:return None
  return self.generic_visit(n)
 def visit_Expr(self,n):
  if isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=="counter_clock_domain":return None
  return self.generic_visit(n)
 def visit_Assign(self,n):
  if any(isinstance(t,ast.Name)and t.id in {"counter_module","core_current_timing","core_current_clock_domain"}for t in n.targets):return None
  return self.generic_visit(n)
 def visit_If(self,n):
  if any(isinstance(x,ast.Name)and x.id in {"counter_module","core_current_timing","core_current_clock_domain"}for x in ast.walk(n.test))or "core_current_passive_counter" in ast.unparse(n.test):return None
  return self.generic_visit(n)
 def visit_Nonlocal(self,n):n.names=[x for x in n.names if x not in {"core_current_timing","core_current_clock_domain"}];return n
oldtree=ast.parse(old.read_text());newtree=ast.parse(new.read_text());normalized=StripOptional().visit(copy.deepcopy(newtree));assert ast.dump(oldtree)==ast.dump(normalized);records.append(dict(name="entire_original_hook_AST_exact_after_only_optional_counter_insertions_removed",result="PASS_ACCEPT"))
for path in (old,new):compile(path.read_bytes(),str(path),"exec")
def nprofile(tree):return [ast.dump(n)for n in ast.walk(tree)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and isinstance(n.func.value,ast.Name)and n.func.value.id=="sys" and n.func.attr=="setprofile"]
assert nprofile(oldtree)==nprofile(newtree);records.append(dict(name="all_original_setprofile_calls_exact_unchanged_no_new_profile",result="PASS_ACCEPT"))
spec=importlib.util.spec_from_file_location("actual_new_receiver_hook",new);hook=importlib.util.module_from_spec(spec);spec.loader.exec_module(hook)
oldcfg=json.loads((lab/"_state/b2-group4-1894149-physical1-sdklogic1-20261212/RUN_CONFIG.json").read_text());c={"framework_directory":oldcfg["framework_directory"],"http_receiver_hook":{"path":str(new),"sha256":sha(new)},"core_current_passive_counter":{"observer_sha256":sha(new.parent/"core_current_passive_counter.py"),"source_path":str(Path(oldcfg["framework_directory"])/"build/compiler.py"),"source_sha256":"4312c909b7dec113800c56885d6344e0627649a9386aea3614753ca232dab4f0"}}
mod=hook.load_core_current_counter_module(c);assert mod.CoreCurrentCounter.__module__=="bound_core_current_counter";records.append(dict(name="actual_Runtime_preceding_source_admission_real_hook_helper_compiler_positive",result="PASS_ACCEPT"))
for name,area,key,value in [("wrong_hook_SHA","http_receiver_hook","sha256","0"*64),("wrong_hook_path","http_receiver_hook","path","/wrong/hook.py"),("wrong_compiler_source_SHA","core_current_passive_counter","source_sha256","0"*64),("wrong_compiler_source_path","core_current_passive_counter","source_path",str(new)),("wrong_helper_SHA","core_current_passive_counter","observer_sha256","0"*64)]:
 bad=copy.deepcopy(c);bad[area][key]=value;neg(name,lambda bad=bad:hook.load_core_current_counter_module(bad))
bad=copy.deepcopy(c);bad["core_current_passive_counter"]["extra"]=1;neg("unknown_counter_field_rejected",lambda:hook.load_core_current_counter_module(bad))
observe=next(n for n in newtree.body if isinstance(n,ast.FunctionDef)and n.name=="observe_engine_spawn")
finish=next(n for n in observe.body if isinstance(n,ast.FunctionDef)and n.name=="finish")
finalwrite=next(i for i,n in enumerate(finish.body)if isinstance(n,ast.Expr)and ".final.json"in ast.unparse(n));counterwrite=next(i for i,n in enumerate(finish.body)if isinstance(n,ast.If)and "core_current_timing" in ast.unparse(n.test));assert finalwrite<counterwrite;records.append(dict(name="original_final_receipt_saved_before_optional_snapshot_write",result="PASS_ACCEPT"))
profile=next(n for n in observe.body if isinstance(n,ast.FunctionDef)and n.name=="profile");text=ast.unparse(profile);assert text.index("core_current_timing.detach()")<text.index("sys.setprofile(previous)");records.append(dict(name="counter_detach_precedes_original_Profile_remove_actual_coverage_boundary",result="PASS_ACCEPT"))
helper=next(n for n in observe.body if isinstance(n,ast.FunctionDef)and n.name=="counter_failure")
with tempfile.TemporaryDirectory(prefix="b2-core-current-diagnostic-Host-")as t:
 ns=dict(output=Path(t),identity=dict(pid=os.getpid(),scope="ACTUAL_HOST_ONLY_NOT_ENGINE"),write=hook.write,os=os,sys=sys,json=json)
 exec(compile(ast.fix_missing_locations(ast.Module(body=[helper],type_ignores=[])),str(new),"exec"),ns)
 for stage in ("init","detach","snapshot"):
  ns["counter_failure"](stage,RuntimeError("actual Host diagnostic-error persistence check"));r=json.loads((Path(t)/("engine-spawn-%s.core-current-%s-error.json"%(os.getpid(),stage))).read_text());assert r["stage"]==stage and r["product_control_flow_unchanged"] is True
 records.append(dict(name="actual_receiver_counter_error_records_all_three_scopes_without_Runtime_or_product_substitutes",result="PASS_ACCEPT"))
assert not any(k.split(".")[0]in {"jittor","jittor_core","jit_utils_core","torch","torch_npu","vllm","acl","transformers"}for k in sys.modules)
r=dict(schema="B2_ACTUAL_CORE_CURRENT_RECEIVER_INCREMENTAL_HOST_V1",status="PASS_HOST_ONLY_NOT_RUNTIME",recorded_ns=time.time_ns(),checks=len(records),records=records,hook=dict(path=str(new),sha256=sha(new)),helper=dict(path=str(new.parent/"core_current_passive_counter.py"),sha256=sha(new.parent/"core_current_passive_counter.py")),full_original_AST_protected=True,existing_profile_calls_unchanged=True,Core_imports=0,Core_builds=0,NPU_calls=0,Tensor_reads=0,HTTP_calls=0,real_Runtime_attachment_and_HTTP="NOT_RUN_PENDING_ROOT_POST_BINDING_AND_TOOL_APPROVAL")
with out.open("x")as f:json.dump(r,f,indent=2);f.write("\n")
print(json.dumps(dict(status=r["status"],checks=len(records),output=str(out))))

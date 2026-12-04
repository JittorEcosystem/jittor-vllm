"""Offline stock-framework ACL platform contracts; no device support claim."""
import ctypes
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
from jittor_vllm import acl_worker


@pytest.mark.parametrize("order", ["acl_first", "vllm_first"])
@pytest.mark.parametrize("failure", [
    "none", "stale_core", "no_devices", "capability", "owner", "backend",
])
def test_platform_registration_during_package_import(order, failure):
    root = Path(__file__).resolve().parents[1]
    script = root / "tests/_support/acl_import_chain.py"
    process = subprocess.run(
        [sys.executable, "-I", "-B", str(script), str(root), order, failure],
        capture_output=True, text=True, timeout=10)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    if failure == "none":
        assert result["exact_class"]
        assert result["fields"] == dict(device_type="cuda", physical_backend="acl",
                                        dist_backend="hccl")
        assert result["errors"] == []
    else:
        assert not result["exact_class"]
        assert len(result["errors"]) == 1
        assert result["errors"][0].startswith("RuntimeError:")
        assert "partially initialized" not in result["errors"][0]


@pytest.fixture
def acl_env(monkeypatch, tmp_path):
    for key in ("ASCEND_RT_VISIBLE_DEVICES", "JT_HCCL_WORLD_SIZE", "JT_HCCL_RANK"):
        monkeypatch.delenv(key, raising=False)
    for k, v in dict(JITTOR_VLLM_PLATFORM="acl", JT_BACKEND="acl",
                     JITTOR_VLLM_ACL_PHYSICAL_DEVICES="3,6", JT_HCCL_LOCAL_RANK="3",
                     HCCL_NPU_SOCKET_PORT_RANGE="auto", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                     JITTOR_VLLM_ACL_ROOTINFO_FILE=str(tmp_path / "rootinfo")).items():
        monkeypatch.setenv(k, v)
    tmp_path.chmod(0o700)


def test_device_domains_explicit(acl_env, monkeypatch):
    assert acl_worker.worker_device(0) == 3
    assert acl_worker.worker_device(1) == 6
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,6")
    assert acl_worker.worker_device(0) == 0
    assert acl_worker.worker_device(1) == 1
    with pytest.raises(ValueError):
        acl_worker.worker_device(True)


@pytest.mark.parametrize("key,value", [("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", "3,3"),
    ("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", "3,-1"),
    ("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", ""), ("ASCEND_RT_VISIBLE_DEVICES", "6,3")])
def test_invalid_device_lists_fail(acl_env, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError):
        acl_worker.admitted_devices()


@pytest.fixture
def platform(monkeypatch):
    interface = ModuleType("vllm.platforms.interface")
    interface.Platform = type("Platform", (), {})
    interface.PlatformEnum = NS(OOT=object())
    monkeypatch.setitem(sys.modules,"vllm.platforms.interface",interface)
    sys.modules.pop("jittor_vllm._acl_platform",None)
    sys.modules.pop("jittor_vllm.acl_platform",None)
    module = importlib.import_module("jittor_vllm.acl_platform")
    yield module
    sys.modules.pop("jittor_vllm._acl_platform",None)
    sys.modules.pop("jittor_vllm.acl_platform",None)


def fake_runtime(inverse_bad=False, *, user=0, logical=3, physical=3, calls=None):
    calls = [] if calls is None else calls
    def fill(value, out):
        out._obj.value = value
        return 0
    def convert(name, expected, result):
        def query(value, out):
            calls.append((name, value))
            # Model the SDK ID domain, not just its successful output.
            if value != expected:
                return 107001
            return fill(result, out)
        return query
    return NS(aclrtGetDevice=lambda out:fill(user,out),
        aclrtGetLogicDevIdByUserDevId=convert("user_to_logical",user,logical),
        aclrtGetPhyDevIdByLogicDevId=convert("legacy_user_to_physical",user,physical),
        aclrtGetUserDevIdByLogicDevId=convert("logical_to_user",logical,user+1 if inverse_bad else user),
        aclrtGetLogicDevIdByPhyDevId=convert("legacy_physical_to_user",physical,user))


def test_sdk_id_domains_and_inverse(platform, acl_env, monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES","3")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","3")
    monkeypatch.setattr(platform,"_require_acl",lambda:1)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:0),raising=False)
    monkeypatch.setattr(platform,"_runtime",lambda:fake_runtime())
    assert platform.device_identity() == dict(user_device=0,logical_device=3,physical_device=3,
        runtime_masked=True,backend="acl",api_device_type="cuda")
    monkeypatch.setattr(platform,"_runtime",lambda:fake_runtime(inverse_bad=True))
    with pytest.raises(RuntimeError,match="inverse"):
        platform.device_identity()


def test_sdk_wrong_physical_device_fails(platform, acl_env, monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES","6")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","6")
    monkeypatch.setattr(platform,"_require_acl",lambda:1)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:0),raising=False)
    monkeypatch.setattr(platform,"_runtime",lambda:fake_runtime())
    with pytest.raises(RuntimeError,match="admitted mapping"):
        platform.device_identity()


@pytest.mark.parametrize("user,logical,physical,masked",[
    (0,3,3,True),  # B's actual visible=3 / user0 failure conditions.
    (1,6,6,True),  # Neither the user ordinal nor the physical ID is fixed.
    (6,6,6,False), # No mask: the old double-translation bug was hidden here.
])
def test_sdk_legacy_physical_pair_uses_user_domain(platform, acl_env, monkeypatch,
                                                  user,logical,physical,masked):
    allocation="3,6" if user==1 else str(physical)
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES",allocation)
    if masked:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES",allocation)
    else:
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES",raising=False)
    monkeypatch.setattr(platform,"_require_acl",lambda:2 if user==1 else 8)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:user),raising=False)
    calls=[]
    monkeypatch.setattr(platform,"_runtime",lambda:fake_runtime(
        user=user,logical=logical,physical=physical,calls=calls))
    result=platform.device_identity(user)
    assert (result["user_device"],result["logical_device"],result["physical_device"]) == (user,logical,physical)
    assert calls==[("user_to_logical",user),("legacy_user_to_physical",user),
                   ("logical_to_user",logical),("legacy_physical_to_user",physical)]


def test_sdk_three_domains_remain_independent(platform,monkeypatch):
    # Isolate SDK composition from the existing host-only allocation parser.
    # This is not a real container/mask admission claim.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","5")
    monkeypatch.setattr(acl_worker,"admitted_devices",lambda:(7,))
    monkeypatch.setattr(platform,"_require_acl",lambda:1)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:0),raising=False)
    monkeypatch.setattr(platform,"_runtime",lambda:fake_runtime(user=0,logical=5,physical=7))
    result=platform.device_identity(0)
    assert [result[k] for k in ("user_device","logical_device","physical_device")]==[0,5,7]


@pytest.mark.parametrize("api",["aclrtGetDevice","aclrtGetLogicDevIdByUserDevId",
    "aclrtGetPhyDevIdByLogicDevId","aclrtGetUserDevIdByLogicDevId","aclrtGetLogicDevIdByPhyDevId"])
@pytest.mark.parametrize("failure",["107001","unwritten","negative"])
def test_mapping_sdk_errors_have_no_retry_or_identity_fallback(platform,acl_env,monkeypatch,api,failure):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES","3")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","3")
    monkeypatch.setattr(platform,"_require_acl",lambda:1)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:0),raising=False)
    library=fake_runtime()
    calls=[]
    def fail(*args):
        calls.append(api)
        if failure=="negative":args[-1]._obj.value=-2
        return 107001 if failure=="107001" else 0
    setattr(library,api,fail)
    monkeypatch.setattr(platform,"_runtime",lambda:library)
    with pytest.raises(RuntimeError):platform.device_identity(0)
    assert calls==[api]


def test_legacy_inverse_must_return_user_not_logical(platform,acl_env,monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES","3")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","3")
    monkeypatch.setattr(platform,"_require_acl",lambda:1)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:0),raising=False)
    library=fake_runtime()
    def wrong_domain(physical,out):
        assert physical==3
        out._obj.value=3
        return 0
    library.aclrtGetLogicDevIdByPhyDevId=wrong_domain
    monkeypatch.setattr(platform,"_runtime",lambda:library)
    with pytest.raises(RuntimeError,match="inverse"):
        platform.device_identity(0)


@pytest.mark.parametrize("location,backend,device",[("cpu",2,0),("device",0,0),("device",2,1)])
def test_tensor_residency_fails_closed(platform, monkeypatch, location, backend, device):
    class Tensor(platform.jt.Var):
        placement_backend=backend
        device_id=device
        def sync(self):pass
        def location(self):return location
    monkeypatch.setattr(platform,"device_identity",lambda:NS(user_device=0).__dict__)
    with pytest.raises(RuntimeError,match="resident"):
        platform.tensor_identity(Tensor())


def test_default_platform_queries_use_current_device_not_implicit_zero(platform, monkeypatch):
    calls=[]
    monkeypatch.setattr(platform,"_current_memory",lambda dev=None:(calls.append(dev) or (10,20)))
    monkeypatch.setattr(platform,"_runtime",lambda:NS(aclrtGetSocName=lambda:b"Ascend910B3"))
    assert platform.AclPlatform.get_device_name() == "Ascend910B3"
    assert platform.AclPlatform.get_device_total_memory() == 20
    assert calls == [None,None]


@pytest.fixture
def compute_runtime(platform, acl_env, monkeypatch):
    def setup(*, user=0, physical=3, masked=True, error=0, count=24):
        allocation = "3,6" if user == 1 else str(physical)
        monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", allocation)
        if masked:
            monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", allocation)
        else:
            monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(platform, "_require_acl", lambda: 2 if user == 1 else 8)
        monkeypatch.setattr(platform.jt, "core", NS(current_device=lambda: user), raising=False)
        library = fake_runtime(user=user, logical=physical, physical=physical)
        def context(out):
            out._obj.value = 123
            return 0
        def memory(attr, free, total):
            assert attr == 1
            free._obj.value, total._obj.value = 10, 20
            return 0
        calls = []
        def capability(device, info, out):
            calls.append((device, info))
            assert isinstance(out._obj, ctypes.c_int64)
            if device != user:
                return 100000  # Exact SDK failure: physical3 is not visible user0.
            if count is not None:
                out._obj.value = count
            return error
        library.aclrtGetCurrentContext = context
        library.aclrtGetMemInfo = memory
        library.aclGetDeviceCapability = capability
        monkeypatch.setattr(platform, "_runtime", lambda: library)
        return library, calls
    return setup


@pytest.mark.parametrize("user,physical,masked,requested,count", [
    (0, 3, True, 0, 24),
    (0, 3, True, None, 16),
    (1, 6, True, 1, 32),
    (6, 6, False, 6, 20),
])
def test_compute_units_uses_verified_user_ordinal(platform, compute_runtime,
                                                  user, physical, masked, requested, count):
    _, calls = compute_runtime(user=user, physical=physical, masked=masked, count=count)
    assert platform.AclPlatform.num_compute_units(requested) == count
    assert calls == [(user, 0)]


@pytest.mark.parametrize("error,count", [(100000, 24), (107001, 0),
                                         (0, 0), (0, -1), (0, None)])
def test_compute_units_sdk_failure_has_no_retry_or_fallback(platform, compute_runtime,
                                                            error, count):
    _, calls = compute_runtime(error=error, count=count)
    with pytest.raises(RuntimeError, match="ACL AI Core count query failed"):
        platform.AclPlatform.num_compute_units(0)
    assert calls == [(0, 0)]


@pytest.mark.parametrize("failure", ["physical_argument", "inverse", "context", "allocation"])
def test_compute_units_keeps_identity_and_context_guards(platform, compute_runtime,
                                                         monkeypatch, failure):
    library, calls = compute_runtime()
    requested = 0
    if failure == "physical_argument":
        requested = 3
    elif failure == "inverse":
        library.aclrtGetLogicDevIdByPhyDevId = lambda value, out: 107001
    elif failure == "context":
        library.aclrtGetCurrentContext = lambda out: 0  # Missing actual context.
    else:
        monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", "6")
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "6")
    with pytest.raises((ValueError, RuntimeError)):
        platform.AclPlatform.num_compute_units(requested)
    assert calls == []


def test_unallocated_device_rejected_before_scope_or_tensor(acl_env, monkeypatch):
    from jittor_vllm import runtime
    # This fake has no device APIs: even reading them before rejection is a bug.
    with pytest.raises(ValueError,match="admitted allocation"):
        runtime._probe_device(NS(), NS(), "npu", 0)
    monkeypatch.setattr(runtime,"_require_fresh_process",lambda:None)
    monkeypatch.setattr(runtime,"_activate_frontend",lambda:pytest.fail("frontend must not initialize"))
    report={"issues":[],"engine_support":""}
    runtime._run_runtime_doctor(report,"npu",0)
    assert report["preflight_ok"] is False
    assert "admitted allocation" in report["issues"][0]


def test_platform_physical_id_mapping(acl_env, platform, monkeypatch):
    assert platform.AclPlatform.device_id_to_physical_device_id(0)==3
    assert platform.AclPlatform.device_id_to_physical_device_id(1)==6
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","3,6")
    assert platform.AclPlatform.device_id_to_physical_device_id(1)==6


def test_platform_set_device_rejects_unallocated_before_switch(acl_env, platform, monkeypatch):
    monkeypatch.setattr(platform.torch,"device",lambda value:NS(type="cuda",index=0),raising=False)
    monkeypatch.setattr(platform,"_require_acl",lambda:pytest.fail("no runtime query before admission"))
    with pytest.raises(ValueError,match="admitted allocation"):
        platform.AclPlatform.set_device("cuda:0")


def test_fresh_process_admission_precedes_all_framework_imports():
    root=Path(__file__).resolve().parents[1]
    code = r"""
import importlib.abc,json,os,sys
sys.path.insert(0,ROOT)
blocked=[]
class BlockFramework(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('jittor','torch','vllm'):
            blocked.append(fullname)
            raise AssertionError('framework import before admission')
sys.meta_path.insert(0,BlockFramework())
os.environ.update(JT_BACKEND='acl',JITTOR_VLLM_PLATFORM='acl',JITTOR_VLLM_ACL_PHYSICAL_DEVICES='3,6')
os.environ.pop('ASCEND_RT_VISIBLE_DEVICES',None)
from jittor_vllm import runtime
report={'issues':[]}
runtime._run_runtime_doctor(report,'npu',0)
assert report['preflight_ok'] is False
assert 'admitted allocation' in report['issues'][0]
assert blocked==[]
assert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm'))
print(json.dumps({'blocked_import_attempts':blocked,'result':'rejected before import'}))
""".replace('ROOT',repr(str(root)),1)
    p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,check=True)
    assert json.loads(p.stdout)['blocked_import_attempts']==[]



@pytest.fixture
def memory_api(platform, monkeypatch):
    config=dict(context=41,context_code=0,memory_code=0,free=3072,total=4096)
    calls=[]
    def context(out):
        calls.append("context")
        out._obj.value=config["context"]
        return config["context_code"]
    def memory(attr,free,total):
        calls.append(("memory",attr))
        free._obj.value,total._obj.value=config["free"],config["total"]
        return config["memory_code"]
    monkeypatch.setattr(platform,"_require_acl",lambda:1)
    monkeypatch.setattr(platform.jt,"core",NS(current_device=lambda:0),raising=False)
    monkeypatch.setattr(platform,"device_identity",lambda device=None:dict(user_device=0,physical_device=3))
    monkeypatch.setattr(platform,"_runtime",lambda:NS(aclrtGetCurrentContext=context,aclrtGetMemInfo=memory))
    return NS(config=config,calls=calls,query=platform._current_memory)


def test_platform_memory_reads_public_sdk_without_torch_patch(memory_api):
    assert memory_api.query()==(3072,4096)
    assert memory_api.calls==["context",("memory",1)]


@pytest.mark.parametrize("key,value",[("context",0),("context_code",7),("memory_code",7),("total",0),("free",4097)])
def test_platform_memory_failure_has_no_cuda_or_pool_fallback(memory_api,key,value):
    memory_api.config[key]=value
    with pytest.raises(RuntimeError):memory_api.query()


def test_platform_memory_wrong_device_does_not_read_driver(memory_api):
    with pytest.raises(ValueError):memory_api.query(1)
    assert memory_api.calls==[]


def test_model_config_fails_without_mutating_input_or_importing_helpers(platform):
    config=NS(model_config=object())
    before=dict(vars(config))
    with pytest.raises(RuntimeError,match="ACL_MODEL_BLOCKED_IN_STOCK_FRAMEWORK"):
        platform.AclPlatform.check_and_update_config(config)
    assert vars(config)==before


@pytest.mark.parametrize("profile", ["none", "basic", "pooling", "greedy"])
def test_modelless_operator_config_returns_without_model_initialization(
        platform, monkeypatch, profile):
    from jittor_vllm import acl_basic, acl_greedy, acl_pooling_engine, acl_scope

    flags = {"basic": acl_basic.FLAG, "pooling": acl_pooling_engine.FLAG,
             "greedy": acl_greedy.FLAG}
    for name, flag in flags.items():
        monkeypatch.delenv(flag, raising=False)
        if name == profile:
            monkeypatch.setenv(flag, "1")

    def unexpected(*args, **kwargs):
        pytest.fail("An explicit model-free operator config must not initialize a model")

    monkeypatch.setattr(acl_basic, "require_config", unexpected)
    monkeypatch.setattr(acl_pooling_engine, "require_config", unexpected)
    monkeypatch.setattr(acl_greedy, "require_config", unexpected)
    monkeypatch.setattr(acl_scope, "reject_model_benchmark", unexpected)
    config = NS(model_config=None, operator_option=object())
    before = dict(vars(config))
    assert platform.AclPlatform.check_and_update_config(config) is None
    assert vars(config) == before


@pytest.mark.parametrize("model", [object(), False, 0, "", {}])
def test_non_none_model_config_never_becomes_operator_admission(platform, monkeypatch, model):
    from jittor_vllm import acl_basic, acl_greedy, acl_pooling_engine
    for flag in (acl_basic.FLAG, acl_greedy.FLAG, acl_pooling_engine.FLAG):
        monkeypatch.delenv(flag, raising=False)
    with pytest.raises(RuntimeError, match="ACL_MODEL_BLOCKED_IN_STOCK_FRAMEWORK"):
        platform.AclPlatform.check_and_update_config(NS(model_config=model))


@pytest.mark.parametrize("config", [None, object(), NS()])
def test_missing_model_field_is_not_the_explicit_modelless_contract(platform, monkeypatch, config):
    from jittor_vllm import acl_basic, acl_greedy, acl_pooling_engine
    for flag in (acl_basic.FLAG, acl_greedy.FLAG, acl_pooling_engine.FLAG):
        monkeypatch.delenv(flag, raising=False)
    with pytest.raises(RuntimeError, match="ACL_MODEL_BLOCKED_IN_STOCK_FRAMEWORK"):
        platform.AclPlatform.check_and_update_config(config)


@pytest.mark.parametrize("name",["JT_HCCL_WORLD_SIZE","JT_HCCL_RANK","JT_NCCL_WORLD_SIZE","JT_NCCL_RANK"])
def test_single_rank_scope_rejects_distributed_initialization(name):
    from jittor_vllm.acl_scope import require_single_rank_environment
    with pytest.raises(RuntimeError,match="no distributed WORLD"):
        require_single_rank_environment({name:"1"})
    require_single_rank_environment({"JT_HCCL_LOCAL_RANK":"0"})


def test_model_benchmark_execute_rejected_before_framework_import():
    root=Path(__file__).resolve().parents[1]
    code = "import runpy,sys; sys.path.insert(0,"+repr(str(root))+" ); tool=runpy.run_path("+repr(str(root/'tools/benchmark_acl.py'))+"); \ntry: tool['execute']('qwen3',None)\nexcept RuntimeError as e: assert 'ACL_MODEL_BLOCKED' in str(e)\nelse: raise AssertionError('model unexpectedly ran')\nassert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm'))"
    subprocess.run([sys.executable,"-B","-c",code],capture_output=True,text=True,check=True)


@pytest.mark.parametrize("case,exitcode,status",[("attention",0,"PREPARED_NOT_RUN"),("qwen3",2,"BLOCKED")])
def test_benchmark_preparation_is_host_only(case,exitcode,status):
    tool=Path(__file__).resolve().parents[1]/"tools/benchmark_acl.py"
    code="import runpy,sys; sys.argv="+repr([str(tool),"--case",case])+"; \ntry: runpy.run_path("+repr(str(tool))+",run_name='__main__')\nexcept SystemExit as e: code=e.code\nassert code=="+str(exitcode)+"\nassert not any(n in sys.modules for n in ('jittor','jittor_core','torch','vllm'))"
    child=subprocess.run([sys.executable,"-B","-c",code],capture_output=True,text=True,check=True)
    report=json.loads(child.stdout)
    assert report["status"]==status and report["device_executed"] is False


def test_stale_core_build_is_rejected_before_device_queries(platform,monkeypatch):
    compiler=NS(has_acl=True,build_config=NS(backend="acl"),core_build_is_current=lambda:False)
    monkeypatch.setattr(platform.jt,"compiler",compiler,raising=False)
    monkeypatch.setattr(platform.jt,"core",NS(),raising=False)
    with pytest.raises(RuntimeError,match="source/build identity"):
        platform._require_acl()

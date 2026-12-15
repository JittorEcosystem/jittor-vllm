"""Source/identity policy regressions only; synthetic receipts are not NPU evidence."""
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pytest
from jittor_vllm import acl_async, acl_greedy, runtime


def environment():
    return {acl_async.FLAG:"1", "JT_BACKEND":"acl", "JITTOR_VLLM_PLATFORM":"acl",
            "JITTOR_VLLM_ACL_GREEDY_ENGINE":"1", "JITTOR_VLLM_ACL_BASIC_ENGINE":"1",
            "VLLM_USE_V2_MODEL_RUNNER":"0", "VLLM_ENABLE_V1_MULTIPROCESSING":"1",
            "VLLM_WORKER_MULTIPROC_METHOD":"spawn", "JITTOR_VLLM_EXPERIMENTAL_ENGINE":"1",
            "JITTOR_VLLM_ACL_PHYSICAL_DEVICES":"3", "ASCEND_RT_VISIBLE_DEVICES":"3"}


@pytest.fixture
def selected(monkeypatch):
    for key,value in environment().items(): monkeypatch.setenv(key,value)
    for key in (acl_async.SESSION, acl_async.PARENT, acl_async.PARENT_TICKS,
                "JITTOR_VLLM_ACL_PRIVATE_GENERATOR"):monkeypatch.delenv(key,raising=False)


def test_new_profile_requires_all_explicit_selections(selected):
    acl_async.require_environment()
    acl_greedy.require_environment()
    for key in environment():
        if key in ("ASCEND_RT_VISIBLE_DEVICES",): continue
        env=environment();env.pop(key)
        # Allocation is checked against actual environment by the allocator,
        # which owns this contract independently of an optional dict input.
        if key=="JITTOR_VLLM_ACL_PHYSICAL_DEVICES":continue
        with pytest.raises(RuntimeError):acl_async.require_environment(env)


@pytest.mark.parametrize("key,value",[
    ("VLLM_ENABLE_V1_MULTIPROCESSING","0"),("VLLM_USE_V2_MODEL_RUNNER","1"),
    ("VLLM_WORKER_MULTIPROC_METHOD","fork"),("JITTOR_VLLM_ACL_PRIVATE_GENERATOR","1"),
    ("JITTOR_VLLM_SERVE","garbage")])
def test_wrong_execution_profile_refused(selected,monkeypatch,key,value):
    monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError):acl_async.require_environment()


def test_allocation_requires_one_physical_device(selected,monkeypatch):
    monkeypatch.setenv("JITTOR_VLLM_ACL_PHYSICAL_DEVICES","3,6")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES","3,6")
    with pytest.raises(RuntimeError,match="exactly one"):acl_async.require_environment()


def test_api_identity_matches_live_kernel_and_repeats(selected):
    first=acl_async.prepare_identity()
    assert acl_async.prepare_identity()==first
    session,parent=acl_async.validate_identity()
    assert parent["pid"]==os.getpid() and parent["uid"]==os.getuid()
    assert str(parent["start_ticks"])==first[acl_async.PARENT_TICKS]


@pytest.mark.parametrize("key,value",[
    (acl_async.SESSION,"bad"),(acl_async.PARENT_TICKS,"0"),(acl_async.PARENT,"-1")])
def test_parent_identity_cannot_be_relabelled(selected,monkeypatch,key,value):
    acl_async.prepare_identity();monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError):acl_async.validate_identity()


def test_wrong_source_rejected_before_any_import(tmp_path):
    for relative in acl_async.SOURCES:
        path=tmp_path/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("changed")
    with pytest.raises(RuntimeError,match="source changed"):acl_async.verify_sources(tmp_path)


def test_actual_original_mp_sources():
    from importlib.metadata import distribution
    root=distribution("vllm").locate_file("")
    acl_async.verify_sources(root)


def test_old_non_serving_configuration_unchanged(monkeypatch):
    env={"JITTOR_VLLM_ACL_GREEDY_ENGINE":"1","JT_BACKEND":"acl",
         "JITTOR_VLLM_PLATFORM":"acl","VLLM_USE_V2_MODEL_RUNNER":"0",
         "VLLM_ENABLE_V1_MULTIPROCESSING":"0"}
    acl_greedy.require_environment(env)
    env["JITTOR_VLLM_SERVE"]="1"
    with pytest.raises(RuntimeError,match="not a serving"):acl_greedy.require_environment(env)


def test_non_target_selection():
    assert not acl_async.selected({})
    assert not acl_async.selected({acl_async.FLAG:"1","JT_BACKEND":"cuda","JITTOR_VLLM_PLATFORM":"acl"})


def test_no_warmup_or_engine_method_replacement():
    root=Path(__file__).resolve().parents[1]
    source=(root/"jittor_vllm/acl_async.py").read_text()
    assert "patch_runner" not in source and "setattr(" not in source
    assert "worker_extension_cls = EXTENSION" in source
    assert "scope.close()" in source


def _identity_child(connection):
    try:
        session,parent=acl_async.validate_identity()
        connection.send({"identity":acl_async.process_identity(),"session":session,
                         "parent":parent,"method":multiprocessing.get_start_method()})
        connection.recv()
    finally:connection.close()


def test_real_spawn_identity_and_metadata_receipt_refusals(selected,tmp_path,monkeypatch):
    # Process identity is real; ACL fields below are deliberately synthetic
    # policy fixtures. This test does not claim Tensor or physical execution.
    # Real installed pinned vLLM sources, with explicit module/version policy
    # fixtures only. No vLLM import, model, tensor or accelerator is executed.
    from importlib import metadata
    import sys
    from types import SimpleNamespace
    installed = metadata.distribution("vllm")
    module_path = str(installed.locate_file("vllm/__init__.py").resolve())
    module = SimpleNamespace(__version__="0.29.0", __file__=module_path,
                             __spec__=SimpleNamespace(origin=module_path))
    parent_dist = SimpleNamespace(version="0.29.0", locate_file=installed.locate_file)
    original_distribution = metadata.distribution
    monkeypatch.setattr(metadata, "distribution", lambda name:
                        parent_dist if name == "vllm" else original_distribution(name))
    monkeypatch.setitem(sys.modules, "vllm", module)
    acl_async.prepare_identity()
    session,parent=acl_async.validate_identity()
    context=multiprocessing.get_context("spawn")
    receiver,sender=context.Pipe()
    process=context.Process(target=_identity_child,args=(sender,))
    process.start();sender.close()
    try:
        assert receiver.poll(20)
        actual=receiver.recv()
        assert actual["session"]==session and actual["parent"]==parent
        assert actual["method"]=="spawn"
        mapping={"backend":"acl","api_device_type":"cuda","user_device":0,"physical_device":3}
        param=dict(mapping,location="device",placement_backend=2,tensor_device_id=0)
        checks=[{"name":name,"status":"passed"} for name in
                ("device_execution","accelerator_memory_info","int32_cumsum",
                 "noncontiguous_dtype_view","backend_fallback")]
        binary=tmp_path/"explicit-policy-fixture";binary.write_bytes(b"not-a-native-Core")
        stamp=tmp_path/"explicit-policy-stamp";stamp.write_bytes(b"not-a-native-stamp")
        core={"backend":"acl","source_current":True,"path":str(binary),
              "sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),"stamp_path":str(stamp),
              "stamp_sha256":hashlib.sha256(stamp.read_bytes()).hexdigest()}
        report=dict(actual["identity"],guard_pid=process.pid,parent_pid=os.getpid(),
                    parent_start_ticks=parent["start_ticks"],session=session,
                    start_method="spawn",frontend="jittor",device="npu:0",api_target="cuda:0",
                    parameter_devices=["npu:0"],parameter_count=10,parameters_are_jittor_vars=True,
                    model_class="explicit.policy.Fixture",physical_backend="acl",
                    acl_mapping=mapping,parameter_acl_identity=param,runtime_checks=checks,core_identity=core,
                    fallback_baseline=0,fallback_count=0,versions={"vllm":"0.29.0"})
        assert acl_async.validate_reports([report],session,parent["pid"])==[report]
        parent_dist.version = "0.29.0+cpu"
        report["versions"]["vllm"] = "0.29.0+cpu"
        assert acl_async.validate_reports([report],session,parent["pid"])==[report]
        for child_version in ("0.29.0", "0.29.0+cuda", "0.29.1", "0.29.0+cpu.1", None):
            bad=copy.deepcopy(report);bad["versions"]["vllm"]=child_version
            with pytest.raises(runtime.PrerequisiteError) as caught:
                acl_async.validate_reports([bad],session,parent["pid"])
            diagnostic=json.loads(caught.value.receipt_json)
            assert diagnostic["reports"] == [bad]
            assert diagnostic["checks"]["child_distribution_matches_parent"] is False
            assert diagnostic["checks"]["parameter_physical_device"] is True
        for attribute,bad_value in (("__version__","0.29.0+cpu"),
                                    ("__version__","0.29.1")):
            with monkeypatch.context() as patch:
                patch.setattr(module,attribute,bad_value)
                with pytest.raises(runtime.PrerequisiteError):
                    acl_async.validate_reports([report],session,parent["pid"])
        for version in ("0.29.0+cuda", "0.29.1"):
            with monkeypatch.context() as patch:
                patch.setattr(parent_dist,"version",version)
                with pytest.raises(runtime.PrerequisiteError):
                    acl_async.validate_reports([report],session,parent["pid"])
        with monkeypatch.context() as patch:
            def wrong_source(root):raise RuntimeError("ACL AsyncMP source changed: fixture")
            patch.setattr(acl_async,"verify_sources",wrong_source)
            with pytest.raises(runtime.PrerequisiteError) as caught:
                acl_async.validate_reports([report],session,parent["pid"])
            diagnostic=json.loads(caught.value.receipt_json)
            assert diagnostic["checks"]["parent_sources"] is None
            assert "RuntimeError" in diagnostic["errors"]["parent_sources"]
        bad=copy.deepcopy(report);del bad["core_identity"]
        bad["fallback_count"]=1
        with pytest.raises(runtime.PrerequisiteError) as caught:
            acl_async.validate_reports([bad],session,parent["pid"])
        diagnostic=json.loads(caught.value.receipt_json)
        assert diagnostic["checks"]["core_source_current"] is None
        assert diagnostic["checks"]["zero_fallback"] is False
        assert diagnostic["checks"]["parameter_physical_device"] is True
        for key,value in [
                ("start_ticks",0),("uid",-1),("guard_pid",parent["pid"]),
                ("parent_start_ticks",0),("session","foreign"),("start_method","fork"),
                ("frontend","native"),("core_identity",{}),("device","cuda:0"),("physical_backend","cpu"),
                ("api_target","cuda:1"),("parameter_devices",["cpu"]),("parameter_count",True),
                ("parameters_are_jittor_vars",False),("model_class",""),
                ("fallback_count",1),("fallback_count",False),("runtime_checks",[])]:
            bad=copy.deepcopy(report);bad[key]=value
            with pytest.raises(runtime.PrerequisiteError):acl_async.validate_reports([bad],session,parent["pid"])
        for key,value in [("physical_device",6),("placement_backend",0),
                          ("location","cpu"),("tensor_device_id",1)]:
            bad=copy.deepcopy(report);bad["parameter_acl_identity"][key]=value
            with pytest.raises(runtime.PrerequisiteError):acl_async.validate_reports([bad],session,parent["pid"])
    finally:
        receiver.send("close");receiver.close();process.join(10)
    assert process.exitcode==0 and not process.is_alive()

def test_launcher_scopes_offline_and_child_shim_without_disabling_mp(selected, monkeypatch):
    import sys
    from jittor_vllm import acl_serve, serve
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "JITTOR_TORCH_SHIM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)
    values = acl_serve.launch_environment()
    with pytest.raises(ValueError, match="unwind"):
        with serve._environ(values):
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
            assert os.environ["JITTOR_TORCH_SHIM"] == "1"
            assert os.environ["JITTOR_TORCH_KEEP_HOME"] == "1"
            assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
            assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
            assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
            raise ValueError("unwind")
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "JITTOR_TORCH_SHIM" not in os.environ
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"


def test_launcher_rejects_preloaded_online_policy_without_mutating_it(monkeypatch):
    from types import SimpleNamespace
    import sys
    from jittor_vllm import acl_serve
    constants = SimpleNamespace(HF_HUB_OFFLINE=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)
    with pytest.raises(runtime.PrerequisiteError, match="fresh process"):
        acl_serve.launch_environment()
    assert constants.HF_HUB_OFFLINE is False
    constants.HF_HUB_OFFLINE = True
    assert acl_serve.launch_environment()["HF_HUB_OFFLINE"] == "1"


def test_real_hf_first_import_observes_launcher_offline_policy(monkeypatch):
    import subprocess, sys
    from jittor_vllm import acl_serve
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)
    env = dict(os.environ, **acl_serve.launch_environment())
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run([sys.executable, "-c",
        "from huggingface_hub import constants; "
        "assert constants.HF_HUB_OFFLINE is True; print(constants.__file__)"],
        env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "huggingface_hub" in result.stdout


def test_rejected_receipt_diagnostic_handles_non_json_and_cycles(selected):
    reports=[{"opaque":object()}];reports[0]["cycle"]=reports
    with pytest.raises(runtime.PrerequisiteError) as caught:
        acl_async.validate_reports(reports,"missing",os.getpid())
    diagnostic=json.loads(caught.value.receipt_json)
    assert diagnostic["checks"]["child_pid_type"] is None
    assert diagnostic["reports"][0]["opaque"]["unserializable_type"] == "builtins.object"
    assert diagnostic["reports"][0]["cycle"] == {"unserializable":"cycle"}
    assert "receipt=" in str(caught.value)

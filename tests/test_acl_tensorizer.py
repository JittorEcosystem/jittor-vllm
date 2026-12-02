"""Metadata and lifecycle contracts; these fixtures never assert NPU execution."""
import asyncio
import copy
from contextlib import asynccontextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace as N
import pytest
from jittor_vllm import acl_async, acl_serve, acl_tensorizer, acl_service_entry, runtime
from test_acl_async import environment


@pytest.fixture
def selected(monkeypatch):
    for name, value in environment().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(acl_tensorizer.FLAG, "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", os.environ["JITTOR_VLLM_TEST_OPT_CACHE"])
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", os.environ["JITTOR_VLLM_TEST_OPT_CACHE"])


@pytest.fixture
def checkpoint(selected):
    path = Path(os.environ["JITTOR_VLLM_TEST_TENSORIZER_CHECKPOINT"])
    assert path.is_dir(), "Supply the authentic existing serialized checkpoint"
    return path


def configuration(root, extra=None):
    return N(model_config=N(model=str(root), model_weights=str(root), hf_config_path=None,
                            hf_overrides={}, revision=None),
             load_config=N(load_format="tensorizer", model_loader_extra_config=extra or {}))


def test_actual_copied_opt_assets_and_original_archive(checkpoint):
    info = acl_tensorizer.inspect_checkpoint(checkpoint)
    assert info["source_revision"] == "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
    assert info["config_sha256"] == "54162c9cd0377110df1859dfabebb106fc0988c8aadb88207ce1ee0d34985df6"
    assert info["weights"] == [{"name":"model.tensors","bytes":328076560,
        "sha256":"a719ad08fec2e3862e9e5a2f1ece766f1d3e4c88c3040ad4a22a9a6ba8294134"}]
    assert info["weight_content_hashes_verified"] is False
    assert acl_tensorizer.model_identity(configuration(checkpoint))


@pytest.mark.parametrize("field,value", [
    ("model_weights", "/foreign"), ("hf_config_path", "/foreign"),
    ("hf_overrides", {"hidden_size": 1}), ("revision", "other")])
def test_model_identity_fields_still_refused(checkpoint, field, value):
    c = configuration(checkpoint)
    setattr(c.model_config, field, value)
    assert not acl_tensorizer.model_identity(c)


def test_wrong_loader_foreign_archive_or_directory_refused(checkpoint, tmp_path):
    c = configuration(checkpoint); c.load_config.load_format="auto"
    assert not acl_tensorizer.model_identity(c)
    for field,value in [("tensorizer_uri",str(tmp_path/"foreign.tensors")),
                        ("tensorizer_dir",str(tmp_path))]:
        c=configuration(checkpoint, {"tensorizer_config":{field:value}})
        assert not acl_tensorizer.model_identity(c)
    c=configuration(checkpoint, {"tensorizer_config":{
        "tensorizer_uri":str(checkpoint/"model.tensors"),"verify_hash":True,"num_readers":1}})
    assert acl_tensorizer.model_identity(c)


@pytest.mark.parametrize("name", acl_tensorizer.ASSET_FILES)
def test_wrong_config_or_tokenizer_refused(checkpoint, tmp_path, name):
    for source in checkpoint.iterdir():
        if source.is_file():
            (tmp_path/source.name).symlink_to(source)
    (tmp_path/name).unlink()
    (tmp_path/name).write_text("foreign metadata")
    with pytest.raises(runtime.PrerequisiteError, match="identity differs"):
        acl_tensorizer.inspect_checkpoint(tmp_path)


def test_missing_real_archive_refused(checkpoint, tmp_path):
    for name in acl_tensorizer.ASSET_FILES:
        (tmp_path/name).symlink_to(checkpoint/name)
    with pytest.raises(runtime.PrerequisiteError, match="model.tensors"):
        acl_tensorizer.inspect_checkpoint(tmp_path)


def test_tensorizer_profile_is_not_general_admission(selected, monkeypatch):
    assert acl_tensorizer.selected()
    monkeypatch.setenv("JT_BACKEND", "cpu")
    assert not acl_tensorizer.selected()
    with pytest.raises(runtime.PrerequisiteError, match="exact ACL Meta"):
        acl_tensorizer.inspect_checkpoint("/does-not-exist")


def test_non_target_serve_loader_refused_before_any_runtime(monkeypatch):
    from jittor_vllm import serve
    monkeypatch.delenv(acl_async.FLAG, raising=False)
    with pytest.raises(runtime.PrerequisiteError, match="selected ACL"):
        serve.serve("/unused", load_format="tensorizer", experimental=True)


def test_service_guard_does_not_touch_non_target_module(monkeypatch):
    monkeypatch.delenv(acl_async.FLAG, raising=False)
    assert acl_service_entry.guard_client(N()) is False


@pytest.mark.parametrize("failure", [None, "model", "rpc", "receipt", "request"])
def test_original_context_unwinds_on_each_stage(failure, monkeypatch):
    # Exercise the real wrapper and transaction logic with an explicitly
    # synthetic transport, not a substitute Framework/model in product code.
    from jittor.compat.transaction import runtime_hook
    events=[]
    class Client:
        async def collective_rpc(self, method, timeout):
            assert method=="jittor_runtime_evidence" and timeout==120
            events.append("rpc")
            if failure=="rpc":raise LookupError("rpc")
            return [{"fixture":True}]
    @asynccontextmanager
    async def original(*args, **kwargs):
        events.append("enter")
        try:
            if failure=="model":raise LookupError("model")
            yield Client()
        finally:events.append("close")
    module=N(build_async_engine_client=original)
    monkeypatch.setattr(acl_async,"selected",lambda:True)
    monkeypatch.setattr(acl_async,"verify_sources",lambda root:None)
    monkeypatch.setattr(acl_async,"require_environment",lambda:None)
    monkeypatch.setattr(acl_async,"validate_identity",lambda:("fixture",{"pid":os.getpid()}))
    def reports(*args):
        events.append("receipt")
        if failure=="receipt":raise LookupError("receipt")
    monkeypatch.setattr(acl_async,"validate_reports",reports)
    # Foreign callable refusal is separately checked; this lifecycle fixture
    # deliberately supplies its own source under an explicit test-only hook.
    monkeypatch.setattr(acl_service_entry,"_original_client_source",lambda fn:None)
    with runtime_hook("test.original-service") as tx:
        assert acl_service_entry.guard_client(module)
        assert not acl_service_entry.guard_client(module)
    async def run():
        async with module.build_async_engine_client(N()):
            events.append("request")
            if failure=="request":raise LookupError("request")
    if failure:
        with pytest.raises(LookupError,match=failure):asyncio.run(run())
    else:asyncio.run(run())
    assert events[-1]=="close"
    if failure in ("rpc","receipt","model"):assert "request" not in events
    tx.rollback()
    assert module.build_async_engine_client is original


def test_foreign_service_implementation_rejected():
    with pytest.raises(runtime.PrerequisiteError, match="foreign implementation"):
        acl_service_entry._original_client_source(lambda:None)

def test_original_example_arguments_and_source_guard(tmp_path):
    from jittor_vllm import acl_upstream
    root=Path(__file__).resolve().parents[1]
    source=root/"upstream/vllm/examples/features/tensorize_vllm_model.py"
    args=["--model","facebook/opt-125m","serialize","--serialized-directory",str(tmp_path/"output")]
    actual,forwarded=acl_upstream.example_arguments(["example",str(source),"--",*args])
    assert actual==source.resolve() and forwarded==args
    changed=tmp_path/"changed.py";changed.write_bytes(source.read_bytes()+b"#different source")
    with pytest.raises(runtime.PrerequisiteError,match="source changed"):
        acl_upstream.example_arguments(["example",str(changed),"--",*args])
    args[1]="facebook/opt-350m"
    with pytest.raises(ValueError,match="original OPT"):
        acl_upstream.example_arguments(["example",str(source),"--",*args])


def test_original_launcher_help_has_no_runtime_requirement(capsys):
    from jittor_vllm import acl_upstream
    assert acl_upstream.main(["--help"])==0
    assert "--host-check-only" in capsys.readouterr().out


def test_existing_cpu_import_profile_remains_exact():
    from jittor_vllm import version_contract as version
    assert version.supported_version_pair("0.29.0+cpu","0.29.0",cpu_mode=True)
    for value in (1,"true",None):
        assert not version.supported_version_pair("0.29.0+cpu","0.29.0",cpu_mode=value)
    assert version.cpu_variant_selected({"JT_BACKEND":"cpu","JITTOR_VLLM_PLATFORM":"cpu"})
    assert not version.cpu_variant_selected({"JT_BACKEND":"acl","JITTOR_VLLM_PLATFORM":"cpu"})
    assert not version.supported_version_pair("0.29.0+cuda","0.29.0",cpu_mode=True)

def test_forged_function_filename_is_not_source_provenance():
    from importlib.metadata import distribution
    path=Path(distribution("vllm").locate_file("vllm/entrypoints/launchers/api_server/entry.py"))
    ns={}
    exec(compile("async def build_async_engine_client(*args, **kwargs):\n    yield None\n",str(path),"exec"),ns)
    with pytest.raises(runtime.PrerequisiteError,match="bytecode changed"):
        acl_service_entry._original_client_source(ns["build_async_engine_client"])


@pytest.mark.parametrize("origin", [None, {"url": "https://github.com/Jittor/jittor/archive/main.tar.gz"},
                                     {"url": "https://github.com/Jittor/jittor/archive/642a230a046892571cfc65fc2825a5f310447439.tar.gz", "subdirectory": "compat"}])
def test_framework_installation_origin_refuses_unbound_sources(origin):
    from jittor_vllm import acl_installation
    dist = N(read_text=lambda filename: None if origin is None else json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match="origin"):
        acl_installation._origin(dist, "jittor")


def test_actual_installed_framework_sources_and_shadow_refusal(monkeypatch):
    from jittor_vllm import acl_installation
    report = acl_installation.verify()
    assert report["critical_source_files_checked"] == 28
    assert report["Core_imported"] is False
    monkeypatch.setattr(acl_installation.machinery.PathFinder, "find_spec",
                        lambda *args: N(origin=__file__))
    with pytest.raises(runtime.PrerequisiteError, match="shadows"):
        acl_installation.verify()

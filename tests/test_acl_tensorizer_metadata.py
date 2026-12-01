"""Actual HF request/response policy; no framework Tensor or device bootstrap."""
import json
import sys
import httpx2
import pytest
from huggingface_hub import constants
from jittor_vllm import acl_serve, acl_tensorizer_metadata as api, runtime
from jittor_vllm.acl_basic import MODEL_REVISION


@pytest.fixture
def selected(monkeypatch):
    monkeypatch.setenv("JT_BACKEND","acl")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM","acl")
    monkeypatch.setenv("JITTOR_VLLM_ACL_TENSORIZER","1")
    monkeypatch.setenv(api.FLAG,"1")


def test_explicit_online_preload_is_preserved_for_original_serialize(selected,monkeypatch):
    monkeypatch.setattr(constants,"HF_HUB_OFFLINE",False)
    values=acl_serve.launch_environment(original_serialize=True)
    assert values["HF_HUB_OFFLINE"]=="0" and values["TRANSFORMERS_OFFLINE"]=="1"
    assert constants.HF_HUB_OFFLINE is False


@pytest.mark.parametrize("original,enabled",[(False,True),(True,False)])
def test_policy_not_general_serve_or_non_tensorizer(selected,monkeypatch,original,enabled):
    if not enabled:monkeypatch.setenv("JITTOR_VLLM_ACL_TENSORIZER","0")
    with pytest.raises(runtime.PrerequisiteError):acl_serve.launch_environment(original_serialize=original)


def test_cached_offline_constant_not_mutated(selected,monkeypatch):
    monkeypatch.setattr(constants,"HF_HUB_OFFLINE",True)
    with pytest.raises(runtime.PrerequisiteError,match="before importing"):
        acl_serve.launch_environment(original_serialize=True)
    assert constants.HF_HUB_OFFLINE is True


@pytest.mark.parametrize("method,url",[
    ("GET","https://huggingface.co/api/models/facebook/opt-125m/revision/main"),
    ("GET","https://huggingface.co/api/models/facebook/opt-125m/revision/"+MODEL_REVISION),
    ("GET","https://huggingface.co/api/models/facebook/opt-125m/tree/"+MODEL_REVISION),
    ("HEAD","https://huggingface.co/facebook/opt-125m/resolve/"+MODEL_REVISION+"/config.json"),
])
def test_real_metadata_requests_are_admitted(method,url):
    policy=api.MetadataPolicy()
    policy.request(httpx2.Request(method,url))
    assert policy.requests[-1]["allowed"] is True


@pytest.mark.parametrize("method,url",[
    ("GET","https://huggingface.co/facebook/opt-125m/resolve/main/pytorch_model.bin"),
    ("GET","https://huggingface.co/facebook/opt-125m/resolve/"+MODEL_REVISION+"/config.json"),
    ("GET","https://huggingface.co/api/models/foreign/model/revision/main"),
    ("GET","https://huggingface.co/api/models/facebook/opt-125m/revision/foreign"),
    ("GET","http://huggingface.co/api/models/facebook/opt-125m/revision/main"),
    ("POST","https://huggingface.co/api/models/facebook/opt-125m/revision/main"),
    ("HEAD","https://foreign.example/weights"),
])
def test_bodies_foreign_revisions_and_transport_refused(method,url):
    policy=api.MetadataPolicy()
    with pytest.raises(runtime.PrerequisiteError):policy.request(httpx2.Request(method,url))
    assert policy.requests[-1]["allowed"] is False


def test_wrong_metadata_commit_refused_before_sdk_consumes_it():
    request=httpx2.Request("GET","https://huggingface.co/api/models/facebook/opt-125m/revision/main")
    response=httpx2.Response(200,request=request,json={"sha":"0"*40})
    with pytest.raises(runtime.PrerequisiteError,match="frozen model revision"):
        api.MetadataPolicy().response(response)


def test_real_metadata_response_and_only_known_head_redirect():
    policy=api.MetadataPolicy()
    request=httpx2.Request("HEAD","https://huggingface.co/facebook/opt-125m/resolve/"+MODEL_REVISION+"/config.json")
    policy.request(request)
    response=httpx2.Response(302,request=request,headers={"Location":"https://cdn.example/signed-metadata","X-Repo-Commit":MODEL_REVISION})
    policy.response(response)
    policy.request(httpx2.Request("HEAD","https://cdn.example/signed-metadata"))
    with pytest.raises(runtime.PrerequisiteError):
        policy.request(httpx2.Request("GET","https://cdn.example/signed-metadata"))
    metadata=httpx2.Response(200,request=httpx2.Request("GET","https://huggingface.co/api/models/facebook/opt-125m/revision/main"),json={"sha":MODEL_REVISION})
    policy.response(metadata)
    assert policy.responses[-1]["bytes"]>0


def test_actual_sdk_source_identity():
    api.verify_sdk()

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


def test_original_default_tree_lookup_is_bound_to_the_frozen_revision():
    policy=api.MetadataPolicy()
    request=httpx2.Request("GET","https://huggingface.co/api/models/facebook/opt-125m/tree/main?recursive=true&expand=false")
    before_query=request.url.query
    policy.request(request)
    assert request.url.path=="/api/models/facebook/opt-125m/tree/"+MODEL_REVISION
    assert request.url.query==before_query
    assert policy.requests[-1]["requested_path"].endswith("/tree/main")
    assert policy.requests[-1]["allowed"] is True


@pytest.mark.parametrize("method,url",[
    ("GET","https://huggingface.co/api/models/facebook/opt-125m/tree/foreign"),
    ("GET","https://huggingface.co/api/models/foreign/model/tree/main"),
    ("GET","https://foreign.example/api/models/facebook/opt-125m/tree/main"),
    ("GET","http://huggingface.co/api/models/facebook/opt-125m/tree/main"),
    ("POST","https://huggingface.co/api/models/facebook/opt-125m/tree/main"),
])
def test_tree_policy_does_not_rewrite_or_admit_other_requests(method,url):
    policy=api.MetadataPolicy();request=httpx2.Request(method,url);original=request.url
    with pytest.raises(runtime.PrerequisiteError):policy.request(request)
    assert request.url==original and policy.requests[-1]["allowed"]is False


def test_rejected_method_host_path_are_visible_without_credentials_or_query():
    policy=api.MetadataPolicy();request=httpx2.Request("GET","https://huggingface.co/facebook/opt-125m/resolve/main/model.safetensors?secret=never-log-this")
    with pytest.raises(runtime.PrerequisiteError)as error:policy.request(request)
    assert "GET huggingface.co/facebook/opt-125m/resolve/main/model.safetensors"in str(error.value)
    assert "never-log-this"not in str(error.value)and "secret"not in str(error.value)


def test_optional_tokenizer_tree_is_immutable_and_sdk_404_is_preserved():
    from huggingface_hub.errors import RemoteEntryNotFoundError
    from huggingface_hub.utils import hf_raise_for_status
    policy=api.MetadataPolicy()
    request=httpx2.Request('GET','https://huggingface.co/api/models/facebook/opt-125m/tree/main/additional_chat_templates?recursive=false&expand=false')
    policy.request(request)
    assert request.url.path=='/api/models/facebook/opt-125m/tree/'+MODEL_REVISION+'/additional_chat_templates'
    assert request.url.query==b'recursive=false&expand=false'
    response=httpx2.Response(404,request=request,headers={'X-Error-Code':'EntryNotFound'},json={'error':'Entry not found'})
    policy.response(response)
    assert policy.responses[-1]['status']==404
    with pytest.raises(RemoteEntryNotFoundError):hf_raise_for_status(response)


@pytest.mark.parametrize('path',[
    '/api/models/facebook/opt-125m/tree/main/additional_chat_templates/file.jinja',
    '/api/models/facebook/opt-125m/tree/main/foreign_directory',
    '/api/models/facebook/opt-125m/tree/foreign/additional_chat_templates',
    '/facebook/opt-125m/resolve/main/additional_chat_templates/file.jinja',
])
def test_optional_directory_does_not_admit_file_bodies_or_other_paths(path):
    with pytest.raises(runtime.PrerequisiteError):api.MetadataPolicy().request(httpx2.Request('GET','https://huggingface.co'+path))


@pytest.mark.parametrize("name",["added_tokens.json","tokenizer.json","chat_template.jinja"])
@pytest.mark.parametrize("revision",["main",MODEL_REVISION])
def test_optional_tokenizer_head_404_retains_real_sdk_exception(name,revision):
    from huggingface_hub.errors import RemoteEntryNotFoundError
    from huggingface_hub.utils import hf_raise_for_status
    policy=api.MetadataPolicy()
    request=httpx2.Request("HEAD","https://huggingface.co/facebook/opt-125m/resolve/"+revision+"/"+name)
    policy.request(request)
    response=httpx2.Response(404,request=request,headers={"X-Repo-Commit":MODEL_REVISION,"X-Error-Code":"EntryNotFound"})
    policy.response(response)
    assert policy.responses[-1]=={"path":request.url.path,"method":"HEAD","status":404,"bytes":0}
    assert response.status_code==404 and response.request is request
    with pytest.raises(RemoteEntryNotFoundError):hf_raise_for_status(response)


@pytest.mark.parametrize("name",["vocab.json","merges.txt","config.json","tokenizer_config.json","special_tokens_map.json","pytorch_model.bin","foreign.json","nested/added_tokens.json"])
def test_required_and_unreviewed_head_404_stays_strict(name):
    request=httpx2.Request("HEAD","https://huggingface.co/facebook/opt-125m/resolve/"+MODEL_REVISION+"/"+name)
    response=httpx2.Response(404,request=request,headers={"X-Repo-Commit":MODEL_REVISION,"X-Error-Code":"EntryNotFound"})
    with pytest.raises(httpx2.HTTPStatusError):api.MetadataPolicy().response(response)


@pytest.mark.parametrize("status",[400,401,403,429,500,503])
def test_optional_file_other_errors_stay_strict(status):
    request=httpx2.Request("HEAD","https://huggingface.co/facebook/opt-125m/resolve/"+MODEL_REVISION+"/added_tokens.json")
    response=httpx2.Response(status,request=request,headers={"X-Repo-Commit":MODEL_REVISION,"X-Error-Code":"EntryNotFound"})
    with pytest.raises(httpx2.HTTPStatusError):api.MetadataPolicy().response(response)


@pytest.mark.parametrize("headers",[{}, {"X-Error-Code":"EntryNotFound"}, {"X-Repo-Commit":MODEL_REVISION}, {"X-Repo-Commit":MODEL_REVISION,"X-Error-Code":"RepoNotFound"}])
def test_optional_head_missing_requires_frozen_repo_and_entry_not_found(headers):
    request=httpx2.Request("HEAD","https://huggingface.co/facebook/opt-125m/resolve/main/added_tokens.json")
    response=httpx2.Response(404,request=request,headers=headers)
    with pytest.raises(httpx2.HTTPStatusError):api.MetadataPolicy().response(response)


@pytest.mark.parametrize("url",[
    "https://huggingface.co/facebook/opt-125m/resolve/foreign/added_tokens.json",
    "https://foreign.example/facebook/opt-125m/resolve/main/added_tokens.json",
    "http://huggingface.co/facebook/opt-125m/resolve/main/added_tokens.json",
])
def test_optional_head_404_does_not_relax_source_boundaries(url):
    policy=api.MetadataPolicy();request=httpx2.Request("HEAD",url)
    with pytest.raises(runtime.PrerequisiteError):policy.request(request)
    response=httpx2.Response(404,request=request,headers={"X-Repo-Commit":MODEL_REVISION,"X-Error-Code":"EntryNotFound"})
    with pytest.raises(httpx2.HTTPStatusError):policy.response(response)


def test_optional_head_wrong_commit_and_foreign_redirect_404_are_refused():
    policy=api.MetadataPolicy()
    request=httpx2.Request("HEAD","https://huggingface.co/facebook/opt-125m/resolve/main/added_tokens.json")
    response=httpx2.Response(404,request=request,headers={"X-Repo-Commit":"0"*40,"X-Error-Code":"EntryNotFound"})
    with pytest.raises(runtime.PrerequisiteError,match="frozen revision"):policy.response(response)
    redirect=httpx2.Response(302,request=request,headers={"Location":"https://cdn.example/added_tokens.json","X-Repo-Commit":MODEL_REVISION})
    policy.response(redirect)
    destination=httpx2.Request("HEAD","https://cdn.example/added_tokens.json");policy.request(destination)
    with pytest.raises(httpx2.HTTPStatusError):
        policy.response(httpx2.Response(404,request=destination,headers={"X-Repo-Commit":MODEL_REVISION,"X-Error-Code":"EntryNotFound"}))


@pytest.fixture
def cpu_selected(monkeypatch):
    monkeypatch.delenv(api.FLAG, raising=False)
    monkeypatch.setenv(api.CPU_FLAG, "1")
    monkeypatch.setenv("JT_BACKEND", "cpu")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "cpu")
    monkeypatch.setenv("JITTOR_VLLM_CPU_CAUSAL_ENGINE", "1")


def test_explicit_cpu_original_metadata_reuses_strict_policy(cpu_selected, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert api.selected()
    assert api.launch_environment(original_serialize=True) == {
        "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"}
    with api.metadata_requests(original_serialize=True) as policy:
        assert type(policy) is api.MetadataPolicy
        with pytest.raises(runtime.PrerequisiteError):
            policy.request(httpx2.Request("GET", "https://huggingface.co/facebook/opt-125m/resolve/main/config.json"))


@pytest.mark.parametrize("key,value", [
    ("JT_BACKEND", "acl"), ("JITTOR_VLLM_PLATFORM", "acl"),
    ("JITTOR_VLLM_CPU_CAUSAL_ENGINE", "0"),
])
def test_cpu_metadata_refuses_non_target_profile(cpu_selected, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(runtime.PrerequisiteError):
        api.launch_environment(original_serialize=True)


def test_cpu_metadata_refuses_non_original_and_cached_offline(cpu_selected, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    with pytest.raises(runtime.PrerequisiteError):
        api.launch_environment()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(runtime.PrerequisiteError, match="before importing"):
        api.launch_environment(original_serialize=True)
    assert constants.HF_HUB_OFFLINE is True


def test_cpu_metadata_requires_its_own_explicit_flag(cpu_selected, monkeypatch):
    monkeypatch.delenv(api.CPU_FLAG)
    monkeypatch.setenv(api.FLAG, "1")
    assert not api.selected()
    with pytest.raises(runtime.PrerequisiteError):
        api.launch_environment(original_serialize=True)

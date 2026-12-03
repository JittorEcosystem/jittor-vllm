"""Source/selection contracts only; real Tensor math is tested separately."""
import hashlib
from pathlib import Path
import pytest
from jittor_vllm import acl_jina as api


@pytest.mark.parametrize("backend,platform,enabled", [
    ("cpu","cpu",True),("acl","acl",True),("cuda","cuda",False),
    ("cpu","acl",False),("acl","cpu",False),("rocm","rocm",False),
])
def test_explicit_profile_selection(backend,platform,enabled):
    env={api.FLAG:"1","JT_BACKEND":backend,"JITTOR_VLLM_PLATFORM":platform}
    assert api.selected(env)is enabled
    assert not api.production_selected(env)


def test_production_needs_pooling_and_explicit_acl():
    env={api.FLAG:"1","JT_BACKEND":"acl","JITTOR_VLLM_PLATFORM":"acl","JITTOR_VLLM_ACL_POOLING_ENGINE":"1"}
    assert api.production_selected(env)
    env[api.FLAG]="0"
    assert not api.production_selected(env)


def test_default_cannot_patch_a_module(monkeypatch):
    monkeypatch.delenv(api.FLAG,raising=False)
    assert api.patch_encoder(None)is False
    assert api.patch_cpu_linear(None)is False


def test_wrong_model_assets_are_not_matryoshka_evidence(tmp_path):
    (tmp_path/"config.json").write_text('{"architectures":["XLMRobertaModel"],"matryoshka_dimensions":[32]}')
    with pytest.raises(RuntimeError,match="fixed original revision"):
        api.inspect_assets(tmp_path)


def test_original_model_and_example_source_pins():
    root=Path(__file__).resolve().parents[1]
    source=root/"upstream/vllm/examples/pooling/embed/embed_matryoshka_fy_offline.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest()==api.EXAMPLE_SHA256
    assert api.MODEL_REVISION=="ab036b023d30b4d1138c4c3bfa9f0c445ab455d6"
    assert api.CODE_REVISION=="bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3"


def original_config_fixture():
    return Path(__file__).parent/"fixtures/jina_v3"


def test_authentic_config_is_not_weight_acceptance():
    result=api.inspect_assets(original_config_fixture())
    assert result["revision"]==api.MODEL_REVISION
    assert not result["weights_present"] and result["weights_sha256"] is None
    with pytest.raises(FileNotFoundError):
        api.inspect_assets(original_config_fixture(),require_weights=True)


def test_empty_or_foreign_weights_refused(tmp_path):
    import shutil
    shutil.copytree(original_config_fixture(),tmp_path,dirs_exist_ok=True)
    (tmp_path/"model.safetensors").write_bytes(b"")
    with pytest.raises(RuntimeError,match="safetensors identity"):
        api.inspect_assets(tmp_path,require_weights=True)


def test_authenticated_asset_symlinks_are_supported(tmp_path):
    source=original_config_fixture()
    for relative in api.ASSET_CONFIGS:
        dest=tmp_path/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to((source/relative).resolve())
    assert api.inspect_assets(tmp_path)["config_sha256"]==api.CONFIG_SHA256


def test_changed_pooling_configuration_refused(tmp_path):
    import shutil
    shutil.copytree(original_config_fixture(),tmp_path,dirs_exist_ok=True)
    (tmp_path/"1_Pooling/config.json").write_text('{"pooling_mode_cls_token":true}')
    with pytest.raises(RuntimeError,match="asset configuration changed"):
        api.inspect_assets(tmp_path)


def test_offline_example_wrong_revision_refused(monkeypatch):
    for key,value in {api.FLAG:"1","JT_BACKEND":"acl","JITTOR_VLLM_PLATFORM":"acl","JITTOR_VLLM_ACL_POOLING_ENGINE":"1"}.items():monkeypatch.setenv(key,value)
    source=Path(__file__).resolve().parents[1]/"upstream/vllm/examples/pooling/embed/embed_matryoshka_fy_offline.py"
    with pytest.raises(ValueError,match="Pin original Jina"):
        api.example_arguments(["example",str(source),"--","--revision","wrong"])

def test_local_checkpoint_resolution_uses_the_actual_directory(tmp_path):
    assert api.cached_model_root(str(tmp_path))==tmp_path.resolve()

@pytest.mark.parametrize("args",[[],["--revision","wrong","--code-revision",api.CODE_REVISION],
    ["--revision",api.MODEL_REVISION,"--code-revision","wrong"]])
def test_serve_revision_pins_fail_before_any_model_or_runtime_lookup(args):
    with pytest.raises(ValueError,match="Pin original Jina"):
        api.require_source_arguments(args)

def test_original_public_revision_arguments_are_accepted_without_rewriting():
    args=["--revision",api.MODEL_REVISION,"--code-revision",api.CODE_REVISION,"--runner","pooling"]
    before=list(args)
    assert api.require_source_arguments(args)is None
    assert args==before


@pytest.mark.integration
def test_real_cached_configuration_survives_by_value_spawn(tmp_path):
    import json
    import os
    import subprocess
    import sys
    model = os.environ.get("JITTOR_VLLM_TEST_JINA_MODEL_ROOT")
    cache = os.environ.get("JITTOR_VLLM_TEST_JINA_HUB_CACHE")
    if not model or not cache:
        pytest.skip("Requires original locally cached Jina configuration assets")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "spawn.json"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TORCH_DEVICE_BACKEND_AUTOLOAD="0", HF_HUB_CACHE=cache,
               JITTOR_NO_BUILD="1",
               HF_MODULES_CACHE=str(tmp_path / "hf-modules"))
    subprocess.run([sys.executable, "-I", "-B",
        str(root / "tests/_support/jina_configuration_spawn.py"),
        "--adapter-root", str(root), "--model-root", model,
        "--cache-root", cache, "--output", str(output)],
        env=env, check=True, timeout=240)
    result = json.loads(output.read_text())
    assert result["verification"] == "PASS"
    assert result["child_exitcode"] == 0 and not result["module_present"]
    assert "built-in class" in result["old_inspect_error"]
    assert result["source_sha256"] == api.CONFIG_CLASS_SHA256
    assert set(result["negatives"]) == {
        "changed_live_code", "changed_source", "changed_class_identity",
        "inherited_initializer", "changed_module_identity"}
    assert result["forbidden_imports"] == []

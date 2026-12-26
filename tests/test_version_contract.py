"""Offline version admission, without relaxing upstream source guards."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from jittor_vllm.version_contract import (acl_variant_selected, supported_distribution,
                                          supported_version_pair)


@pytest.mark.parametrize("dist,module,acl,expected", [
    ("0.29.0", "0.29.0", False, True),
    ("0.29.0+cpu", "0.29.0", True, True),
    ("0.29.0+cpu", "0.29.0", False, False),
    ("0.29.0+cpu", "0.29.0", 1, False),
    ("0.29.0+cuda", "0.29.0", True, False),
    ("0.29", "0.29.0", True, False),
    ("0.29.0", "0.29.0+cpu", True, False),
    (None, "0.29.0", True, False),
    ("0.29.0+cpu", None, True, False),
])
def test_exact_pair(dist, module, acl, expected):
    assert supported_version_pair(dist, module, acl_mode=acl) is expected


@pytest.mark.parametrize("env,expected", [({}, False), ({"JT_BACKEND": "acl"}, False),
    ({"JITTOR_VLLM_PLATFORM": "acl"}, False),
    ({"JT_BACKEND": "cuda", "JITTOR_VLLM_PLATFORM": "acl"}, False),
    ({"JT_BACKEND": "acl", "JITTOR_VLLM_PLATFORM": "acl"}, True)])
def test_environment_pair(env, expected):
    assert acl_variant_selected(env) is expected


def test_compatibility_rejects_declaration_drift(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("acl_checker", root / "tools/check_compatibility.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for file in ("pyproject.toml", "compatibility.json"):
        shutil.copyfile(root / file, tmp_path / file)
    shutil.copytree(root / "jittor_vllm", tmp_path / "jittor_vllm")
    p = tmp_path / "compatibility.json"
    matrix = json.loads(p.read_text())
    # Include the pooling and V2 contracts added since the original twelve.
    expected = {
        "jittor_vllm/transformers_imports.py",
        "jittor_vllm/optional_imports.py",
        "jittor_vllm/runtime.py",
        "jittor_vllm/version_contract.py",
        "jittor_vllm/acl_scope.py",
        "jittor_vllm/acl_model_memory.py",
        "jittor_vllm/acl_host_storage.py",
        "jittor_vllm/acl_single_rank.py",
        "jittor_vllm/acl_doctor.py",
        "jittor_vllm/acl_basic.py",
        "jittor_vllm/acl_pooling.py",
        "jittor_vllm/acl_private_generator.py",
        "jittor_vllm/pooling_serialization.py",
        "jittor_vllm/pooling_fp8_wire.py",
        "jittor_vllm/trace_replay.py",
        "jittor_vllm/trace_block_table.py",
        "jittor_vllm/trace_cpu_engine.py",
        "jittor_vllm/trace_acl_engine.py",
    }
    assert {entry["module"] for entry in matrix["source_contracts"]} == expected
    assert checker.validate(tmp_path) == (1, 18)
    matrix["adapters"][0]["version_guard"]["accepted_distribution_module_pairs"][1]["distribution"] = "0.29.0+cuda"
    p.write_text(json.dumps(matrix))
    with pytest.raises(ValueError, match="contract drift"):
        checker.validate(tmp_path)


@pytest.mark.parametrize("name,value", [
    ("DEVICE_GETTER_MODULE", "untrusted.tensor"),
    ("DEVICE_GETTER_SHA256", "0" * 64),
    ("PRIVATE_FRAMEWORK_COMMIT", "0" * 40),
    ("PRIVATE_DEVICE_GETTER_SHA256", "0" * 64),
])
def test_doctor_source_contract_rejects_declaration_drift(tmp_path, name, value):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("doctor_checker", root / "tools/check_compatibility.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for file in ("pyproject.toml", "compatibility.json"):
        shutil.copyfile(root / file, tmp_path / file)
    shutil.copytree(root / "jittor_vllm", tmp_path / "jittor_vllm")
    path = tmp_path / "compatibility.json"
    matrix = json.loads(path.read_text())
    record = next(item for item in matrix["source_contracts"]
                  if item["module"] == "jittor_vllm/acl_doctor.py")
    record["constants"][name] = value
    path.write_text(json.dumps(matrix))
    with pytest.raises(ValueError, match="version/source guard drift"):
        checker.validate(tmp_path)


@pytest.mark.parametrize("field,value",[("source_override_allowed",True),("companion_required",True),("kind","explicit_unmerged_development_override")])
def test_single_repo_profile_rejects_source_overrides(tmp_path,field,value):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location("acl_stock_checker",root/"tools/check_compatibility.py")
    checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    for file in ("pyproject.toml","compatibility.json"):
        shutil.copyfile(root/file,tmp_path/file)
    shutil.copytree(root/"jittor_vllm",tmp_path/"jittor_vllm")
    p=tmp_path/"compatibility.json";matrix=json.loads(p.read_text())
    matrix["acl_candidate"]["framework_profile"][field]=value
    p.write_text(json.dumps(matrix))
    with pytest.raises(ValueError,match="single-repository source/profile drift"):
        checker.validate(tmp_path)

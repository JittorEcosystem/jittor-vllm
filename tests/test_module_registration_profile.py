"""Actual artifact/source qualification; no Tensor or device capability claim."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from jittor_vllm import acl_installation as api, acl_scope, runtime


def test_registration_source_is_part_of_exact_framework_contract():
    root = Path(os.environ['JITTOR_VLLM_TEST_META_SOURCE'])
    source = root / '_core/module.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256['jittor/_core/module.py']
    assert api.COMMIT == acl_scope.FRAMEWORK_COMMIT


def test_parent_archive_cannot_masquerade_as_registration_fix():
    origin = {'url': 'https://github.com/Jittor/jittor/archive/3b97c9c653a21d3382e9a88d6749883bd74cb792.tar.gz', 'archive_info': {}}
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match='exact approved'):
        api._origin(dist, 'jittor')


@pytest.mark.parametrize('role', ['jittor', 'jittor-compat'])
def test_changed_local_package_is_refused(role, tmp_path):
    path = tmp_path / 'changed.whl'
    path.write_bytes(b'not-the-approved-framework-artifact')
    origin = {'url': path.as_uri(), 'archive_info': {}}
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match='exact approved'):
        api._origin(dist, role)


@pytest.mark.parametrize("relative", ['jittor/compat/torch/auto_functionalize.py', 'jittor/compat/torch/functionalization.py', 'jittor/compat/torch/aot_inference.py', 'jittor/compat/torch/aot_opcheck.py', 'jittor/compat/torch/opcheck.py', 'jittor/compat/torch/library_schema.py', 'jittor/compat/torch/fake_tensor.py', 'jittor/compat/torch/tensor_placement.py', 'jittor/compat/torch/library_metadata.py', 'jittor/compat/torch/fx/__init__.py', 'jittor/compat/torch/fx/graph.py', 'jittor/compat/torch/fx/node.py', 'jittor/compat/torch/fx/proxy.py', 'jittor/compat/torch/fx/interpreter.py', 'jittor/compat/torch/installers/core.py', 'jittor/compat/torch/installers/tensor/methods.py', 'jittor/compat/torch/strided_allocation.py', 'jittor/compat/torch/library_autograd.py'])
def test_rms_inference_consumer_is_bound_to_actual_installed_source(relative):
    from importlib.metadata import distribution
    source = Path(distribution("jittor-compat").locate_file(relative))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256[relative]
    assert len(api.META_SOURCE_SHA256) == 51


def test_mean_cardinality_fix_is_bound_to_native_source():
    from importlib.metadata import distribution
    relative = "jittor/src/ops/reduce_op.cc"
    source = Path(distribution("jittor").locate_file(relative))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256[relative]


@pytest.mark.parametrize("relative", [
    "jittor/backends/acl/kernels/install.py",
    "jittor/backends/acl/kernels/neural.py",
    "jittor/backends/acl/kernels/ops/matmul_op.py",
    "jittor/compat/torch/opcheck.py",
])
def test_combined_qkv_rms_sources_match_actual_installed_files(relative):
    from importlib.metadata import distribution
    role = "jittor-compat" if relative.startswith("jittor/compat/") else "jittor"
    source = Path(distribution(role).locate_file(relative))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256[relative]
    assert len(api.META_SOURCE_SHA256) == 51


@pytest.mark.parametrize("relative", list(api.META_SOURCE_SHA256))
def test_every_guard_refuses_changed_installed_source(relative, tmp_path, monkeypatch):
    # Keep the actual installation and its normal distribution metadata intact.
    # Redirect just one locate_file result to a deliberately changed copy.
    from importlib.metadata import distribution
    installed = {role: distribution(role) for role in ("jittor", "jittor-compat")}
    role = "jittor-compat" if relative.startswith("jittor/compat/") else "jittor"
    original = installed[role]
    changed = tmp_path / "changed-source"
    changed.write_bytes(Path(original.locate_file(relative)).read_bytes() + b"\n# changed source\n")

    def locate_file(name):
        return changed if name == relative else original.locate_file(name)

    installed[role] = SimpleNamespace(version=original.version,
                                     read_text=original.read_text, locate_file=locate_file)
    monkeypatch.setattr(api.metadata, "distribution", installed.__getitem__)
    with pytest.raises(runtime.PrerequisiteError, match="source mismatch: " + relative):
        api.verify()


@pytest.mark.parametrize("role", ["jittor", "jittor-compat"])
@pytest.mark.parametrize("commit", [
    "f2b5739f149f80c13d696f45f6c282bcee115296",  # frozen parent
    "bda189741cfb13102076f77818a351126f8c176a",  # superseded structural inventory
    "bfc3df61bbb905202e8b1b7b778df6c1f8295e55",  # pure compat repair only
    "6ad489d43a5f5f31441575c3f2f351c7ce7438b1",  # ACL repair without integration
])
def test_parent_or_component_archive_cannot_masquerade_as_combined_source(role, commit):
    origin = {"url": "https://github.com/chk0410/jittor/archive/" + commit + ".tar.gz",
              "archive_info": {}}
    if role == "jittor-compat":
        origin["subdirectory"] = "compat"
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    with pytest.raises(runtime.PrerequisiteError, match="exact approved"):
        api._origin(dist, role)


@pytest.mark.parametrize("role", ["jittor", "jittor-compat"])
def test_exact_public_archive_keeps_role_specific_subdirectory(role):
    origin = {"url": api.ARCHIVE, "archive_info": {}}
    if role == "jittor-compat":
        origin["subdirectory"] = "compat"
    dist = SimpleNamespace(read_text=lambda name: json.dumps(origin))
    assert api._origin(dist, role) == origin
    origin["subdirectory"] = None if role == "jittor-compat" else "compat"
    with pytest.raises(runtime.PrerequisiteError, match="exact approved"):
        api._origin(dist, role)

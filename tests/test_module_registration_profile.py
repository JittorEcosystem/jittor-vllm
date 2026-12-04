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
    assert len(api.META_SOURCE_SHA256) == 48


def test_mean_cardinality_fix_is_bound_to_native_source():
    from importlib.metadata import distribution
    relative = "jittor/src/ops/reduce_op.cc"
    source = Path(distribution("jittor").locate_file(relative))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == api.META_SOURCE_SHA256[relative]

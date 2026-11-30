"""Guarded optional registration timing; no ONNX module/provider is supplied."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import types
import builtins
import pytest

PATH = Path(__file__).parents[1] / "jittor_vllm/torchvision_onnx.py"
spec = importlib.util.spec_from_file_location("onnx_under_test", PATH)
onnx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(onnx)
SOURCE = b'''from ._register_onnx_ops import _register_custom_op
sentinel = object()
_register_custom_op()
__all__ = ["sentinel"]
'''

@pytest.fixture
def boundary(monkeypatch):
 monkeypatch.setattr(onnx, "SOURCE_SHA256", hashlib.sha256(SOURCE).hexdigest())
 torch = types.SimpleNamespace(onnx=types.SimpleNamespace())
 def fixture_import(name, *args, **kwargs):
  if name == "torch":
   return torch  # local metadata input; never registered in sys.modules
  return builtins.__import__(name, *args, **kwargs)
 local_builtins = dict(vars(builtins), __import__=fixture_import)
 return {"__name__": "absent_provider.ops", "__package__": "absent_provider.ops",
         "torch": torch, "__builtins__": local_builtins}


def test_deferred_import_preserves_explicit_registration_failure(boundary):
 with pytest.raises(ImportError):
  exec(compile(SOURCE, "fixture.py", "exec"), dict(boundary))
 namespace = dict(boundary)
 exec(onnx._compile_source(SOURCE, "fixture.py", "0.28.0+cpu"), namespace)
 assert type(namespace["sentinel"]) is object
 assert namespace["__all__"] == ["sentinel"]
 with pytest.raises(ImportError):
  namespace["_register_custom_op"]()
 assert not hasattr(namespace["torch"].onnx, "register_custom_op_symbolic")


def test_present_callable_keeps_eager_registration(boundary):
 # A built-in callable is only a presence test input, not a registration API.
 boundary["torch"].onnx.register_custom_op_symbolic = len
 with pytest.raises(ImportError):
  exec(onnx._compile_source(SOURCE, "fixture.py", "0.28.0+cpu"), dict(boundary))


@pytest.mark.parametrize("version", ["0.28.0", "0.27.0+cpu", "0.29.0+cpu", None])
def test_version_rejection(boundary, version):
 with pytest.raises(onnx.UnsupportedOnnxImport):
  onnx._compile_source(SOURCE, "fixture.py", version)


def test_source_hash_rejection(boundary):
 with pytest.raises(onnx.UnsupportedOnnxImport):
  onnx._compile_source(SOURCE + b"\n", "fixture.py", "0.28.0+cpu")


@pytest.mark.parametrize("changed", [
 SOURCE.replace(b"_register_custom_op()", b"_register_custom_op(1)"),
 SOURCE.replace(b"from ._register_onnx_ops", b"from other_provider"),
 SOURCE + b"\nadditional_use = _register_custom_op\n",
 SOURCE + b"\ndef _register_custom_op():\n raise RuntimeError('changed')\n",
 SOURCE.replace(b"import _register_custom_op", b"import _register_custom_op as other"),
])
def test_ast_rejection_even_after_hash_rebinding(boundary, monkeypatch, changed):
 monkeypatch.setattr(onnx, "SOURCE_SHA256", hashlib.sha256(changed).hexdigest())
 with pytest.raises(onnx.UnsupportedOnnxImport):
  onnx._compile_source(changed, "fixture.py", "0.28.0+cpu")


@pytest.mark.parametrize("backend,platform,expected", [
 ("cpu", "acl", False), ("cuda", "cuda", False), ("acl", "cuda", False), ("acl", "acl", True),
])
def test_selection(monkeypatch, backend, platform, expected):
 monkeypatch.setenv("JT_BACKEND", backend)
 monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)
 assert onnx.selected() is expected


def test_unrelated_module_not_intercepted(monkeypatch):
 monkeypatch.setattr(onnx, "_require_integration", lambda: pytest.fail("must not intercept"))
 assert onnx.find_spec("torchvision.transforms") is None


def test_registration_source_mismatch_rejected(tmp_path):
 path = tmp_path / "ops" / "__init__.py"
 path.parent.mkdir()
 (path.parent / "_register_onnx_ops.py").write_text("# changed\n")
 with pytest.raises(onnx.UnsupportedOnnxImport, match="source SHA256"):
  onnx._check_sources(path)


def test_original_source_loader_preserved(boundary, monkeypatch, tmp_path):
 path = tmp_path / "ops" / "__init__.py"
 path.parent.mkdir();path.write_bytes(SOURCE)
 monkeypatch.setattr(onnx, "_require_integration", lambda: None)
 spec = onnx.find_spec(onnx.TARGET_MODULE, [str(tmp_path)])
 assert spec.submodule_search_locations is not None
 assert spec.origin == str(path)
 assert spec.loader.get_source(onnx.TARGET_MODULE) == SOURCE.decode()
 assert spec.loader.get_filename(onnx.TARGET_MODULE) == str(path)


def test_nonpackage_source_rejected(monkeypatch, tmp_path):
 (tmp_path / "ops.py").write_text("pass\n")
 monkeypatch.setattr(onnx, "_require_integration", lambda: None)
 with pytest.raises(onnx.UnsupportedOnnxImport, match="source loader"):
  onnx.find_spec(onnx.TARGET_MODULE, [str(tmp_path)])


def test_activation_router_bound_to_explicit_acl():
 tree = ast.parse((PATH.parent / "bootstrap.py").read_text())
 cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_ArmOnFirstImport")
 function = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "find_spec")
 branches = [node for node in function.body if isinstance(node, ast.If)
             and ast.unparse(node.test) == "fullname == 'torchvision.ops' and _installed"]
 assert len(branches) == 1
 branch = branches[0]
 assert ast.unparse(branch.test) == "fullname == 'torchvision.ops' and _installed"
 assert ast.unparse(branch.body[1].test) == "torchvision_onnx.selected()"
 assert ast.unparse(branch.body[1].body[0]) == "return torchvision_onnx.find_spec(fullname, path, target)"

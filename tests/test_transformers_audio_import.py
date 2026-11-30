"""Import-timing contracts; fixtures do not provide audio implementations."""
import ast
import hashlib
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
import pytest

PATH = Path(__file__).parents[1] / "jittor_vllm/transformers_audio.py"
spec = importlib.util.spec_from_file_location("audio_under_test", PATH)
audio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audio)
SOURCE = b'''if is_torchaudio_available():
 import torchaudio
def load_audio(audio, sampling_rate=16000, timeout=None, backend="auto"):
 if backend == "auto":
  return audio
 resolved_backend = backend
 if resolved_backend == "torchaudio":
  requires_backends(load_audio, ["torchaudio"])
  waveform, src_sampling_rate = torchaudio.load(audio)
  if src_sampling_rate != sampling_rate:
   waveform = torchaudio.functional.resample(waveform, orig_freq=src_sampling_rate, new_freq=sampling_rate)
  return waveform
'''

@pytest.fixture
def boundary(monkeypatch):
 monkeypatch.setattr(audio, "SOURCE_SHA256", hashlib.sha256(SOURCE).hexdigest())
 def unavailable(*args):
  raise ImportError("real provider unavailable")
 return {"is_torchaudio_available": lambda: True, "requires_backends": unavailable}


def test_red_green_and_original_consumer_failure(boundary, monkeypatch):
 import builtins
 real_import = builtins.__import__
 def reject(name, *args, **kwargs):
  if name == "torchaudio":
   raise ImportError("original extension ABI error")
  return real_import(name, *args, **kwargs)
 monkeypatch.setattr(builtins, "__import__", reject)
 with pytest.raises(ImportError, match="original extension ABI error"):
  exec(compile(SOURCE, "fixture.py", "exec"), dict(boundary))
 result = dict(boundary)
 exec(audio._compile_source(SOURCE, "fixture.py", "5.22.1"), result)
 assert "torchaudio" not in result
 value = object()
 assert result["load_audio"](value) is value
 with pytest.raises(ImportError, match="real provider unavailable"):
  result["load_audio"](value, backend="torchaudio")
 result["requires_backends"] = lambda *a: None
 with pytest.raises(ImportError, match="original extension ABI error"):
  result["load_audio"](value, backend="torchaudio")


@pytest.mark.parametrize("version", ["5.22.0", "5.23.0", None])
def test_versions_rejected(boundary, version):
 with pytest.raises(audio.UnsupportedAudioImport):
  audio._compile_source(SOURCE, "fixture.py", version)


def test_sha_rejected(boundary):
 with pytest.raises(audio.UnsupportedAudioImport):
  audio._compile_source(SOURCE + b"\n", "fixture.py", "5.22.1")


@pytest.mark.parametrize("changed", [
 SOURCE + b"\nx = torchaudio.load\n",
 SOURCE.replace(b"torchaudio.functional.resample", b"torchaudio.other.resample"),
 SOURCE.replace(b'requires_backends(load_audio, ["torchaudio"])', b"pass"),
 SOURCE.replace(b'if is_torchaudio_available():', b'if True:'),
 SOURCE.replace(b'if resolved_backend == "torchaudio":', b'if resolved_backend != "torchaudio":'),
])
def test_ast_rejects_drift_after_digest_rebinding(boundary, monkeypatch, changed):
 monkeypatch.setattr(audio, "SOURCE_SHA256", hashlib.sha256(changed).hexdigest())
 with pytest.raises(audio.UnsupportedAudioImport):
  audio._compile_source(changed, "fixture.py", "5.22.1")


@pytest.mark.parametrize("backend,platform,expected", [
 ("cpu", "acl", False), ("cuda", "cuda", False), ("acl", "cuda", False), ("acl", "acl", True),
])
def test_target_selection(monkeypatch, backend, platform, expected):
 monkeypatch.setenv("JT_BACKEND", backend)
 monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)
 assert audio.selected() is expected


def test_unrelated_modules_unchanged(monkeypatch):
 monkeypatch.setattr(audio, "_require_integration", lambda: pytest.fail("must not select"))
 assert audio.find_spec("transformers.other") is None


def test_original_loader_and_source_preserved(boundary, monkeypatch, tmp_path):
 path = tmp_path / "audio_utils.py"
 path.write_bytes(SOURCE)
 monkeypatch.setattr(audio, "_require_integration", lambda: None)
 spec = audio.find_spec(audio.TARGET_MODULE, [str(tmp_path)])
 assert isinstance(spec.loader.delegate, importlib.machinery.SourceFileLoader)
 assert spec.origin == str(path)
 assert spec.loader.get_source(audio.TARGET_MODULE) == SOURCE.decode()
 assert spec.loader.get_filename(audio.TARGET_MODULE) == str(path)


def test_missing_original_source_rejected(monkeypatch, tmp_path):
 monkeypatch.setattr(audio, "_require_integration", lambda: None)
 with pytest.raises(audio.UnsupportedAudioImport):
  audio.find_spec(audio.TARGET_MODULE, [str(tmp_path)])


def test_activation_router_only_enters_explicit_acl(monkeypatch):
 # Extract only the real finder method. The existing bootstrap is imported by
 # the product, never supplied by this test boundary.
 tree = ast.parse((PATH.parent / "bootstrap.py").read_text())
 cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_ArmOnFirstImport")
 method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "find_spec")
 branches = [node for node in method.body if isinstance(node, ast.If)
             and ast.unparse(node.test) == "fullname == 'transformers.audio_utils' and _installed"]
 assert len(branches) == 1
 branch = branches[0]
 assert ast.unparse(branch.test) == "fullname == 'transformers.audio_utils' and _installed"
 assert ast.unparse(branch.body[1].test) == "transformers_audio.selected()"
 assert ast.unparse(branch.body[1].body[0]) == "return transformers_audio.find_spec(fullname, path, target)"


def test_source_changes_only_import_location(boundary):
 original = ast.parse(SOURCE)
 transformed = ast.parse(SOURCE)
 block = transformed.body[0]
 function = transformed.body[1]
 branch = function.body[2]
 branch.body.insert(1, block.body[0])
 transformed.body.remove(block)
 # Compare executed code rather than bytecode, whose line tables differ.
 expected = compile(ast.fix_missing_locations(transformed), "fixture.py", "exec", dont_inherit=True)
 actual = audio._compile_source(SOURCE, "fixture.py", "5.22.1")
 import dis
 def ops(code):
  return [(n.opname, n.argrepr) for n in dis.get_instructions(code)
          if n.opname != "LOAD_CONST" or not isinstance(n.argval, types.CodeType)]
 assert ops(actual) == ops(expected)
 a = next(x for x in actual.co_consts if isinstance(x, types.CodeType))
 e = next(x for x in expected.co_consts if isinstance(x, types.CodeType))
 assert ops(a) == ops(e)

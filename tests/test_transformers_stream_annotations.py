"""Import-timing contracts, with deliberately unavailable stream/graph APIs.

These metadata/provider doubles are test inputs, never runtime replacements.
The installed original file is checked separately in source-bound CPU evidence.
"""
import ast
import copy
import hashlib
import importlib.util
import sys
import types
import typing

import pytest

from jittor_vllm import bootstrap, transformers_imports as adapter
from test_transformers_imports import active_acl  # noqa: F401


SOURCE = b'''from contextlib import nullcontext
import torch
def stream_context(stream: torch.cuda.Stream | None) -> torch.cuda.StreamContext:
    """The original None branch remains a null context."""
    if stream is None:
        return nullcontext()
    return torch.get_device_module().stream(stream)
def accelerator_graph_capture_context(
    graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream | None, pool: int
) -> torch.cuda.graph:
    device_module = torch.get_device_module()
    capture_kwargs = {"stream": stream, "pool": pool}
    if device_module.__name__.endswith("cuda"):
        capture_kwargs["capture_error_mode"] = "thread_local"
    return device_module.graph(graph, **capture_kwargs)
'''


@pytest.fixture
def boundary(monkeypatch):
    monkeypatch.setattr(adapter, "CB_UTILS_SOURCE_SHA256", hashlib.sha256(SOURCE).hexdigest())
    cuda = types.ModuleType("torch.cuda")
    cuda.Stream = type("StreamMetadata", (), {})
    cuda.CUDAGraph = type("GraphMetadata", (), {})
    torch = sys.modules["torch"]
    monkeypatch.setattr(torch, "cuda", cuda, raising=False)
    # No stream/graph callable or StreamContext is supplied at this boundary.
    monkeypatch.setattr(torch, "get_device_module", lambda: cuda, raising=False)
    return cuda


def execute(source=SOURCE):
    namespace = {}
    exec(adapter._compile_continuous_batching_utils_source(source, "fixture.py", "5.22.1"), namespace)
    return namespace


def test_red_green_preserves_missing_apis_and_none_branch(boundary):
    original_exports = dict(vars(boundary))
    with pytest.raises(AttributeError, match="StreamContext"):
        exec(compile(SOURCE, "fixture.py", "exec"), {})
    after = execute()
    assert vars(boundary) == original_exports
    assert after["stream_context"].__annotations__["return"] == "torch.cuda.StreamContext"
    assert after["accelerator_graph_capture_context"].__annotations__["return"] == "torch.cuda.graph"
    with after["stream_context"](None) as value:
        assert value is None
    with pytest.raises(AttributeError, match="StreamContext"):
        typing.get_type_hints(after["stream_context"])
    with pytest.raises(AttributeError, match="graph"):
        typing.get_type_hints(after["accelerator_graph_capture_context"])


def test_second_real_annotation_would_fail_after_only_first_is_quoted(boundary):
    only_first = SOURCE.replace(b"-> torch.cuda.StreamContext:", b'-> "torch.cuda.StreamContext":')
    with pytest.raises(AttributeError, match="has no attribute 'graph'"):
        exec(compile(only_first, "fixture.py", "exec"), {})


@pytest.mark.parametrize("name,kwargs,error", [
    ("stream_context", {"stream": object()}, "stream"),
    ("accelerator_graph_capture_context", {"graph": object(), "stream": object(), "pool": 7}, "graph"),
])
def test_real_unsupported_consumer_does_not_turn_into_noop(boundary, name, kwargs, error):
    with pytest.raises(AttributeError, match=error):
        execute()[name](**kwargs)


def test_provider_arguments_results_context_and_exceptions_preserved(boundary, monkeypatch):
    after = execute()
    stream, graph = object(), object()
    entered, exited, calls = [], [], []
    class Context:
        def __enter__(self):
            entered.append(True)
            return self
        def __exit__(self, *exc):
            exited.append(exc)
            return False
    context = Context()
    def stream_provider(value):
        calls.append(value)
        return context
    def graph_provider(value, **kwargs):
        calls.append((value, kwargs))
        return context
    boundary.stream = stream_provider
    boundary.graph = graph_provider
    assert after["stream_context"](stream) is context
    with pytest.raises(ValueError, match="body failure"):
        with after["stream_context"](stream):
            raise ValueError("body failure")
    assert len(entered) == len(exited) == 1
    assert exited[0][0] is ValueError
    assert after["accelerator_graph_capture_context"](graph, stream, 7) is context
    assert calls == [stream, stream, (graph, {
        "stream": stream, "pool": 7, "capture_error_mode": "thread_local"})]
    boundary.__name__ = "torch.xpu"
    after["accelerator_graph_capture_context"](graph, stream, 9)
    assert calls[-1] == (graph, {"stream": stream, "pool": 9})
    def failure(*args, **kwargs):
        raise RuntimeError("provider failure")
    boundary.stream = boundary.graph = failure
    for name, args in [("stream_context", (stream,)),
                       ("accelerator_graph_capture_context", (graph, stream, 7))]:
        with pytest.raises(RuntimeError, match="provider failure"):
            after[name](*args)
    def missing_device():
        raise NotImplementedError("device provider unavailable")
    monkeypatch.setattr(sys.modules["torch"], "get_device_module", missing_device)
    with pytest.raises(NotImplementedError, match="device provider unavailable"):
        after["stream_context"](stream)


def test_exactly_two_return_annotations_changed(boundary, monkeypatch):
    captured = []
    def capture(tree, *args, **kwargs):
        captured.append(copy.deepcopy(tree))
        return compile(tree, *args, **kwargs)
    monkeypatch.setattr(adapter, "compile", capture, raising=False)
    execute()
    expected = ast.parse(SOURCE)
    for function in expected.body:
        if isinstance(function, ast.FunctionDef):
            function.returns = ast.Constant(ast.unparse(function.returns))
    assert ast.dump(captured[0]) == ast.dump(expected)


@pytest.mark.parametrize("version", [None, "5.22.0", "5.22.1+local", "5.23.0"])
def test_wrong_version_rejected(boundary, version):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="requires Transformers"):
        adapter._compile_continuous_batching_utils_source(SOURCE, "fixture.py", version)


def test_wrong_source_rejected(boundary):
    with pytest.raises(adapter.UnsupportedDistributedImport, match="SHA256 changed"):
        execute(SOURCE + b"\n")


@pytest.mark.parametrize("source", [
    SOURCE.replace(b"stream: torch.cuda.Stream | None)", b"stream=None)"),
    SOURCE.replace(b"-> torch.cuda.StreamContext:", b"-> object:"),
    SOURCE.replace(b"-> torch.cuda.graph:", b"-> object:"),
    SOURCE.replace(b" -> torch.cuda.StreamContext:", b":"),
    SOURCE.replace(b"pool: int", b"pool: int = 0"),
    SOURCE.replace(b"def stream_context", b"@decorator\ndef stream_context"),
    SOURCE + b"\nother = torch.cuda.StreamContext\n",
    SOURCE + b"\nother = torch.cuda.graph\n",
    SOURCE + b"\ndef stream_context(stream): pass\n",
])
def test_ast_drift_rejected_even_with_rebound_fixture_sha(boundary, monkeypatch, source):
    monkeypatch.setattr(adapter, "CB_UTILS_SOURCE_SHA256", hashlib.sha256(source).hexdigest())
    with pytest.raises(adapter.UnsupportedDistributedImport, match="shape|consumers"):
        execute(source)


def test_owned_finder_loader_preserves_original_source(boundary, active_acl, tmp_path):
    source = tmp_path / "utils.py"
    source.write_bytes(SOURCE)
    spec = bootstrap._ArmOnFirstImport().find_spec(adapter.CB_UTILS_MODULE, [str(tmp_path)])
    assert isinstance(spec.loader, adapter._LazyWaitImport)
    assert spec.loader.get_source(adapter.CB_UTILS_MODULE).encode() == SOURCE
    assert spec.loader.get_filename(adapter.CB_UTILS_MODULE) == str(source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(AttributeError, match="stream"):
        module.stream_context(object())


@pytest.mark.parametrize("installed,backend,platform", [
    (False, "acl", "acl"), (True, "cuda", "cuda"), (True, "acl", "cuda"),
    (True, "cuda", "acl"), (True, "", ""),
])
def test_cuda_and_unselected_paths_not_intercepted(monkeypatch, installed, backend, platform):
    monkeypatch.setattr(bootstrap, "_installed", installed)
    monkeypatch.setenv("JT_BACKEND", backend)
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", platform)
    monkeypatch.setattr(adapter, "find_spec", lambda *args: pytest.fail("must not intercept"))
    assert bootstrap._ArmOnFirstImport().find_spec(adapter.CB_UTILS_MODULE, []) is None

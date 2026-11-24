"""Contracts for the explicit pinned-example client configuration boundary."""
from pathlib import Path
import hashlib
import sys
from types import ModuleType

import pytest

from jittor_vllm import rag_client


SOURCE = (Path(__file__).resolve().parents[1] / "upstream/vllm/examples/"
          "applications/rag" / rag_client.OFFICIAL_FILENAME)


class StopBeforeDatabase(Exception):
    pass


@pytest.fixture
def dependencies(monkeypatch):
    seen = {}

    class Embeddings:
        model_fields = {"check_embedding_ctx_length": object()}
        def __init__(self, **kwargs):
            seen["embedding_kwargs"] = kwargs

    class Loader:
        def __init__(self, web_paths):
            seen["web_paths"] = web_paths
        def load(self):
            return ["unchanged original text"]

    class Splitter:
        def __init__(self, **kwargs):
            seen["splitter"] = kwargs
        def split_documents(self, documents):
            return documents

    class Milvus:
        @staticmethod
        def from_documents(**kwargs):
            seen["database_kwargs"] = kwargs
            seen["official_namespace"] = sys._getframe(1).f_globals
            raise StopBeforeDatabase()

    modules = {
        "langchain_community.document_loaders": {"WebBaseLoader": Loader},
        "langchain_core.documents": {"Document": object},
        "langchain_core.output_parsers": {"StrOutputParser": object},
        "langchain_core.prompts": {"PromptTemplate": object},
        "langchain_core.runnables": {"RunnablePassthrough": object},
        "langchain_milvus": {"Milvus": Milvus},
        "langchain_openai": {"ChatOpenAI": object, "OpenAIEmbeddings": Embeddings},
        "langchain_text_splitters": {"RecursiveCharacterTextSplitter": Splitter},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    seen["dependency_class"] = Embeddings
    return seen


@pytest.mark.parametrize("mode,expected", [("original", None), ("text", False)])
def test_configuration_is_local_and_exception_restores_state(dependencies, mode, expected):
    argv = sys.argv
    with pytest.raises(StopBeforeDatabase):
        rag_client.run_langchain(SOURCE, [
            "--embedding-model", "same-e5-model", "--vllm-api-key", "EMPTY",
            "--vllm-embedding-endpoint", "http://localhost:8000/v1",
            "--uri", "same-milvus.db", "--url", "http://localhost/document",
            "--chunk-size", "1000", "--chunk-overlap", "200",
        ], embedding_input_mode=mode)
    kwargs = dependencies["embedding_kwargs"]
    assert kwargs == dict(model="same-e5-model", openai_api_key="EMPTY",
                          openai_api_base="http://localhost:8000/v1", **(
                              {} if expected is None else
                              {"check_embedding_ctx_length": expected}))
    assert dependencies["database_kwargs"]["documents"] == ["unchanged original text"]
    assert dependencies["database_kwargs"]["connection_args"] == {"uri": "same-milvus.db"}
    assert dependencies["database_kwargs"]["drop_old"] is True
    assert dependencies["splitter"] == {"chunk_size": 1000, "chunk_overlap": 200}
    assert sys.argv is argv
    assert dependencies["official_namespace"]["OpenAIEmbeddings"] is dependencies["dependency_class"]
    assert sys.modules["langchain_openai"].OpenAIEmbeddings is dependencies["dependency_class"]


def test_original_is_default_and_help_restores_argv(dependencies):
    argv = sys.argv
    with pytest.raises(SystemExit) as exc:
        rag_client.run_langchain(SOURCE, ["--help"])
    assert exc.value.code == 0
    assert sys.argv is argv
    assert "embedding_kwargs" not in dependencies


def test_source_guard_rejects_modified_official_before_import(tmp_path):
    source = tmp_path / rag_client.OFFICIAL_FILENAME
    source.write_bytes(SOURCE.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="unsupported official"):
        rag_client.run_langchain(source, [])


def test_filename_guard_rejects_other_entry(tmp_path):
    source = tmp_path / "other.py"
    source.write_bytes(SOURCE.read_bytes())
    with pytest.raises(RuntimeError, match="unsupported official"):
        rag_client.run_langchain(source, [])


def test_invalid_mode_rejected_before_loading():
    with pytest.raises(ValueError, match="embedding_input_mode"):
        rag_client.run_langchain("missing", [], embedding_input_mode="guess")


def test_cli_requires_explicit_text_mode_and_forwards_arguments(monkeypatch):
    seen = []
    monkeypatch.setattr(rag_client, "run_langchain", lambda *a, **kw: seen.append((a, kw)))
    rag_client.main(["--official-script", str(SOURCE), "--", "--embedding-model", "same"])
    assert seen[-1] == ((SOURCE, ["--embedding-model", "same"]), {"embedding_input_mode": "original"})
    rag_client.main(["--official-script", str(SOURCE), "--embedding-input-mode", "text", "--", "--interactive"])
    assert seen[-1] == ((SOURCE, ["--interactive"]), {"embedding_input_mode": "text"})


def test_pinned_original_hash_and_adapter_import_boundary():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == rag_client.OFFICIAL_SHA256
    source = Path(rag_client.__file__).read_text()
    assert "import jittor" not in source
    assert "import torch" not in source


def test_text_rejects_unrecognized_dependency_option_without_forwarding(dependencies):
    del dependencies["dependency_class"].model_fields
    argv = sys.argv
    with pytest.raises(RuntimeError, match="lacks public"):
        rag_client.run_langchain(SOURCE, [], embedding_input_mode="text")
    assert "embedding_kwargs" not in dependencies
    assert sys.argv is argv
    assert sys.modules["langchain_openai"].OpenAIEmbeddings is dependencies["dependency_class"]


def test_original_does_not_require_extra_dependency_option(dependencies):
    del dependencies["dependency_class"].model_fields
    with pytest.raises(StopBeforeDatabase):
        rag_client.run_langchain(SOURCE, [])
    assert "check_embedding_ctx_length" not in dependencies["embedding_kwargs"]

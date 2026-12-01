"""Host profile contracts only; no claim of ACL execution."""
import copy
import os
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from jittor_vllm import acl_async, acl_pooling, acl_pooling_engine as pooling, acl_upstream
from test_acl_async import environment


@pytest.fixture
def enabled(monkeypatch):
    for key, value in environment().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(pooling.FLAG, "1")
    monkeypatch.delenv("JITTOR_VLLM_ACL_BASIC_ENGINE", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_TENSORIZER", raising=False)
    monkeypatch.delenv("JITTOR_VLLM_ACL_PRIVATE_GENERATOR", raising=False)


def config():
    return N(model_config=N(runner_type="pooling", convert_type="embed",
        architectures=["Qwen3ForCausalLM"], dtype="bfloat16", quantization=None,
        hf_overrides={}, enforce_eager=True, max_model_len=128,
        is_matryoshka=False, pooler_config=N(seq_pooling_type="LAST", normalize=True)),
        parallel_config=N(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            worker_cls="vllm.v1.worker.gpu_worker.Worker", distributed_executor_backend="uni",
            disable_custom_all_reduce=True),
        quant_config=None, lora_config=None, speculative_config=None, use_v2_model_runner=False,
        scheduler_config=N(async_scheduling=False, max_num_seqs=1, enable_chunked_prefill=False,
            max_num_batched_tokens=128),
        compilation_config=N(mode=0), attention_config=N(backend=N(name="FLASH_ATTN")))


def test_existing_http_requires_explicit_pooling_profile(enabled):
    acl_async.require_environment()
    c = config()
    before = copy.deepcopy(c)
    pooling.require_config(c)
    assert vars(c.model_config) == vars(before.model_config)
    assert c.model_config.is_matryoshka is False
    assert not acl_pooling._selected()  # Genuine upstream Meta path stays in use.


@pytest.mark.parametrize("key,value", [
    ("JITTOR_VLLM_ACL_BASIC_ENGINE", "1"),
    ("JITTOR_VLLM_ACL_TENSORIZER", "1"),
    ("JITTOR_VLLM_ACL_PRIVATE_GENERATOR", "1"),
    ("VLLM_ENABLE_V1_MULTIPROCESSING", "0"),
    ("VLLM_WORKER_MULTIPROC_METHOD", "fork"),
])
def test_foreign_or_mixed_runtime_refused(enabled, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError):
        pooling.require_config(config())


@pytest.mark.parametrize("section,field,value", [
    ("model_config", "runner_type", "generate"),
    ("model_config", "convert_type", "classify"),
    ("model_config", "architectures", ["OPTForCausalLM"]),
    ("model_config", "dtype", "float16"),
    ("model_config", "quantization", "awq"),
    ("model_config", "hf_overrides", {"is_matryoshka": True}),
    ("parallel_config", "tensor_parallel_size", 2),
    ("parallel_config", "data_parallel_size", 2),
    ("parallel_config", "distributed_executor_backend", "mp"),
    ("scheduler_config", "async_scheduling", True),
    ("scheduler_config", "max_num_seqs", 2),
    ("scheduler_config", "enable_chunked_prefill", True),
    ("scheduler_config", "max_num_batched_tokens", 16),
    ("compilation_config", "mode", 3),
])
def test_wrong_model_or_execution_refused_without_mutation(enabled, section, field, value):
    c = config()
    setattr(getattr(c, section), field, value)
    before = copy.deepcopy(c)
    with pytest.raises(RuntimeError):
        pooling.require_config(c)
    assert vars(getattr(c, section)) == vars(getattr(before, section))


def test_lora_and_speculation_refused(enabled):
    for field in ("lora_config", "speculative_config", "quant_config"):
        c = config()
        setattr(c, field, object())
        with pytest.raises(RuntimeError):
            pooling.require_config(c)


def test_original_cli_arguments_are_preserved(tmp_path):
    args = ["serve", str(tmp_path), "--runner", "pooling", "--convert", "embed",
            "--served-model-name", "actual-model", "--dtype", "bfloat16"]
    before = list(args)
    assert pooling.serve_arguments(args) == tmp_path.resolve()
    assert args == before


@pytest.mark.parametrize("tail", [[], ["--runner", "generate", "--convert", "embed"],
    ["--runner", "pooling", "--convert", "classify"],
    ["--runner", "pooling", "--convert", "embed", "--load-format", "dummy"]])
def test_cli_does_not_invent_pooling_or_replace_the_loader(tmp_path, tail):
    with pytest.raises(RuntimeError):
        pooling.serve_arguments(["serve", str(tmp_path)] + tail)


def test_non_acl_profile_has_no_effect(monkeypatch):
    monkeypatch.setenv(pooling.FLAG, "1")
    monkeypatch.setenv("JT_BACKEND", "cuda")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM", "acl")
    c = config()
    assert not pooling.selected()
    assert pooling.apply_defaults(c) is False


def test_original_model_warmup_and_response_are_not_replaced():
    root = Path(__file__).resolve().parents[1]
    source = (root / "jittor_vllm/acl_pooling_engine.py").read_text()
    for forbidden in ("patch_runner", "set_attr(", "manual_seed", "set_rng_state",
                      "def forward", "def _dummy_pooler_run"):
        assert forbidden not in source

def test_pooling_policy_sets_real_worker_extension_without_changing_task(enabled, monkeypatch):
    # Enum carriers are opaque Host metadata. The real identity/source checks
    # and default policy execute; no model or device is simulated as passing.
    from types import ModuleType
    import sys
    comp = ModuleType("vllm.config.compilation")
    comp.CompilationMode = N(NONE=0)
    comp.CUDAGraphMode = N(NONE=N(name="NONE"))
    registry = ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = N(FLASH_ATTN=N(name="FLASH_ATTN"))
    monkeypatch.setitem(sys.modules, comp.__name__, comp)
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    for key in (acl_async.SESSION, acl_async.PARENT, acl_async.PARENT_TICKS):
        monkeypatch.delenv(key, raising=False)
    c = config()
    c.parallel_config.worker_extension_cls = ""
    c.scheduler_config.async_scheduling = True
    c.scheduler_config.enable_chunked_prefill = True
    c.scheduler_config.max_num_seqs = 256
    c.scheduler_config.max_num_batched_tokens = 8192
    original = copy.deepcopy(vars(c.model_config))
    assert pooling.apply_defaults(c)
    pooling.require_config(c)
    assert vars(c.model_config) == original
    from jittor_vllm.worker import EXTENSION
    assert c.parallel_config.worker_extension_cls == EXTENSION


def test_pooling_verifies_actual_original_source():
    from importlib.metadata import distribution
    pooling.verify_sources(distribution("vllm").locate_file(""))


def test_wrong_pooling_source_refused(tmp_path):
    for relative in pooling.SOURCES:
        p = tmp_path / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("unreviewed source")
    with pytest.raises(RuntimeError, match="source changed"):
        pooling.verify_sources(tmp_path)

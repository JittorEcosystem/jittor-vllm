"""Original source-function replay with genuine Native CPU objects; no ACL claim.

The full Engine imports Jittor Core. This bounded Host regression executes the
unchanged upstream function bodies and the actual retirement function against
Native Torch Module/Parameter storage, without substituting any import module.
"""
import ast
from functools import cache
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not all(os.environ.get(k) for k in ("JITTOR_VLLM_TEST_REAL_SITE",
        "JITTOR_VLLM_TEST_REAL_QWEN", "JITTOR_VLLM_TEST_PARENT_POOLING")):
    pytest.skip("Explicit genuine Native CPU/source checkpoint replay environment required",
                allow_module_level=True)
UPSTREAM = Path(os.environ["JITTOR_VLLM_TEST_REAL_SITE"])
MODEL = Path(os.environ["JITTOR_VLLM_TEST_REAL_QWEN"])


def definitions(path, names, namespace):
    tree = ast.parse(path.read_bytes())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in names]
    assert {n.name for n in selected} == set(names)
    # Original source locations remain in traceback; no source text is rewritten.
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), namespace)
    return namespace


@pytest.fixture(scope="module")
def actual():
    import torch
    assert torch.__version__ == "2.10.0+cpu"
    assert "manual-native-npu-20261209/venv" in torch.__file__
    # Genuine installed Transformers config, not a synthetic Torch/vLLM module.
    from transformers import AutoConfig
    hf = AutoConfig.from_pretrained(str(MODEL), local_files_only=True,
                                   trust_remote_code=False)
    ns = dict(Path=Path, json=json, struct=struct, cache=cache,
              logger=logging.getLogger(__name__))
    definitions(UPSTREAM / "vllm/transformers_utils/utils.py",
                ["parse_safetensors_file_metadata"], ns)
    definitions(UPSTREAM / "vllm/transformers_utils/config.py",
                ["_read_safetensors_metadata_in_dir", "get_safetensors_params_metadata",
                 "checkpoint_has_lm_head"], ns)
    model_tree = ast.parse((UPSTREAM / "vllm/config/model.py").read_bytes())
    cls = next(n for n in model_tree.body if isinstance(n, ast.ClassDef)
               and n.name == "ModelConfig")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "maybe_untie_word_embeddings")
    exec(compile(ast.Module(body=[method], type_ignores=[]),
                 str(UPSTREAM / "vllm/config/model.py"), "exec"), ns)
    adapter = ROOT / "jittor_vllm/acl_pooling.py"
    definitions(adapter, ["_check_config", "_retire_hook"], ns)
    ns["nn"] = torch.nn
    definitions(UPSTREAM / "vllm/model_executor/models/utils.py",
                ["StageMissingLayer"], ns)
    return SimpleNamespace(ns=ns, torch=torch, hf=hf)


def config(hf):
    return SimpleNamespace(model_config=SimpleNamespace(
        runner_type="pooling", convert_type="embed",
        architectures=["Qwen3ForCausalLM"], quantization=None,
        word_embeddings_untied_by_checkpoint=False, hf_config=hf,
        model=str(MODEL), revision=None), quant_config=None, lora_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1))


def test_actual_checkpoint_original_metadata_untying_red_to_green(actual):
    from transformers import AutoConfig
    c = config(AutoConfig.from_pretrained(str(MODEL), local_files_only=True))
    assert c.model_config.hf_config.tie_word_embeddings is True
    assert actual.ns["checkpoint_has_lm_head"](str(MODEL)) is True
    actual.ns["maybe_untie_word_embeddings"](c.model_config)
    assert c.model_config.word_embeddings_untied_by_checkpoint is True
    assert c.model_config.hf_config.tie_word_embeddings is False
    old = Path(os.environ["JITTOR_VLLM_TEST_PARENT_POOLING"])
    ns = definitions(old, ["_check_config"], {})
    with pytest.raises(RuntimeError, match="without LoRA/checkpoint retying"):
        ns["_check_config"](c)
    actual.ns["_check_config"](c)


@pytest.mark.parametrize("flag,tie", [(True, True), (True, "missing"), (1, False),
                                     (0, False), (None, False), ("False", False)])
def test_inconsistent_or_non_boolean_tying_rejected(actual, flag, tie):
    import copy
    hf = copy.deepcopy(actual.hf)
    if tie != "missing":
        hf.tie_word_embeddings = tie
    c = config(None if tie == "missing" else hf)
    c.model_config.word_embeddings_untied_by_checkpoint = flag
    with pytest.raises(RuntimeError, match="checkpoint untying"):
        actual.ns["_check_config"](c)


@pytest.mark.parametrize("owner,field,value", [
    ("model_config", "runner_type", "generate"),
    ("model_config", "convert_type", "none"),
    ("model_config", "architectures", ["OtherModel"]),
    ("model_config", "quantization", "awq"),
    ("parallel_config", "tensor_parallel_size", 2),
    ("parallel_config", "pipeline_parallel_size", 2),
    (None, "quant_config", object()), (None, "lora_config", object())])
def test_other_original_exclusions_preserved(actual, owner, field, value):
    c = config(actual.hf)
    setattr(getattr(c, owner) if owner else c, field, value)
    with pytest.raises(RuntimeError, match="requires unquantized single-rank"):
        actual.ns["_check_config"](c)


@pytest.mark.parametrize("shared", [False, True])
def test_native_cpu_retirement_keeps_input_storage_and_hides_output_head(actual, shared):
    torch, ns = actual.torch, actual.ns

    class Method:
        pass

    class Embedding(torch.nn.Embedding):
        def __init__(self):
            super().__init__(8, 4, dtype=torch.bfloat16)
            self.quant_method = Method()

    class Head(Embedding):
        def __init__(self):
            super().__init__()
            self.weight.requires_grad_(False)
            self.bias = self.quant_config = None
            self.num_embeddings_per_partition, self.embedding_dim = 8, 4

    parent, embed, head = torch.nn.Module(), Embedding(), Head()
    if shared:
        embed.weight.requires_grad_(False)
        head.weight = embed.weight
    parent.embed_tokens = embed
    before = embed.weight.detach().clone()
    pointer, parameter = embed.weight.data_ptr(), embed.weight
    stage = ns["StageMissingLayer"]
    hook = ns["_retire_hook"](parent, lambda child: stage("output", child),
                               stage, Head, Method, torch.nn.Identity)
    parent.lm_head = hook(parent, "lm_head", head)
    assert head.weight is None
    assert embed.weight is parameter and embed.weight.data_ptr() == pointer
    assert torch.equal(embed.weight, before)
    assert [name for name, _ in parent.named_parameters()] == ["embed_tokens.weight"]
    assert vars(parent.lm_head)["module"] is head
    assert parent.lm_head.num_embeddings_per_partition == 8
    with pytest.raises(RuntimeError, match="should not be called"):
        parent.lm_head()
    # Replay the pinned original post-load reconciliation. The retired head is
    # not in named_modules, so there is nothing to compare or re-tie.
    ns.update(torch=torch, nn=torch.nn, VocabParallelEmbedding=Embedding,
              ParallelLMHead=Head, UnquantizedEmbeddingMethod=Method)
    definitions(UPSTREAM / "vllm/model_executor/model_loader/weight_tying.py",
                ["_get_untied_lm_head", "maybe_retie_word_embeddings"], ns)
    assert ns["_get_untied_lm_head"](parent) is None
    ns["maybe_retie_word_embeddings"](
        parent, SimpleNamespace(word_embeddings_untied_by_checkpoint=True))
    assert embed.weight is parameter and torch.equal(embed.weight, before)
    # The original loader must skip StageMissingLayer before accessing any
    # checkpoint iterator or attempting a write into the retired head.
    tree = ast.parse((UPSTREAM / "vllm/model_executor/models/utils.py").read_bytes())
    loader = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                  and n.name == "AutoWeightsLoader")
    method = next(n for n in loader.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_load_module")
    ns["PPMissingLayer"] = torch.nn.Identity
    exec(compile(ast.Module(body=[method], type_ignores=[]),
                 str(UPSTREAM / "vllm/model_executor/models/utils.py"), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), ns)
    class ForbiddenWeights:
        def __iter__(self):
            raise AssertionError("Retired output checkpoint must not be read")
    assert list(ns["_load_module"](object(), "lm_head.", parent.lm_head,
                                    ForbiddenWeights())) == []


def test_all_pinned_original_source_files_are_genuine(actual):
    ns = {}
    source = ROOT / "jittor_vllm/acl_pooling.py"
    for node in ast.parse(source.read_bytes()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                t.id in ("TARGET_MODULE", "SOURCE_SHA256", "SOURCES") for t in node.targets):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
    for name, digest in ns["SOURCES"].items():
        path = UPSTREAM / (name.replace(".", "/") + ".py")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_real_source_reader_rejects_wrong_digest():
    import inspect
    ns = dict(inspect=inspect, Path=Path, hashlib=hashlib)
    definitions(ROOT / "jittor_vllm/acl_pooling.py", ["_source"], ns)
    raw = Path(json.__file__).read_bytes()
    assert ns["_source"](json, hashlib.sha256(raw).hexdigest())[0] == raw
    with pytest.raises(RuntimeError, match="source changed"):
        ns["_source"](json, "0" * 64)

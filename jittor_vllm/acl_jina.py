"""Source-bound Jina V3 encoder attention; no model or Matryoshka substitution."""
from functools import wraps
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys
from .version_contract import acl_variant_selected, cpu_variant_selected, supported_version_pair

FLAG = "JITTOR_VLLM_ACL_JINA_V3"
MODEL_ID = "jinaai/jina-embeddings-v3"
MODEL_REVISION = "ab036b023d30b4d1138c4c3bfa9f0c445ab455d6"
CODE_REVISION = "bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3"
CONFIG_SHA256 = "556941599709401b3dc94acf775526f1c4670abe5e123cb53cca8eb5250b0cb5"
CONFIG_CLASS_SHA256 = "c9f89c2fca97b2495c2cc0f348c6b4133b0d164760291ac4549a0eeb7b650e4d"
WEIGHT_SHA256 = "17ca06efd886a065d0081912b04c9e27ef5086a9dd09659cce32aa9c84587f23"
EXAMPLE_SHA256 = "a29be46a53c6a3999b75bb930b53bc277c1b25740e587201b2bf176a1de841a9"
JINA_EXAMPLE_SHA256 = "f05c5a46965dad30d73558e19f539434e20588087673f3e6eb7801383e7e0f6b"
EXAMPLE_SOURCES = {
    "embed_matryoshka_fy_offline.py": "a29be46a53c6a3999b75bb930b53bc277c1b25740e587201b2bf176a1de841a9",
    "embed_jina_embeddings_v3_offline.py": "f05c5a46965dad30d73558e19f539434e20588087673f3e6eb7801383e7e0f6b",
}
TARGET = "vllm.model_executor.layers.attention.encoder_only_attention"
SOURCES = {'vllm/model_executor/layers/utils.py': 'bc4f5701aad407bdd5a7f02872dfb1e14b75d247199619e218482555451502fe', 'vllm/model_executor/layers/attention/encoder_only_attention.py': '5da31520a03c08633b039ab810cf3bf31fa53d8d471b3f2c67aa0643ce16bb09', 'vllm/model_executor/layers/attention/attention.py': '64a1b218f04a7178d9d41c12fc6ae08f6cff648031bf118216019a48d15572c7', 'vllm/model_executor/models/roberta.py': '7c8031e79bbdf9c05a6b093df35010fd4306ce45e7cc6e432961e6110fa4f880', 'vllm/model_executor/models/bert.py': 'f2ac9bb84e443a977fced95752d3048a675f4accde69d124ec291afa0a3734d4', 'vllm/model_executor/models/bert_with_rope.py': '59349581cd9d424a77361d90b7bca4545f53af003ab840de561fc33d572e2eb7', 'vllm/model_executor/layers/pooler/seqwise/heads.py': '6c9f51997f6bb7d6fb94cf2f159f5710a80a2e5d7ea1e1dee9eb100220188cb4'}
ASSET_CONFIGS = {'config.json': '556941599709401b3dc94acf775526f1c4670abe5e123cb53cca8eb5250b0cb5', 'modules.json': '5195606c12cbe65635173069d503c1eeb503b6358d6453936f66ca0e38390c29', '1_Pooling/config.json': '2dcd38f327d6becc231516951049ddc841d0e0dee9bb4ec5514fb413341b6401', 'config_sentence_transformers.json': '151f37c3e01b7ec0a97f5301ff559496c6a178b7ffb2a2bbb13348a3344072c6'}
TOKENIZER_FILES = {"tokenizer.json": ("sha256", "f59925fcb90c92b894cb93e51bb9b4a6105c5c249fe54ce1c704420ac39b81af"), "tokenizer_config.json": ("git_blob", "8cc4b5371966caaa004a24ee183bc6dbda9dbd4d"), "special_tokens_map.json": ("git_blob", "b1879d702821e753ffe4245048eee415d54a9385")}
_MARKER = "_jittor_jina_encoder_attention"


def selected(environment=None):
    env = os.environ if environment is None else environment
    return env.get(FLAG) == "1" and env.get("JT_BACKEND") in ("cpu", "acl") and env.get("JITTOR_VLLM_PLATFORM") == env.get("JT_BACKEND")


def production_selected(environment=None):
    env = os.environ if environment is None else environment
    return selected(env) and env.get("JT_BACKEND") == "acl" and env.get("JITTOR_VLLM_ACL_POOLING_ENGINE") == "1"


def verify_sources():
    root = Path(metadata.distribution("vllm").locate_file("")).resolve(strict=True)
    for relative, expected in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Jina encoder source changed: " + relative)


def frontend(*values):
    if not selected():
        raise RuntimeError("Jina encoder requires explicit CPU or ACL profile")
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    vllm = sys.modules.get("vllm")
    if (namespace_owner(torch) is not jt or vllm is None
            or not supported_version_pair(metadata.version("vllm"), vllm.__version__,
                acl_mode=acl_variant_selected(), cpu_mode=cpu_variant_selected())
            or not jt.compiler.core_build_is_current()
            or jt.compiler.build_config.backend != os.environ["JT_BACKEND"]):
        raise RuntimeError("Jina frontend/Core/version ownership changed")
    if any(type(x) is not torch.Tensor or not isinstance(x, jt.Var) for x in values):
        raise TypeError("Jina attention requires actual active-frontend Tensors")
    if len({str(x.device) for x in values}) > 1:
        raise ValueError("Jina attention operands occupy different devices")
    if acl_variant_selected():
        from .acl_platform import _require_acl, tensor_identity
        _require_acl()
        for x in values: tensor_identity(x)
    elif any(str(x.device) != "cpu" for x in values):
        raise RuntimeError("CPU encoder component refuses non-CPU storage")
    return jt, torch


def encoder_attention(query, key, value, cumulative, scale):
    """Packed bidirectional self-attention with real backend math, no KV cache."""
    _, torch = frontend(query, key, value, cumulative)
    if (query.ndim != 3 or key.shape != query.shape or value.shape != query.shape
            or query.dtype != key.dtype or query.dtype != value.dtype
            or query.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or cumulative.ndim != 1 or cumulative.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Jina Q/K/V shape, dtype or sequence metadata changed")
    starts = cumulative.cpu().tolist()
    if (len(starts) < 2 or starts[0] != 0 or starts[-1] != query.shape[0]
            or any(a >= b for a,b in zip(starts, starts[1:]))):
        raise ValueError("Jina cumulative sequence boundaries are invalid")
    if not isinstance(scale, (float, int)) or not 0 < float(scale) < float("inf"):
        raise ValueError("Jina attention scale must be finite and positive")
    from .flash_attn import flash_attn_varlen_func
    return flash_attn_varlen_func(query, key, value, cumulative, cumulative,
        softmax_scale=float(scale), causal=False)


def patch_encoder(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    frontend()
    verify_sources()
    if module.__name__ != TARGET or sys.modules.get(TARGET) is not module:
        raise RuntimeError("Jina encoder module owner changed")
    owner = sys.modules.get(module.Attention.__module__)
    original = module.EncoderOnlyAttention.forward
    path = Path(inspect.getfile(owner)).resolve(strict=True)
    if original is not module.Attention.forward:
        raise RuntimeError("Jina inherited attention callable changed")
    # Attention.forward is a class method, not a top-level function. Validate
    # its real code against the exact pinned original class before installing.
    from types import CodeType
    top = compile(path.read_bytes(), str(path), "exec", dont_inherit=True, optimize=sys.flags.optimize)
    cls = next(x for x in top.co_consts if isinstance(x, CodeType) and x.co_name == "Attention")
    expected = next(x for x in cls.co_consts if isinstance(x, CodeType) and x.co_name == "forward")
    if original.__code__ != expected or original.__globals__ is not vars(owner):
        raise RuntimeError("Jina inherited attention code/source changed")

    @wraps(original)
    def forward(self, query, key, value, output_shape=None, output_dtype=None):
        if not selected():
            return original(self, query, key, value, output_shape, output_dtype)
        _, torch = frontend(query, key, value)
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backend import AttentionType
        if (self.impl.attn_type != AttentionType.ENCODER_ONLY or self.query_quant is not None
                or self.kv_cache_dtype != "auto" or self.num_heads != self.num_kv_heads
                or self.head_size != self.head_size_v):
            raise RuntimeError("Jina attention does not admit quantized/cross/GQA/cache variants")
        shape = (query.shape[0], self.num_heads * self.head_size)
        if output_shape is not None and tuple(output_shape) != shape:
            raise ValueError("Jina attention output shape changed")
        if output_dtype is not None and output_dtype != query.dtype:
            raise ValueError("Jina attention output dtype changed")
        context = get_forward_context()
        if context.no_compile_layers.get(self.layer_name) is not self:
            raise RuntimeError("Jina attention layer is not owned by this forward context")
        meta = context.attn_metadata
        if isinstance(meta, dict):meta = meta[self.layer_name]
        elif isinstance(meta, list):
            raise RuntimeError("Jina encoder does not admit speculative/microbatch contexts")
        if meta is None:
            # Exact original profiling contract: no sequence metadata exists.
            # Formal model/pooler warmup still runs in the original Engine.
            return torch.zeros(shape, dtype=query.dtype, device=query.device)
        if meta.causal is not False:
            raise RuntimeError("Jina encoder metadata must be genuinely bidirectional")
        tokens = meta.num_actual_tokens
        if type(tokens) is not int or not 0 < tokens <= query.shape[0]:
            raise ValueError("Jina encoder actual token count is invalid")
        attended = encoder_attention(query[:tokens].view(tokens,self.num_heads,self.head_size),
            key[:tokens].view(tokens,self.num_heads,self.head_size),
            value[:tokens].view(tokens,self.num_heads,self.head_size),meta.query_start_loc,self.impl.scale)
        if tokens == query.shape[0]:return attended.reshape(shape)
        output = torch.zeros(shape,dtype=query.dtype,device=query.device)
        output[:tokens] = attended.reshape(tokens,shape[1])
        return output

    from jittor.compat.transaction import set_attr
    set_attr(module.EncoderOnlyAttention, "forward", forward)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET: patch_encoder}


def cached_model_root(model):
    """Resolve the original public model ID using only its exact local cache."""
    if str(model) == MODEL_ID:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                      local_files_only=True)).resolve(strict=True)
    return Path(model).expanduser().resolve(strict=True)


def require_source_arguments(args):
    import argparse
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--revision")
    parser.add_argument("--code-revision")
    known, _ = parser.parse_known_args(args)
    if known.revision != MODEL_REVISION or known.code_revision != CODE_REVISION:
        raise ValueError("Pin original Jina model and configuration code revisions via public arguments")


def inspect_assets(root, *, require_weights=False):
    """Authenticate the original Jina config; never infer MRL from a label."""
    import json
    root = Path(root).resolve(strict=True)
    config_path = (root / "config.json").resolve(strict=True)
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise RuntimeError("Jina V3 config does not match its fixed original revision")
    for relative,expected in ASSET_CONFIGS.items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Jina original asset configuration changed: " + relative)
    config = json.loads(config_path.read_text())
    if (config["architectures"] != ["XLMRobertaModel"]
            or config["matryoshka_dimensions"] != [32,64,128,256,512,768,1024]
            or config["position_embedding_type"] != "rotary"
            or config["rotary_emb_base"] != 20000.):
        raise RuntimeError("Jina original architecture/Matryoshka/RoPE contract changed")
    weight = root / "model.safetensors"
    result = {"path":str(root),"revision":MODEL_REVISION,"config_sha256":CONFIG_SHA256,
              "weights_present":weight.is_file(),"weights_sha256":None}
    if require_weights:
        digest = hashlib.sha256()
        with weight.open("rb") as source:
            for part in iter(lambda:source.read(4*1024*1024), b""):digest.update(part)
        if digest.hexdigest() != WEIGHT_SHA256:
            raise RuntimeError("Jina V3 original safetensors identity changed")
        result["weights_sha256"] = digest.hexdigest()
        for relative,(algorithm,expected) in TOKENIZER_FILES.items():
            payload=(root/relative).read_bytes()
            actual=(hashlib.sha256(payload).hexdigest() if algorithm=="sha256" else
                    hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest())
            if actual!=expected:raise RuntimeError("Jina original tokenizer changed: "+relative)
        from huggingface_hub import hf_hub_download
        original_code=Path(hf_hub_download("jinaai/xlm-roberta-flash-implementation",
            "configuration_xlm_roberta.py",revision=CODE_REVISION,local_files_only=True))
        if hashlib.sha256(original_code.read_bytes()).hexdigest()!=CONFIG_CLASS_SHA256:
            raise RuntimeError("Jina original configuration code cache changed")
        result["tokenizer_verified"]=True
        result["configuration_code_verified"]=True
    return result


def verify_configuration_class(config):
    """Authenticate the original class even after remote-code by-value spawn.

    vLLM cloudpickles transformers_modules classes by value. The receiving
    process need not have their module in sys.modules, so inspect.getfile on
    the class is invalid there. Its own Python initializer retains the real
    source filename; bind that file's fixed hash to the live initializer code.
    """
    from types import CodeType, FunctionType
    cls = type(config)
    module = ("transformers_modules.jinaai."
              "xlm_hyphen_roberta_hyphen_flash_hyphen_implementation."
              + CODE_REVISION + ".configuration_xlm_roberta")
    initializer = vars(cls).get("__init__")
    if (cls.__module__ != module or cls.__name__ != "XLMRobertaFlashConfig"
            or cls.__qualname__ != "XLMRobertaFlashConfig"
            or type(initializer) is not FunctionType
            or initializer.__module__ != module
            or initializer.__qualname__ != "XLMRobertaFlashConfig.__init__"):
        raise RuntimeError("Jina original configuration class identity changed")
    source = Path(inspect.getfile(initializer)).resolve(strict=True)
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != CONFIG_CLASS_SHA256:
        raise RuntimeError("Jina original configuration class source changed")
    top = compile(payload, str(source), "exec", dont_inherit=True,
                  optimize=sys.flags.optimize)
    original = next(x for x in top.co_consts
                    if isinstance(x, CodeType) and x.co_name == "XLMRobertaFlashConfig")
    expected = next(x for x in original.co_consts
                    if isinstance(x, CodeType) and x.co_name == "__init__")
    if initializer.__code__ != expected:
        raise RuntimeError("Jina original configuration initializer code/source changed")


def require_model(config):
    """Admit the source-qualified real encoder, not arbitrary XLM-R models."""
    if not production_selected():
        raise RuntimeError("Select the explicit ACL Jina V3 pooling profile")
    from . import acl_async
    if acl_async.selected():
        acl_async.require_environment()
    else:
        from .acl_greedy import require_environment
        require_environment()
    model, parallel = config.model_config, config.parallel_config
    if (model.runner_type != "pooling" or model.convert_type != "none"
            or list(model.architectures) != ["XLMRobertaModel"]
            or str(model.dtype) not in ("bfloat16","torch.bfloat16")
            or model.quantization is not None or config.quant_config is not None
            or config.lora_config is not None or config.speculative_config is not None
            or model.hf_overrides or config.use_v2_model_runner is not False
            or (parallel.tensor_parallel_size,parallel.pipeline_parallel_size,
                parallel.data_parallel_size) != (1,1,1)
            or model.revision != MODEL_REVISION or model.code_revision != CODE_REVISION):
        raise RuntimeError("ACL Jina requires the pinned original BF16 unquantized single-rank encoder")
    inspect_assets(model.model)
    verify_configuration_class(model.hf_config)
    if (model.pooler_config.seq_pooling_type != "MEAN" or model.pooler_config.use_activation is not True
            or not model.is_matryoshka or list(model.matryoshka_dimensions) != [32,64,128,256,512,768,1024]):
        raise RuntimeError("Jina must retain original MEAN pooling, MRL dimensions and normalization")
    verify_sources()
    inspect_assets(model.model, require_weights=True)


def patch_cpu_linear(module):
    """Compatibility entry for the shared, genuine CPU dense provider."""
    if not selected() or not cpu_variant_selected():
        return False
    from .cpu_linear import patch
    return patch(module)


def example_arguments(argv):
    import argparse
    if not production_selected() or len(argv)<2 or argv[0]!="example":
        raise ValueError("Use an original Jina or Matryoshka offline example under the explicit Jina profile")
    source=Path(argv[1]).resolve(strict=True)
    expected=EXAMPLE_SOURCES.get(source.name)
    if expected is None or hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
        raise RuntimeError("Original Jina/Matryoshka offline example identity changed")
    args=list(argv[2:])
    if args[:1]==["--"]:args.pop(0)
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--model",default="jinaai/jina-embeddings-v3")
    parser.add_argument("--revision");parser.add_argument("--code-revision")
    known,_=parser.parse_known_args(args)
    if known.revision!=MODEL_REVISION or known.code_revision!=CODE_REVISION:
        raise ValueError("Pin original Jina model and configuration code revisions via public arguments")
    root=cached_model_root(known.model)
    inspect_assets(root,require_weights=True)
    return source,args,root

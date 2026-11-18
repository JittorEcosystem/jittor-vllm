"""Configuration/source refusals only. No fake Generator or Tensor execution."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from jittor_vllm import acl_greedy as greedy


def environment():
    return {greedy.FLAG:"1", "JT_BACKEND":"acl", "JITTOR_VLLM_PLATFORM":"acl",
            "VLLM_USE_V2_MODEL_RUNNER":"0", "VLLM_ENABLE_V1_MULTIPROCESSING":"0"}


def config():
    return NS(model_config=NS(logprobs_mode="processed_logits", enforce_eager=True,
                              dtype="bfloat16", quantization=None, use_fp64_gumbel=False,
                              architectures=["Qwen3ForCausalLM"]),
              parallel_config=NS(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=1,
                                 worker_cls="vllm.v1.worker.gpu_worker.Worker",
                                 distributed_executor_backend="uni",disable_custom_all_reduce=True),
              scheduler_config=NS(async_scheduling=False,max_num_seqs=1,enable_chunked_prefill=False),
              compilation_config=NS(mode=0),attention_config=NS(backend=NS(name="FLASH_ATTN")),
              use_v2_model_runner=False,speculative_config=None)


def test_legal_configuration_preserves_original_warmup():
    c=config()
    greedy.require_config(c,environment())
    assert c.model_config.enforce_eager and c.model_config.logprobs_mode=="processed_logits"
    kwargs=greedy.engine_kwargs("/local/model")
    assert kwargs['logprobs_mode']=="processed_logits" and kwargs['seed']==0
    assert kwargs['max_num_seqs']==1 and kwargs['distributed_executor_backend']=="uni"
    assert kwargs['attention_config']=={"backend":"FLASH_ATTN"}


@pytest.mark.parametrize("section,field,value",[
    ("model_config","logprobs_mode","raw_logprobs"),
    ("model_config","enforce_eager",False),
    ("model_config","use_fp64_gumbel",True),
    ("model_config","quantization","awq"),
    ("model_config","architectures",["OtherModel"]),
    ("parallel_config","tensor_parallel_size",2),
    ("parallel_config","worker_cls","auto"),
    ("parallel_config","distributed_executor_backend","mp"),
    ("scheduler_config","async_scheduling",True),
    ("scheduler_config","max_num_seqs",2),
    ("scheduler_config","enable_chunked_prefill",True),
    ("compilation_config","mode",3),
    ("attention_config","backend",NS(name="TRITON_ATTN")),
])
def test_unsupported_configuration_rejected(section,field,value):
    c=config();setattr(getattr(c,section),field,value)
    with pytest.raises(RuntimeError):greedy.require_config(c,environment())


def test_v2_and_speculative_rejected():
    for name,value in [('use_v2_model_runner',True),('speculative_config',object())]:
        c=config();setattr(c,name,value)
        with pytest.raises(RuntimeError):greedy.require_config(c,environment())


def test_explicit_mode_and_cpu_cuda_refusals():
    for key in environment():
        e=environment();e.pop(key)
        with pytest.raises(RuntimeError):greedy.require_environment(e)
    e=environment();e['JT_BACKEND']='cuda'
    with pytest.raises(RuntimeError):greedy.require_environment(e)
    e=environment();e['JITTOR_VLLM_SERVE']='1'
    with pytest.raises(RuntimeError):greedy.require_environment(e)


def test_only_unseeded_greedy_request():
    p=NS(temperature=0.0,seed=None,n=1,logprobs=None,prompt_logprobs=None)
    greedy.require_request(p)
    for name,value in [('temperature',0.8),('seed',0),('n',2),('logprobs',1),('prompt_logprobs',1)]:
        changed=NS(**vars(p));setattr(changed,name,value)
        with pytest.raises(RuntimeError):greedy.require_request(changed)


def test_wrong_original_source_rejected(tmp_path):
    path=tmp_path/next(iter(greedy.SOURCES));path.parent.mkdir(parents=True)
    path.write_text('raise AssertionError("not reviewed source")')
    with pytest.raises(RuntimeError,match="source changed"):greedy.verify_sources(tmp_path)


def test_gate_is_opt_in_and_no_cuda_or_warmup_patch():
    root=Path(__file__).resolve().parents[1]
    tree=ast.parse((root/'jittor_vllm/_acl_platform.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AclPlatform')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='check_and_update_config')
    assert len([n for n in ast.walk(method) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                and n.func.id=='reject_model_benchmark'])==1
    assert not any(isinstance(n,(ast.Assign,ast.AugAssign)) for n in ast.walk(method))
    assert not any(isinstance(n,ast.Name) and n.id in ('Generator','_dummy_sampler_run') for n in ast.walk(method))


def test_entry_refuses_missing_configuration_before_Core(monkeypatch):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('greedy_entry',root/'tools/run_acl_greedy_engine.py')
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    monkeypatch.delenv(greedy.FLAG,raising=False)
    with pytest.raises(RuntimeError,match='explicit'):
        entry.execute('/not-opened-before-admission')


def test_acl_entry_reuses_original_guarded_import_loader(tmp_path, monkeypatch):
    from jittor_vllm import optional_imports
    for key, value in environment().items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv(optional_imports.OPT_IN, raising=False)
    source = tmp_path / 'flashinfer_autotune_cache.py'
    source.write_text('# Source is validated by the existing loader before execution\n')
    spec = optional_imports.find_spec(optional_imports.TARGET_MODULE, [str(tmp_path)])
    assert isinstance(spec.loader, optional_imports._LazyCompilationImport)
    assert spec.origin == str(source)
    monkeypatch.setenv('JT_BACKEND', 'cuda')
    assert optional_imports.find_spec(optional_imports.TARGET_MODULE, [str(tmp_path)]) is None
    monkeypatch.setenv('JT_BACKEND', 'acl')
    monkeypatch.delenv(greedy.FLAG)
    assert optional_imports.find_spec(optional_imports.TARGET_MODULE, [str(tmp_path)]) is None

"""CPU scope/control contracts; no native Tensor, RNG algorithm or Engine PASS."""
import ast
import copy
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace as N, FunctionType, CodeType

import pytest

from jittor_vllm import acl_basic as basic


@pytest.fixture
def enabled(monkeypatch):
    for k, v in {basic.FLAG: '1', 'JITTOR_VLLM_ACL_GREEDY_ENGINE': '1',
                 'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
                 'VLLM_USE_V2_MODEL_RUNNER': '0', 'VLLM_ENABLE_V1_MULTIPROCESSING': '0'}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv('JITTOR_VLLM_SERVE', raising=False)


def config():
    return N(model_config=N(model='facebook/opt-125m', revision=None, model_weights='',
                           hf_config_path=None, hf_overrides={}, architectures=['OPTForCausalLM'],
                           logprobs_mode='raw_logprobs', quantization=None, dtype='bfloat16',
                           use_fp64_gumbel=False, enforce_eager=False, max_model_len=2048),
             parallel_config=N(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                               worker_cls='auto', distributed_executor_backend=None, disable_custom_all_reduce=False),
             scheduler_config=N(async_scheduling=True, max_num_seqs=256, enable_chunked_prefill=True,
                                max_num_batched_tokens=8192),
             compilation_config=N(mode=None, cudagraph_mode=None), attention_config=N(backend=None),
             use_v2_model_runner=False, speculative_config=None)


@pytest.fixture
def policy(enabled, monkeypatch):
    # Explicit config enum transport doubles, not imported vLLM/Core execution.
    compilation = ModuleType('vllm.config.compilation')
    compilation.CompilationMode = N(NONE=0)
    compilation.CUDAGraphMode = N(NONE=N(name='NONE'))
    registry = ModuleType('vllm.v1.attention.backends.registry')
    registry.AttentionBackendEnum = N(FLASH_ATTN=N(name='FLASH_ATTN'))
    monkeypatch.setitem(sys.modules, compilation.__name__, compilation)
    monkeypatch.setitem(sys.modules, registry.__name__, registry)


def test_original_opt_profile_preserves_semantic_fields(policy):
    c = config()
    original = copy.deepcopy(vars(c.model_config))
    assert basic.apply_defaults(c)
    basic.require_config(c)
    assert {k: v for k, v in vars(c.model_config).items() if k != 'enforce_eager'} == {
        k: v for k, v in original.items() if k != 'enforce_eager'}
    assert c.scheduler_config.max_num_seqs == 1
    assert c.scheduler_config.max_num_batched_tokens == 2048
    assert c.model_config.logprobs_mode == 'raw_logprobs'


@pytest.mark.parametrize('field,value', [('model', '/a/local/model'), ('architectures', ['Qwen3ForCausalLM']),
    ('logprobs_mode', 'processed_logits'), ('dtype', 'float16'), ('quantization', 'awq'), ('use_fp64_gumbel', True)])
def test_wrong_model_contract_refused_before_policy_changes(policy, field, value):
    c = config()
    setattr(c.model_config, field, value)
    before = copy.deepcopy(vars(c.model_config))
    with pytest.raises(RuntimeError):
        basic.apply_defaults(c)
    assert vars(c.model_config) == before and c.scheduler_config.max_num_seqs == 256


def test_wrong_parallel_and_v2_refused(policy):
    c = config(); c.parallel_config.tensor_parallel_size = 2
    with pytest.raises(RuntimeError): basic.apply_defaults(c)
    c = config(); basic.apply_defaults(c); c.use_v2_model_runner = True
    with pytest.raises(RuntimeError): basic.require_config(c)


@pytest.mark.parametrize('key', [basic.FLAG, 'JT_BACKEND', 'JITTOR_VLLM_PLATFORM'])
def test_non_target_policy_no_change(enabled, monkeypatch, key):
    monkeypatch.setenv(key, 'cuda' if key != basic.FLAG else '0')
    c = config()
    assert not basic.apply_defaults(c)
    assert not basic.patch_runner(object())
    assert not c.model_config.enforce_eager


@pytest.fixture
def scoped(enabled, monkeypatch):
    import torch
    # Execute the actual pinned compat fork_rng class body; its providers below
    # use Python's real CPU RNG for state-transition tests, not NPU substitutes.
    from _support.paths import compat_source
    source = (compat_source() / 'torch/installers/core.py').read_bytes()
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ('fork_rng', '_ForkRng')]
    assert len(nodes) == 2
    cpu, device = random.Random(23), random.Random(71)
    events = []
    provider = N(is_available=lambda: True, get_rng_state=lambda d: device.getstate(),
                 set_rng_state=lambda state, d: device.setstate(state), manual_seed=device.seed,
                 synchronize=lambda d: events.append('drain'))
    ns = dict(get_rng_state=cpu.getstate, set_rng_state=cpu.setstate,
              _misc_context=lambda: N(jittor_module=N(cuda=provider)))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'pinned-compat-fork-rng', 'exec'), ns)
    monkeypatch.setattr(torch, 'random', N(fork_rng=ns['fork_rng']), raising=False)
    monkeypatch.setattr(torch, 'cuda', provider, raising=False)
    platform = ModuleType('jittor_vllm.acl_platform')
    platform.tensor_identity = lambda tensor: {'user_device': 0, 'physical_device': 3}
    monkeypatch.setitem(sys.modules, platform.__name__, platform)
    return N(torch=torch, cpu=cpu, device=device, events=events, logits=N(shape=(1, 50272)),
             metadata=N(generators={}, all_greedy=False))


def test_real_fork_body_restores_and_replays_scoped_draw(scoped):
    state = scoped.device.getstate(), scoped.cpu.getstate()
    draws = []
    def sampler(**kw):
        assert kw['sampling_metadata'] is scoped.metadata
        draws.append([scoped.device.random() for _ in range(8)])
        scoped.cpu.random()
        return object()
    basic.isolated_sampler_warmup(sampler, scoped.logits, scoped.metadata)
    assert (scoped.device.getstate(), scoped.cpu.getstate()) == state
    assert scoped.events == ['drain', 'drain']
    basic.isolated_sampler_warmup(sampler, scoped.logits, scoped.metadata)
    assert draws[0] == draws[1]
    assert (scoped.device.getstate(), scoped.cpu.getstate()) == state
    assert scoped.events == ['drain', 'drain', 'drain', 'drain']


def test_exception_restores_and_is_not_swallowed(scoped):
    state = scoped.device.getstate(), scoped.cpu.getstate()
    def fail(**kw):
        scoped.device.random(); scoped.cpu.random()
        raise RuntimeError('actual sampler failure')
    with pytest.raises(RuntimeError, match='actual sampler failure'):
        basic.isolated_sampler_warmup(fail, scoped.logits, scoped.metadata)
    assert (scoped.device.getstate(), scoped.cpu.getstate()) == state
    assert scoped.events == ['drain', 'drain']


def test_multirow_or_seeded_metadata_never_draws(scoped):
    def fail(**kw): raise AssertionError('Must refuse before sampler')
    for logits, metadata in [(N(shape=(2, 50272)), scoped.metadata),
                             (scoped.logits, N(generators={0: object()}, all_greedy=False)),
                             (scoped.logits, N(generators={}, all_greedy=True))]:
        with pytest.raises(RuntimeError): basic.isolated_sampler_warmup(fail, logits, metadata)


def runner_source():
    value = os.environ.get('JITTOR_VLLM_TEST_RUNNER_SOURCE')
    if not value: pytest.skip('Set explicit pinned Runner source for full-source replay')
    source = Path(value).read_bytes()
    assert hashlib.sha256(source).hexdigest() == basic.RUNNER_SHA256
    return source


def test_full_original_warmup_two_calls_and_minimal_AST_change(scoped, monkeypatch):
    source = runner_source()
    transformed = basic.transformed_warmup(source)
    original = ast.parse(source)
    cls = next(n for n in original.body if isinstance(n, ast.ClassDef) and n.name == 'GPUModelRunner')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_dummy_sampler_run')
    restored = copy.deepcopy(transformed.body[0])
    a = next(n for n in ast.walk(restored) if isinstance(n, ast.If) and n.lineno == 6359)
    b = next(n for n in ast.walk(fn) if isinstance(n, ast.If) and n.lineno == 6359)
    a.body = copy.deepcopy(b.body)
    assert ast.dump(restored) == ast.dump(fn)
    calls = []
    def sampler(**kw):
        calls.append(kw['sampling_metadata'].generators)
        scoped.device.random()
        return 'first sampler result'
    sampler.logprobs_mode = 'raw_logprobs'
    tensor = N(shape=(1, 50272), size=lambda i: (1, 50272)[i])
    monkeypatch.setattr(scoped.torch, 'Tensor', object)
    monkeypatch.setattr(scoped.torch, 'inference_mode', lambda: lambda f: f, raising=False)
    monkeypatch.setattr(scoped.torch, 'rand_like', lambda hidden: hidden, raising=False)
    monkeypatch.setattr(scoped.torch, 'full', lambda *a, **kw: object(), raising=False)
    # Sentinels are control-only; sampling math is not performed in this replay.
    env = dict(torch=scoped.torch, SamplingMetadata=lambda **kw: N(**kw),
               LogitsProcessors=lambda: object(), PROCESSED_LOGPROBS_MODES={'processed_logits','processed_logprobs'},
               _jittor_acl_basic_warmup=basic.isolated_sampler_warmup)
    exec(compile(transformed, 'pinned-runner-method', 'exec'), env)
    runner = N(vllm_config=N(model_config=N(multimodal_config=None)),
               model=N(compute_logits=lambda hidden: tensor), sampler=sampler,
               device='cuda:0', speculative_config=None)
    before = scoped.device.getstate()
    reference = random.Random(); reference.setstate(before); reference.random()
    assert env['_dummy_sampler_run'](runner, tensor) == 'first sampler result'
    assert calls == [{}, {}]
    # Only the first/default sampler's draw remains in the caller's stream.
    assert scoped.device.getstate() == reference.getstate()
    assert b.body[0].value.keywords[1].value.func.id == 'replace'


def test_wrong_source_refused():
    with pytest.raises(RuntimeError, match='source changed'):
        basic.transformed_warmup(b'class GPUModelRunner: pass')


def test_transaction_installs_and_restores_actual_source_method(policy, scoped, monkeypatch, tmp_path):
    from jittor.compat.transaction import runtime_hook
    source = runner_source()
    module = ModuleType('vllm.v1.worker.gpu_model_runner')
    path = tmp_path / 'gpu_model_runner.py'; path.write_bytes(source)
    module.__file__ = str(path)
    monkeypatch.setattr(scoped.torch, 'inference_mode', lambda: lambda f: f, raising=False)
    module.torch = scoped.torch
    compiled = compile(source, str(path), 'exec', dont_inherit=True)
    cls_code = next(n for n in compiled.co_consts if isinstance(n, CodeType) and n.co_name == 'GPUModelRunner')
    fn_code = next(n for n in cls_code.co_consts if isinstance(n, CodeType) and n.co_name == '_dummy_sampler_run')
    module.GPUModelRunner = type('GPUModelRunner', (), {
        '_dummy_sampler_run': FunctionType(fn_code, vars(module))})
    original = module.GPUModelRunner._dummy_sampler_run
    with runtime_hook('basic-warmup-source-test') as tx:
        assert basic.patch_runner(module)
        assert not basic.patch_runner(module)
        assert module.GPUModelRunner._dummy_sampler_run.__wrapped__ is original
        tx.rollback()
    assert module.GPUModelRunner._dummy_sampler_run is original
    # A different callable despite an unchanged on-disk source is rejected.
    module.GPUModelRunner._dummy_sampler_run = lambda self: None
    with pytest.raises(RuntimeError, match='callable/source changed'):
        basic.patch_runner(module)


@pytest.fixture
def offline_cache(monkeypatch, tmp_path):
    # Real HF API, isolated cache metadata only; no weights or tokenizer load.
    import huggingface_hub as hub
    from huggingface_hub import constants
    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', True)
    monkeypatch.setattr(constants, 'HF_HUB_CACHE', str(tmp_path))
    repo = tmp_path / 'models--facebook--opt-125m'
    snapshot = repo / 'snapshots' / basic.MODEL_REVISION
    snapshot.mkdir(parents=True)
    (repo / 'refs').mkdir()
    (repo / 'refs' / 'main').write_text(basic.MODEL_REVISION)
    return N(hub=hub, repo=repo, snapshot=snapshot)


def test_real_offline_resolver_and_policy_projection(policy, offline_cache):
    # Exact pinned resolver, without importing vLLM/Jittor/Core. Full native
    # composite config creation is outside this object-projection test.
    root = os.environ.get('JITTOR_VLLM_TEST_VLLM_SOURCE')
    if not root: pytest.skip('Set explicit vLLM source for source-bound replay')
    raw = (Path(root) / 'transformers_utils/repo_utils.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'e49f14267604cf7e5a9b95e09c7be2801cf4364e06ea9b3fe7226d6654731793'
    fn = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'get_model_path')
    ns = dict(os=os, Path=Path, huggingface_hub=offline_cache.hub,
              envs=N(VLLM_USE_MODELSCOPE=False), hf_api=offline_cache.hub.HfApi)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'pinned-get-model-path', 'exec'), ns)
    for revision in (None, 'main', basic.MODEL_REVISION):
        c = config(); c.model_config.revision = revision
        resolved = ns['get_model_path'](basic.MODEL_ID, revision)
        assert Path(resolved) == offline_cache.snapshot
        c.model_config.model = resolved
        before = copy.deepcopy(vars(c.model_config))
        assert basic.apply_defaults(c)
        basic.require_config(c)
        assert {k: v for k, v in vars(c.model_config).items() if k != 'enforce_eager'} == {
            k: v for k, v in before.items() if k != 'enforce_eager'}
    raw = (Path(root) / 'config/model.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'de2309f4f710f04588ac0835e1cfd215e1310bcb136bf53142685c926256a27c'
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == 'ModelConfig')
    fields = {n.target.id: n.value for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    for name, value in dict(model_weights='', hf_config_path=None, revision=None,
                            logprobs_mode='raw_logprobs', use_fp64_gumbel=False, quantization=None).items():
        assert ast.literal_eval(fields[name]) == value


@pytest.mark.parametrize('field,value', [
    ('revision', 'other'), ('revision', '0' * 40),
    ('model_weights', '/external/weights'), ('hf_config_path', '/external/config'),
    ('hf_overrides', {'hidden_size': 1}), ('hf_overrides', lambda x: x),
    ('architectures', ['Qwen3ForCausalLM']), ('logprobs_mode', 'processed_logits'),
    ('quantization', 'awq'), ('dtype', 'float16'), ('use_fp64_gumbel', True)])
def test_resolved_snapshot_retains_all_model_guards(policy, offline_cache, field, value):
    c = config(); c.model_config.model = str(offline_cache.snapshot)
    setattr(c.model_config, field, value)
    before = copy.deepcopy(vars(c.model_config))
    with pytest.raises(RuntimeError): basic.apply_defaults(c)
    assert vars(c.model_config) == before and c.scheduler_config.max_num_seqs == 256


def test_offline_path_identity_fail_closed(policy, offline_cache, monkeypatch, tmp_path):
    from huggingface_hub import constants
    for path in (tmp_path / 'arbitrary',
                 tmp_path / 'models--other--opt-125m' / 'snapshots' / basic.MODEL_REVISION,
                 offline_cache.repo / 'snapshots' / ('0' * 40)):
        path.mkdir(parents=True)
        c = config(); c.model_config.model = str(path)
        with pytest.raises(RuntimeError): basic.apply_defaults(c)
    c = config(); c.model_config.model = str(offline_cache.snapshot)
    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', False)
    with pytest.raises(RuntimeError): basic.apply_defaults(c)
    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', True)
    (offline_cache.repo / 'refs' / 'main').write_text('0' * 40)
    with pytest.raises(RuntimeError): basic.apply_defaults(c)
    (offline_cache.repo / 'refs' / 'main').unlink()
    with pytest.raises(RuntimeError): basic.apply_defaults(c)


def test_resolved_snapshot_parallel_and_speculation_guards(policy, offline_cache):
    for field in ('tensor_parallel_size', 'pipeline_parallel_size', 'data_parallel_size'):
        c = config(); c.model_config.model = str(offline_cache.snapshot)
        setattr(c.parallel_config, field, 2)
        with pytest.raises(RuntimeError): basic.apply_defaults(c)
    c = config(); c.model_config.model = str(offline_cache.snapshot)
    c.speculative_config = object()
    with pytest.raises(RuntimeError): basic.apply_defaults(c)


def _private_chunked_config(monkeypatch):
    from jittor_vllm.acl_private_generator import FLAG
    monkeypatch.setenv(FLAG, '1')
    c = config()
    c.model_config.max_model_len = 128
    c.scheduler_config.max_num_batched_tokens = 16
    c.scheduler_config.max_num_seqs = 1
    c.scheduler_config.async_scheduling = False
    return c


def test_private_chunked_public_request_preserved(policy, monkeypatch):
    c = _private_chunked_config(monkeypatch)
    assert c.scheduler_config.enable_chunked_prefill is True
    assert basic.apply_defaults(c)
    basic.require_config(c)
    assert c.scheduler_config.enable_chunked_prefill is True
    assert c.scheduler_config.max_num_batched_tokens == 16
    assert c.model_config.max_model_len == 128
    assert c.scheduler_config.max_num_seqs == 1
    assert c.scheduler_config.async_scheduling is False


def test_private_chunked_false_and_non_optin_preserve_old_policy(policy, monkeypatch):
    from jittor_vllm.acl_private_generator import FLAG
    for private, chunked in [('1', False), ('0', True)]:
        c = _private_chunked_config(monkeypatch)
        monkeypatch.setenv(FLAG, private)
        c.scheduler_config.enable_chunked_prefill = chunked
        basic.apply_defaults(c); basic.require_config(c)
        assert c.scheduler_config.enable_chunked_prefill is False
        assert c.scheduler_config.max_num_batched_tokens == 128


@pytest.mark.parametrize('field,value', [
    ('enable_chunked_prefill', 1), ('enable_chunked_prefill', None),
    ('max_num_batched_tokens', True), ('max_num_batched_tokens', 16.0),
    ('max_num_batched_tokens', 0), ('max_num_batched_tokens', 129),
    ('max_num_batched_tokens', 32), ('max_num_seqs', True),
    ('max_num_seqs', 2), ('max_model_len', 128.0), ('max_model_len', 256),
    ('async_scheduling', True)])
def test_private_chunked_invalid_public_request_refuses_before_mutation(policy, monkeypatch, field, value):
    c = _private_chunked_config(monkeypatch)
    owner = c.model_config if field == 'max_model_len' else c.scheduler_config
    setattr(owner, field, value)
    before = copy.deepcopy(vars(c.model_config)), copy.deepcopy(vars(c.scheduler_config))
    with pytest.raises(RuntimeError): basic.apply_defaults(c)
    assert (vars(c.model_config), vars(c.scheduler_config)) == before


@pytest.mark.parametrize('field,value', [('max_num_batched_tokens', True),
    ('max_num_batched_tokens', 32), ('max_num_seqs', True),
    ('max_model_len', 256), ('enable_chunked_prefill', 1),
    ('enable_chunked_prefill', False), ('async_scheduling', True)])
def test_private_chunked_post_policy_drift_refused(policy, monkeypatch, field, value):
    c = _private_chunked_config(monkeypatch)
    basic.apply_defaults(c)
    owner = c.model_config if field == 'max_model_len' else c.scheduler_config
    setattr(owner, field, value)
    with pytest.raises(RuntimeError): basic.require_config(c)

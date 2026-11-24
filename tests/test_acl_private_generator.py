"""Bounded CPU control/source contracts; these are not ACL numerical evidence."""
import ast
from contextlib import nullcontext
import copy
import hashlib
import os
from pathlib import Path
import random
import threading
from types import ModuleType, SimpleNamespace as N, FunctionType

import numpy as np
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import acl_private_generator as private


@pytest.fixture
def enabled(monkeypatch):
    # Metadata-only namespace transport for host contracts. This is explicitly
    # not validation of a native device owner or ACL random-number execution.
    import jittor as jt
    import torch
    import jittor.compat.torch as domain
    monkeypatch.setattr(torch, 'Generator', StateOwner, raising=False)
    monkeypatch.setattr(domain, 'namespace_owner', lambda module: jt, raising=False)
    for key in (private.FLAG,):
        monkeypatch.setenv(key, '1')
    for key in ('JT_BACKEND', 'JITTOR_VLLM_PLATFORM'):
        monkeypatch.setenv(key, 'acl')


class StateOwner:
    """Real Python CPU RNG, only for request ownership/lifecycle checks."""
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.restores = 0
        self.device = N(type="npu", index=0)
    def get_state(self): return self.rng.getstate()
    def set_state(self, state):
        self.restores += 1
        self.rng.setstate(state)
    def get_offset(self): raise AssertionError('No offset translation is permitted')
    def set_offset(self, offset): raise AssertionError('No offset translation is permitted')


def source():
    path = os.environ.get('JITTOR_VLLM_TEST_RUNNER_SOURCE')
    if not path:
        pytest.skip('Set explicit pinned Runner source for full-source CPU replay')
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == private.RUNNER_SHA256
    return raw


@pytest.fixture
def patched(enabled, tmp_path):
    raw = source()
    path = tmp_path / 'gpu_model_runner.py'
    path.write_bytes(raw)
    module = ModuleType('vllm.v1.worker.gpu_model_runner')
    module.__file__ = str(path)
    module.torch = N(Tensor=object)
    module.SamplerOutput = N
    module.LogprobsLists = module.LogprobsTensors = object
    module.np = np
    module.envs = N(VLLM_COMPUTE_NANS_IN_LOGITS=False)
    module.gpu_sync_allowed = nullcontext
    compiled = compile(raw, str(path), 'exec', dont_inherit=True)
    code = next(c for c in compiled.co_consts if hasattr(c, 'co_name') and c.co_name == 'GPUModelRunner')
    names = ('_sample', '_bookkeeping_sync', '_dummy_sampler_run')
    methods = {c.co_name: FunctionType(c, vars(module)) for c in code.co_consts
               if hasattr(c, 'co_name') and c.co_name in names}
    module.GPUModelRunner = type('GPUModelRunner', (), methods)
    warmup = methods['_dummy_sampler_run']
    with runtime_hook('acl-private-generator-test') as tx:
        assert private.patch_runner(module)
        assert not private.patch_runner(module)
        assert module.GPUModelRunner._dummy_sampler_run is warmup
        yield module
        tx.rollback()
    assert all(getattr(module.GPUModelRunner, name) is fn for name, fn in methods.items())
    assert not hasattr(module.GPUModelRunner, private._INSTALLED)


def runner(module):
    obj = module.GPUModelRunner()
    obj.use_async_scheduling = False
    obj.device = N(type="cuda", index=0)
    obj.speculative_config = None
    obj.model_config = N(use_fp64_gumbel=False)
    gens = {0: StateOwner(17), 1: StateOwner(31)}
    batch = obj.input_batch = N(num_reqs=2, req_ids=['discard', 'accept'],
        req_id_to_index={'discard': 0, 'accept': 1}, generators=gens,
        sampling_metadata=N(generators=gens), update_async_output_token_ids=lambda: None,
        num_tokens_no_spec=np.array([0, 0]), token_ids_cpu=np.zeros((2, 8), dtype=int),
        is_token_ids=np.zeros((2, 8), dtype=bool))
    obj.discard_request_mask = N(np=np.array([True, False]))
    def sampler(**kwargs):
        for gen in kwargs['sampling_metadata'].generators.values():
            for _ in range(7): gen.rng.random()
        return N(sampled_token_ids=np.array([[2], [3]]), logprobs_tensors=None)
    sampler.use_fp64_gumbel = False
    obj.sampler = sampler
    obj.routed_experts_initialized = False
    obj._to_list = lambda values: values.tolist()
    obj.requests = {req: N(output_token_ids=[], generator=gens[i])
                    for i, req in enumerate(batch.req_ids)}
    obj.max_model_len = 8
    obj._get_prompt_logprobs_dict = lambda hidden, tokens: {}
    return obj


def bookkeeping(obj, output):
    return obj._bookkeeping_sync(N(num_scheduled_tokens={}), output, None, [], 0)


def test_original_sample_and_full_bookkeeping_restore_only_discarded(patched):
    obj = runner(patched)
    gens = obj.input_batch.generators
    initial = {i: gen.get_state() for i, gen in gens.items()}
    reference = random.Random(); reference.setstate(initial[1])
    for _ in range(2):
        for _ in range(7): reference.random()
        output = obj._sample(None, None)
        assert all(gen.get_state() != initial[i] for i, gen in gens.items())
        result = bookkeeping(obj, output)
        assert result[3] == [[], [3]]
        assert gens[0].get_state() == initial[0]
        assert gens[1].get_state() == reference.getstate()
        assert not hasattr(obj, private._PENDING)
    assert (gens[0].restores, gens[1].restores) == (2, 0)
    assert obj.requests['accept'].output_token_ids == [3, 3]


@pytest.mark.parametrize('fault', ['async', 'spec', 'metadata_spec', 'fp64', 'sampler_fp64', 'alias', 'device'])
def test_unsupported_modes_refuse_before_rng_consumption(patched, fault):
    obj = runner(patched); spec = None
    before = {i: gen.get_state() for i, gen in obj.input_batch.generators.items()}
    if fault == 'async': obj.use_async_scheduling = True
    elif fault == 'spec': obj.speculative_config = object()
    elif fault == 'metadata_spec': spec = object()
    elif fault == 'fp64': obj.model_config.use_fp64_gumbel = True
    elif fault == 'sampler_fp64': obj.sampler.use_fp64_gumbel = True
    elif fault == 'alias': obj.input_batch.generators[1] = obj.input_batch.generators[0]
    elif fault == 'device': obj.input_batch.generators[0].device.type = 'cpu'
    with pytest.raises(RuntimeError): obj._sample(None, spec)
    assert obj.input_batch.generators[0].get_state() == before[0]
    assert not hasattr(obj, private._PENDING)


@pytest.mark.parametrize('fault', ['request', 'generator', 'mask', 'batch', 'owner'])
def test_changed_transaction_owner_refuses_without_restore_and_cleans(patched, fault):
    obj = runner(patched); output = obj._sample(None, None)
    original = obj.input_batch.generators[0]
    if fault == 'request': obj.input_batch.req_ids[0] = 'other'
    elif fault == 'generator': obj.input_batch.generators[0] = StateOwner(17)
    elif fault == 'mask': obj.discard_request_mask.np[0] = False
    elif fault == 'batch': obj.input_batch = copy.copy(obj.input_batch)
    elif fault == 'owner': getattr(obj, private._PENDING)['owner'] = object()
    with pytest.raises(RuntimeError): bookkeeping(obj, output)
    assert original.restores == 0
    assert not hasattr(obj, private._PENDING)


def test_pending_transaction_and_duplicate_restore_fail_closed(patched):
    obj = runner(patched); output = obj._sample(None, None)
    with pytest.raises(RuntimeError, match='pending'): obj._sample(None, None)
    private._restore(obj, 0, obj.input_batch.generators[0])
    with pytest.raises(RuntimeError, match='lifecycle'): bookkeeping(obj, output)
    assert not hasattr(obj, private._PENDING)


def test_exceptions_and_disabled_selection_do_not_leak_transaction(patched, monkeypatch):
    obj = runner(patched)
    def fail(**kw): raise ValueError('sampler failed')
    fail.use_fp64_gumbel = False
    obj.sampler = fail
    with pytest.raises(ValueError, match='sampler failed'): obj._sample(None, None)
    assert not hasattr(obj, private._PENDING)
    obj = runner(patched); output = obj._sample(None, None)
    monkeypatch.setenv(private.FLAG, '0')
    with pytest.raises(RuntimeError, match='selection changed'): bookkeeping(obj, output)
    assert not hasattr(obj, private._PENDING)


def test_non_target_paths_and_original_warmup(patched, monkeypatch):
    from jittor_vllm import acl_basic
    monkeypatch.setenv(acl_basic.FLAG, '1')
    assert not acl_basic.patch_runner(patched)
    obj = runner(patched)
    monkeypatch.setenv('JT_BACKEND', 'cuda')
    assert not private.patch_runner(object())
    obj._sample(None, None)
    assert not hasattr(obj, private._PENDING)
    monkeypatch.setenv('JT_BACKEND', 'acl'); monkeypatch.setenv(private.FLAG, '0')
    assert not private.patch_runner(object())


def test_exact_AST_change_and_source_guard(monkeypatch):
    raw = source(); transformed = private.transformed_bookkeeping(raw)
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == 'GPUModelRunner')
    original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_bookkeeping_sync')
    restored = copy.deepcopy(transformed.body[0])
    call = next(n for n in ast.walk(restored) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == '_jittor_acl_private_restore')
    replacement = ast.parse('gen.set_offset(gen.get_offset() - 4)').body[0].value
    call.func, call.args, call.keywords = replacement.func, replacement.args, replacement.keywords
    assert ast.dump(restored) == ast.dump(original)
    changed = raw.replace(b'gen.get_offset() - 4', b'gen.get_offset() - 8')
    with pytest.raises(RuntimeError, match='source changed'): private.transformed_bookkeeping(changed)
    # Even a deliberately approved new file hash cannot bypass the AST contract.
    monkeypatch.setattr(private, 'RUNNER_SHA256', hashlib.sha256(changed).hexdigest())
    with pytest.raises(RuntimeError, match='AST changed'): private.transformed_bookkeeping(changed)


def test_loaded_code_and_existing_warmup_guard(patched, monkeypatch):
    with monkeypatch.context() as m:
        m.delattr(patched.GPUModelRunner, private._INSTALLED)
        m.setattr(patched.GPUModelRunner, '_jittor_basic_warmup', True, raising=False)
        with pytest.raises(RuntimeError, match='original private warmup'): private.patch_runner(patched)
        m.delattr(patched.GPUModelRunner, '_jittor_basic_warmup')
        m.setattr(patched.GPUModelRunner, '_sample', lambda self, logits, meta: None)
        with pytest.raises(RuntimeError, match='callable/source changed'): private.patch_runner(patched)


def test_missing_and_cross_thread_transactions_refused(patched):
    obj = runner(patched)
    with pytest.raises(RuntimeError, match='owner changed'): bookkeeping(obj, None)
    output = obj._sample(None, None)
    failures = []
    def other_thread():
        for call in (lambda: obj._sample(None, None), lambda: bookkeeping(obj, output)):
            try: call()
            except RuntimeError as error: failures.append(str(error))
    thread = threading.Thread(target=other_thread)
    thread.start(); thread.join(timeout=2)
    assert not thread.is_alive() and len(failures) == 2
    assert hasattr(obj, private._PENDING)
    bookkeeping(obj, output)
    assert not hasattr(obj, private._PENDING)


def test_reentrant_state_snapshot_rejected_before_owner_overwrite(patched):
    obj = runner(patched)
    gen = obj.input_batch.generators[0]
    original = gen.get_state
    def state():
        with pytest.raises(RuntimeError, match='pending'): obj._sample(None, None)
        return original()
    gen.get_state = state
    bookkeeping(obj, obj._sample(None, None))
    assert not hasattr(obj, private._PENDING)


def test_fake_generator_and_foreign_namespace_refuse(patched, monkeypatch):
    import jittor.compat.torch as domain
    obj = runner(patched)
    fake = N(device=N(type='npu', index=0), get_state=lambda: pytest.fail('fake must not draw'))
    obj.input_batch.generators[0] = fake
    obj.requests['discard'].generator = fake
    with pytest.raises(RuntimeError, match='real ACL Generator'): obj._sample(None, None)
    obj = runner(patched)
    monkeypatch.setattr(domain, 'namespace_owner', lambda module: object())
    with pytest.raises(RuntimeError, match='namespace owner'): obj._sample(None, None)
    assert not hasattr(obj, private._PENDING)


def test_same_file_modified_loaded_code_rejected(patched, monkeypatch):
    original = patched.GPUModelRunner._sample.__wrapped__
    changed = FunctionType(original.__code__.replace(
        co_consts=original.__code__.co_consts + ('changed loaded code',)), vars(patched))
    with monkeypatch.context() as m:
        m.delattr(patched.GPUModelRunner, private._INSTALLED)
        m.setattr(patched.GPUModelRunner, '_sample', changed)
        with pytest.raises(RuntimeError, match='loaded Runner code changed'):
            private.patch_runner(patched)


def test_bookkeeping_exception_cleans_after_restoration(patched):
    obj = runner(patched)
    before = obj.input_batch.generators[0].get_state()
    output = obj._sample(None, None)
    accepted = obj.input_batch.generators[1].get_state()
    def fail(values): raise ValueError('host output failure')
    obj._to_list = fail
    with pytest.raises(ValueError, match='host output failure'): bookkeeping(obj, output)
    assert obj.input_batch.generators[0].get_state() == before
    assert obj.input_batch.generators[1].get_state() == accepted
    assert not hasattr(obj, private._PENDING)


def test_reentrant_bookkeeping_cannot_clear_inflight_sample(patched):
    obj = runner(patched)
    original = obj.sampler
    def sampler(**kwargs):
        pending = getattr(obj, private._PENDING)
        with pytest.raises(RuntimeError, match='phase changed'): bookkeeping(obj, None)
        assert getattr(obj, private._PENDING) is pending
        return original(**kwargs)
    sampler.use_fp64_gumbel = False
    obj.sampler = sampler
    bookkeeping(obj, obj._sample(None, None))
    assert not hasattr(obj, private._PENDING)

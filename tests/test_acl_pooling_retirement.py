"""Reference/config host contracts with opaque metadata, not Tensor math."""
import ast
import hashlib
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace as N

import pytest

from jittor.compat.transaction import runtime_hook
from jittor_vllm import acl_pooling as pooling


class Weight:
    requires_grad = False
    shape = (8, 4)

    def __call__(self, *args, **kwargs):
        raise AssertionError('Retirement must not execute a shared embedding')

    def to(self, *args, **kwargs):
        raise AssertionError('Retirement must not move shared storage')


class Method:
    pass


class Head:
    def __init__(self):
        self.weight = Weight()
        self.parameters = {'weight': self.weight}
        self.children = []
        self.buffers = []
        self.bias = self.quant_config = None
        self.quant_method = Method()
        self.num_embeddings_per_partition, self.embedding_dim = 8, 4
        self.registrations = []

    def named_children(self): return iter(self.children)
    def named_buffers(self): return iter(self.buffers)
    def named_parameters(self, recurse=True):
        return iter((name, value) for name, value in self.parameters.items() if value is not None)
    def register_parameter(self, name, value):
        self.registrations.append((name, value))
        self.parameters[name] = value
        setattr(self, name, value)


class Logits(Head):
    def __init__(self):
        super().__init__()
        self.parameters = {}
        del self.weight


class Stage:
    """Explicit placeholder metadata transport, not an upstream execution claim."""
    def __init__(self, child):
        self.stage_name = 'output'
        self.module = child


def hook(parent, placeholder=Stage, stage_type=Stage):
    return pooling._retire_hook(parent, placeholder, stage_type, Head, Method, Logits)


def test_retirement_releases_head_reference_and_allows_a_second_tie():
    parent, head = object(), Head()
    embedding = N(weight=head.weight)
    original = embedding.weight
    before = dict(vars(original))
    retire = hook(parent)
    retired = retire(parent, 'lm_head', head)
    assert type(retired) is Stage and retired.module is head and retired.stage_name == 'output'
    assert head.weight is None and list(head.named_parameters()) == []
    assert head.registrations == [('weight', None)]
    assert embedding.weight is original and vars(original) == before
    # A later tie restores a reference to the same embedding; retire it again.
    head.weight = original
    head.parameters['weight'] = original
    again = retire(parent, 'lm_head', head)
    assert again.module is head and head.weight is None
    assert embedding.weight is original and vars(original) == before
    assert head.registrations == [('weight', None), ('weight', None)]


def test_actual_source_placeholder_keeps_attributes_and_call_refusal():
    source_path = os.environ.get('JITTOR_VLLM_TEST_MODEL_UTILS_SOURCE')
    if not source_path:
        pytest.skip('Set explicit pinned utils.py source for upstream placeholder replay')
    source = Path(source_path).read_bytes()
    assert hashlib.sha256(source).hexdigest() == pooling.SOURCE_SHA256
    cls = next(node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef) and node.name == 'StageMissingLayer')
    # Only the upstream class body executes; nn.Module is an opaque host base.
    namespace = {'nn': N(Module=type('OpaqueModule', (), {}))}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source_path), 'exec'), namespace)
    stage_type = namespace['StageMissingLayer']
    parent, head = object(), Head()
    retired = hook(parent, lambda child: stage_type('output', child), stage_type)(parent, 'lm_head', head)
    assert type(retired) is stage_type and vars(retired)['module'] is head
    assert retired.stage_name == 'output'
    assert retired.embedding_dim == 4 and retired.num_embeddings_per_partition == 8
    assert retired.extra_repr() == "stage_name='output'"
    with pytest.raises(RuntimeError, match='should not be called'):
        retired()


@pytest.mark.parametrize('owner_matches,name', [(False, 'lm_head'), (True, 'input_embedding'),
                                              (False, 'logits_processor')])
def test_unrelated_registration_untouched(owner_matches, name):
    parent, head = object(), Head()
    original = head.weight
    assert hook(parent)(parent if owner_matches else object(), name, head) is None
    assert head.weight is original and head.registrations == []


@pytest.mark.parametrize('fault', ['child', 'buffer', 'extra_weight', 'trainable', 'shape',
                                  'bias', 'quant_config', 'quant_method', 'placeholder_type',
                                  'placeholder_stage', 'placeholder_module'])
def test_invalid_head_or_placeholder_rejected_before_mutation(fault):
    parent, head = object(), Head()
    placeholder = Stage
    if fault == 'child': head.children = [('nested', object())]
    elif fault == 'buffer': head.buffers = [('buffer', object())]
    elif fault == 'extra_weight': head.parameters['extra'] = Weight()
    elif fault == 'trainable': head.weight.requires_grad = True
    elif fault == 'shape': head.weight.shape = (4, 8)
    elif fault == 'bias': head.bias = Weight()
    elif fault == 'quant_config': head.quant_config = object()
    elif fault == 'quant_method': head.quant_method = object()
    elif fault == 'placeholder_type': placeholder = lambda child: N(stage_name='output', module=child)
    elif fault == 'placeholder_stage':
        def placeholder(child):
            result = Stage(child); result.stage_name = 'input'; return result
    else:
        def placeholder(child): return Stage(object())
    original, parameters = head.weight, dict(head.parameters)
    with pytest.raises(RuntimeError): hook(parent, placeholder)(parent, 'lm_head', head)
    assert head.weight is original and head.parameters == parameters and head.registrations == []


def test_wrong_exact_stage_type_rejected_without_mutation():
    class DerivedHead(Head): pass
    parent, head = object(), DerivedHead()
    original = head.weight
    with pytest.raises(RuntimeError, match='type changed'):
        hook(parent)(parent, 'lm_head', head)
    assert head.weight is original and head.registrations == []


def test_parameterless_logits_allowed_but_weighted_logits_rejected():
    parent, logits = object(), Logits()
    retired = hook(parent)(parent, 'logits_processor', logits)
    assert retired.module is logits and retired.stage_name == 'output'
    assert logits.registrations == []
    logits.parameters['unexpected'] = Weight()
    with pytest.raises(RuntimeError, match='unexpected parameters'):
        hook(parent)(parent, 'logits_processor', logits)
    assert logits.registrations == [] and 'unexpected' in logits.parameters


def config():
    return N(model_config=N(runner_type='pooling', convert_type='embed',
             architectures=['Qwen3ForCausalLM'], quantization=None,
             word_embeddings_untied_by_checkpoint=False),
             parallel_config=N(tensor_parallel_size=1, pipeline_parallel_size=1),
             quant_config=None, lora_config=None)


def test_supported_config():
    pooling._check_config(config())


@pytest.mark.parametrize('owner,field,value', [
    ('model_config', 'runner_type', 'generate'), ('model_config', 'convert_type', 'none'),
    ('model_config', 'architectures', ['OtherModel']), ('model_config', 'quantization', 'awq'),
    ('model_config', 'word_embeddings_untied_by_checkpoint', True),
    ('parallel_config', 'tensor_parallel_size', 2), ('parallel_config', 'pipeline_parallel_size', 2),
    (None, 'quant_config', object()), (None, 'lora_config', object())])
def test_unsupported_config_rejected(owner, field, value):
    selected = config()
    setattr(getattr(selected, owner) if owner else selected, field, value)
    with pytest.raises(RuntimeError, match='requires unquantized single-rank'):
        pooling._check_config(selected)


def test_inactive_cuda_registration_does_not_mutate(monkeypatch):
    monkeypatch.setenv('JT_BACKEND', 'cuda')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'cuda')
    monkeypatch.setenv('JITTOR_VLLM_ACL_GREEDY_ENGINE', '1')
    module = ModuleType(pooling.TARGET_MODULE)
    original = object()
    module.no_init_weights = original
    before = dict(vars(module))
    with runtime_hook('pooling-retirement-inactive'):
        assert pooling.patch_pooling_retirement(module) is False
    assert vars(module) == before


@pytest.fixture
def wrapper(monkeypatch):
    """Explicit class/registration transports for wrapper control only."""
    from contextlib import contextmanager
    import sys
    events = []
    for name, value in {'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
                        'JITTOR_VLLM_ACL_GREEDY_ENGINE': '1'}.items():
        monkeypatch.setenv(name, value)
    Qwen3ForCausalLM = type('Qwen3ForCausalLM', (), {
        '__module__': 'vllm.model_executor.models.qwen3', 'is_pooling_model': True})
    module = ModuleType(pooling.TARGET_MODULE)
    @contextmanager
    def original(parent, placeholder, *, targets=None):
        events.append('original-enter')
        try:
            yield
        finally:
            events.append('original-exit')
    @contextmanager
    def registration(hook):
        events.append('adapter-hook-enter')
        try:
            yield
        finally:
            events.append('adapter-hook-exit')
    module.no_init_weights = original
    module.StageMissingLayer = Stage
    module.register_module_module_registration_hook = registration
    def providers(owner, function):
        assert owner is module and function is original
        events.append('providers')
        return Qwen3ForCausalLM, Head, Method, Logits
    monkeypatch.setattr(pooling, '_providers', providers)
    current = ModuleType('vllm.config')
    current.get_current_vllm_config = config
    monkeypatch.setitem(sys.modules, current.__name__, current)
    return N(module=module, original=original, parent=Qwen3ForCausalLM(), events=events,
             targets=(Logits, Head))


@pytest.mark.parametrize('fail', [False, True])
def test_wrapper_hook_order_cleanup_and_transaction_rollback(wrapper, fail):
    value = wrapper
    with runtime_hook('pooling-retirement-wrapper') as tx:
        assert pooling.patch_pooling_retirement(value.module)
        assert value.module.no_init_weights is not value.original
        captured = value.module.no_init_weights
        def invoke():
            with value.module.no_init_weights(value.parent, Stage, targets=value.targets):
                value.events.append('body')
                if fail:
                    raise ValueError('body failed')
        if fail:
            with pytest.raises(ValueError, match='body failed'):
                invoke()
        else:
            invoke()
        assert value.events == ['providers', 'adapter-hook-enter', 'original-enter',
                                'body', 'original-exit', 'adapter-hook-exit']
        tx.rollback()
    assert value.module.no_init_weights is value.original
    assert pooling._MARKER not in vars(value.module)
    with pytest.raises(RuntimeError, match='owner changed or was rolled back'):
        with captured(value.parent, Stage, targets=value.targets):
            raise AssertionError('Captured retired wrapper must refuse after rollback')


def test_wrapper_wrong_targets_rejected_before_registration(wrapper):
    value = wrapper
    with runtime_hook('pooling-retirement-targets') as tx:
        assert pooling.patch_pooling_retirement(value.module)
        with pytest.raises(RuntimeError, match='target set changed'):
            with value.module.no_init_weights(value.parent, Stage, targets=(Head, Logits)):
                raise AssertionError('Wrong targets must not enter body')
        assert value.events == ['providers']
        tx.rollback()
    assert value.module.no_init_weights is value.original


@pytest.mark.parametrize('inactive', ['missing_flag', 'other_parent'])
def test_wrapper_delegates_without_provider_access(wrapper, monkeypatch, inactive):
    value = wrapper
    with runtime_hook('pooling-retirement-delegation') as tx:
        assert pooling.patch_pooling_retirement(value.module)
        parent = value.parent
        if inactive == 'missing_flag':
            monkeypatch.delenv('JITTOR_VLLM_ACL_GREEDY_ENGINE')
        else:
            parent = N(is_pooling_model=True)
        with value.module.no_init_weights(parent, Stage, targets=value.targets):
            value.events.append('body')
        assert value.events == ['original-enter', 'body', 'original-exit']
        tx.rollback()
    assert value.module.no_init_weights is value.original


def test_source_change_is_rejected(tmp_path):
    path = tmp_path / 'utils.py'
    path.write_text('original source')
    module = ModuleType(pooling.TARGET_MODULE)
    module.__file__ = str(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert pooling._source(module, digest) == (b'original source', path)
    path.write_text('changed source')
    with pytest.raises(RuntimeError, match='source changed'):
        pooling._source(module, digest)

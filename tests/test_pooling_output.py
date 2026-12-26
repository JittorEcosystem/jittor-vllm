"""Host control contracts; actual CPU/CUDA evidence is recorded separately."""
import linecache
from contextlib import contextmanager
from types import SimpleNamespace, ModuleType
from uuid import uuid4
import sys
import pytest
from jittor_vllm import pooling_output as product
from jittor.compat.transaction import runtime_hook

_PUBLIC_SCOPE = product._scope

ORIGINAL = '@contextmanager\ndef no_init_weights(\n    module: nn.Module,\n    placeholder: Callable[[nn.Module], nn.Module],\n    *,\n    targets: type[nn.Module] | tuple[type[nn.Module], ...] | None = None,\n):\n    """\n    Within this context, prevent weight initialization from using device memory and\n    replace direct child assignments to `module` with the result of `placeholder()`.\n\n    If `targets` is set, instead prevent weight initialization and\n    replace assignments where the child is an instance of `targets`,\n    even if they aren\'t direct children of `module`.\n    """\n    if targets is None:\n\n        def hook(module_: nn.Module, name: str, submodule: nn.Module):\n            if module_ is module:\n                return placeholder(submodule)\n\n            return submodule\n\n        with register_module_module_registration_hook(hook), torch.device("meta"):\n            yield\n    else:\n\n        def hook(module_: nn.Module, name: str, submodule: nn.Module):\n            if isinstance(module_, targets):\n                submodule.to("meta")  # Free memory\n            if isinstance(submodule, targets):\n                submodule.to("meta")  # Free memory\n                return placeholder(submodule)\n\n            return submodule\n\n        # Not all descendents are targeted, so we can\'t use a blanket\n        # `torch.device("meta")` context\n        with register_module_module_registration_hook(hook):\n            yield\n'

class Parameter:
    def __init__(self, data=None, requires_grad=False):
        self._shape = (3, 4) if data is None else data.shape
        self._dtype = 'fp32' if data is None else data.dtype
        self._requires_grad = requires_grad
    shape = property(lambda s:s._shape)
    ndim = property(lambda s:len(s._shape))
    dtype = property(lambda s:s._dtype)
    requires_grad = property(lambda s:s._requires_grad)

class Method: pass
class Module:
    def __init__(self): self.assigned={}
    def assign(self,name,child):
        for hook in tuple(HOOKS):
            replacement=hook(self,name,child)
            if replacement is not None:child=replacement
        self.assigned[name]=child
class Logits(Module):
    def children(self):return []
    def named_buffers(self,recurse=False):return []
    def named_parameters(self,recurse=False):return []
class Head(Module):
    def __init__(self):
        super().__init__();self.quant_config=None;self.quant_method=Method();self.params={'weight':Parameter()};self.buffers=[];self.child=[]
        p=self.params['weight'];p.input_dim=1;p.output_dim=0;p.weight_loader=lambda *args:None
    def named_parameters(self,recurse=False):return list(self.params.items())
    def named_buffers(self,recurse=False):return self.buffers
    def children(self):return self.child
    def register_parameter(self,name,value):self.params[name]=value
    def to(self,device):self.requested_device=device;return self

HOOKS=[]
@contextmanager
def register(hook):
    HOOKS.append(hook)
    try:yield
    finally:HOOKS.remove(hook)
@contextmanager
def device(name):yield

@pytest.fixture
def fixture(monkeypatch):
    torch=SimpleNamespace(nn=SimpleNamespace(Parameter=Parameter),float32='fp32',float16='fp16',bfloat16='bf16',device=device,empty=lambda shape,dtype,device:SimpleNamespace(shape=shape,dtype=dtype))
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'torch.nn.modules.module',SimpleNamespace(register_module_module_registration_hook=register))
    filename=__file__+':pinned-original';monkeypatch.setitem(linecache.cache,filename,(len(ORIGINAL),None,ORIGINAL.splitlines(True),filename))
    ns={'contextmanager':contextmanager,'nn':SimpleNamespace(Module=Module),'Callable':__import__('typing').Callable,'register_module_module_registration_hook':register,'torch':torch}
    exec(compile(ORIGINAL,filename,'exec'),ns)
    module=ModuleType('vllm.model_executor.models.utils');module.no_init_weights=ns['no_init_weights']
    monkeypatch.setattr(product,'_scope',lambda owner,targets:(Logits,Head,Method))
    yield torch,module
    assert HOOKS==[]

def test_metadata_replacement_preserves_shared_parameter_and_attributes(fixture):
    torch,_=fixture;head=Head();embedding_parameter=head.params['weight'];method=head.quant_method
    previous=product._replace_discarded_head(head,torch,(Logits,Head,Method));new=head.params['weight']
    assert previous=={'weight':embedding_parameter} and new is not embedding_parameter
    assert new.shape==embedding_parameter.shape and new.dtype==embedding_parameter.dtype
    assert (new.input_dim,new.output_dim)==(1,0) and new.weight_loader is embedding_parameter.weight_loader
    assert head.quant_method is method and vars(embedding_parameter)==vars(previous['weight'])

@pytest.mark.parametrize('problem',['quant','method','grad','dtype','ndim','metadata','buffer','child'])
def test_unknown_or_unsupported_head_rejected_before_write(fixture,problem):
    torch,_=fixture;head=Head();original=head.params['weight']
    if problem=='quant':head.quant_config=object()
    elif problem=='method':head.quant_method=object()
    elif problem=='grad':original._requires_grad=True
    elif problem=='dtype':original._dtype='int8'
    elif problem=='ndim':original._shape=(12,)
    elif problem=='metadata':original.unknown=object()
    elif problem=='buffer':head.buffers=[('state',object())]
    elif problem=='child':head.child=[Module()]
    with pytest.raises(NotImplementedError):product._replace_discarded_head(head,torch,(Logits,Head,Method))
    assert head.params['weight']is original

def test_normal_children_unchanged_and_discarded_head_uses_placeholder(fixture):
    _,module=fixture;owner=Module();head=Head();normal=Module()
    with runtime_hook(('pooling-output',uuid4().hex)):
        assert product.patch_pooling_output_metadata(module)
        with module.no_init_weights(owner,lambda h:('placeholder',h),targets=(Logits,Head)):
            owner.assign('normal',normal);owner.assign('head',head)
        assert owner.assigned['normal']is normal and owner.assigned['head']==('placeholder',head)

def test_context_failure_restores_original_parameter_references(fixture):
    _,module=fixture;owner=Module();head=Head();original=head.params['weight']
    with runtime_hook(('pooling-output',uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        with pytest.raises(RuntimeError,match='construction failure'):
            with module.no_init_weights(owner,lambda h:h,targets=(Logits,Head)):
                owner.assign('head',head);raise RuntimeError('construction failure')
    assert head.params['weight']is original

def test_placeholder_failure_restores_original_parameter(fixture):
    _,module=fixture;owner=Module();head=Head();original=head.params['weight']
    def fail(h):raise ValueError('placeholder failure')
    with runtime_hook(('pooling-output',uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        with pytest.raises(ValueError,match='placeholder failure'):
            with module.no_init_weights(owner,fail,targets=(Logits,Head)):owner.assign('head',head)
    assert head.params['weight']is original

def test_registration_rollback_and_idempotence(fixture):
    _,module=fixture;original=module.no_init_weights
    with runtime_hook(('pooling-output',uuid4().hex))as transaction:
        assert product.patch_pooling_output_metadata(module)
        assert not product.patch_pooling_output_metadata(module)
        transaction.rollback()
    assert module.no_init_weights is original and not hasattr(module,product._MARKER)

def test_source_drift_is_rejected_before_install(fixture,monkeypatch):
    _,module=fixture;original=module.no_init_weights;getsource=product.inspect.getsource
    monkeypatch.setattr(product.inspect,'getsource',lambda fn:getsource(fn)+'# drift')
    with pytest.raises(RuntimeError,match='source/signature'):product.patch_pooling_output_metadata(module)
    assert module.no_init_weights is original

def test_non_selected_scope_keeps_original_meta_path(fixture,monkeypatch):
    _,module=fixture;owner=Module();head=Head();monkeypatch.setattr(product,'_scope',lambda *a:None)
    with runtime_hook(('pooling-output',uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        with module.no_init_weights(owner,lambda h:h,targets=(Head,)):owner.assign('head',head)
    assert head.requested_device=='meta'


@pytest.mark.parametrize('problem', [None, 'quant', 'runner', 'convert', 'dtype',
                                    'architecture', 'model_type', 'num_labels',
                                    'hidden_size', 'num_hidden_layers', 'vocab_size',
                                    'classifier_from_token', 'method', 'other_model'])
def test_selected_reward_scope_is_bounded(monkeypatch, problem):
    class Qwen3: pass
    class Vision: pass
    hf = SimpleNamespace(architectures=['Qwen3ForSequenceClassification'],
                         model_type='qwen3', num_labels=1, hidden_size=1024,
                         num_hidden_layers=28, vocab_size=151936)
    mc = SimpleNamespace(runner_type='pooling', convert_type='classify',
                         dtype='torch.float32', hf_config=hf)
    config = SimpleNamespace(model_config=mc, quant_config=None)
    monkeypatch.setattr(product, 'jt', SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name:SimpleNamespace(enabled=True, evidence={'build_backend':'cuda'}))))
    modules = {
      'vllm.config': SimpleNamespace(get_current_vllm_config_or_none=lambda:config),
      'vllm.model_executor.layers.logits_processor': SimpleNamespace(LogitsProcessor=Logits),
      'vllm.model_executor.layers.vocab_parallel_embedding': SimpleNamespace(
          ParallelLMHead=Head, UnquantizedEmbeddingMethod=Method),
      'vllm.model_executor.models.qwen3_vl': SimpleNamespace(Qwen3VLForConditionalGeneration=Vision),
      'vllm.model_executor.models.qwen3': SimpleNamespace(Qwen3ForCausalLM=Qwen3),
    }
    for name, module in modules.items():monkeypatch.setitem(sys.modules,name,module)
    owner=Qwen3()
    if problem=='quant':config.quant_config=object()
    elif problem=='runner':mc.runner_type='generate'
    elif problem=='convert':mc.convert_type='embed'
    elif problem=='dtype':mc.dtype='torch.bfloat16'
    elif problem=='architecture':hf.architectures=['Qwen3ForCausalLM']
    elif problem in ('model_type', 'num_labels', 'hidden_size', 'num_hidden_layers', 'vocab_size'):
        setattr(hf,problem,'unsupported')
    elif problem in ('classifier_from_token','method'):setattr(hf,problem,'conversion')
    elif problem=='other_model':owner=Module()
    actual=product._scope(owner,(Logits,Head))
    assert actual == ((Logits,Head,Method) if problem is None else None)


@pytest.mark.parametrize('problem', [None, 'quant', 'runner', 'convert', 'dtype',
    'head_dtype', 'architecture', 'model_type', 'hidden_size', 'num_hidden_layers',
    'vocab_size', 'num_attention_heads', 'num_key_value_heads', 'reward_token_id',
    'tied', 'missing_tied', 'tp', 'pp', 'missing_parallel', 'other_owner', 'subclass',
    'init_source', 'init_signature'])
def test_internlm_token_reward_scope_is_exact_and_guarded(monkeypatch, problem):
    class Qwen3: pass
    class Vision: pass
    class InternLM:
        def __init__(self, *, vllm_config=None, prefix='', model_type=None): pass
    class Derived(InternLM): pass
    hf = SimpleNamespace(architectures=['InternLM2ForRewardModel'],
        model_type='internlm2', hidden_size=2048, num_hidden_layers=24,
        vocab_size=92544, num_attention_heads=16, num_key_value_heads=8,
        reward_token_id=92527, tie_word_embeddings=False)
    mc = SimpleNamespace(runner_type='pooling', convert_type='none',
        dtype='torch.float32', head_dtype='torch.float32', hf_config=hf)
    parallel = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    config = SimpleNamespace(model_config=mc, quant_config=None, parallel_config=parallel)
    monkeypatch.setattr(product, 'jt', SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name:SimpleNamespace(enabled=True, evidence={'build_backend':'cuda'}))))
    modules = {
      'vllm.config': SimpleNamespace(get_current_vllm_config_or_none=lambda:config),
      'vllm.model_executor.layers.logits_processor': SimpleNamespace(LogitsProcessor=Logits),
      'vllm.model_executor.layers.vocab_parallel_embedding': SimpleNamespace(
          ParallelLMHead=Head, UnquantizedEmbeddingMethod=Method),
      'vllm.model_executor.models.qwen3_vl': SimpleNamespace(Qwen3VLForConditionalGeneration=Vision),
      'vllm.model_executor.models.qwen3': SimpleNamespace(Qwen3ForCausalLM=Qwen3),
      'vllm.model_executor.models.internlm2': SimpleNamespace(InternLM2ForRewardModel=InternLM),
    }
    for name, module in modules.items(): monkeypatch.setitem(sys.modules, name, module)
    original_source = product.inspect.getsource(InternLM.__init__)
    monkeypatch.setattr(product, '_INTERNLM_INIT_SOURCE',
        product.hashlib.sha256(original_source.encode()).hexdigest())
    owner = InternLM()
    if problem == 'quant': config.quant_config = object()
    elif problem == 'runner': mc.runner_type = 'generate'
    elif problem == 'convert': mc.convert_type = 'classify'
    elif problem in ('dtype', 'head_dtype'): setattr(mc, problem, 'torch.bfloat16')
    elif problem == 'architecture': hf.architectures = ['InternLM2ForCausalLM']
    elif problem in ('model_type', 'hidden_size', 'num_hidden_layers', 'vocab_size',
                     'num_attention_heads', 'num_key_value_heads', 'reward_token_id'):
        setattr(hf, problem, 'unsupported')
    elif problem == 'tied': hf.tie_word_embeddings = True
    elif problem == 'missing_tied': del hf.tie_word_embeddings
    elif problem == 'tp': parallel.tensor_parallel_size = 2
    elif problem == 'pp': parallel.pipeline_parallel_size = 2
    elif problem == 'missing_parallel': del config.parallel_config
    elif problem == 'other_owner': owner = Module()
    elif problem == 'subclass': owner = Derived()
    elif problem == 'init_source': monkeypatch.setattr(product, '_INTERNLM_INIT_SOURCE', 'drift')
    elif problem == 'init_signature':
        monkeypatch.setattr(InternLM, '__init__', lambda self:None)
    if problem in ('init_source', 'init_signature'):
        with pytest.raises(RuntimeError, match='initializer source/signature'):
            product._scope(owner, (Logits, Head))
    else:
        actual = product._scope(owner, (Logits, Head))
        assert actual == ((Logits, Head, Method) if problem is None else None)


def test_discard_context_preserves_real_embedding_and_scalar_head(fixture):
    _, module = fixture
    owner = Module()
    embedding, scalar_head = Module(), Module()
    embedding.weight = Parameter()
    scalar_head.weight = Parameter()
    kept = (embedding.weight, scalar_head.weight)
    discarded = Head()
    with runtime_hook(('pooling-output', uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        with module.no_init_weights(owner, lambda h:('placeholder', h), targets=(Logits, Head)):
            owner.assign('tok_embeddings', embedding)
            owner.assign('output', discarded)
            owner.assign('v_head', scalar_head)
        assert owner.assigned['tok_embeddings'] is embedding
        assert owner.assigned['v_head'] is scalar_head
        assert (embedding.weight, scalar_head.weight) == kept
        assert owner.assigned['output'] == ('placeholder', discarded)


@pytest.mark.parametrize('problem', [None, 'explicit_fp32_head', 'quant', 'runner',
    'convert', 'dtype', 'head_dtype', 'tp', 'pp', 'missing_parallel', 'architecture',
    'model_type', 'flag', 'tokens', 'method', 'num_labels', 'hidden_size',
    'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'head_dim',
    'intermediate_size', 'vocab_size', 'tied', 'other_owner', 'targets',
    'disabled_cuda', 'other_build', 'helper_source', 'helper_signature',
    'init_source', 'init_signature'])
def test_qwen_reranker_scope_preserves_original_two_token_loader(monkeypatch, problem):
    class Qwen3:
        def __init__(self, *, vllm_config=None, prefix=''): pass
    class Vision: pass
    def make_pooling(orig_cls): pass
    def load_two(model, weights): pass
    def seq_load(model, weights): pass
    helpers = SimpleNamespace(_create_pooling_model_cls=make_pooling,
        load_weights_using_from_2_way_softmax=load_two, seq_cls_model_loader=seq_load)
    hf = SimpleNamespace(architectures=['Qwen3ForSequenceClassification'],
        model_type='qwen3', is_original_qwen3_reranker=True,
        classifier_from_token=['no', 'yes'], method='from_2_way_softmax',
        num_labels=1, hidden_size=1024, num_hidden_layers=28,
        num_attention_heads=16, num_key_value_heads=8, head_dim=128,
        intermediate_size=3072, vocab_size=151669, tie_word_embeddings=True)
    mc = SimpleNamespace(runner_type='pooling', convert_type='classify',
        dtype='torch.float32', head_dtype=None, hf_config=hf)
    config = SimpleNamespace(model_config=mc, quant_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1))
    cap = SimpleNamespace(enabled=True, evidence={'build_backend':'cuda'})
    monkeypatch.setattr(product, 'jt', SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name:cap)))
    modules = {
      'vllm.config': SimpleNamespace(get_current_vllm_config_or_none=lambda:config),
      'vllm.model_executor.layers.logits_processor': SimpleNamespace(LogitsProcessor=Logits),
      'vllm.model_executor.layers.vocab_parallel_embedding': SimpleNamespace(
          ParallelLMHead=Head, UnquantizedEmbeddingMethod=Method),
      'vllm.model_executor.models.qwen3_vl': SimpleNamespace(Qwen3VLForConditionalGeneration=Vision),
      'vllm.model_executor.models.qwen3': SimpleNamespace(Qwen3ForCausalLM=Qwen3),
      'vllm.model_executor.models': SimpleNamespace(adapters=helpers),
    }
    for name, module in modules.items(): monkeypatch.setitem(sys.modules, name, module)
    sources = {name:(tuple(product.inspect.signature(getattr(helpers,name)).parameters),
        product.hashlib.sha256(product.inspect.getsource(getattr(helpers,name)).encode()).hexdigest())
        for name in product._QWEN_RERANKER_SOURCES}
    monkeypatch.setattr(product, '_QWEN_RERANKER_SOURCES', sources)
    monkeypatch.setattr(product, '_QWEN_INIT_SOURCE',
        product.hashlib.sha256(product.inspect.getsource(Qwen3.__init__).encode()).hexdigest())
    owner, targets = Qwen3(), (Logits, Head)
    if problem == 'explicit_fp32_head': mc.head_dtype = 'torch.float32'
    elif problem == 'quant': config.quant_config = object()
    elif problem == 'runner': mc.runner_type = 'generate'
    elif problem == 'convert': mc.convert_type = 'embed'
    elif problem in ('dtype', 'head_dtype'): setattr(mc, problem, 'torch.bfloat16')
    elif problem in ('tp', 'pp'):
        setattr(config.parallel_config, 'tensor_parallel_size' if problem=='tp' else 'pipeline_parallel_size', 2)
    elif problem == 'missing_parallel': del config.parallel_config
    elif problem == 'architecture': hf.architectures = ['Qwen3ForCausalLM']
    elif problem == 'flag': hf.is_original_qwen3_reranker = False
    elif problem == 'tokens': hf.classifier_from_token = ['yes', 'no']
    elif problem == 'method': hf.method = 'no_post_processing'
    elif problem == 'tied': hf.tie_word_embeddings = False
    elif problem in ('model_type', 'num_labels', 'hidden_size', 'num_hidden_layers',
        'num_attention_heads', 'num_key_value_heads', 'head_dim', 'intermediate_size', 'vocab_size'):
        setattr(hf, problem, 'unsupported')
    elif problem == 'other_owner': owner = Module()
    elif problem == 'targets': targets = (Head,)
    elif problem == 'disabled_cuda': cap.enabled = False
    elif problem == 'other_build': cap.evidence['build_backend'] = 'cpu'
    elif problem == 'helper_source': sources['_create_pooling_model_cls'] = (('orig_cls',), 'drift')
    elif problem == 'helper_signature': helpers.load_weights_using_from_2_way_softmax = lambda model:None
    elif problem == 'init_source': monkeypatch.setattr(product, '_QWEN_INIT_SOURCE', 'drift')
    elif problem == 'init_signature': Qwen3.__init__ = lambda self:None
    if problem in ('helper_source', 'helper_signature', 'init_source', 'init_signature'):
        with pytest.raises(RuntimeError, match='source/signature'):
            product._scope(owner, targets)
    else:
        actual = product._scope(owner, targets)
        assert actual == ((Logits, Head, Method) if problem in (None, 'explicit_fp32_head') else None)


def test_reranker_real_lm_head_created_after_discard_context_is_untouched(fixture):
    _, module = fixture
    owner = Module()
    embedding_weight = Parameter()
    initial_head, real_loader_head = Head(), Head()
    initial_head.params['weight'] = embedding_weight
    real_loader_head.params['weight'] = embedding_weight
    with runtime_hook(('pooling-output', uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        with module.no_init_weights(owner, lambda h:('placeholder',h), targets=(Logits,Head)):
            owner.assign('lm_head', initial_head)
        assert initial_head.params['weight'] is not embedding_weight
        owner.assign('lm_head', real_loader_head)
        assert owner.assigned['lm_head'] is real_loader_head
        assert real_loader_head.params['weight'] is embedding_weight
        assert HOOKS == []


@pytest.mark.parametrize('fail_second', [False, True])
def test_tied_head_double_assignment_and_failure_restores_shared_owner(fixture, fail_second):
    _, module = fixture
    owner, head = Module(), Head()
    initial, embedding = head.params['weight'], Parameter()
    embedding_state = vars(embedding).copy()
    class Placeholder:
        def __init__(self, delegated): self.module = delegated
        def __getattr__(self, name): return getattr(self.module, name)
    count = []
    def placeholder(value):
        count.append(value)
        if fail_second and len(count)==2: raise ValueError('second discard failure')
        return Placeholder(value)
    with runtime_hook(('pooling-output', uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        try:
            with module.no_init_weights(owner, placeholder, targets=(Logits,Head)):
                owner.assign('lm_head', head)
                assert owner.assigned['lm_head'].module is head
                head.register_parameter('weight', embedding)
                owner.assign('lm_head', head)
        except ValueError as exc:
            assert fail_second and str(exc)=='second discard failure'
        assert len(count)==2 and vars(embedding)==embedding_state
        assert head.params['weight'] is initial if fail_second else head.params['weight'] is not embedding
        assert HOOKS == []


def test_partial_parameter_installation_failure_restores_all_references(fixture, monkeypatch):
    torch, _ = fixture
    head = Head()
    head.params['bias'] = Parameter()
    head.params['bias']._shape = (3,)
    previous = head.params.copy()
    register = head.register_parameter
    armed = [True]
    def fail_once(name, value):
        if name == 'bias' and armed[0]:
            armed[0] = False
            raise RuntimeError('partial parameter publication failed')
        register(name, value)
    monkeypatch.setattr(head, 'register_parameter', fail_once)
    with pytest.raises(RuntimeError, match='partial parameter publication failed'):
        product._replace_discarded_head(head, torch, (Logits, Head, Method))
    assert all(head.params[name] is old for name, old in previous.items())


@pytest.mark.parametrize('problem', [None, 'backend', 'disabled', 'targets',
    'reversed_targets', 'config', 'model_config', 'runner', 'quant', 'model_quant'])
def test_public_pooling_scope_preserves_execution_boundaries(monkeypatch, problem):
    cap = SimpleNamespace(enabled=True, evidence={'build_backend':'cuda'})
    mc = SimpleNamespace(runner_type='pooling')
    config = SimpleNamespace(model_config=mc, quant_config=None)
    current = [config]
    monkeypatch.setattr(product, 'jt', SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name:cap)))
    modules = {
      'vllm.config': SimpleNamespace(get_current_vllm_config_or_none=lambda:current[0]),
      'vllm.model_executor.layers.logits_processor': SimpleNamespace(LogitsProcessor=Logits),
      'vllm.model_executor.layers.vocab_parallel_embedding': SimpleNamespace(
          ParallelLMHead=Head, UnquantizedEmbeddingMethod=Method),
    }
    for name, module in modules.items():monkeypatch.setitem(sys.modules,name,module)
    targets = (Logits, Head)
    if problem=='backend':cap.evidence['build_backend']='acl'
    elif problem=='disabled':cap.enabled=False
    elif problem=='targets':targets=(Head,)
    elif problem=='reversed_targets':targets=(Head,Logits)
    elif problem=='config':current[0]=None
    elif problem=='model_config':config.model_config=None
    elif problem=='runner':mc.runner_type='generate'
    elif problem=='quant':config.quant_config=object()
    elif problem=='model_quant':mc.quantization='gptq'
    assert product._scope(Module(), targets) == ((Logits,Head,Method) if problem is None else None)


@pytest.mark.parametrize('model', ['local-arbitrary-classifier', 'vendor/new-embedding',
    'nvidia/llama-nemotron-rerank-1b-v2', 'Qwen/Qwen3-Embedding'])
@pytest.mark.parametrize('dtype', ['torch.float32','torch.float16','torch.bfloat16'])
def test_discard_contract_does_not_select_model_identity_or_dimensions(monkeypatch, model, dtype):
    mc=SimpleNamespace(runner_type='pooling', model=model, revision='new-revision',
        dtype=dtype, convert_type='none', hf_config=SimpleNamespace(
            hidden_size=17, num_hidden_layers=3, vocab_size=257))
    config=SimpleNamespace(model_config=mc,quant_config=None)
    monkeypatch.setattr(product,'jt',SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name:SimpleNamespace(enabled=True,evidence={'build_backend':'cuda'}))))
    for name,module in {
      'vllm.config':SimpleNamespace(get_current_vllm_config_or_none=lambda:config),
      'vllm.model_executor.layers.logits_processor':SimpleNamespace(LogitsProcessor=Logits),
      'vllm.model_executor.layers.vocab_parallel_embedding':SimpleNamespace(
          ParallelLMHead=Head,UnquantizedEmbeddingMethod=Method),
    }.items():monkeypatch.setitem(sys.modules,name,module)
    assert product._scope(Module(),(Logits,Head)) == (Logits,Head,Method)


@pytest.mark.parametrize('fail', [False, True])
def test_unknown_model_uses_real_public_scope_and_restores_tied_embedding(fixture, monkeypatch, fail):
    _, module=fixture
    monkeypatch.setattr(product,'_scope',_PUBLIC_SCOPE)
    mc=SimpleNamespace(runner_type='pooling', model='arbitrary/new-classifier',
        revision='not-in-a-whitelist', hf_config=SimpleNamespace(hidden_size=17))
    config=SimpleNamespace(model_config=mc,quant_config=None)
    monkeypatch.setattr(product,'jt',SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name:SimpleNamespace(enabled=True,evidence={'build_backend':'cuda'}))))
    for name,value in {
      'vllm.config':SimpleNamespace(get_current_vllm_config_or_none=lambda:config),
      'vllm.model_executor.layers.logits_processor':SimpleNamespace(LogitsProcessor=Logits),
      'vllm.model_executor.layers.vocab_parallel_embedding':SimpleNamespace(
          ParallelLMHead=Head,UnquantizedEmbeddingMethod=Method),
    }.items():monkeypatch.setitem(sys.modules,name,value)
    owner,head=Module(),Head()
    embedding=head.params['weight']
    before=vars(embedding).copy()
    with runtime_hook(('pooling-output',uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        try:
            with module.no_init_weights(owner,lambda h:h,targets=(Logits,Head)):
                owner.assign('head',head)
                assert head.params['weight'] is not embedding
                head.register_parameter('weight',embedding)
                owner.assign('head',head)
                assert head.params['weight'] is not embedding
                if fail:raise ValueError('abort after tie')
        except ValueError as exc:
            assert fail and str(exc)=='abort after tie'
    assert vars(embedding)==before
    if fail:assert head.params['weight'] is embedding
    assert HOOKS==[]


def test_rag_discard_releases_unshared_weight_without_touching_checkpoint_loader(fixture):
    """PR68's memory/loader requirement survives the public placeholder path."""
    import gc
    import weakref
    _, module = fixture
    owner, head = Module(), Head()
    embedding = Parameter()
    checkpoint_calls = []
    embedding.weight_loader = lambda param, value: checkpoint_calls.append((param, value))
    discarded_reference = weakref.ref(head.params['weight'])
    loader = head.params['weight'].weight_loader
    class Placeholder:
        def __init__(self, child): self.module = child
        def __getattr__(self, name): return getattr(self.module, name)
    with runtime_hook(('pooling-output', uuid4().hex)):
        product.patch_pooling_output_metadata(module)
        with module.no_init_weights(owner, Placeholder, targets=(Logits, Head)):
            owner.assign('lm_head', head)
        gc.collect()
        assert discarded_reference() is None
        assert owner.assigned['lm_head'].module is head
        assert head.params['weight'].weight_loader is loader
        assert checkpoint_calls == []
        payload = object()
        embedding.weight_loader(embedding, payload)
        assert checkpoint_calls == [(embedding, payload)]
        assert HOOKS == []


@pytest.mark.parametrize('problem', [None, 'quantized', 'generation', 'classification', 'reranker', 'wrong_owner'])
def test_embedding_conversion_discards_only_causal_head(monkeypatch, problem):
    class Causal: pass
    class Vision: pass
    hf = SimpleNamespace(architectures=['Qwen3ForCausalLM'], model_type='qwen3',
                         tie_word_embeddings=True)
    mc = SimpleNamespace(runner_type='pooling', convert_type='embed', hf_config=hf)
    cfg = SimpleNamespace(model_config=mc, quant_config=None)
    owner = Causal()
    if problem == 'quantized': mc.quantization = 'gptq'
    if problem == 'generation': mc.runner_type = 'generate'
    if problem == 'classification': hf.architectures = ['Qwen3ForSequenceClassification']
    if problem == 'reranker': hf.is_original_qwen3_reranker = True
    if problem == 'wrong_owner': owner = Module()
    cap = SimpleNamespace(enabled=True, evidence={'build_backend': 'cuda'})
    monkeypatch.setattr(product, 'jt', SimpleNamespace(capability=SimpleNamespace(
        accelerator=lambda name: cap)))
    for name, module in {
        'vllm.config': SimpleNamespace(get_current_vllm_config_or_none=lambda: cfg),
        'vllm.model_executor.layers.logits_processor': SimpleNamespace(LogitsProcessor=Logits),
        'vllm.model_executor.layers.vocab_parallel_embedding': SimpleNamespace(
            ParallelLMHead=Head, UnquantizedEmbeddingMethod=Method),
        'vllm.model_executor.models.qwen3_vl': SimpleNamespace(Qwen3VLForConditionalGeneration=Vision),
        'vllm.model_executor.models.qwen3': SimpleNamespace(Qwen3ForCausalLM=Causal),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    assert product._scope(owner, (Logits, Head)) == ((Logits, Head, Method) if problem is None else None)

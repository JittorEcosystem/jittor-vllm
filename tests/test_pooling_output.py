"""Host control contracts; actual CPU/CUDA evidence is recorded separately."""
import linecache
from contextlib import contextmanager
from types import SimpleNamespace, ModuleType
from uuid import uuid4
import sys
import pytest
from jittor_vllm import pooling_output as product
from jittor.compat.transaction import runtime_hook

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

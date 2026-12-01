"""Local CUDA boundaries; not an official model or Score acceptance test."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get('QWEN_RERANKER_FIXED_MODEL'),
    reason='requires the frozen local original Qwen reranker configuration')


def test_initial_metadata_context_and_original_real_two_token_loader(tmp_path):
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (init_distributed_environment,
        initialize_model_parallel, destroy_model_parallel, destroy_distributed_environment)
    from vllm.model_executor.models import adapters, utils
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm.model_executor.layers.linear import ReplicatedLinear
    cfg = EngineArgs(model=os.environ['QWEN_RERANKER_FIXED_MODEL'],
        runner='pooling', dtype='float32', tensor_parallel_size=1,
        enforce_eager=True, max_model_len=512, gpu_memory_utilization=.20,
        max_num_seqs=4, max_num_batched_tokens=512, enable_prefix_caching=False,
        async_scheduling=False, seed=7,
        attention_config={'backend':'TRITON_ATTN'},
        hf_overrides={'architectures':['Qwen3ForSequenceClassification'],
            'classifier_from_token':['no','yes'],
            'is_original_qwen3_reranker':True}).create_engine_config()
    hf = cfg.model_config.hf_config
    # These fields must be produced by the original public configuration path.
    assert (hf.method, hf.classifier_from_token, hf.num_labels,
        hf.is_original_qwen3_reranker, hf.vocab_size) == (
        'from_2_way_softmax', ['no','yes'], 1, True, 151669)
    assert cfg.model_config.head_dtype is None or cfg.model_config.head_dtype == torch.float32
    init_distributed_environment(world_size=1, rank=0,
        distributed_init_method='file://'+str(tmp_path/'dist'), local_rank=0,
        backend='nccl')
    try:
        with set_current_vllm_config(cfg):
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        with set_current_vllm_config(cfg), torch.device('cuda'), torch.no_grad():
            owner = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
            torch.nn.Module.__init__(owner)
            embedding = VocabParallelEmbedding(10000, 8, params_dtype=torch.float32)
            embedding.weight.data.fill_(.25)
            ptr = embedding.weight.data_ptr()
            before = embedding.weight.detach().clone()
            with utils.no_init_weights(owner, lambda m:utils.StageMissingLayer('output',m),
                    targets=(LogitsProcessor,ParallelLMHead)):
                owner.lm_head = ParallelLMHead(10000,8, params_dtype=torch.float32)
                owner.lm_head = owner.lm_head.tie_weights(embedding)
            assert embedding.weight.data_ptr() == ptr
            torch.testing.assert_close(embedding.weight, before, rtol=0, atol=0)
            assert isinstance(owner.lm_head, utils.StageMissingLayer)
            with pytest.raises((RuntimeError, NotImplementedError)):
                owner.lm_head(torch.ones((1,8),device='cuda'))
            # A real post-context head must retain real CUDA storage, not metadata.
            owner.lm_head = ParallelLMHead(10000,8, params_dtype=torch.float32)
            owner.lm_head = owner.lm_head.tie_weights(embedding)
            assert isinstance(owner.lm_head, ParallelLMHead)
            assert owner.lm_head.weight is embedding.weight
            del owner.lm_head

            # Exercise the original pinned loader on a small real CUDA checkpoint.
            # Only this local wrapper is small; the official model/data are not changed.
            class SmallConversion(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.vllm_config = cfg
                    self.config = SimpleNamespace(vocab_size=10000,hidden_size=8,
                        tie_word_embeddings=True,classifier_from_token=['no','yes'])
                    self.config.get_text_config=lambda:self.config
                    self.model = torch.nn.Module()
                    self.model.embed_tokens = embedding
                    self.score = ReplicatedLinear(8,1,bias=False,
                        params_dtype=torch.float32,quant_config=None)
                    self.observed_tied = False
                def _load_pooling_model_weights(self, weights):
                    assert isinstance(self.lm_head, ParallelLMHead)
                    assert self.lm_head.weight is self.model.embed_tokens.weight
                    self.observed_tied = True
                    for name, value in weights:
                        assert name == 'model.embed_tokens.weight'
                        self.model.embed_tokens.weight_loader(self.model.embed_tokens.weight,value)
                    return {'model.embed_tokens.weight'}
            model = SmallConversion()
            checkpoint = torch.arange(80000,device='cuda',dtype=torch.float32).reshape(10000,8)/128
            expected = checkpoint[[9693]].float()-checkpoint[[2152]].float()
            returned = adapters.load_weights_using_from_2_way_softmax(model,
                iter([('model.embed_tokens.weight',checkpoint)]))
            assert model.observed_tied and not hasattr(model,'lm_head')
            assert 'score.weight' in returned
            assert model.model.embed_tokens.weight.data_ptr() == ptr
            torch.testing.assert_close(model.score.weight,expected,rtol=0,atol=0)
            torch.testing.assert_close(model.model.embed_tokens.weight[:10000],checkpoint,rtol=0,atol=0)
            # Constructor failure restores the discarded head's parameter reference.
            head = ParallelLMHead(10000,8,params_dtype=torch.float32)
            saved = head.weight
            with pytest.raises(ValueError,match='intentional local boundary failure'):
                with utils.no_init_weights(owner,lambda m:utils.StageMissingLayer('output',m),
                        targets=(LogitsProcessor,ParallelLMHead)):
                    owner.lm_head = head
                    raise ValueError('intentional local boundary failure')
            if os.environ.get('QWEN_RERANKER_ROLE') == 'jittor':
                assert head.weight is saved
            owner.lm_head = ParallelLMHead(10000,8,params_dtype=torch.float32)
            assert owner.lm_head.weight.device.type == 'cuda'
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()

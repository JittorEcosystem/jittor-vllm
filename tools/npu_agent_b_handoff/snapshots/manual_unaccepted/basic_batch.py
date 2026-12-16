"""Four new original semantics; passive observation, never replacement math."""
import ast
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time
from passive_perf import observer_method
from pooler_batch import (CONTEXT_MODULES, COMPUTE_OPS as PRIOR_COMPUTE_OPS, PublicDeviceScope,
    PHYSICAL_DEVICE, EXPECTED_LOGICAL_DEVICE, PoolerObserver, canonical, parse_history, public_context_modules, require, validate_sdk_mapping,
    validate_card4_snapshot, STOP_POLICY, POST_ASSERT_MATH_RESULT_ROLES)

# Source-bound pinned native names; exact operation source gates still apply.
COMPUTE_OPS=(*PRIOR_COMPUTE_OPS,'mapped_matmul','matmul','matmul_trans_0','matmul_trans_1','reindex','reindex_reduce')
ROOT=Path(__file__).resolve().parents[1]
SITE=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages')
TEST_HEADS=ROOT/'upstream/vllm/tests/model_executor/layers/test_pooler_heads.py'
TEST_METHODS=ROOT/'upstream/vllm/tests/model_executor/layers/test_pooler_methods.py'
SEQ=SITE/'vllm/model_executor/layers/pooler/seqwise/heads.py'
TOK=SITE/'vllm/model_executor/layers/pooler/tokwise/heads.py'
METHODS=SITE/'vllm/model_executor/layers/pooler/seqwise/methods.py'
NODES=(
 'tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_projector',
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenClassifierPoolerHead::test_platt_scaling_combined',
 'tests/model_executor/layers/test_pooler_methods.py::TestCLSPool::test_extracts_first_token',
 'tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_list_input_gets_stacked',
)
SPECS={
 NODES[0]:dict(semantic='matrix_projection',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='EmbeddingPoolerHead',method='forward',implementation=SEQ,sites=[80],input_arg='pooled_data',local='x',roles={'input':[3,16],'weight':[8,16],'output':[3,8]}),
 NODES[1]:dict(semantic='affine_calibration',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.tokwise.heads',provider='TokenClassifierPoolerHead',method='forward_chunk',implementation=TOK,sites=[161,163],input_arg='pooled_data',local='x',roles={'input':[5,16],'output':[5,16]}),
 NODES[2]:dict(semantic='index_gather',official=TEST_METHODS,module='vllm.model_executor.layers.pooler.seqwise.methods',provider='CLSPool',method='forward',implementation=METHODS,sites=[47],input_arg='hidden_states',local='hidden',roles={'input':[5,2],'output':[2,2]}),
 NODES[3]:dict(semantic='list_stack',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='EmbeddingPoolerHead',method='forward',implementation=SEQ,sites=[72],input_arg='pooled_data',local='tensors',roles={'input0':[16],'input1':[16],'input2':[16],'output':[3,16]}),
}
ARITHMETIC_NODES=(
 'tests/model_executor/layers/test_pooler_heads.py::TestClassifierPoolerHead::test_logit_mean',
 'tests/model_executor/layers/test_pooler_heads.py::TestClassifierPoolerHead::test_logit_sigma',
)
SPECS.update({
 ARITHMETIC_NODES[0]:dict(semantic='score_center',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='ClassifierPoolerHead',method='forward',implementation=SEQ,sites=[181],input_arg='pooled_data',local='x',roles={'input':[3,16],'output':[3,16]}),
 ARITHMETIC_NODES[1]:dict(semantic='score_scale',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='ClassifierPoolerHead',method='forward',implementation=SEQ,sites=[183],input_arg='pooled_data',local='x',roles={'input':[3,16],'output':[3,16]}),
})
LINEAR_HEAD_NODES=(
 'tests/model_executor/layers/test_pooler_heads.py::TestClassifierPoolerHead::test_classifier',
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenClassifierPoolerHead::test_classifier',
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenEmbeddingPoolerHead::test_projector',
)
SPECS.update({
 LINEAR_HEAD_NODES[0]:dict(semantic='sequence_classification',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='ClassifierPoolerHead',method='forward',implementation=SEQ,sites=[174],input_arg='pooled_data',local='x',weight_attr='classifier',roles={'input':[3,16],'weight':[3,16],'output':[3,3]}),
 LINEAR_HEAD_NODES[1]:dict(semantic='token_classification',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.tokwise.heads',provider='TokenClassifierPoolerHead',method='forward_chunk',implementation=TOK,sites=[154],input_arg='pooled_data',local='x',weight_attr='classifier',roles={'input':[5,16],'weight':[3,16],'output':[5,3]}),
 LINEAR_HEAD_NODES[2]:dict(semantic='token_embedding_projection',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.tokwise.heads',provider='TokenEmbeddingPoolerHead',method='forward_chunk',implementation=TOK,sites=[89],input_arg='pooled_data',local='x',weight_attr='projector',roles={'input':[5,16],'weight':[8,16],'output':[5,8]}),
})
NODES=(*NODES,*ARITHMETIC_NODES,*LINEAR_HEAD_NODES)
# Fixed next batch; no original input, assertion or implementation changes.
ACT_TEST=ROOT/'upstream/vllm/tests/model_executor/layers/test_pooler_activations.py'
ACT=SITE/'vllm/model_executor/layers/pooler/activations.py'
SAMPLER_TEST=ROOT/'upstream/vllm/tests/v1/sample/test_sampler.py'
SAMPLER=SITE/'vllm/v1/sample/sampler.py'
BAD_WORDS=SITE/'vllm/v1/sample/ops/bad_words.py'
NEW_POOLER_NODES=(
 'tests/model_executor/layers/test_pooler_activations.py::TestPoolerClassify::test_infers_from_shape_when_num_labels_none',
 'tests/model_executor/layers/test_pooler_heads.py::TestClassifierPoolerHead::test_list_input_gets_stacked',
 'tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_projector_then_matryoshka',
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenEmbeddingPoolerHead::test_projector_then_matryoshka',
)
SPECS.update({
 NEW_POOLER_NODES[0]:dict(semantic='softmax_inferred_shape',official=ACT_TEST,module='vllm.model_executor.layers.pooler.activations',provider='PoolerClassify',method='forward_chunk',implementation=ACT,sites=[142],input_arg='pooled_data',local='x',roles={'input':[2,5],'output':[2,5]}),
 NEW_POOLER_NODES[1]:dict(semantic='list_stack',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='ClassifierPoolerHead',method='forward',implementation=SEQ,sites=[167],input_arg='pooled_data',local='tensors',roles={'input0':[16],'input1':[16],'input2':[16],'output':[3,16]}),
 NEW_POOLER_NODES[2]:dict(semantic='sequence_projection_view',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider='EmbeddingPoolerHead',method='forward',implementation=SEQ,sites=[80],input_arg='pooled_data',local='x',weight_attr='projector',roles={'input':[3,16],'weight':[8,16],'output':[3,4]}),
 NEW_POOLER_NODES[3]:dict(semantic='token_projection_view',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.tokwise.heads',provider='TokenEmbeddingPoolerHead',method='forward_chunk',implementation=TOK,sites=[89],input_arg='pooled_data',local='x',weight_attr='projector',roles={'input':[5,16],'weight':[8,16],'output':[5,4]}),
})
BAD_WORDS_NODES=tuple(f'tests/v1/sample/test_sampler.py::test_sampler_bad_words[bad_words_lengths{k}-{batch}-cuda:0]' for k in range(3) for batch in (1,2,32))
for k,lengths in enumerate(((1,),(1,3),(2,2))):
 for index,batch in enumerate((1,2,32)):
  node=BAD_WORDS_NODES[k*3+index]
  SPECS[node]=dict(semantic=f'bad_words_{k}_batch{batch}',official=SAMPLER_TEST,module='vllm.v1.sample.sampler',provider='Sampler',method='apply_logits_processors',implementation=BAD_WORDS,provider_implementation=SAMPLER,sites=[27],input_arg='logits',local='fake_logits',roles={'input':[batch,1024],'output':[batch,1024]},callspec=dict(device='cuda:0',batch_size=batch,bad_words_lengths=lengths),early_line=443,original_inplace=True)
NEXT_NODES=(*NEW_POOLER_NODES,*BAD_WORDS_NODES)
NODES=(*NODES,*NEXT_NODES)
# Remaining continuous segment: exact original penalties and allowed-mask parameters.
CONTINUOUS_SCOPE=[('tests/v1/sample/test_sampler.py::test_sampler_presence_penalty[-2.0-1-cuda:0]', {'presence_penalty': -2.0, 'batch_size': 1, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_presence_penalty[-2.0-2-cuda:0]', {'presence_penalty': -2.0, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_presence_penalty[-2.0-32-cuda:0]', {'presence_penalty': -2.0, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_presence_penalty[2.0-2-cuda:0]', {'presence_penalty': 2.0, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_presence_penalty[2.0-32-cuda:0]', {'presence_penalty': 2.0, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_frequency_penalty[-2.0-1-cuda:0]', {'frequency_penalty': -2.0, 'batch_size': 1, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_frequency_penalty[-2.0-2-cuda:0]', {'frequency_penalty': -2.0, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_frequency_penalty[-2.0-32-cuda:0]', {'frequency_penalty': -2.0, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_frequency_penalty[2.0-2-cuda:0]', {'frequency_penalty': 2.0, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_frequency_penalty[2.0-32-cuda:0]', {'frequency_penalty': 2.0, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_repetition_penalty[0.1-1-cuda:0]', {'repetition_penalty': 0.1, 'batch_size': 1, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_repetition_penalty[0.1-2-cuda:0]', {'repetition_penalty': 0.1, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_repetition_penalty[0.1-32-cuda:0]', {'repetition_penalty': 0.1, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_repetition_penalty[1.9-2-cuda:0]', {'repetition_penalty': 1.9, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_repetition_penalty[1.9-32-cuda:0]', {'repetition_penalty': 1.9, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[0-1-cuda:0]', {'num_allowed_token_ids': 0, 'batch_size': 1, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[0-2-cuda:0]', {'num_allowed_token_ids': 0, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[0-32-cuda:0]', {'num_allowed_token_ids': 0, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[1-2-cuda:0]', {'num_allowed_token_ids': 1, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[1-32-cuda:0]', {'num_allowed_token_ids': 1, 'batch_size': 32, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[2-2-cuda:0]', {'num_allowed_token_ids': 2, 'batch_size': 2, 'device': 'cuda:0'}), ('tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[2-32-cuda:0]', {'num_allowed_token_ids': 2, 'batch_size': 32, 'device': 'cuda:0'})]
UTILS=SITE/'vllm/model_executor/layers/utils.py'
_TREE=ast.parse(SAMPLER_TEST.read_text())
for node,params in CONTINUOUS_SCOPE:
 fn_name=node.split('::')[1].split('[')[0]
 fn=next(x for x in _TREE.body if isinstance(x,ast.FunctionDef) and x.name==fn_name)
 batch=params['batch_size'];is_allowed='num_allowed_token_ids' in params
 if is_allowed:
  expected=[410]+([406] if params['num_allowed_token_ids']>0 else [])+([400] if batch>1 else [])
  spec=dict(semantic=f'allowed_{params["num_allowed_token_ids"]}_batch{batch}',method='apply_logits_processors',implementation=SAMPLER,sites=[394],roles={'input':[batch,1024],'mask':[batch,1024],'output':[batch,1024]},role_dtypes={'mask':'torch.bool'},early_line=402,early_mode='first_scalar',kind='allowed',required_assertion_lines=sorted(expected))
 else:
  key=next(k for k in params if k.endswith('_penalty'));value=params[key];threshold=1 if key=='repetition_penalty' else 0
  branch=next(x for x in ast.walk(fn) if isinstance(x,ast.If) and isinstance(x.test,ast.Compare) and isinstance(x.test.left,ast.Name) and x.test.left.id==key)
  selected=branch.body if value>threshold else branch.orelse[0].body
  expected=sorted(x.lineno for z in selected for x in ast.walk(z) if isinstance(x,ast.Assert))
  cpu_index=next(i for i,x in enumerate(fn.body) if isinstance(x,ast.Assign) and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Attribute) and x.value.func.attr=='cpu')
  edge=fn.body[cpu_index+1].lineno
  spec=dict(semantic=f'{key}_{value}_batch{batch}',method='apply_penalties',implementation=UTILS,sites=[88],roles={'input':[batch,1024],'output':[batch,1024]},early_line=edge,early_mode='post_cpu',kind='penalty',provider_static=True,required_assertion_lines=expected)
 SPECS[node]=dict(spec,official=SAMPLER_TEST,module='vllm.v1.sample.sampler',provider='Sampler',provider_implementation=SAMPLER,input_arg='logits',local='fake_logits',callspec=params,original_inplace=True)
CONTINUOUS_NODES=tuple(n for n,_ in CONTINUOUS_SCOPE)
NODES=(*NODES,*CONTINUOUS_NODES)
# Native lm_head dtype tests retain all original fixtures, mocks and assertions.
HEAD_DTYPE_TEST=ROOT/'upstream/vllm/tests/v1/sample/test_head_dtype.py'
LOGITS_PROCESSOR=SITE/'vllm/model_executor/layers/logits_processor.py'
HEAD_DTYPE_NODES=tuple('tests/v1/sample/test_head_dtype.py::'+name for name in (
 'test_non_fp32_head_dtype_uses_cast_path',
 'test_head_dtype_equal_to_model_dtype_uses_quant_method',
 'test_fp32_head_runs_projection_in_fp32',
 'test_fp32_head_uses_mm_fast_path_on_device',
 'test_get_top_tokens_honors_head_dtype',
))
for index,node in enumerate(HEAD_DTYPE_NODES):
 output_dtype=('torch.float16' if index==0 else 'torch.bfloat16' if index==1 else 'torch.int64' if index==4 else 'torch.float32')
 SPECS[node]=dict(semantic=('head_cast_fp16','head_quant_dispatch_bf16','head_projection_fp32','head_mm_out_dtype','head_local_argmax')[index],official=HEAD_DTYPE_TEST,module='vllm.model_executor.layers.logits_processor',provider='LogitsProcessor',provider_implementation=LOGITS_PROCESSOR,method=('get_top_tokens' if index==4 else '_get_logits'),implementation=(HEAD_DTYPE_TEST if index==1 else LOGITS_PROCESSOR),sites=([90] if index==1 else [231,235] if index==4 else [174] if index==0 else [170] if index==3 else [170,174]),input_arg='hidden_states',weight_arg='lm_head',local='hidden_states',output_local=('top' if index==4 else 'logits'),roles={'input':[4,16],'weight':[64,16],'output':([4] if index==4 else [4,64])},role_dtypes={'input':'torch.bfloat16','weight':'torch.bfloat16','output':output_dtype},callspec={})
NODES=(*NODES,*HEAD_DTYPE_NODES)
# Remaining original scalar-Tensor Pooler mathematics; no new observer paths.
POOLER_MATH_SCOPE=(
 ('activations','TestPoolerMultiLabelClassify','test_output_in_zero_one','PoolerMultiLabelClassify','forward_chunk',[4,10],[4,10],115,None),
 ('activations','TestPoolerMultiLabelClassify','test_large_positive_maps_near_one','PoolerMultiLabelClassify','forward_chunk',[1,3],[1,3],115,None),
 ('activations','TestPoolerClassify','test_sigmoid_when_num_labels_lt_2','PoolerClassify','forward_chunk',[1,1],[1,1],139,None),
 ('activations','TestPoolerClassify','test_num_labels_zero_uses_sigmoid','PoolerClassify','forward_chunk',[1,3],[1,3],139,None),
 ('heads_seq','TestClassifierPoolerHead','test_platt_scaling_combined','ClassifierPoolerHead','forward',[3,16],[3,16],183,None),
 ('heads_seq','TestClassifierPoolerHead','test_classifier_then_platt_scaling','ClassifierPoolerHead','forward',[3,16],[3,3],183,'classifier'),
 ('heads_tok','TestTokenClassifierPoolerHead','test_logit_mean','TokenClassifierPoolerHead','forward_chunk',[5,16],[5,16],161,None),
 ('heads_tok','TestTokenClassifierPoolerHead','test_logit_sigma','TokenClassifierPoolerHead','forward_chunk',[5,16],[5,16],163,None),
 ('activations','TestPoolerNormalize','test_output_has_unit_norm','PoolerNormalize','forward_chunk',[4,128],[4,128],110,None),
 ('heads_seq_norm','TestEmbeddingPoolerHead','test_activation_uniform_true','EmbeddingPoolerHead','forward',[3,16],[3,16],110,None),
 ('heads_seq_norm','TestEmbeddingPoolerHead','test_matryoshka_then_activation','EmbeddingPoolerHead','forward',[3,16],[3,4],110,None),
 ('heads_seq_norm','TestClassifierPoolerHead','test_activation_uniform_true','ClassifierPoolerHead','forward',[3,16],[3,16],110,None),
 ('heads_tok_norm','TestTokenEmbeddingPoolerHead','test_activation_true','TokenEmbeddingPoolerHead','forward_chunk',[5,16],[5,16],110,None),
 ('heads_tok_norm','TestTokenEmbeddingPoolerHead','test_matryoshka_then_activation','TokenEmbeddingPoolerHead','forward_chunk',[5,16],[5,4],110,None),
)
POOLER_MATH_NODES=[]
for family,cls,fn,provider,method,input_shape,output_shape,site,weight in POOLER_MATH_SCOPE:
 official=ACT_TEST if family=='activations' else TEST_HEADS
 provider_source=ACT if family=='activations' else TOK if family.startswith('heads_tok') else SEQ
 module='vllm.model_executor.layers.pooler.'+('activations' if family=='activations' else 'tokwise.heads' if family.startswith('heads_tok') else 'seqwise.heads')
 node=str(official.relative_to(ROOT/'upstream/vllm'))+'::'+cls+'::'+fn
 roles={'input':input_shape,'output':output_shape}
 if weight:roles['weight']=[3,16]
 SPECS[node]=dict(semantic=cls+'_'+fn,official=official,module=module,provider=provider,method=method,provider_implementation=provider_source,implementation=(ACT if family.endswith('_norm') else provider_source),sites=[site],input_arg='pooled_data',local='x',roles=roles,callspec={},**({'weight_attr':weight} if weight else {}))
 POOLER_MATH_NODES.append(node)
POOLER_MATH_NODES=tuple(POOLER_MATH_NODES)
NODES=(*NODES,*POOLER_MATH_NODES)
# New original list-return activation and Host-metadata pooling cases.
LIST_METHOD_NODES=[]
for cls,shapes,site in [('TestLambdaPoolerActivation',[[2],[2]],158),('TestPoolerNormalize',[[1,64],[1,128]],110)]:
 node=f'tests/model_executor/layers/test_pooler_activations.py::{cls}::test_forward_list'
 provider='LambdaPoolerActivation' if cls=='TestLambdaPoolerActivation' else 'PoolerNormalize'
 SPECS[node]=dict(semantic=cls+'_list',official=ACT_TEST,module='vllm.model_executor.layers.pooler.activations',provider=provider,method='forward',implementation=ACT,sites=[site],input_arg='pooled_data',local='tensors',list_inputs=2,list_outputs=2,assertion_repeat=(2 if provider=='PoolerNormalize' else 1),roles={**{f'input{i}':v for i,v in enumerate(shapes)},**{f'output{i}':v for i,v in enumerate(shapes)}})
 LIST_METHOD_NODES.append(node)
for cls,fn,ishape,oshape,site in [
 ('LastPool','test_extracts_last_token',[5,2],[2,2],57),
 ('LastPool','test_partial_prefill_extracts_last_scheduled',[2,2],[1,2],57),
 ('MeanPool','test_computes_mean',[3,2],[2,2],106),
 ('MeanPool','test_uniform_values_return_same',[4,3],[1,3],106),
 ('MeanPool','test_multiple_sequences',[4,2],[2,2],106),
 ('MeanPool','test_chunked_accumulation',[5,4],[2,4],106),
 ('MeanPool','test_upcasts_to_float32',[2,2],[1,2],106),
]:
 node=f'tests/model_executor/layers/test_pooler_methods.py::Test{cls}::{fn}'
 SPECS[node]=dict(semantic=cls+'_'+fn,official=TEST_METHODS,module='vllm.model_executor.layers.pooler.seqwise.methods',provider=cls,method='forward',implementation=METHODS,sites=[site],input_arg='hidden_states',local='hidden',host_metadata_scope=True,roles={'input':ishape,'output':oshape},role_dtypes=({'input':'torch.float16'} if fn=='test_upcasts_to_float32' else {}))
 LIST_METHOD_NODES.append(node)
LIST_METHOD_NODES=tuple(LIST_METHOD_NODES)
NODES=(*NODES,*LIST_METHOD_NODES)

TOK_METHODS=SITE/'vllm/model_executor/layers/pooler/tokwise/methods.py'
STEP_POOL_NODES=[]
for fn,ishape,oshape,sites in [
 ('test_filters_by_step_tag_id',[4,2],[2,2],[136]),
 ('test_filters_by_returned_token_ids',[2,3],[2,2],[131]),
 ('test_combined_step_tag_and_returned_token_ids',[3,3],[1,2],[136]),
 ('test_chunked_prefill_filters_when_finished',[4,2],[2,2],[136]),
]:
 node=f'tests/model_executor/layers/test_pooler_methods.py::TestStepPool::{fn}'
 SPECS[node]=dict(semantic='StepPool_'+fn,official=TEST_METHODS,module='vllm.model_executor.layers.pooler.tokwise.methods',provider='StepPool',method='forward',implementation=TOK_METHODS,sites=sites,input_arg='hidden_states',local='hidden',list_outputs=1,assertion_repeat=1,host_metadata_scope=True,host_metadata_token_ids=True,roles={'input':ishape,'output0':oshape})
 STEP_POOL_NODES.append(node)
STEP_POOL_NODES=tuple(STEP_POOL_NODES)
NODES=(*NODES,*STEP_POOL_NODES)

COPY_POOL_NODES=(
 'tests/model_executor/layers/test_pooler_methods.py::TestAllPool::test_non_chunked_owns_output_under_async_scheduling',
 'tests/model_executor/layers/test_pooler_methods.py::TestAllPool::test_chunked_prefill_single_shot_matches_non_chunked[True]',
)
for index,node in enumerate(COPY_POOL_NODES):
 SPECS[node]=dict(semantic=('AllPool_async_owned_copy','AllPool_chunked_async_owned_copy')[index],official=TEST_METHODS,module='vllm.model_executor.layers.pooler.tokwise.methods',provider='AllPool',method='forward',implementation=TOK_METHODS,sites=[69 if index==0 else 85],input_arg='hidden_states',local='hidden',list_outputs=2,assertion_repeat=1,host_metadata_scope=True,storage_copy=True,compute_ops=('copy',),callspec=({'async_scheduling':True} if index else {}),roles={'input':[3 if index==0 else 5,2],'output0':[2,2],'output1':[1 if index==0 else 3,2]})
NODES=(*NODES,*COPY_POOL_NODES)

SPLIT_POOL_NODES=[]
for fn,ishape,outputs in [
 ('test_splits_by_sequence',[5,2],{'output0':[2,2],'output1':[3,2]}),
 ('test_single_sequence',[3,2],{'output0':[3,2]}),
]:
 node=f'tests/model_executor/layers/test_pooler_methods.py::TestAllPool::{fn}'
 SPECS[node]=dict(semantic='AllPool_'+fn,official=TEST_METHODS,module='vllm.model_executor.layers.pooler.tokwise.methods',provider='AllPool',method='forward',implementation=TOK_METHODS,sites=[64],compute_ops=('code',),input_arg='hidden_states',local='hidden',list_outputs=len(outputs),assertion_repeat=1,host_metadata_scope=True,roles={'input':ishape,**outputs})
 SPLIT_POOL_NODES.append(node)
SPLIT_POOL_NODES=tuple(SPLIT_POOL_NODES)
NODES=(*NODES,*SPLIT_POOL_NODES)

MULTI_POOL_NODES=[]
for fn,ishape,oshape,site,extra in [
 ('test_chunked_prefill_returns_concat_when_finished',[2,2],[4,2],96,dict(provider_calls=2,metadata_calls=2,local='chunk2',output_local='out2',first_unfinished_shape=[2,2])),
 ('test_chunked_prefill_mixed_finished_unfinished',[3,2],[2,2],64,dict(list_outputs=2,none_outputs=(1,))),
]:
 node=f'tests/model_executor/layers/test_pooler_methods.py::TestAllPool::{fn}'
 SPECS[node]=dict(semantic='AllPool_'+fn,official=TEST_METHODS,module='vllm.model_executor.layers.pooler.tokwise.methods',provider='AllPool',method='forward',implementation=TOK_METHODS,sites=[site],input_arg='hidden_states',local='hidden',list_outputs=1,assertion_repeat=1,host_metadata_scope=True,roles={'input':ishape,'output0':oshape})
 SPECS[node].update(extra);MULTI_POOL_NODES.append(node)
MULTI_POOL_NODES=tuple(MULTI_POOL_NODES)
NODES=(*NODES,*MULTI_POOL_NODES)

SYNC_POOL_NODES=('tests/model_executor/layers/test_pooler_methods.py::TestAllPool::test_chunked_prefill_single_shot_matches_non_chunked[False]',)
SPECS[SYNC_POOL_NODES[0]]=dict(semantic='AllPool_single_shot_sync_split',official=TEST_METHODS,module='vllm.model_executor.layers.pooler.tokwise.methods',provider='AllPool',method='forward',implementation=TOK_METHODS,sites=[64],compute_ops=('code',),input_arg='hidden_states',local='hidden',list_outputs=2,assertion_repeat=1,host_metadata_scope=True,callspec={'async_scheduling':False},roles={'input':[5,2],'output0':[2,2],'output1':[3,2]})
NODES=(*NODES,*SYNC_POOL_NODES)

# Prospective bounded math-only policy: no independent output storage contract.
SERIAL_MATH_NODES=(
 'tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_single_token_is_identity',
 'tests/model_executor/layers/test_pooler_heads.py::TestTokenClassifierPoolerHead::test_activation_true',
 'tests/model_executor/layers/test_pooler_heads.py::TestEmbeddingPoolerHead::test_activation_mixed_flags',
 'tests/model_executor/layers/test_pooler_heads.py::TestClassifierPoolerHead::test_activation_mixed_flags',
)
SPECS[SERIAL_MATH_NODES[0]]=dict(semantic='MeanPool_single_token',official=TEST_METHODS,module='vllm.model_executor.layers.pooler.seqwise.methods',provider='MeanPool',method='forward',implementation=METHODS,sites=[106],input_arg='hidden_states',local='hidden',host_metadata_scope=True,math_result_roles=('output',),roles={'input':[1,2],'output':[1,2]})
SPECS[SERIAL_MATH_NODES[1]]=dict(semantic='TokenClassifier_normalize',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.tokwise.heads',provider='TokenClassifierPoolerHead',method='forward_chunk',provider_implementation=TOK,implementation=ACT,sites=[110],input_arg='pooled_data',local='x',math_result_roles=('output',),roles={'input':[5,16],'output':[5,16]})
for node,provider in zip(SERIAL_MATH_NODES[2:],('EmbeddingPoolerHead','ClassifierPoolerHead')):
 SPECS[node]=dict(semantic=provider+'_mixed_normalize',official=TEST_HEADS,module='vllm.model_executor.layers.pooler.seqwise.heads',provider=provider,method='forward',provider_implementation=SEQ,implementation=ACT,sites=[110],input_arg='pooled_data',local='x',list_outputs=2,assertion_repeat=1,math_result_roles=('output0','output1'),roles={'input':[2,16],'output0':[16],'output1':[16]})
NODES=(*NODES,*SERIAL_MATH_NODES)

# Exact legacy cases now use the already-reviewed BasicObserver paths.
NORMALIZE_SINGLE_NODE='tests/model_executor/layers/test_pooler_activations.py::TestPoolerNormalize::test_single_vector'
SPECS[NORMALIZE_SINGLE_NODE]=dict(semantic='Normalize_single_vector',official=ACT_TEST,module='vllm.model_executor.layers.pooler.activations',provider='PoolerNormalize',method='forward_chunk',implementation=ACT,sites=[110],input_arg='pooled_data',local='x',roles={'input':[1,64],'output':[1,64]},callspec={})
SPECS['tests/model_executor/layers/test_pooler_methods.py::TestCLSPool::test_extracts_first_token']['host_metadata_scope']=True
NODES=(*NODES,NORMALIZE_SINGLE_NODE)

MEAN_CHUNKED_NODE='tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_chunked_accumulation'
SPECS[MEAN_CHUNKED_NODE]['math_result_roles']=('output',)

# Three unchanged original packed-RoPE cases; wrapper still executes normally.
ROPE_TEST=ROOT/'upstream/vllm/tests/kernels/core/test_pos_encoding.py'
ROPE_BASE=SITE/'vllm/model_executor/layers/rotary_embedding/base.py'
ROPE_COMMON=SITE/'vllm/model_executor/layers/rotary_embedding/common.py'
ROPE_LAYERS=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/subagent-b1-unit-20261118/replicated-head-e8d214c652d5602790fdf86e6cde8b986408a959-20261126/target/jittor_vllm/layers.py')
GRAD_WRAPPER=SITE/'jittor/compat/torch/grad.py'
ROPE_NODES=[]
for _dtype_id,_dtype,_head,_seq in [(1,'torch.float32',64,11),(1,'torch.float32',256,11),(0,'torch.bfloat16',64,11),(0,'torch.bfloat16',256,11),(1,'torch.float32',64,8192),(0,'torch.bfloat16',64,8192),(1,'torch.float32',256,8192),(0,'torch.bfloat16',256,8192)]:
 _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{_dtype_id}-None-{_head}-17-{_seq}-5-_get_flat_tensor_shape-True]'
 SPECS[_node]=dict(semantic=f'packed_rope_{_dtype_id}_{_head}'+('_seq8192' if _seq==8192 else ''),official=ROPE_TEST,module='vllm.model_executor.layers.rotary_embedding.base',provider='RotaryEmbedding',method='forward_native',provider_implementation=ROPE_BASE,provider_code_source=ROPE_LAYERS,implementation=ROPE_LAYERS,sites=[75],original_reference_target=True,input_arg='query',local='query',extra_input_args={'positions':'positions','key':'key'},extra_tensor_attrs={'cache':'cos_sin_cache'},list_outputs=2,output_tuple=True,output_locals=('out_query','out_key'),assertion_repeat=1,official_inference_wrapper=True,restore_official_default_device=True,callable_params={'tensor_shape_fn':'_get_flat_tensor_shape'},dtype_params={'dtype':_dtype},callspec=dict(use_key=True,device='cuda:0',seed=0,dtype=_dtype,rotary_dim=None,head_size=_head,num_heads=17,seq_len=_seq,batch_size=5,tensor_shape_fn='_get_flat_tensor_shape',is_neox_style=True),roles={'input':[5,_seq,_head],'key':[5,_seq,_head],'positions':[5,_seq],'cache':[8192,_head],'output0':[5,_seq,_head],'output1':[5,_seq,_head]},role_dtypes={'input':_dtype,'key':_dtype,'positions':'torch.int32','cache':_dtype,'output0':_dtype,'output1':_dtype},required_assertion_lines=[108,115],early_mode='first_numerical_assertion',early_line=114,completed_assertion_line=108)
 ROPE_NODES.append(_node)
ROPE_NODES=tuple(ROPE_NODES)
for _node in ROPE_NODES:SPECS[_node]['compute_ops']=('code',)
NODES=(*NODES,*ROPE_NODES)

# Original, previously uncovered RoPE variants that use the generic Jittor
# arithmetic fallback in serving_ops.py. Keep exact upstream parameters and
# the same observer/source site; only the operation allow-list differs from
# the dedicated packed-ACL `code` route above.
GENERIC_ROPE_NODES=[]
for _neox,_rotary_dim,_head,_dtype_id,_dtype,_seq in [
 (False,None,80,1,'torch.float32',11),(False,None,120,1,'torch.float32',11),
 (False,32,80,1,'torch.float32',11),(False,32,120,1,'torch.float32',11),
 (False,None,64,1,'torch.float32',8192),(False,None,80,1,'torch.float32',8192),
 (False,None,120,1,'torch.float32',8192),(False,None,256,1,'torch.float32',8192),
 (False,32,64,1,'torch.float32',8192),(False,32,80,1,'torch.float32',8192),
 (False,32,120,1,'torch.float32',8192),(False,32,256,1,'torch.float32',8192)]:
 # Pytest builds IDs in decorator application order: use_key first and
 # is_neox_style last. These exact selectors use key=True and NeoX=False.
 _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{_dtype_id}-{_rotary_dim}-{_head}-17-{_seq}-5-_get_flat_tensor_shape-{_neox}]'
 _cache_dim=_head if _rotary_dim is None else _rotary_dim
 SPECS[_node]=dict(semantic=f'generic_rope_neox{_neox}_rotary{_rotary_dim}_head{_head}_seq{_seq}_dtype{_dtype_id}',official=ROPE_TEST,module='vllm.model_executor.layers.rotary_embedding.base',provider='RotaryEmbedding',method='forward_native',provider_implementation=ROPE_BASE,provider_code_source=ROPE_LAYERS,implementation=ROPE_LAYERS,sites=[75],original_reference_target=True,input_arg='query',local='query',extra_input_args={'positions':'positions','key':'key'},extra_tensor_attrs={'cache':'cos_sin_cache'},list_outputs=2,output_tuple=True,output_locals=('out_query','out_key'),assertion_repeat=1,official_inference_wrapper=True,restore_official_default_device=True,callable_params={'tensor_shape_fn':'_get_flat_tensor_shape'},dtype_params={'dtype':_dtype},callspec=dict(use_key=True,device='cuda:0',seed=0,dtype=_dtype,rotary_dim=_rotary_dim,head_size=_head,num_heads=17,seq_len=_seq,batch_size=5,tensor_shape_fn='_get_flat_tensor_shape',is_neox_style=_neox),roles={'input':[5,_seq,_head],'key':[5,_seq,_head],'positions':[5,_seq],'cache':[8192,_cache_dim],'output0':[5,_seq,_head],'output1':[5,_seq,_head]},role_dtypes={'input':_dtype,'key':_dtype,'positions':'torch.int32','cache':_dtype,'output0':_dtype,'output1':_dtype},required_assertion_lines=[108,115],early_mode='first_numerical_assertion',early_line=114,completed_assertion_line=108)
 # The generic route performs real external-product arithmetic at layers.py:75.
 # This reuses the observer's strict default native-op allow-list, not a new
 # arbitrary-kernel exemption.
 SPECS[_node]['compute_ops']=PRIOR_COMPUTE_OPS
 GENERIC_ROPE_NODES.append(_node)
GENERIC_ROPE_NODES=tuple(GENERIC_ROPE_NODES)
# Exact additional key=True/NeoX=False partial32 batch and padded layouts.
# The official test allocates query with head+64 for padded selectors, then
# slices to head_size; observer records its existing public stride metadata.
GENERIC_LAYOUT_ROPE_NODES=[]
for _shape_fn in ('_get_batch_tensor_shape','_get_padded_tensor_shape'):
 for _head in (64,256):
  for _seq in (11,8192):
   _flat=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype1-32-{_head}-17-{_seq}-5-_get_flat_tensor_shape-False]'
   _node=_flat.replace('_get_flat_tensor_shape',_shape_fn);_query=[5,_seq,17,_head]
   if _flat in SPECS:
    _base=dict(SPECS[_flat])
   else:
    _template=next(SPECS[n] for n in GENERIC_ROPE_NODES if SPECS[n]['callspec']['rotary_dim']==32 and SPECS[n]['callspec']['dtype']=='torch.float32' and SPECS[n]['callspec']['tensor_shape_fn']=='_get_flat_tensor_shape')
    _base=dict(_template)
    _base.update(callspec=dict(_template['callspec'],rotary_dim=32,head_size=_head,seq_len=_seq,batch_size=5),
        roles=dict(_template['roles'],input=_query,key=_query,positions=[5,_seq],cache=[8192,32],output0=_query,output1=_query),
        semantic=f'generic_rope_keyTrue_neoxFalse_rotary32_flat_head{_head}_seq{_seq}_dtype1')
   _spec=dict(_base)
   _spec.update(semantic=f'generic_rope_keyTrue_neoxFalse_rotary32_{_shape_fn}_head{_head}_seq{_seq}_dtype1',
       callable_params={'tensor_shape_fn':_shape_fn},callspec=dict(_base['callspec'],tensor_shape_fn=_shape_fn),
       roles=dict(_base['roles'],input=_query,key=_query,positions=[5,_seq],cache=[8192,32],output0=_query,output1=_query),passive_padded_layout=(_shape_fn=='_get_padded_tensor_shape'))
   if _shape_fn=='_get_padded_tensor_shape':
    _backing=[5,_seq,17,_head+64]
    _spec.update(padded_original_shape=_backing,
        expected_query_stride=[_seq*17*(_head+64),17*(_head+64),_head+64,1],passive_padded_layout=True)
   SPECS[_node]=_spec;GENERIC_LAYOUT_ROPE_NODES.append(_node)
GENERIC_LAYOUT_ROPE_NODES=tuple(GENERIC_LAYOUT_ROPE_NODES)
# Exact BF16 counterparts of the already reviewed key=True/NeoX=False
# partial32 batch and padded layouts. Reuse the existing generic math/source
# witness contract; only the original dtype and role metadata differ.
GENERIC_LAYOUT_ROPE_BF16_NODES=[]
for _source_node in GENERIC_LAYOUT_ROPE_NODES:
 _source_spec=SPECS[_source_node]
 _source_call=_source_spec['callspec']
 _bf16_node=_source_node.replace('dtype1-32-','dtype0-32-')
 _bf16_call=dict(_source_call,dtype='torch.bfloat16')
 _bf16_spec=dict(_source_spec)
 _bf16_spec.update(semantic=_source_spec['semantic'].replace('dtype1','dtype0'),
     callspec=_bf16_call,dtype_params={'dtype':'torch.bfloat16'})
 _bf16_spec['role_dtypes']={role:('torch.int32' if role=='positions' else 'torch.bfloat16')
     for role in _bf16_spec['roles']}
 SPECS[_bf16_node]=_bf16_spec
 GENERIC_LAYOUT_ROPE_BF16_NODES.append(_bf16_node)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*GENERIC_LAYOUT_ROPE_BF16_NODES)
# Exact original long-sequence key=True/NeoX=True partial32 layouts. Clone
# only the already declared seq_len=8192 batch/padded contracts; preserve all
# original roles, witnesses, numerical assertions, and padded allocation data.
GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES=[]
for _source_node in GENERIC_LAYOUT_ROPE_NODES:
 _source_spec=SPECS[_source_node];_source_call=_source_spec['callspec']
 if _source_call['seq_len']!=8192:continue
 _node=_source_node[:-len('-False]')]+'-True]'
 _spec=dict(_source_spec);_call=dict(_source_call,is_neox_style=True)
 _spec.update(semantic=_source_spec['semantic'].replace('neoxFalse','neoxTrue'),callspec=_call)
 SPECS[_node]=_spec;GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES.append(_node)
GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES=tuple(GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES)
assert len(GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES)==8 and len(set(GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES))==8
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES)
NODES=(*NODES,*GENERIC_ROPE_NODES,*GENERIC_LAYOUT_ROPE_NODES)

# Original no-key partial-RoPE variants.  The official call returns
# (query_result, None); these declarations intentionally omit key as a Tensor
# role and require an explicit None contract in BasicObserver.
FALSE_KEY_ROPE_NODES=[]
for _dtype_id,_dtype in [(0,'torch.bfloat16'),(1,'torch.float32')]:
 for _rotary_dim,_heads in ((32,(64,80,120,256)),(None,(64,80,120,256))):
  for _head in _heads:
   for _seq in (11,8192):
    _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype{_dtype_id}-{_rotary_dim}-{_head}-17-{_seq}-5-_get_flat_tensor_shape-True]'
    SPECS[_node]=dict(semantic=f'generic_rope_keyNone_neoxTrue_rotary{_rotary_dim}_head{_head}_seq{_seq}_dtype{_dtype_id}',official=ROPE_TEST,module='vllm.model_executor.layers.rotary_embedding.base',provider='RotaryEmbedding',method='forward_native',provider_implementation=ROPE_BASE,provider_code_source=ROPE_LAYERS,implementation=ROPE_COMMON,sites=[175],compute_ops=('fused_op',),original_reference_target=True,input_arg='query',local='query',extra_input_args={'positions':'positions'},none_input_args={'key':'key'},extra_tensor_attrs={'cache':'cos_sin_cache'},list_outputs=2,none_outputs=(1,),output_tuple=True,output_locals=('out_query','out_key'),assertion_repeat=1,official_inference_wrapper=True,restore_official_default_device=True,callable_params={'tensor_shape_fn':'_get_flat_tensor_shape'},dtype_params={'dtype':_dtype},callspec=dict(use_key=False,device='cuda:0',seed=0,dtype=_dtype,rotary_dim=_rotary_dim,head_size=_head,num_heads=17,seq_len=_seq,batch_size=5,tensor_shape_fn='_get_flat_tensor_shape',is_neox_style=True),roles={'input':[5,_seq,_head],'positions':[5,_seq],'cache':[8192,_head if _rotary_dim is None else _rotary_dim],'output0':[5,_seq,_head]},role_dtypes={'input':_dtype,'positions':'torch.int32','cache':_dtype,'output0':_dtype},required_assertion_lines=[108],early_mode='actual_numpy_helper',early_line=539,completed_assertion_line=108,target_static_source_line=161,target_static_math_source_line=175)
    FALSE_KEY_ROPE_NODES.append(_node)
# Original batch-shaped no-key partial32 selectors; two accepted representatives are excluded from this batch.
# Only source-derived callspec and exact role shapes differ from reviewed flat cases.
for _dtype_id,_dtype,_head,_seq in tuple((d,dt,h,s) for d,dt in ((0,'torch.bfloat16'),(1,'torch.float32')) for s in (11,8192) for h in (64,80,120,256)):
 _flat=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype{_dtype_id}-32-{_head}-17-{_seq}-5-_get_flat_tensor_shape-True]'
 _node=_flat.replace('_get_flat_tensor_shape','_get_batch_tensor_shape')
 _spec=dict(SPECS[_flat]);_spec.update(semantic=f'generic_rope_keyNone_batch_neoxTrue_rotary32_head{_head}_seq{_seq}_dtype{_dtype_id}',callable_params={'tensor_shape_fn':'_get_batch_tensor_shape'},callspec=dict(SPECS[_flat]['callspec'],tensor_shape_fn='_get_batch_tensor_shape'),roles=dict(SPECS[_flat]['roles'],input=[5,_seq,17,_head],output0=[5,_seq,17,_head]))
 SPECS[_node]=_spec;FALSE_KEY_ROPE_NODES.append(_node)
FALSE_KEY_ROPE_NODES=tuple(FALSE_KEY_ROPE_NODES)
NODES=(*NODES,*FALSE_KEY_ROPE_NODES)

# Exact original padded-layout cases, preserving the official slice and all math.
PADDED_FALSE_KEY_ROPE_NODES=[]
for _dtype_id,_dtype in [(0,'torch.bfloat16'),(1,'torch.float32')]:
 for _head in (64,80,120,256):
  for _seq in (11,8192):
   _flat=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype{_dtype_id}-None-{_head}-17-{_seq}-5-_get_flat_tensor_shape-True]'
   _node=_flat.replace('_get_flat_tensor_shape','_get_padded_tensor_shape')
   _spec=dict(SPECS[_flat]);_spec.update(semantic=f'generic_rope_keyNone_padded_neoxTrue_fullhead{_head}_seq{_seq}_dtype{_dtype_id}',callable_params={'tensor_shape_fn':'_get_padded_tensor_shape'},callspec=dict(SPECS[_flat]['callspec'],tensor_shape_fn='_get_padded_tensor_shape'),roles=dict(SPECS[_flat]['roles'],input=[5,_seq,17,_head],output0=[5,_seq,17,_head]),padded_original_shape=[5,_seq,17,_head+64],passive_padded_layout=True)
   SPECS[_node]=_spec;PADDED_FALSE_KEY_ROPE_NODES.append(_node)
FALSE_KEY_ROPE_NODES=(*FALSE_KEY_ROPE_NODES,*PADDED_FALSE_KEY_ROPE_NODES)
NODES=(*NODES,*PADDED_FALSE_KEY_ROPE_NODES)

# Exact original partial-rotary padded selectors.  The official query is
# created with head_size+64 and then sliced to head_size; retain its real
# backing shape and stride as passive metadata, without extra tensor work.
PADDED_PARTIAL32_FALSE_KEY_ROPE_NODES=[]
for _dtype_id,_dtype in [(0,'torch.bfloat16'),(1,'torch.float32')]:
 for _head in (64,256):
  for _seq in (11,8192):
   _flat=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype{_dtype_id}-32-{_head}-17-{_seq}-5-_get_flat_tensor_shape-True]'
   _node=_flat.replace('_get_flat_tensor_shape','_get_padded_tensor_shape')
   _spec=dict(SPECS[_flat]);_spec.update(
       semantic=f'generic_rope_keyNone_padded_neoxTrue_rotary32_head{_head}_seq{_seq}_dtype{_dtype_id}',
       callable_params={'tensor_shape_fn':'_get_padded_tensor_shape'},
       callspec=dict(SPECS[_flat]['callspec'],tensor_shape_fn='_get_padded_tensor_shape'),
       roles=dict(SPECS[_flat]['roles'],input=[5,_seq,17,_head],output0=[5,_seq,17,_head]),
       padded_original_shape=[5,_seq,17,_head+64],
       expected_query_stride=[_seq*17*(_head+64),17*(_head+64),_head+64,1],
       passive_padded_layout=True)
   SPECS[_node]=_spec;PADDED_PARTIAL32_FALSE_KEY_ROPE_NODES.append(_node)
PADDED_PARTIAL32_FALSE_KEY_ROPE_NODES=tuple(PADDED_PARTIAL32_FALSE_KEY_ROPE_NODES)
FALSE_KEY_ROPE_NODES=(*FALSE_KEY_ROPE_NODES,*PADDED_PARTIAL32_FALSE_KEY_ROPE_NODES)
NODES=(*NODES,*PADDED_PARTIAL32_FALSE_KEY_ROPE_NODES)

# The three no-key padded selectors not previously executed, plus the
# eight exact key=True/NeoX=False shape variants above. Previously accepted
# no-key PASS selectors are deliberately excluded.
REMAINING_KEYNONE_LAYOUT_NODES=tuple(
 f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype1-32-{head}-17-{seq}-5-_get_padded_tensor_shape-True]'
 for head,seq in ((64,8192),(256,11),(256,8192)))
LAYOUT_ROPE_NODES=tuple(GENERIC_LAYOUT_ROPE_NODES[4:16])
assert len(LAYOUT_ROPE_NODES)==12 and len(set(LAYOUT_ROPE_NODES))==12
LAYOUT_ROPE_NODES_NEOX_TRUE=GENERIC_LAYOUT_ROPE_NEOX_TRUE_NODES
assert len(LAYOUT_ROPE_NODES_NEOX_TRUE)==8 and len(set(LAYOUT_ROPE_NODES_NEOX_TRUE))==8

# One original non-opcheck Gemma case. Observe its naturally evaluated actual
# before the unchanged assert_close reads expected; never evaluate a Tensor.
GEMMA_NODE='tests/kernels/core/test_layernorm.py::test_gemma_rms_norm_mixed_input_weight_dtype'
GEMMA_TEST=ROOT/'upstream/vllm/tests/kernels/core/test_layernorm.py'
GEMMA_PROVIDER=SITE/'vllm/model_executor/layers/layernorm.py'
GEMMA_IR=SITE/'vllm/ir/ops/layernorm.py'
SPECS[GEMMA_NODE]=dict(semantic='GemmaRMSNorm_mixed_weight_dtype',official=GEMMA_TEST,module='vllm.model_executor.layers.layernorm',provider='GemmaRMSNorm',method='forward_native',provider_implementation=GEMMA_PROVIDER,implementation=GEMMA_IR,sites=[21],input_arg='x',local='x',extra_tensor_attrs={'scale':'weight'},roles={'input':[32,1024],'scale':[1024],'output':[32,1024]},role_dtypes={'input':'torch.bfloat16','scale':'torch.float32','output':'torch.bfloat16'},callspec={},official_inference_wrapper=True,restore_official_default_device=True,required_assertion_lines=[249,259,260],comparison_lines=[260],early_mode='actual_numpy_helper',early_line=539)
NODES=(*NODES,GEMMA_NODE)

# Exact original BF16/FP32 native IR selectors.  The test bodies deliberately
# use their own fixed [4, 8] fixtures; the callspec retains the official
# decorator values and is never rewritten.
NATIVE_LAYERNORM_TEST=ROOT/'upstream/vllm/tests/kernels/ir/test_layernorm.py'
NATIVE_COMPARE_TEST=ROOT/'upstream/vllm/tests/ir/ir_test_utils.py'
NATIVE_COMPARE_SOURCE_SHA256='c79523c4a96fa766402eb34cbc01d599d142943e316de590b561df693ffd1841'
NATIVE_NUMPY_SOURCE=SITE/'jittor/compat/torch/installers/tensor/method_api.py'
NATIVE_NUMPY_SOURCE_SHA256='a8edeca926f3121f50b89b834beca8b9c23c843b51ce14bbf37a97d7549b4d57'
NATIVE_LAYERNORM_NODES=(
 'tests/kernels/ir/test_layernorm.py::TestRMSNorm::test_native_semantics[1e-05-2048-1-dtype1]',
 'tests/kernels/ir/test_layernorm.py::TestRMSNorm::test_native_semantics[1e-05-2048-1-dtype2]',
 'tests/kernels/ir/test_layernorm.py::TestFusedAddRMSNorm::test_native_semantics[1e-05-2048-1-dtype1]',
 'tests/kernels/ir/test_layernorm.py::TestFusedAddRMSNorm::test_native_semantics[1e-05-2048-1-dtype2]',
)
for _node in NATIVE_LAYERNORM_NODES:
    _fused='TestFusedAddRMSNorm' in _node
    _dtype='torch.bfloat16' if _node.endswith('dtype1]') else 'torch.float32'
    _roles={'input':[4,8],'weight':[8],'output':[4,8]}
    _extra={}
    _outputs=('out',)
    if _fused:
        _roles={'input':[4,8],'residual':[4,8],'weight':[8],
                'output0':[4,8],'output1':[4,8]}
        _extra={'residual':'x_residual','weight':'weight'}
        _outputs=('out','residual_out')
    SPECS[_node]=dict(
        semantic=('FusedAddRMSNorm' if _fused else 'RMSNorm')+'_native_'+_dtype.rsplit('.',1)[-1],
        official=NATIVE_LAYERNORM_TEST,module='vllm.ir.ops.layernorm',
        provider=('fused_add_rms_norm' if _fused else 'rms_norm'),method='impls',
        implementation=GEMMA_IR,native_ir_function=True,native_dtype=_dtype,
        sites=[62 if _fused else 21],compute_ops=('fused_op',),
        native_output_source_line=62 if _fused else 21,
        native_compare_line=300 if _fused else 76,
        native_compare_helper_line=31,
        provider_calls=(5 if _fused else 4),target_call_index=1,provider_static=True,
        input_arg='x',local='x',extra_input_args=({'weight':'weight'} if not _fused else _extra),weight_arg='native',
        **({'output_locals':_outputs} if _fused else {'output_local':'out'}),
        list_outputs=(2 if _fused else 0),output_tuple=_fused,
        dtype_params={'dtype':_dtype},callspec={'epsilon':1e-5,'hidden_size':2048,'n_tokens':1,'dtype':_dtype},
        roles=_roles,role_dtypes={name:_dtype for name in _roles})
NODES=(*NODES,*NATIVE_LAYERNORM_NODES)

# Keep the exact source/shape/provider and witness predicates unchanged.
for _node,_roles in POST_ASSERT_MATH_RESULT_ROLES.items():
 if _node in SPECS:
  require(set(_roles)<=set(SPECS[_node]['roles']),'declared math output roles exist')
  SPECS[_node]['math_result_roles']=_roles
for _node,_next_line in zip(SERIAL_MATH_NODES[2:],(149,269)):
 SPECS[_node].update(early_mode='first_numerical_assertion',early_line=_next_line,completed_assertion_line=_next_line-1)
PARAMS={n:dict(semantic=SPECS[n]['semantic'],device_context='cuda:0',tensor_shapes=SPECS[n]['roles'],dtype='torch.float32') for n in NODES}
for n in NATIVE_LAYERNORM_NODES:
    PARAMS[n].update(dtype=SPECS[n]['native_dtype'],role_dtypes=SPECS[n]['role_dtypes'])
for n in SERIAL_MATH_NODES:PARAMS[n].update(math_result_roles=list(SPECS[n]['math_result_roles']),allocation_contract='original_math_without_independent_output_allocation',history_contract='per_node_fresh_target_with_64_global_launch_span_bound')
for n in SERIAL_MATH_NODES[2:]:PARAMS[n].update(evaluation_boundary='after_first_original_numerical_assert_before_next_assert',completed_assertion_line=SPECS[n]['completed_assertion_line'])
for n in POST_ASSERT_MATH_RESULT_ROLES:
 if n in SPECS:PARAMS[n].update(math_result_roles=list(SPECS[n]['math_result_roles']),allocation_contract='original_math_without_independent_output_allocation',history_contract='original_strict_native_integrity_zero_overwrite')
PARAMS[MEAN_CHUNKED_NODE].update(math_result_roles=['output'],allocation_contract='original_math_without_independent_output_allocation',history_contract='VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1')
for n in ROPE_NODES:PARAMS[n].update(dtype=None,role_dtypes=SPECS[n]['role_dtypes'],evaluation_boundary='after_first_original_assert_close_before_original_key_assert_close')
for n in GENERIC_ROPE_NODES:PARAMS[n].update(dtype=SPECS[n]['dtype_params']['dtype'],role_dtypes=SPECS[n]['role_dtypes'],evaluation_boundary='after_first_original_assert_close_before_original_key_assert_close')
for n in FALSE_KEY_ROPE_NODES:PARAMS[n].update(dtype=SPECS[n]['dtype_params']['dtype'],role_dtypes=SPECS[n]['role_dtypes'],none_input_args={'key':None},none_output_indices=[1],evaluation_boundary='after_original_query_assert_close_before_original_if_use_key_branch')
for n in LAYOUT_ROPE_NODES:
    spec=SPECS[n];call=spec['callspec'];itemsize=2 if call['dtype']=='torch.bfloat16' else 4
    if call['dtype']=='torch.bfloat16':
        PARAMS[n].update(dtype=call['dtype'],role_dtypes=spec['role_dtypes'])
    head=call['head_size'];seq=call['seq_len'];shape_fn=call['tensor_shape_fn']
    backing_head=head+64 if shape_fn=='_get_padded_tensor_shape' else head
    input_backing=5*seq*17*backing_head*itemsize
    output_payload=5*seq*17*head*itemsize
    positions_payload=5*seq*4
    cache_dim=32 if call['rotary_dim']==32 else head
    cache_payload=8192*cache_dim*itemsize
    roles={'input':input_backing,'positions':positions_payload,'cache':cache_payload,
           'output0':output_payload}
    if call['use_key']:
        roles['key']=output_payload;roles['output1']=output_payload
    payload=sum(roles.values())
    PARAMS[n].update(memory_accounting=dict(
        contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
        original_query_backing_shape=[5,seq,17,backing_head],original_query_backing_bytes=input_backing,
        role_payload_bytes=roles,declared_tensor_payload_bytes=payload,
        allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
for n in LAYOUT_ROPE_NODES_NEOX_TRUE:
    spec=SPECS[n];call=spec['callspec'];itemsize=2 if call['dtype']=='torch.bfloat16' else 4
    if call['dtype']=='torch.bfloat16':
        PARAMS[n].update(dtype=call['dtype'],role_dtypes=spec['role_dtypes'])
    head=call['head_size'];seq=call['seq_len'];shape_fn=call['tensor_shape_fn']
    backing_head=head+64 if shape_fn=='_get_padded_tensor_shape' else head
    input_backing=5*seq*17*backing_head*itemsize
    output_payload=5*seq*17*head*itemsize
    positions_payload=5*seq*4;cache_payload=8192*32*itemsize
    roles={'input':input_backing,'positions':positions_payload,'cache':cache_payload,'output0':output_payload,
           'key':output_payload,'output1':output_payload}
    PARAMS[n].update(memory_accounting=dict(
        contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
        original_query_backing_shape=[5,seq,17,backing_head],original_query_backing_bytes=input_backing,
        role_payload_bytes=roles,declared_tensor_payload_bytes=sum(roles.values()),
        allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
for n in HEAD_DTYPE_NODES:
 PARAMS[n].update(dtype=None,role_dtypes=SPECS[n]['role_dtypes'])
PARAMS[GEMMA_NODE].update(dtype=None,role_dtypes=SPECS[GEMMA_NODE]['role_dtypes'],evaluation_boundary='after_original_actual_numpy_before_original_expected_numpy')
SOURCES={str(TEST_HEADS):'78902d898a0f0027e2ecdc5822fdd2cf0a5d597452169f6cfb0f58ace40351f1',
 str(TEST_METHODS):'46979428dbca3a8c5bc09fd9d4ed9e497565b1c454ba741906d23acdffaf7cd7',
 str(SEQ):'6c9f51997f6bb7d6fb94cf2f159f5710a80a2e5d7ea1e1dee9eb100220188cb4',
 str(TOK):'05271f01bb2f9566b29609677096a365c2eed424500b883da0812b2824d2c576',
 str(METHODS):'420d1e1beaf848044030c6c7efac3b309cded7d7e3884bcae0fbc1925a7f758f',
 str(SITE/'vllm/v1/pool/metadata.py'):'a6baa8db4f6b431a0ec7215e80f16407ca73f4cb6069cf26e775a4a49ccd8587',
 **{r['path']:r['sha256'] for r in CONTEXT_MODULES.values()}}

SOURCES[str(UTILS)]='bc4f5701aad407bdd5a7f02872dfb1e14b75d247199619e218482555451502fe'
SOURCES[str(SITE/'jittor/compat/torch/installers/utilities.py')]='9b7f2b116b065112d4e89eaac6464138b6ebf4d1fd8b3bf448a1620681f1b44a'
SOURCES[str(HEAD_DTYPE_TEST)]='6346560494f431cfa26a9a4526222a16f934a89c65506b1fe6b34d035cf01473'
SOURCES[str(LOGITS_PROCESSOR)]='6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f'

SOURCES.update({str(ACT_TEST):'d779cb1988ade221fcdc2b59771e65fc307b11dd349d1385fc2605769b2edb83',str(ACT):'965bb3a9068c326e26a8438981ffa7a6b9bf910eae5ec9420e830135d7510d21',str(SAMPLER_TEST):'ee73dd66f7d2c5f9e69aa9b59fdcc79a4bdf4517d4564f2a36ee21ff6f43f640',str(SAMPLER):'f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216',str(BAD_WORDS):'0b1d0a9b13b92ddcae2c83393c07a34c0f107813725700dee794caa7fe7f3b12'})

SOURCES.update({'/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/backends/acl/src/acl_op_exec.cc': '6c29a3b0eb4022c0951227a62cff55b89a50a8e1b4e8303079985f7b8f7c59b7', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/ops/composite/mapped_matmul_op.cc': '344bdf196a5ef5079c5527ee0da2bbdbbe2b9daefa8abac78ee8b5e087e2974a', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/ops/reindex_op.cc': '731a668cf777de9735a3c23f2d7e0219c1f4f70921ba14324f38fab570f14dc8', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/ops/reindex_reduce_op.cc': 'f47121a44c4d953aaed74643e4c0aaf7f1e4cce8e16a9696fb3cf256f011532c', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/runtime/launch_diagnostics.cc': '7a629576c59aff7994a99fa9711c1c297fee3b6673794ac9105cd9d6e68f4a14'})
SOURCES[str(TOK_METHODS)]='566a539733aac9618094d081f09c68568fa532be6828b5bcace1f8b24f994237'
SOURCES.update({'/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/core/var_holder.h': '02387951801e1b027ce4f9e54cc3b37c7d31c9bdd3c53df3b7c43fb29c5a2a97', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/core/var_holder.cc': '233f8b3ca16b05bf51a64ba71c2fddab5d9e16cb46fb61e5660a2a200073ce08', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/core/var.cc': '1a697dc39e4ab31f532af6667570395c89e5459ddd282b91810fb312e1643e01', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/core/op.cc': '60be5ef3087bb464fc50394a2f2c0a3263723a462f2240a4d9b2668a1785e18c', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/core/graph.cc': '25a0ac69f9b3ead88f4d4eb642ce21042f6ce937cef257743f6a35d72b01e0d2', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/core/graph.h': '21186d67b56fe2e0d85bb28b73eb8f9b45ee8d819e5a15445b30529425fc4467', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/ops/composite/copy_op.cc': '6999a65e6cfae610d54c662f6d46f61985a45b96496c8bd7b8b7a2cbcdff0df2', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/src/runtime/backend.cc': 'a78d28a51e7d7d6eaee3af2dccf7e2802e232f5958d8a2072016d50fe42cdc21', '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/agent-b-count-mapping-fixed-20261111-r12/venv/lib/python3.11/site-packages/jittor/backends/acl/src/backend.cc': '052bf832aeb1d0fef979967d602f212243447cdba48f99360939d88a79045675'})
for _relative in ('src/core/fuser.cc','src/core/fused_op.h','src/core/fused_op.cc','src/core/exec_runner.cc','src/runtime/launch_diagnostics.h','src/runtime/launch_diagnostics.cc','compat/torch/installers/numerical/elementwise.py'):
 _source=SITE/'jittor'/_relative
 SOURCES[str(_source)]=hashlib.sha256(_source.read_bytes()).hexdigest()
NODES=(NODES[1],NODES[3],NODES[2],NODES[0],*NODES[4:])

SOURCES.update({str(ROPE_TEST):'b321234af714c54b2c50fdbfc7808daafacb25b3a918ce5709c3d7fb2887b752',str(ROPE_BASE):'c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5',str(ROPE_LAYERS):'e81eb78bfde5ba73f4a956c5aaf1e3df512c139f6ce00b48886cc70571976550',str(GRAD_WRAPPER):'b6305ae2cd12250584354005fa9e7d5af341557dd002da18a216417de1b4581b'})
SOURCES[str(ROPE_COMMON)]='39bf5bb498ae45ca7a38269e85aa8b9b257a00c919e2d4d14a7ceb44ac7e9c98'
SOURCES.update({
 str(Path(__file__).resolve().with_name('routine_shared_runtime.py')):'d00a4b737e25b1c375e8e0e471aa0ee5a2ba5448d0b83505dc1481379d9b1578',
 '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/subagent-b1-unit-20261118/rope-e8-backport-reception-r112-20261202/target/jittor_vllm/acl_platform.py':'2ceb3cb297bbe473bc11943acb4171d16f10d7cef92f8539466afcca44f5e2f7',
 '/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/subagent-b1-unit-20261118/rope-e8-backport-reception-r112-20261202/target/jittor_vllm/_acl_platform.py':'c3d11ed3a0ff18ca2a3a29b79e51aed76bb8d6271b3339bd7e3bc299cbfc1e6a',
})

# R112 backport: bind only the exact FP32, key-enabled batch-shape selector to
# the installed adapter source and its actual jt.nn.rotary_embedding callsite.
R112_FP32_SELECTOR='tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype1-32-64-17-11-5-_get_batch_tensor_shape-False]'
R112_LAYERS=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/subagent-b1-unit-20261118/rope-e8-backport-reception-r112-20261202/target/jittor_vllm/layers.py')
R112_LAYERS_SHA256='587143fe8f8fbdc553fbc1df107658cc347f266d62512ff88d00d529522a03b0'
if R112_FP32_SELECTOR in SPECS:
    _r112_spec=SPECS[R112_FP32_SELECTOR]
    require(_r112_spec['callspec']==dict(use_key=True,device='cuda:0',seed=0,dtype='torch.float32',rotary_dim=32,head_size=64,num_heads=17,seq_len=11,batch_size=5,tensor_shape_fn='_get_batch_tensor_shape',is_neox_style=False),'exact R112 FP32 selector callspec')
    require(_r112_spec['roles']=={'input':[5,11,17,64],'key':[5,11,17,64],'positions':[5,11],'cache':[8192,32],'output0':[5,11,17,64],'output1':[5,11,17,64]},'exact R112 original tensor roles')
    _r112_spec['implementation']=R112_LAYERS
    _r112_spec['provider_code_source']=R112_LAYERS
    _r112_spec['sites']=[97]
    SOURCES[str(R112_LAYERS)]=R112_LAYERS_SHA256

# Every selected node executes the same unchanged installed R112 provider.
# Keep exact source SHA and the actual native call site for all fifteen profiles.
for _selected_r112 in LAYOUT_ROPE_NODES:
    SPECS[_selected_r112].update(implementation=R112_LAYERS,
        provider_code_source=R112_LAYERS, sites=[97])
for _selected_r112 in LAYOUT_ROPE_NODES_NEOX_TRUE:
    SPECS[_selected_r112].update(implementation=R112_LAYERS,
        provider_code_source=R112_LAYERS, sites=[97])

SOURCES.update({str(SITE/'vllm/model_executor/custom_op.py'):'967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f',str(SITE/'vllm/model_executor/layers/rotary_embedding/__init__.py'):'f703d3f7ca6be6b41837d4a07a27b94d1442149554bb4f4837cd3722671a5bbd',str(SITE/'jittor/nn/serving_ops.py'):'58863b61b829ced8cf0f6d4cfc1aff08961cfe80c9dbf041b8363f26941b1efd',str(SITE/'jittor/backends/acl/kernels/ops/rope_op.py'):'05233cd35843503ca47e1d07ae692104df0f154a3123469e9b20fb2653c11f23',str(ROOT/'upstream/vllm/tests/kernels/allclose_default.py'):'81bc751e3ff8241643323c33c5e3a955a431ef7a3889ccd89328bdabc3f90788'})
for _source in (GEMMA_TEST,GEMMA_PROVIDER,GEMMA_IR,SITE/'vllm/ir/op.py'):
 SOURCES[str(_source)]=hashlib.sha256(_source.read_bytes()).hexdigest()
SOURCES[str(NATIVE_LAYERNORM_TEST)]='c4f80e91b9686787d38df4bf88898a47d6ae500a1097d9b5881592b3aa7558f9'
SOURCES[str(NATIVE_COMPARE_TEST)]=NATIVE_COMPARE_SOURCE_SHA256
SOURCES[str(GEMMA_IR)]='65d33dcb96404ddde273acf84ef901151a8155a2cffc144bdd0c49fe1d576a22'
SOURCES[str(NATIVE_NUMPY_SOURCE)]=NATIVE_NUMPY_SOURCE_SHA256

def witness_boundary(spec):
    if spec.get('native_ir_function'):return 'after_original_target_tensor_numpy_readback_before_numpy_assertion'
    if spec.get('early_mode')=='actual_numpy_helper':return 'after_original_actual_numpy_before_original_expected_numpy'
    if spec.get('early_mode')=='first_numerical_assertion':return 'after_first_original_numerical_assert_before_next_assert'
    if spec.get('early_mode')=='post_cpu':return 'after_original_cpu_before_assertion_loop'
    return 'after_first_original_scalar_assert_before_loop_advance' if spec.get('early_line') else 'original_test_return_after_unchanged_assertions'

def keynone_target_rotary_dim(node):
    """Resolve only a frozen official no-key callspec, never runtime guesses."""
    require(node in FALSE_KEY_ROPE_NODES,'declared original no-key rotary node')
    spec=SPECS[node];call=spec['callspec'];head=call.get('head_size');requested=call.get('rotary_dim')
    require(call.get('use_key') is False and type(call.get('is_neox_style')) is bool and
        (call.get('is_neox_style') is True or node in KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES
         or node in CONTINUITY_KEYNONE_NODES or node in CONTINUITY_FP32_KEYNONE_NODES
         or node in LUNA_SHORT_KEYNONE_NODES or node in LUNA_SHORT_PARTIAL32_FP32_NODES),
        'fixed original no-key callspec boolean branch')
    require(type(head) is int and head in (64,80,120,256),'declared official head size')
    require(requested is None or (type(requested) is int and requested==32),'declared official partial32 or full-head parameter')
    effective=head if requested is None else requested
    shape_fn=call.get('tensor_shape_fn')
    require(shape_fn in ('_get_flat_tensor_shape','_get_batch_tensor_shape','_get_padded_tensor_shape'),'declared original shape function')
    expected_shape=([5,call['seq_len'],head] if shape_fn=='_get_flat_tensor_shape' else [5,call['seq_len'],17,head])
    require(spec['roles']['cache']==[8192,effective] and spec['roles']['input']==expected_shape and spec['roles']['output0']==expected_shape,'same frozen original cache/query/result shapes')
    return effective

def validate_padded_original_layout(node,row):
    spec=SPECS[node];call=spec['callspec']
    require(spec.get('passive_padded_layout') is True and call['tensor_shape_fn']=='_get_padded_tensor_shape','exact original padded scope')
    fn=next(x for x in ast.parse(ROPE_TEST.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='_get_padded_tensor_shape')
    require(row.get('shape_function')==dict(name='_get_padded_tensor_shape',source=str(ROPE_TEST),line=fn.lineno,sha256=SOURCES[str(ROPE_TEST)]),'exact real padded shape function source')
    require(row.get('original_query_shape')==spec['padded_original_shape'] and row.get('actual_query_shape')==spec['roles']['input'],'same official pre-slice and actual sliced query shapes')
    require(row.get('stride_source')==dict(path=str(SITE/'jittor/compat/torch/installers/tensor/method_api.py'),line=1066,sha256=hashlib.sha256((SITE/'jittor/compat/torch/installers/tensor/method_api.py').read_bytes()).hexdigest()),'real passive public stride source')
    require(isinstance(row.get('actual_query_stride'),list) and len(row['actual_query_stride'])==len(spec['roles']['input']) and all(type(v) is int for v in row['actual_query_stride']),'actual original query stride metadata, no assumed contiguous layout')
    if 'expected_query_stride' in spec:
        require(row.get('actual_query_stride')==spec['expected_query_stride'],'exact stride from original padded allocation and slice')
    require(row.get('same_original_query') is True and row.get('added_tensor_work') is False and row.get('added_sync') is False,'passive unchanged original query')

def passive_rope_return_metadata(value):
    # Exact built-in metadata only: never Tensor repr/len/evaluation.
    result=dict(type_module=type(value).__module__,type_name=type(value).__qualname__,is_none=value is None)
    if type(value) in (tuple,list):result.update(sequence_length=len(value),items_none=[item is None for item in value])
    return result

def passive_rope_exception_metadata(frame,exception):
    import traceback,types
    kind,value,tb=exception
    require(isinstance(kind,type) and issubclass(kind,BaseException) and isinstance(value,kind) and isinstance(tb,types.TracebackType),'real Python exception event')
    return dict(type=kind.__name__,message=str(value),source=frame.f_code.co_filename,function=frame.f_code.co_name,line=frame.f_lineno,traceback=''.join(traceback.format_exception(kind,value,tb)))

def validate_layout_batch_scope(nodes):
    require(tuple(nodes)==LAYOUT_ROPE_NODES and len(nodes)==12 and len(set(nodes))==12,
            'exact twelve remaining original key-enabled layout selectors')
    for node in nodes:
        spec=SPECS[node];call=spec['callspec'];shape_fn=call['tensor_shape_fn']
        require(spec['implementation']==spec['provider_code_source']==R112_LAYERS and spec['sites']==[97] and SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256,'exact installed R112 provider and native call site')
        require(call['use_key'] in (True,False) and call['is_neox_style'] is (False if call['use_key'] else True) and
            call['rotary_dim']==32 and call['dtype'] in ('torch.float32','torch.bfloat16') and
            call['head_size'] in (64,256) and call['seq_len'] in (11,8192) and call['batch_size']==5 and
            shape_fn in ('_get_batch_tensor_shape','_get_padded_tensor_shape'),
            'exact original partial32 callspec family')
        if call['dtype']=='torch.bfloat16':
            require(PARAMS[node].get('dtype')=='torch.bfloat16' and
                    PARAMS[node].get('role_dtypes')==spec['role_dtypes'],
                    'BF16 evidence parameters match original per-role dtype contract')
        expected=[5,call['seq_len'],17,call['head_size']]
        require(spec['roles']['input']==expected and spec['roles']['output0']==expected and
            spec['roles']['cache']==[8192,32] and spec['roles']['positions']==[5,call['seq_len']],
            'original target input/output/cache/position roles')
        if call['use_key']:
            require(spec['roles']['key']==expected and spec['roles']['output1']==expected and
                spec['required_assertion_lines']==[108,115] and node in GENERIC_LAYOUT_ROPE_NODES,
                'key=True original two-output assertions')
        else:
            require(spec['roles'].get('key') is None and 'key' not in spec['roles'] and
                spec['required_assertion_lines']==[108] and node in REMAINING_KEYNONE_LAYOUT_NODES,
                'key=None original query-only assertion')
        require(spec.get('passive_padded_layout') is (shape_fn=='_get_padded_tensor_shape'),
                'shape-specific passive padded-layout contract')
        if shape_fn=='_get_padded_tensor_shape':
            backing=[5,call['seq_len'],17,call['head_size']+64]
            stride=[call['seq_len']*17*(call['head_size']+64),17*(call['head_size']+64),call['head_size']+64,1]
            require(spec.get('padded_original_shape')==backing and spec.get('expected_query_stride')==stride,
                    'source-derived padded allocation and slice stride')
        else:
            require('padded_original_shape' not in spec and 'expected_query_stride' not in spec,
                    'batch-shaped layout has no padded allocation claim')
        itemsize=4 if call['dtype']=='torch.float32' else 2
        input_backing=5*call['seq_len']*17*(call['head_size']+(64 if shape_fn=='_get_padded_tensor_shape' else 0))*itemsize
        output_payload=5*call['seq_len']*17*call['head_size']*itemsize
        pos_payload=5*call['seq_len']*4;cache_payload=8192*32*itemsize
        expected_roles={'input':input_backing,'positions':pos_payload,'cache':cache_payload,'output0':output_payload}
        if call['use_key']:
            expected_roles['key']=output_payload;expected_roles['output1']=output_payload
        require(PARAMS[node]['memory_accounting']==dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
            original_query_backing_shape=[5,call['seq_len'],17,call['head_size']+(64 if shape_fn=='_get_padded_tensor_shape' else 0)],
            original_query_backing_bytes=input_backing,role_payload_bytes=expected_roles,
            declared_tensor_payload_bytes=sum(expected_roles.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'),
            'source-visible input/output payload accounting; allocator/workspace remain unknown')
    return True


def validate_neox_true_layout_batch_scope(nodes):
    require(tuple(nodes)==LAYOUT_ROPE_NODES_NEOX_TRUE and len(nodes)==8 and len(set(nodes))==8,
            'exact eight long-sequence original key-enabled NeoX selectors')
    for node in nodes:
        spec=SPECS[node];call=spec['callspec'];shape_fn=call['tensor_shape_fn']
        require(spec['implementation']==spec['provider_code_source']==R112_LAYERS and
            spec['sites']==[97] and SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256,
            'exact installed R112 provider and native call site')
        require(call['use_key'] is True and call['is_neox_style'] is True and
            call['rotary_dim']==32 and call['dtype'] in ('torch.float32','torch.bfloat16') and
            call['head_size'] in (64,256) and call['seq_len']==8192 and call['batch_size']==5 and
            call['num_heads']==17 and shape_fn in ('_get_batch_tensor_shape','_get_padded_tensor_shape'),
            'exact original partial32 long-sequence NeoX callspec')
        expected=[5,8192,17,call['head_size']]
        require(spec['roles']['input']==expected and spec['roles']['key']==expected and
            spec['roles']['output0']==expected and spec['roles']['output1']==expected and
            spec['roles']['positions']==[5,8192] and spec['roles']['cache']==[8192,32] and
            spec['required_assertion_lines']==[108,115],
            'unchanged original tensor roles and two-output assertions')
        require(spec.get('passive_padded_layout') is (shape_fn=='_get_padded_tensor_shape'),
            'shape-specific passive padded-layout contract')
        if shape_fn=='_get_padded_tensor_shape':
            backing=[5,8192,17,call['head_size']+64]
            stride=[8192*17*(call['head_size']+64),17*(call['head_size']+64),call['head_size']+64,1]
            require(spec.get('padded_original_shape')==backing and spec.get('expected_query_stride')==stride,
                'source-derived padded allocation and slice stride')
        else:
            require('padded_original_shape' not in spec and 'expected_query_stride' not in spec,
                'batch-shaped layout has no padded allocation claim')
        require(PARAMS[node]['memory_accounting']['allocator_peak_bytes']=='UNKNOWN' and
            PARAMS[node]['memory_accounting']['workspace_bytes']=='UNKNOWN',
            'allocator peak and workspace remain unknown')
    return True


def validate_keynone_rotary_source_contract():
    """Pin the official None resolution and cache geometry to their original ASTs."""
    test=next(x for x in ast.parse(ROPE_TEST.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='test_rotary_embedding')
    require(any(isinstance(x,ast.If) and ast.unparse(x.test)=='rotary_dim is None' and any(isinstance(y,ast.Assign) and ast.unparse(y)=='rotary_dim = head_size' for y in x.body) for x in ast.walk(test)),'original test resolves None to head size')
    dictionaries=[x for x in ast.walk(test) if isinstance(x,ast.Dict)]
    require(any(any(isinstance(k,ast.Constant) and k.value=='partial_rotary_factor' and ast.unparse(v)=='rotary_dim / head_size' for k,v in zip(d.keys,d.values)) for d in dictionaries),'original partial rotary factor')
    init=SITE/'vllm/model_executor/layers/rotary_embedding/__init__.py'
    get=next(x for x in ast.parse(init.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='get_rope')
    require(any(isinstance(x,ast.Assign) and ast.unparse(x)=='rotary_dim = int(head_size * partial_rotary_factor)' for x in ast.walk(get)),'official get_rope effective rotary dimension')
    require(any(isinstance(x,ast.Assign) and ast.unparse(x).startswith('rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base, is_neox_style, dtype)') for x in ast.walk(get)),'official default RotaryEmbedding constructor')
    base=ast.parse(ROPE_BASE.read_text());cls=next(x for x in base.body if isinstance(x,ast.ClassDef) and x.name=='RotaryEmbeddingBase')
    inv=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_compute_inv_freq');cache=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_compute_cos_sin_cache')
    require(any(isinstance(x,ast.Call) and ast.unparse(x)=='torch.arange(0, self.rotary_dim, 2, dtype=torch.float)' for x in ast.walk(inv)),'original half-rotary frequency width')
    statements={ast.unparse(x) for x in cache.body if isinstance(x,ast.Assign)}
    require("t = torch.arange(self.max_position_embeddings, dtype=torch.float)" in statements and "freqs = torch.einsum('i,j -> ij', t, inv_freq)" in statements and "cache = torch.cat((cos, sin), dim=-1)" in statements,'original cache rows and concatenated rotary width')
    common=ast.parse(ROPE_COMMON.read_text());apply_cls=next(x for x in common.body if isinstance(x,ast.ClassDef) and x.name=='ApplyRotaryEmb')
    apply_fn=next(x for x in apply_cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward_static')
    def exact_statement(node, source):
        # Compare syntax, not ast.unparse's version-dependent tuple spelling.
        return ast.dump(node, include_attributes=False) == ast.dump(
            ast.parse(source).body[0], include_attributes=False)
    branch_ifs=[x for x in ast.walk(apply_fn) if isinstance(x,ast.If) and ast.unparse(x.test)=='is_neox_style']
    require(len(branch_ifs)==2 and
        any(any(isinstance(y,ast.Assign) and exact_statement(y,'x1, x2 = torch.chunk(x, 2, dim=-1)') for y in x.body)
            and any(isinstance(y,ast.Assign) and exact_statement(y,'x1 = x[..., ::2]') for y in x.orelse)
            and any(isinstance(y,ast.Assign) and exact_statement(y,'x2 = x[..., 1::2]') for y in x.orelse) for x in branch_ifs) and
        any(any(isinstance(y,ast.Assign) and exact_statement(y,'output = torch.cat((o1, o2), dim=-1)') for y in x.body)
            and any(isinstance(y,ast.Assign) and exact_statement(y,'output = torch.stack((o1, o2), dim=-1).flatten(-2)') for y in x.orelse)
            for x in branch_ifs), 'both original NeoX split and output-reconstruction branches')


def validate_layernorm_native_source_contract():
    """Pin original selectors, their ordinary IR arithmetic, and device gate."""
    tree=ast.parse(NATIVE_LAYERNORM_TEST.read_text())
    cls={x.name:x for x in tree.body if isinstance(x,ast.ClassDef)}
    aliases={ast.unparse(x.targets[0]):ast.unparse(x.value) for x in tree.body
             if isinstance(x,ast.Assign) and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)}
    require(aliases.get('rms_norm_native')=="ir.ops.rms_norm.impls['native'].impl_fn" and
            aliases.get('fused_add_rms_norm_native')=="ir.ops.fused_add_rms_norm.impls['native'].impl_fn",
            'test aliases are the registered original native IR implementations')
    require(aliases.get('IS_GPGPU_DEVICE')=='current_platform.is_cuda_alike() or current_platform.is_xpu()',
            'original accelerator gate includes the ACL CUDA-alike platform')
    for name in ('TestRMSNorm','TestFusedAddRMSNorm'):
        c=cls[name]
        test=next(x for x in c.body if isinstance(x,ast.FunctionDef) and x.name=='test_native_semantics')
        params=[x for x in c.decorator_list if isinstance(x,ast.Call) and ast.unparse(x.func)=='pytest.mark.parametrize']
        dtype=params[0] if params and ast.literal_eval(params[0].args[0])=='dtype' else next(
            x for x in c.decorator_list if isinstance(x,ast.Call) and ast.unparse(x.func)=='pytest.mark.parametrize'
            and ast.literal_eval(x.args[0])=='dtype')
        require(ast.unparse(dtype.args[1])=='[torch.float16, torch.bfloat16, torch.float32]',
                'official dtype index order remains fp16,bf16,fp32')
        skip=next(x for x in c.decorator_list if isinstance(x,ast.Call) and ast.unparse(x.func)=='pytest.mark.skipif')
        require(ast.unparse(skip.args[0])=='not IS_GPGPU_DEVICE','native test is accelerator-gated, not CPU-fixed')
        require(any(isinstance(x,ast.Assign) and 'generate_inputs' in ast.unparse(x.value)
                    and 'num_tokens=4' in ast.unparse(x.value) and 'hidden_size=8' in ast.unparse(x.value)
                    for x in ast.walk(test)),'original body retains its fixed [4,8] fixture')
        require(not any(isinstance(x,ast.Call) and any(t in ast.unparse(x.func).lower() for t in ('backward','grad','autograd'))
                        for x in ast.walk(test)),'selected semantics body has no gradient call')
        native_name='fused_add_rms_norm_native' if name=='TestFusedAddRMSNorm' else 'rms_norm_native'
        native_calls=sum(isinstance(x,ast.Call) and ast.unparse(x.func)==native_name for x in ast.walk(test))
        require(native_calls==(5 if name=='TestFusedAddRMSNorm' else 4),
                'exact unchanged native function call count')
    ir_tree=ast.parse(GEMMA_IR.read_text())
    native={x.name:x for x in ir_tree.body if isinstance(x,ast.FunctionDef)}
    for name,required in {
        'rms_norm':('x.to(torch.float32)','x_var.pow(2)','x_var.pow(2).mean(dim=-1, keepdim=True)','torch.rsqrt(variance + epsilon)'),
        'fused_add_rms_norm':('x.to(torch.float32)','x + x_residual.to(torch.float32)','torch.rsqrt(variance + epsilon)'),
    }.items():
        body=ast.unparse(native[name])
        require(all(statement in body for statement in required),'native IR uses the expected ordinary tensor primitives')
    native_returns={name:[x for x in ast.walk(native[name]) if isinstance(x,ast.Return)]
                    for name in ('rms_norm','fused_add_rms_norm')}
    require(len(native_returns['rms_norm'])==1 and
            ast.unparse(native_returns['rms_norm'][0].value)=='x.to(orig_dtype)' and
            native_returns['rms_norm'][0].lineno==21 and
            len(native_returns['fused_add_rms_norm'])==1 and
            ast.unparse(native_returns['fused_add_rms_norm'][0].value)=='(x.to(orig_dtype), x_residual)' and
            native_returns['fused_add_rms_norm'][0].lineno==62,
            'native output-producing return sites are the pinned original cast expressions')
    utility_tree=ast.parse(NATIVE_COMPARE_TEST.read_text())
    utility=next(x for x in utility_tree.body if isinstance(x,ast.FunctionDef) and x.name=='assert_close')
    require(utility.lineno==31 and any(isinstance(x,ast.Call) and
            ast.unparse(x.func)=='torch.testing.assert_close' for x in ast.walk(utility)) and
            SOURCES[str(NATIVE_COMPARE_TEST)]==NATIVE_COMPARE_SOURCE_SHA256,
            'official IR assert_close helper and natural torch.testing comparison source')
    expected_comparisons={
        'TestRMSNorm':('assert_close(ir.ops.rms_norm, out2, out)',76),
        'TestFusedAddRMSNorm':('assert_close(ir.ops.fused_add_rms_norm, (out, residual_out), (expected_out, expected_residual))',300),
    }
    for class_name,(expression,line) in expected_comparisons.items():
        cls=next(x for x in ast.parse(NATIVE_LAYERNORM_TEST.read_text()).body
                 if isinstance(x,ast.ClassDef) and x.name==class_name)
        test=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='test_native_semantics')
        matches=[x for x in ast.walk(test) if isinstance(x,ast.Expr) and
                 isinstance(x.value,ast.Call) and ast.unparse(x.value)==expression]
        require(len(matches)==1 and matches[0].lineno==line,
                'exact first original native output comparison and caller line')
    platform=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/subagent-b1-unit-20261118/rope-e8-backport-reception-r112-20261202/target/jittor_vllm/_acl_platform.py').read_text()
    require('device_type = "cuda"' in platform and 'return [torch.bfloat16, torch.float32]' in platform and
            'def is_cuda_alike(self):' in platform and 'return True' in platform,
            'R112 exact device and supported dtype contract')


def validate_layernorm_native_scope(nodes):
    require(type(nodes) in (tuple,list) and tuple(nodes)==NATIVE_LAYERNORM_NODES and
            len(nodes)==4 and len(set(nodes))==4,
            'only the four existing bf16/fp32 short native LayerNorm selectors')
    for node in nodes:
        spec=SPECS[node];fused='TestFusedAddRMSNorm' in node;dtype='torch.bfloat16' if node.endswith('dtype1]') else 'torch.float32'
        require(spec['native_ir_function'] is True and spec['native_dtype']==dtype and
                spec['callspec']=={'epsilon':1e-5,'hidden_size':2048,'n_tokens':1,'dtype':dtype},
                'exact source selector parameters and admitted dtype')
        require(spec['roles']==({'input':[4,8],'residual':[4,8],'weight':[8],
                    'output0':[4,8],'output1':[4,8]} if fused else
                    {'input':[4,8],'weight':[8],'output':[4,8]}),
                'actual fixed test-body tensor roles, distinct from decorator parameters')
        require(spec['provider_calls']==(5 if fused else 4) and spec['target_call_index']==1,
                'native call count and first naturally asserted target call')
        require(spec['implementation']==GEMMA_IR and spec['sites']==[spec['native_output_source_line']] and
                spec['native_output_source_line']==(62 if fused else 21) and
                spec['compute_ops']==('fused_op',) and
                spec['native_compare_line']==(300 if fused else 76) and
                spec['native_compare_helper_line']==31,
                'native witness uses only the exact output cast site and first original comparison')
    validate_layernorm_native_source_contract()
    return True

def native_target_frame_matches(frame,target_frame):
    """Match a live target frame by object identity, never a recyclable id()."""
    return target_frame is not None and frame is target_frame

def check_sources():
    for path,digest in SOURCES.items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'basic original source '+path)
    validate_keynone_rotary_source_contract()
    validate_layernorm_native_scope(NATIVE_LAYERNORM_NODES)

def validate_identity(t,stage,node):
    roles=SPECS[node]['roles']
    require(t.get('role') in roles and t.get('shape')==roles[t['role']],'exact basic Tensor role/shape')
    require(t.get('stage')==stage and t.get('owner')=='jittor.Var' and t.get('tensor_origin',{}).get('contract_matches') is True,'Tensor/getter owner')
    require(t.get('dtype')==SPECS[node].get('role_dtypes',{}).get(t.get('role'),'torch.float32') and t.get('device')=='npu:0' and t.get('placement_backend')==2 and t.get('device_id')==0,'float32 ACL2/user0 Tensor')
    math_result=stage=='execution' and t.get('role') in SPECS[node].get('math_result_roles',())
    require(t.get('location') in (('none','device') if stage=='graph' or math_result else ('device',)),'stage-specific residence')
    if math_result:
        require(t.get('allocation_scope')==('DEVICE_STORAGE_OBSERVED' if t['location']=='device' else 'NO_STANDALONE_ALLOCATION_OBSERVED'),'honest math allocation observation')
    m=t.get('sdk_mapping',{})
    require(validate_sdk_mapping(m,PHYSICAL_DEVICE) and m.get('logical_device')==EXPECTED_LOGICAL_DEVICE and t.get('sdk_mapping_scope')=='authenticated_runtime_mapping','SDK physical device/source domain')

def serial_history_window(before,early):
    """Prior-node overwrite is allowed only when the entire new seq window survives."""
    from sampler_evidence import parse_launch_history
    def read(raw):
        require(type(raw) is str and len(raw)<65536,'bounded native history')
        counters={}
        for key in ('overwritten','unavailable_threads','unrecorded_origin_captures'):
            match=re.search(r'\b'+key+r'=(\d+)',raw)
            require(match is not None,'missing native integrity counter')
            counters[key]=int(match[1])
        require(counters['unavailable_threads']==counters['unrecorded_origin_captures']==0,'native source capture unavailable')
        return parse_launch_history(raw),counters
    old,bc=read(before);new,ac=read(early)
    require(ac['overwritten']>=bc['overwritten'],'native history counter regressed')
    high=max((r['sequence'] for r in old),default=0)
    fresh=sorted(r['sequence'] for r in new if r['sequence']>high)
    # The report prints only newest 16 matching rows although each native ring
    # retains 64. With this single admitted accelerator worker, a global new
    # launch span <=64 cannot evict a current-node record from any ring. The
    # exact target must still be actually visible below; formatting omission
    # never manufactures a selected event. CPU compute is not recorded by
    # exec_runner.cc:1085, other accelerators are excluded by admission.
    require(bool(fresh) and len(fresh)==len(set(fresh)) and 0<fresh[-1]-high<=64,'current node history window lost events')
    return old,new

TARGET_VISIBLE_SAMPLER_NODES=frozenset(
    [f'tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[{k}-32-cuda:0]' for k in range(3)]+
    [f'tests/v1/sample/test_sampler.py::test_sampler_bad_words[bad_words_lengths{k}-32-cuda:0]' for k in range(3)])

TARGET_VISIBLE_MATH_NODES=frozenset((MEAN_CHUNKED_NODE,*ROPE_NODES,*GENERIC_ROPE_NODES,*GENERIC_LAYOUT_ROPE_NODES,*FALSE_KEY_ROPE_NODES,*NATIVE_LAYERNORM_NODES))

def target_visible_history(before,early,shared_boundary=None):
    """Exact target existence only; evicted events are not declared unrelated."""
    from sampler_evidence import parse_launch_history
    def read(raw):
        require(type(raw) is str and len(raw)<65536,'bounded native history')
        counters={}
        for key in ('overwritten','unavailable_threads','unrecorded_origin_captures'):
            found=re.findall(r'\b'+key+r'=([^;\s]+)',raw)
            require(len(found)==1 and re.fullmatch(r'[0-9]+',found[0]) is not None,'missing or ambiguous native integrity counter')
            counters[key]=int(found[0])
        require(counters['unavailable_threads']==counters['unrecorded_origin_captures']==0,'native source capture unavailable')
        rows=parse_launch_history(raw)
        require(len({r['sequence'] for r in rows})==len(rows) and all(r['sequence']>0 for r in rows),'ambiguous native event sequences')
        return rows,counters
    old,bc=read(before);new,ac=read(early)
    require(bool(old) and ac['overwritten']>=bc['overwritten'],'nonregressing native counter baseline')
    if shared_boundary is None:
        require(bc['overwritten']==0,'independent worker native counter baseline')
    else:
        require(type(shared_boundary) is dict and shared_boundary.get('schema')=='ONE_PYTEST_NODE_BOUNDARY_V1'
            and type(shared_boundary.get('ordinal')) is int and 1<=shared_boundary['ordinal']<=100
            and type(shared_boundary.get('worker_pid')) is int and shared_boundary['worker_pid']>0
            and type(shared_boundary.get('Core_module_id')) is int and shared_boundary['Core_module_id']>0
            and type(shared_boundary.get('entered_monotonic_ns')) is int and shared_boundary['entered_monotonic_ns']>0,
            'authenticated same-worker node boundary metadata')
    return old,new

def selected_events(node,before,early,shared_boundary=None,native_target_numpy=None):
    if node in NATIVE_LAYERNORM_NODES:
        require(shared_boundary is None,'native local witness cannot borrow a foreign shared boundary')
        require(type(native_target_numpy) is dict and
            native_target_numpy.get('call_index')==SPECS[node]['target_call_index'] and
            native_target_numpy.get('source')==str(NATIVE_NUMPY_SOURCE) and
            native_target_numpy.get('source_sha256')==SOURCES[str(NATIVE_NUMPY_SOURCE)] and
            native_target_numpy.get('line')==954 and
            native_target_numpy.get('provider_source')==str(SPECS[node]['implementation']) and
            native_target_numpy.get('provider_function')==SPECS[node]['provider'] and
            native_target_numpy.get('output_role')==('output0' if 'TestFusedAddRMSNorm' in node else 'output') and
            native_target_numpy.get('caller_source')==str(SITE/'jittor/compat/torch/installers/utilities.py') and
            native_target_numpy.get('caller_line')==535 and
            native_target_numpy.get('boundary')=='same_original_target_numpy_call_return' and
            type(native_target_numpy.get('before')) is str and type(native_target_numpy.get('after')) is str and
            native_target_numpy.get('returned_ndarray') is True and
            native_target_numpy.get('same_original_target_tensor') is True,
            'exact original native target Tensor NumPy call/return boundary')
        old,new=target_visible_history(native_target_numpy['before'],native_target_numpy['after'])
        high=max((r['sequence'] for r in old),default=0)
        spec=SPECS[node];site=str(spec['implementation'])+':'+str(spec['native_output_source_line'])
        rows=[r for r in new if r['sequence']>high and r['site']==site and r['operation']=='fused_op']
        require(len(rows)==1,'one fresh ACL fused_op during exact native output NumPy conversion')
        return rows
    if shared_boundary is not None:
        require(shared_boundary.get('node')==node,'shared witness belongs to this exact node')
        old,new=target_visible_history(before,early,shared_boundary)
    elif node in TARGET_VISIBLE_SAMPLER_NODES or node in TARGET_VISIBLE_MATH_NODES:
        old,new=target_visible_history(before,early)
    elif node in SERIAL_MATH_NODES:
        old,new=serial_history_window(before,early)
    else:
        old=parse_history(before);new=parse_history(early)
    high=max((r['sequence'] for r in old),default=0)
    spec=SPECS[node];sites={str(spec['implementation'])+':'+str(line) for line in spec['sites']}
    rows=[r for r in new if r['sequence']>high and r['site'] in sites and r['operation'] in spec.get('compute_ops',COMPUTE_OPS)]
    require(bool(rows),'fresh original '+spec['semantic']+' ACL submit missing')
    return rows

def make_witness(node,before,early,pid,shared_boundary=None,native_target_numpy=None,native_comparison=None):
    spec=SPECS[node]
    w=dict(node=node,worker_pid=pid,before=before,early=early,selected=selected_events(node,before,early,shared_boundary,native_target_numpy),
        backend='acl',user=0,physical=PHYSICAL_DEVICE,source_sha256=SOURCES[str(spec['implementation'])],capture_count=1,
        boundary=witness_boundary(spec),same_original_input=True,same_original_output=True,added_tensor_work=False,added_sync=False)
    if node in NATIVE_LAYERNORM_NODES:
        require(type(native_comparison) is dict and
            native_comparison.get('official_source')==str(spec['official']) and
            native_comparison.get('official_line')==spec['native_compare_line'] and
            native_comparison.get('helper_source')==str(NATIVE_COMPARE_TEST) and
            native_comparison.get('helper_source_sha256')==SOURCES[str(NATIVE_COMPARE_TEST)] and
            native_comparison.get('helper_line')==spec['native_compare_helper_line'] and
            native_comparison.get('torch_assert_source') in SOURCES and
            native_comparison.get('torch_assert_source_sha256')==SOURCES.get(native_comparison.get('torch_assert_source')) and
            native_comparison.get('torch_assert_line')==535 and
            native_comparison.get('natural_numpy_readback') is True and
            native_comparison.get('actual_numpy') is True and native_comparison.get('expected_numpy') is True and
            native_comparison.get('target_output_identity') is True,
            'original target comparison completed its source-bound natural NumPy readback')
        w['native_target_numpy']=dict(native_target_numpy)
        w['native_comparison']=dict(native_comparison)
    if shared_boundary is not None:
        require(shared_boundary.get('node')==node and shared_boundary.get('worker_pid')==pid,
                'shared witness exact worker/node ownership')
        w.update(history_contract='SHARED_WORKER_VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1',
                 shared_boundary=dict(shared_boundary),exhaustive_history_claim=False,
                 evicted_events_declared_unrelated=False)
    elif node in TARGET_VISIBLE_SAMPLER_NODES or node in TARGET_VISIBLE_MATH_NODES:
        w.update(history_contract='VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1',exhaustive_history_claim=False,evicted_events_declared_unrelated=False)
    require(len(canonical(w))<=196608,'bounded witness')
    w['sha256']=hashlib.sha256(canonical(w)).hexdigest();return w

def validate_witness(w,node):
    require(type(w) is dict,'missing witness')
    payload={k:v for k,v in w.items() if k!='sha256'}
    require(len(canonical(payload))<=196608 and hashlib.sha256(canonical(payload)).hexdigest()==w.get('sha256'),'witness overwritten')
    require(w.get('node')==node and type(w.get('worker_pid')) is int and w['worker_pid']>0 and w.get('backend')=='acl' and w.get('user')==0 and w.get('physical')==PHYSICAL_DEVICE,'witness own worker/device')
    require(w.get('source_sha256')==SOURCES[str(SPECS[node]['implementation'])] and w.get('capture_count')==1 and w.get('boundary')==witness_boundary(SPECS[node]),'source/boundary')
    require(w.get('same_original_input') is True and w.get('same_original_output') is True and w.get('added_tensor_work') is False and w.get('added_sync') is False,'no replacement work')
    boundary=w.get('shared_boundary')
    if boundary is not None:
        require(w.get('history_contract')=='SHARED_WORKER_VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1'
            and boundary.get('node')==node and boundary.get('worker_pid')==w['worker_pid']
            and w.get('exhaustive_history_claim') is False and w.get('evicted_events_declared_unrelated') is False,
            'shared-worker exact target evidence scope')
    elif node in TARGET_VISIBLE_SAMPLER_NODES or node in TARGET_VISIBLE_MATH_NODES:
        require(w.get('history_contract')=='VISIBLE_EXACT_TARGET_NOT_EXHAUSTIVE_V1' and w.get('exhaustive_history_claim') is False and w.get('evicted_events_declared_unrelated') is False,'honest bounded native evidence scope')
    native_target_numpy=w.get('native_target_numpy') if node in NATIVE_LAYERNORM_NODES else None
    require(w.get('selected')==selected_events(node,w['before'],w['early'],boundary,native_target_numpy),'exact target association')
    if node in NATIVE_LAYERNORM_NODES:
        compare=w.get('native_comparison',{});spec=SPECS[node]
        require(boundary is None and
            compare.get('official_source')==str(spec['official']) and compare.get('official_line')==spec['native_compare_line'] and
            compare.get('helper_source')==str(NATIVE_COMPARE_TEST) and compare.get('helper_source_sha256')==SOURCES[str(NATIVE_COMPARE_TEST)] and
            compare.get('helper_line')==spec['native_compare_helper_line'] and
            compare.get('torch_assert_source') in SOURCES and
            compare.get('torch_assert_source_sha256')==SOURCES[compare.get('torch_assert_source')] and
            compare.get('torch_assert_line')==535 and compare.get('natural_numpy_readback') is True and
            compare.get('actual_numpy') is True and compare.get('expected_numpy') is True and
            compare.get('target_output_identity') is True and
            compare.get('boundary')=='after_original_target_tensor_numpy_readback_before_numpy_assertion' and
            compare.get('target_numpy_source')==str(NATIVE_NUMPY_SOURCE) and
            compare.get('target_numpy_source_sha256')==SOURCES[str(NATIVE_NUMPY_SOURCE)] and
            compare.get('target_numpy_line')==954,
            'native original source-bound comparison and NumPy boundary')

def validate_rope_comparisons(e,node):
    if not SPECS[node].get('original_reference_target'):return
    source=SITE/'jittor/compat/torch/installers/utilities.py'
    require(e.get('assert_close_source')==dict(path=str(source),sha256=SOURCES[str(source)],line=535),'official loaded assert_close source')
    require(e.get('assert_close_calls')=={str(line):dict(calls=1,returns=1,same_original_values=True) for line in SPECS[node]['required_assertion_lines']},'two original assert_close calls returned')
    if SPECS[node].get('none_input_args'):
        require(e.get('rope_none_contract')=={'reference_key':None,'reference_ref_key':None,'target_key':None,'target_out_key':None},'original no-key path exact None inputs and outputs')
    require(e.get('official_returns')==1 and not e.get('original_exception') and not e.get('trace_error') and not e.get('original_call_failed'),'normal original comparison/test completion')
    require(e.get('early_boundary',{}).get('line')==SPECS[node]['early_line'] and e.get('observed_assertion_lines')==SPECS[node]['required_assertion_lines'],'original comparison boundary and final sites')
    if node in FALSE_KEY_ROPE_NODES:
        target=e.get('target_static',{});helper=target.get('math_helper',{})
        require(target.get('rotary_dim')==keynone_target_rotary_dim(node) and target.get('head_size')==SPECS[node]['callspec']['head_size'] and target.get('is_neox_style') is SPECS[node]['callspec']['is_neox_style'],'same frozen effective rotary dimension, head size, and exact original boolean')
        require(target.get('calls')==target.get('returns')==1 and target.get('source')==str(ROPE_BASE) and target.get('line')==161 and
            target.get('target_route')==dict(source=str(SPECS[node]['official']),line=106) and target.get('key_none') is True and
            target.get('output_key_none') is True and target.get('same_original_assertion_actual') is True,'exact no-key target static/result route')
        require(helper.get('calls')==helper.get('returns')==1 and helper.get('source')==str(ROPE_COMMON) and helper.get('math_site_line')==175 and
            helper.get('operation')=='fused_op' and helper.get('same_original_query_rot') is True and
            target.get('query_rot_is_helper_result') is True,'exact original common.py rotary arithmetic helper')
        if SPECS[node].get('passive_padded_layout'):validate_padded_original_layout(node,target.get('original_padded_layout',{}))
        boundary=target.get('actual_numpy_boundary',{})
        require(boundary.get('line')==539 and boundary.get('actual_local')=='out_query' and boundary.get('expected_local')=='ref_query' and
            boundary.get('actual_tensor_captured_at_call') is True and boundary.get('actual_is_numpy_array') is True and
            type(boundary.get('actual_numpy_shape')) is list and boundary.get('expected_is_original_reference') is True and
            target.get('assert_actual_tensor_captured') is True,'actual target conversion boundary paired with reference')
    if SPECS[node].get('passive_padded_layout') and not SPECS[node].get('none_input_args'):
        validate_padded_original_layout(node,e.get('original_padded_layout',{}))

def validate_gemma_completion(e):
    source=SITE/'jittor/compat/torch/installers/utilities.py'
    require(e.get('assert_close_source')==dict(path=str(source),sha256=SOURCES[str(source)],line=535),'official loaded assert_close source')
    require(e.get('gemma_comparison')==dict(calls=1,returns=1,same_original_values=True,actual_numpy_completed=True),'one original Gemma comparison completed')
    require(e.get('gemma_native')==dict(calls=1,returns=1,same_original_input=True,same_provider_effective_weight=True,same_original_output=True,source=str(GEMMA_IR),sha256=SOURCES[str(GEMMA_IR)]),'same actual native IR invocation')
    require(e.get('official_returns')==1 and not e.get('original_exception') and not e.get('trace_error') and not e.get('original_call_failed') and not e.get('helper_exception'),'normal original Gemma/helper completion')
    require(e.get('observed_assertion_lines')==[249,259,260] and e.get('early_boundary',{}).get('line')==539,'all original Gemma assertions and actual-read boundary')

def validate_native_layernorm_evidence(e,node):
    validate_layernorm_native_scope(NATIVE_LAYERNORM_NODES)
    spec=SPECS[node]
    expected_calls=[dict(index=i,source=str(spec['implementation']),function=spec['provider'],
                         target=(i==spec['target_call_index']))
                    for i in range(1,spec['provider_calls']+1)]
    require(e.get('native_calls')==expected_calls and e.get('native_target_captures')==1,
            'all original native calls observed and the exact selected call captured once')
    require(e.get('parameters')==PARAMS[node] and PARAMS[node]['dtype']==spec['native_dtype'] and
            PARAMS[node]['role_dtypes']==spec['role_dtypes'],
            'native selector report preserves original selected dtype for every tensor role')

def validate_prior_call_records(e,node):
    prior=e.get('prior_calls',[])
    if node in NATIVE_LAYERNORM_NODES:
        require(prior==[],'native IR uses one complete selected call sequence, not unfinished prior-call records')
        return
    require(len(prior)==SPECS[node].get('provider_calls',1)-1,'all original prior call records')
    for call in prior:
        require(call.get('unfinished_output_is_none') is True,'original prior unfinished result')
        validate_identity(call['graph_input'],'graph',node)

def validate_evidence(e,node):
    validate_rope_comparisons(e,node)
    if node in NATIVE_LAYERNORM_NODES:validate_native_layernorm_evidence(e,node)
    if node==GEMMA_NODE:validate_gemma_completion(e)
    require(e.get('node')==node and e.get('parameters')==PARAMS[node] and e.get('sources')==SOURCES,'fixed node/source/parameters')
    require(not e.get('first_error') and not e.get('original_call_failed') and not e.get('original_exception'),'original call/evidence failure')
    require(e.get('calls')==e.get('returns')==SPECS[node].get('provider_calls',1) and e.get('official_returns')==1 and e.get('same_original_locals') is True,'all original calls and same final locals')
    require(bool(e.get('assertion_lines')) and e['assertion_lines']==e.get('observed_assertion_lines'),'original assertion sites')
    validate_prior_call_records(e,node)
    if SPECS[node].get('host_metadata_scope'):
        h=e.get('host_metadata_context',{})
        require(h.get('calls')==h.get('returns')==SPECS[node].get('metadata_calls',1) and h.get('restored') is True and h.get('source')==str(TEST_METHODS) and h.get('sha256')==SOURCES[str(TEST_METHODS)] and h.get('before')==h.get('after') and h.get('before',{}).get('active')=='cuda:0' and h.get('inside',{}).get('active')=='cpu','original public CPU helper scope and restore')
        require(set(h.get('tensors',{}))==({'prompt_lens','prompt_lens_cpu','seq_lens_cpu','num_scheduled_tokens_cpu','first_token_indices_gpu','last_token_indices_gpu'} | ({'prompt_token_ids_cpu','prompt_token_ids'} if SPECS[node].get('host_metadata_token_ids') else set())),'original Host metadata roles')
        for t in h['tensors'].values():require(t.get('tensor_origin',{}).get('contract_matches') and t.get('device')=='cpu' and t.get('placement_backend')==0 and t.get('location') in ('none','cpu'),'source-bound Host metadata')
        require(len(h.get('passes',[]))==SPECS[node].get('metadata_calls',1),'all original helper pass records')
        for call in h['passes']:
            require(call['before']==call['after'] and call['restored'] is True and call['before']['active']=='cuda:0' and call['inside']['active']=='cpu' and set(call['tensors'])==set(h['tensors']),'every original helper restores')
            for t in call['tensors'].values():require(t.get('tensor_origin',{}).get('contract_matches') and t.get('device')=='cpu' and t.get('placement_backend')==0 and t.get('location') in ('none','cpu'),'every original helper Host metadata')
    for stage in ('graph','execution'):
        require(set(e.get(stage,{}))==execution_roles(node) if stage=='execution' else set(e.get(stage,{}))==set(SPECS[node]['roles']),'all target Tensor roles')
        for name,t in e[stage].items():
            require(name==t.get('role'),'Tensor role label');validate_identity(t,stage,node)
    c=e.get('device_context',{})
    require(c.get('sources')==CONTEXT_MODULES and c.get('scope')=='pytest_runtest_call_only' and c.get('api')=='with torch.device("cuda:0")','public context source/scope')
    require(c.get('before',{}).get('active') is None and c.get('inside',{}).get('active')=='cuda:0' and c['inside']['thread']==c['before']['thread'],'context entry')
    require(c.get('restored') is True and c.get('before')==c.get('after') and c.get('adds_tensor_work') is False and c.get('adds_sync') is False and c.get('manual_device_set') is False,'context restored/no added work')
    validate_witness(e.get('witness'),node)
    if SPECS[node].get('storage_copy'):validate_copy_proof(e,node)
    require(e.get('worker_pid')==e['witness']['worker_pid'],'own witness')

def reports_passed(test,node):
    if test.get('collected')!=[node] or test.get('collection_errors'):return False
    reports=test.get('reports',[])
    if len(reports)!=3 or {r['when'] for r in reports}!={'setup','call','teardown'} or any(r['nodeid']!=node or r['outcome']!='passed' or r.get('wasxfail') for r in reports):return False
    try:validate_evidence(test.get('pooler_node_evidence',{}),node)
    except (RuntimeError,KeyError,TypeError):return False
    return True

def node_status(test,receipt,outer,node):
    if not test.get('reports'):return 'BLOCKED'
    if not reports_passed(test,node):return 'FAIL'
    if not(test.get('exit_code')==0 and test.get('npu_assertion_evidence_complete') is True and receipt.get('test_process_exit_code')==0 and receipt.get('timed_out') is False and outer.get('process_exit_code')==0 and outer.get('normal_exit') is True and not outer.get('timed_out') and not outer.get('forced_signals') and all(test.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally'))):return 'FAIL'
    return 'PASS'

def execution_roles(node):
    return set(SPECS[node]['roles'])-({'input'} if SPECS[node].get('storage_copy') else set())

def parse_var_debug(raw):
    require(type(raw) is str and len(raw)<=8192,'bounded public Var debug')
    match=re.match(r'^Var\((\d+):[^,]*,[^,]*,[^,]*,([0-9a-fA-F]+)\)',raw)
    require(match is not None,'official Var debug format')
    return dict(raw=raw,var_id=int(match[1]),pointer=int(match[2],16))

def copy_ancestry(proof):
    graph=proof['return_graph'];infos=graph['nodes_info'];edges=graph['inputs']
    require(0<len(infos)<=4096 and len(edges)==len(infos) and len(canonical(graph))<=2097152,'bounded public graph')
    ids={}
    for i,text in enumerate(infos):
        m=re.match(r'^(Var|Op)\((\d+)[:)]',text);require(m is not None,'public graph node format')
        require(int(m[2]) not in ids,'unique graph node ids');ids[int(m[2])]=i
    require(all(type(row) is list and all(type(v) is int and 0<=v<len(infos) for v in row) for row in edges),'graph edge indices')
    def ancestors(index):
        seen=set();todo=[index]
        while todo:
            item=todo.pop()
            if item not in seen:seen.add(item);todo.extend(edges[item])
        return seen
    original=ids[proof['input_before']['var_id']];copy_nodes=set()
    calls=proof['public_clone_calls'];require(bool(calls) and all(set(c)>={'input','output','source','line'} for c in calls),'actual original clone calls complete')
    for call in calls:
        result=ids[call['output']['var_id']];parents=edges[result]
        require(len(parents)==1 and re.search(r',copy(?:\.[^,()]+)?(?:->|\))',infos[parents[0]]) is not None,'actual public clone result CopyOp')
        op=parents[0];require(ids[call['input']['var_id']] in ancestors(op) and original in ancestors(ids[call['input']['var_id']]),'actual clone argument and original graph ancestry');copy_nodes.add(op)
    for output in proof['outputs_return'].values():
        ancestry=ancestors(ids[output['var_id']])
        require(original in ancestry and bool(copy_nodes & ancestry),'each original output has observed CopyOp ancestry')
    return sorted(int(re.match(r'^Op\((\d+)',infos[i])[1]) for i in copy_nodes)

def validate_copy_proof(e,node):
    proof=e.get('copy_proof',{});payload={k:v for k,v in proof.items() if k!='sha256'}
    require(len(canonical(payload))<=2097152 and hashlib.sha256(canonical(payload)).hexdigest()==proof.get('sha256'),'copy graph proof seal')
    require(proof.get('input_boundary')=='original_provider_entry_graph_identity_not_claimed_allocation' and proof.get('added_tensor_work') is False and proof.get('added_sync') is False,'copy passive boundary')
    spec=SPECS[node]
    require(set(proof['outputs_return'])==execution_roles(node),'all public copy outputs')
    debug_rows=[proof['input_before'],proof['input_after_original_rebind'],*proof['outputs_return'].values(),*proof['outputs_execution'].values()]+[r for call in proof['public_clone_calls'] for r in (call['input'],call['output'])]
    require(all(parse_var_debug(row['raw'])==row for row in debug_rows),'exact public Var debug fields')
    require(all(c['source']==str(TOK_METHODS) and c['line'] in spec['sites'] for c in proof['public_clone_calls']),'original public clone caller source')
    ops=copy_ancestry(proof);require(ops==proof['copy_node_ids'],'actual graph CopyOps')
    # Match the observed producer group, never pretend native type IDs are Node IDs.
    require(len(e['witness']['selected'])==len(ops) and all(v['operation']=='copy' for v in e['witness']['selected']),'native copy group count from graph/API calls')
    # Official zero_ calls _ip(preserve_storage=True): an allocated detached
    # input can keep its Var/storage. Record the observed boundary, do not
    # invent a required rebind or claim a new allocation. Original zero_ and
    # unchanged post-mutation numerical assertions remain required.
    before,after=proof['input_before'],proof['input_after_original_rebind']
    mode='VAR_REBOUND' if before['var_id']!=after['var_id'] else ('SAME_VAR_SAME_STORAGE' if before['pointer']==after['pointer'] else 'SAME_VAR_STORAGE_CHANGED')
    require(proof.get('input_mutation_identity')==mode,'exact original mutation identity observation')
    require(set(proof['outputs_execution'])==set(proof['outputs_return']),'all original copy outputs')
    pointers=[]
    for name,row in proof['outputs_execution'].items():
        require(row['var_id']==proof['outputs_return'][name]['var_id'] and row['pointer']>0,'same actual output allocated')
        if proof['input_before']['pointer']>0:require(row['pointer']!=proof['input_before']['pointer'],'independent from preexisting input storage')
        pointers.append(row['pointer'])
    require(len(pointers)==len(set(pointers)),'different nonempty output addresses')
    validate_identity(e['current_original_input_snapshot'],'graph',node)

class HostMetadataScope:
    """Scope only pinned original CPU metadata helper, through torch.device."""
    def __init__(self,item,types,frontend,e,snapshot,with_token_ids=False,expected_calls=1):
        self.types,self.frontend,self.torch=types,frontend,sys.modules['torch'];self.with_token_ids=with_token_ids;self.expected_calls=expected_calls
        self.helper=item.obj.__globals__.get('_make_metadata')
        require(self.helper is not None and Path(self.helper.__code__.co_filename).resolve()==TEST_METHODS,'exact original metadata helper')
        require(str(item.obj.__globals__.get('_CPU'))=='cpu','original explicit CPU default')
        tree=ast.parse(TEST_METHODS.read_text())
        fs={x.name:x for x in tree.body if isinstance(x,ast.FunctionDef)}
        cursor=fs['_make_pooling_cursor'];metadata=fs['_make_metadata']
        require(ast.unparse(cursor.args.kw_defaults[-1])==ast.unparse(metadata.args.kw_defaults[-1])=='_CPU','original helper CPU defaults')
        require(any(isinstance(x,ast.Call) and ast.unparse(x)=='torch.cumsum(num_scheduled_tokens_cpu, dim=0, out=cumsum[1:])' for x in ast.walk(cursor)),'original cumsum CPU output contract')
        require(any(isinstance(x,ast.Assign) and ast.unparse(x)=='cumsum = torch.zeros(len(prompt_lens) + 1, dtype=torch.long, device=device)' for x in cursor.body),'original explicit device output')
        require(any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='_make_pooling_cursor' and any(k.arg=='device' and ast.unparse(k.value)=='device' for k in x.keywords) for x in ast.walk(metadata)),'original helper forwards device unchanged')
        origin=snapshot.__globals__.get('npu_tensor_origin_snapshot')
        require(origin is not None and Path(origin.__code__.co_filename).resolve()==ROOT/'tools/run_upstream_tests.py','source-bound passive metadata provenance')
        self.origin=origin;self.context=None;self.rows=e.setdefault('host_metadata_context',dict(api='with torch.device("cpu")',source=str(TEST_METHODS),sha256=SOURCES[str(TEST_METHODS)],helper='_make_metadata',calls=0,returns=0,adds_tensor_work=False,adds_sync=False,changes_original_arguments=False))

    def state(self):
        active=self.types.active_device_context()
        return dict(active=str(active) if active is not None else None,default=str(self.frontend.default_device()))

    def observe(self,frame,event,arg):
        if frame.f_code is not self.helper.__code__:return
        if event=='call':
            self.rows['calls']+=1;require(self.rows['calls']<=self.expected_calls and self.context is None and str(frame.f_locals['device'])=='cpu','bounded original helper with original CPU argument')
            self.rows['before']=self.state();require(self.rows['before']['active']=='cuda:0','original target outer ACL context')
            self.context=self.torch.device('cpu');self.context.__enter__();self.rows['inside']=self.state()
            if self.rows['inside']['active']!='cpu':
                self.context.__exit__(None,None,None);self.context=None;require(False,'public helper CPU context absent')
        if event=='return':
            self.rows['returns']+=1
            require(self.context is not None,'helper CPU context not entered')
            result=self.context.__exit__(None,None,None);self.context=None
            self.rows['after']=self.state();self.rows['restored']=self.rows['after']==self.rows['before']
            require(result is False and self.rows['restored'],'helper public context did not restore')
            if arg is None:self.rows['original_helper_failed']=True;return
            cursor=arg.pooling_cursor
            tensors={'prompt_lens':arg.prompt_lens,**{name:getattr(cursor,name) for name in ('prompt_lens_cpu','seq_lens_cpu','num_scheduled_tokens_cpu','first_token_indices_gpu','last_token_indices_gpu')}}
            if self.with_token_ids:
                require(arg.prompt_token_ids_cpu is not None and arg.prompt_token_ids is not None,'original token IDs present')
                tensors.update(prompt_token_ids_cpu=arg.prompt_token_ids_cpu,prompt_token_ids=arg.prompt_token_ids)
            self.rows['tensors']={}
            for name,tensor in tensors.items():
                row=dict(tensor_origin=self.origin(tensor),device=str(tensor.device),location=tensor.location(),placement_backend=tensor.placement_backend,device_id=tensor.device_id,shape=list(tensor.shape),dtype=str(tensor.dtype))
                self.rows['tensors'][name]=row
                require(row['tensor_origin']['contract_matches'] and row['device']=='cpu' and row['placement_backend']==0 and row['location'] in ('none','cpu'),'original metadata Host placement')
            self.rows.setdefault('passes',[]).append({k:self.rows[k] for k in ('before','inside','after','restored','tensors')})

    def complete(self):
        require(self.rows['calls']==self.rows['returns']==self.expected_calls and len(self.rows.get('passes',[]))==self.expected_calls and all(r['restored'] and r['before']==r['after'] for r in self.rows['passes']) and self.context is None and self.rows.get('restored') is True and not self.rows.get('original_helper_failed'),'original helper complete and restored')

def original_observed_function(item,spec):
    fn=item.obj
    if spec.get('official_inference_wrapper'):
        module=sys.modules.get('jittor.compat.torch.grad')
        require(module is not None and Path(module.__file__).resolve()==GRAD_WRAPPER,'official public inference decorator module')
        import types
        codes=[v for v in module._GradDecoratorCtx.__call__.__code__.co_consts if isinstance(v,types.CodeType) and v.co_name=='wrapped']
        inner=getattr(fn,'__wrapped__',None)
        require(len(codes)==1 and fn.__code__ is codes[0] and inner is not None and any(c.cell_contents is inner for c in (fn.__closure__ or ())), 'official inference wrapper identity and original closure')
        contexts=[c.cell_contents for c in (fn.__closure__ or ()) if type(c.cell_contents) is module._GradDecoratorCtx]
        require(len(contexts)==1 and contexts[0]._scope_factory is module.jt.no_grad and contexts[0]._func is None,'official inference no-grad scope factory')
        fn=inner
        require(Path(fn.__code__.co_filename).resolve()==spec['official'],'original wrapped test source')
    return fn

def original_callspec(item,spec,fn):
    params=dict(getattr(getattr(item,'callspec',None),'params',{}))
    for key,name in spec.get('callable_params',{}).items():
        value=params.get(key)
        require(value is fn.__globals__.get(name) and Path(value.__code__.co_filename).resolve()==spec['official'],'same original callable parameter')
        params[key]=name
    for key,name in spec.get('dtype_params',{}).items():
        require(params.get(key) is getattr(sys.modules['torch'],name.split('.')[-1]),'same official dtype parameter')
        params[key]=name
    return params

def original_output_locals(frame,spec,output):
    names=spec.get('output_locals')
    if names:
        return all((frame.f_locals.get(name) is None if i in spec.get('none_outputs',()) else frame.f_locals.get(name) is output[i]) for i,name in enumerate(names))
    return frame.f_locals.get(spec.get('output_local','out')) is output

def validate_rope_comparison_sites(spec, tree):
    callspec=spec.get('callspec',{})
    use_key=callspec.get('use_key')
    require(type(use_key) is bool,'original use_key callspec is explicit bool')
    fn=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='test_rotary_embedding'),None)
    require(fn is not None,'exact original test function')
    calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=='torch.testing.assert_close']
    static_lines=sorted(n.lineno for n in calls)
    require(static_lines==[108,115] and len(calls)==2,'both exact original comparison call sites exist')
    by_line={n.lineno:n for n in calls}
    require([ast.unparse(x) for x in by_line[108].args[:2]]==['out_query','ref_query'],'line108 compares original query outputs')
    require([ast.unparse(x) for x in by_line[115].args[:2]]==['out_key','ref_key'],'line115 compares original key outputs')
    parents={}
    for parent in ast.walk(fn):
        for child in ast.iter_child_nodes(parent):parents[child]=parent
    def ancestors(node):
        result=[];cur=node
        while cur in parents:
            cur=parents[cur];result.append(cur)
        return result
    branch=next((a for a in ancestors(by_line[115]) if isinstance(a,ast.If) and isinstance(a.test,ast.Name) and a.test.id=='use_key'),None)
    require(branch is not None and by_line[115] in list(ast.walk(branch)),'line115 is inside original if use_key body')
    require(branch not in ancestors(by_line[108]),'line108 remains unconditional')
    require(len(branch.orelse)==1 and isinstance(branch.orelse[0],ast.Assert) and ast.unparse(branch.orelse[0].test)=='ref_key is None and out_key is None','original else branch asserts returned key values are None')
    active=[108,115] if use_key else [108]
    require(spec.get('required_assertion_lines')==active,'callspec active comparison sites match the declaration')
    if use_key is False:
        require(spec.get('none_input_args')=={'key':'key'} and spec.get('none_outputs')==(1,),'all four no-key None roles declared')
        require(spec.get('output_locals')==('out_query','out_key') and spec.get('output_tuple') is True,'original (out_query, out_key) tuple contract')
        require('key' not in spec.get('roles',{}) and 'output1' not in spec.get('roles',{}),'None key is not a Tensor role')
    else:
        require(spec.get('none_input_args') is None and spec.get('none_outputs') in (None,()),'key-enabled branch has no None-key exception')
        require('key' in spec.get('roles',{}) and 'output1' in spec.get('roles',{}),'key-enabled tensors remain ordinary roles')
    return static_lines,active

def original_rope_route(frame,test_code,forward_code,oot_code):
    # Passive original call-chain inspection; no dispatch replacement or Tensor work.
    caller=frame.f_back
    if caller is not None and caller.f_code is test_code and caller.f_lineno==105:
        return 'reference'
    require(caller is not None and caller.f_code is oot_code,'original OOT helper caller')
    outer=caller.f_back
    require(outer is not None and outer.f_code is forward_code,'original CustomOp forward caller')
    test=outer.f_back
    require(test is not None and test.f_code is test_code and test.f_lineno==106,'original target test call site')
    for call in (caller,outer):
        require(call.f_locals.get('self') is frame.f_locals.get('self') and type(call.f_locals.get('args')) is tuple and len(call.f_locals['args'])==3 and all(v is frame.f_locals[name] for v,name in zip(call.f_locals['args'],('positions','query','key'))) and call.f_locals.get('kwargs')=={},'same original target dispatch arguments')
    return 'target'

def original_assertion_lines(function,node):
    lines=[x.lineno for x in ast.walk(function) if isinstance(x,ast.Assert)]
    if node==HEAD_DTYPE_NODES[3]:
        calls=[x for x in ast.walk(function) if isinstance(x,ast.Call) and
            isinstance(x.func,ast.Attribute) and isinstance(x.func.value,ast.Name) and
            x.func.value.id=='linear_mock' and x.func.attr=='assert_not_called']
        require(len(calls)==1 and not calls[0].args and not calls[0].keywords,
            'exact original linear_mock.assert_not_called assertion')
        lines.append(calls[0].lineno)
    return sorted(lines)


def passive_linear_mock_return(node,name,value,stage,original_mock,active_linear):
    """Observe one original patched return without pretending it is a Tensor.

    Only the unchanged device-fast-path test's actual F.linear Mock return is
    eligible. No attribute lookup on that return may synthesize another Mock,
    invoke a tensor method, synchronize, or become ACL acceptance evidence.
    """
    if node!=HEAD_DTYPE_NODES[3] or name!='output' or stage!='graph':return None
    from unittest import mock
    import inspect
    cls=type(value)
    allowed=(mock.Mock,mock.MagicMock)
    if cls.__module__!=mock.__name__ or not (cls in allowed or cls.__bases__ in
            ((mock.Mock,),(mock.MagicMock,))):return None
    owner_cls=type(original_mock)
    require(owner_cls.__module__==mock.__name__ and (owner_cls in allowed or
        owner_cls.__bases__ in ((mock.Mock,),(mock.MagicMock,))),
        'original linear Mock owner required')
    require(active_linear is original_mock,'same original patched F.linear binding required')
    owner=object.__getattribute__(original_mock,'__dict__')
    direct=owner.get('_mock_return_value')
    require(type(direct).__module__==mock.__name__ and type(direct).__bases__ in
        ((mock.Mock,),(mock.MagicMock,)),'original linear return owner required')
    direct_dict=object.__getattribute__(direct,'__dict__')
    getitem=direct_dict.get('_mock_children',{}).get('__getitem__')
    require(type(getitem).__module__==mock.__name__ and type(getitem).__bases__ in
        ((mock.Mock,),(mock.MagicMock,)),'original logits padding slice Mock required')
    sliced=object.__getattribute__(getitem,'__dict__')
    args=sliced.get('_mock_call_args')
    index=args[0][0] if args is not None and len(args[0])==1 and not args[1] else None
    require(owner.get('_mock_call_count')==1 and sliced.get('_mock_call_count')==1 and
        direct_dict.get('_mock_new_parent') is original_mock and
        sliced.get('_mock_new_parent') is direct and sliced.get('_mock_new_name')=='__getitem__' and
        sliced.get('_mock_return_value') is value and
        object.__getattribute__(value,'__dict__').get('_mock_new_parent') is getitem and
        type(index) is tuple and len(index)==2 and index[0] is Ellipsis and
        type(index[1]) is slice and index[1].start is None and index[1].stop==64 and index[1].step is None,
        'same original linear output and exact logits padding slice required')
    source=Path(inspect.getsourcefile(mock.Mock)).resolve()
    require(source==Path(mock.__file__).resolve() and
        Path(mock.Mock.__call__.__code__.co_filename).resolve()==source,
        'actual standard-library Mock implementation required')
    return dict(contract='ORIGINAL_LINEAR_MOCK_RETURN_METADATA_ONLY_V1',
        type_module=cls.__module__,type_name=cls.__qualname__,object_id=id(value),
        type_id=id(cls),original_mock_id=id(original_mock),active_linear_id=id(active_linear),
        direct_return_id=id(direct),getitem_mock_id=id(getitem),
        original_return_chain='F.linear(...)[..., :self.org_vocab_size]',
        original_slice=dict(ellipsis=True,start=None,stop=64,step=None),
        mock_source=str(source),mock_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        mock_call_line=mock.Mock.__call__.__code__.co_firstlineno,
        same_original_return=True,acl_evidence=False,tensor_methods_called=False,
        failure_class='NON_TENSOR_ORIGINAL_PROVIDER_RETURN')


class BasicObserver(PoolerObserver):
    @observer_method('construct', constructor=True)
    def __init__(self,item,snapshot,record,history):
        check_sources();self.node=item.nodeid;self.shared_boundary=record.get('shared_batch_boundary')
        require(self.node in NODES,'fixed node')
        spec=SPECS[self.node];fn=original_observed_function(item,spec);require(original_callspec(item,spec,fn)==spec.get('callspec',{}),'fixed original callspec');self.code=fn.__code__;self.snapshot=snapshot;self.history=history;self.sealed=None;self.tensors={}
        require(str(Path(self.code.co_filename).resolve())==str(spec['official']),'actual original test path')
        parts=self.node.split('::')[1:];cls,fn=((parts[0],parts[1].split('[',1)[0]) if len(parts)==2 else (None,parts[0].split('[')[0]))
        require(item.obj.__qualname__==(cls+'.'+fn if cls else fn),'actual original test class/function')
        mod=sys.modules.get(spec['module']);require(mod is not None and Path(mod.__file__).resolve()==spec.get('provider_implementation',spec['implementation']),'actual provider module')
        self.provider=getattr(mod,spec['provider'])
        if spec.get('native_ir_function'):
            require(spec['method']=='impls' and 'native' in self.provider.impls,'native IR implementation registry')
            self.method=self.provider.impls['native'].impl_fn
            require(Path(self.method.__code__.co_filename).resolve()==spec['implementation'] and
                    self.method.__code__.co_name==spec['provider'],'exact native IR function source')
            self.native_target_frame=None;self.native_numpy_code=None
            self.native_compare_helper=item.obj.__globals__.get('assert_close')
            require(self.native_compare_helper is not None and
                Path(self.native_compare_helper.__code__.co_filename).resolve()==NATIVE_COMPARE_TEST and
                self.native_compare_helper.__code__.co_firstlineno==31,
                'actual original IR comparison helper')
            self.native_compare_frame=None;self.native_torch_assert_frame=None
            self.native_numpy_frame=None;self.native_target_numpy=None;self.native_comparison=None
            torch_assert=sys.modules['torch'].testing.assert_close
            utility_source=SITE/'jittor/compat/torch/installers/utilities.py'
            require(Path(torch_assert.__code__.co_filename).resolve()==utility_source and
                torch_assert.__code__.co_firstlineno==535 and
                SOURCES[str(utility_source)]==hashlib.sha256(utility_source.read_bytes()).hexdigest(),
                'actual source-bound torch.testing.assert_close implementation')
            self.native_torch_assert_code=torch_assert.__code__
        else:
            self.method=getattr(self.provider,spec['method'])
            require(Path(self.method.__code__.co_filename).resolve()==spec.get('provider_code_source',spec.get('provider_implementation',spec['implementation'])),'actual provider code')
        if spec.get('original_reference_target'):
            module=sys.modules.get('jittor_vllm.layers');require(module is not None and Path(module.__file__).resolve()==Path(spec.get('provider_code_source',ROPE_LAYERS)).resolve(),'actual installed product rotary patch module')
            import types
            codes=[v for v in module.patch_rotary_embedding.__code__.co_consts if isinstance(v,types.CodeType) and v.co_name=='forward']
            require(len(codes)==1 and self.method.__code__ is codes[0],'same installed rotary helper code')
            originals=[c.cell_contents for c in self.method.__closure__ or () if isinstance(c.cell_contents,types.FunctionType)]
            require(len(originals)==1 and Path(originals[0].__code__.co_filename).resolve()==ROPE_BASE and originals[0].__name__=='forward_native','original native closure source')
            custom=sys.modules.get('vllm.model_executor.custom_op');require(custom is not None and Path(custom.__file__).resolve()==SITE/'vllm/model_executor/custom_op.py','actual CustomOp source')
            self.rope_forward=custom.CustomOp.forward;self.rope_oot=custom.CustomOp.forward_oot
            require(self.provider.forward is self.rope_forward and self.provider.forward_oot is self.rope_oot,'original CustomOp inherited dispatch methods')
            self.rope_reference=None;self.rope_reference_frame_id=None
            if self.node in FALSE_KEY_ROPE_NODES:
                common=sys.modules.get('vllm.model_executor.layers.rotary_embedding.common')
                require(common is not None and Path(common.__file__).resolve()==ROPE_COMMON,'actual pinned common rotary module')
                self.rope_static=self.provider.forward_static
                self.rope_apply_static=common.ApplyRotaryEmb.forward_static
                require(Path(self.rope_static.__code__.co_filename).resolve()==ROPE_BASE and self.rope_static.__code__.co_firstlineno==160,'original RotaryEmbedding.forward_static code')
                require(Path(self.rope_apply_static.__code__.co_filename).resolve()==ROPE_COMMON and self.rope_apply_static.__code__.co_firstlineno==145,'original ApplyRotaryEmb.forward_static code')
                common_tree=ast.parse(ROPE_COMMON.read_text())
                apply_cls=next(x for x in common_tree.body if isinstance(x,ast.ClassDef) and x.name=='ApplyRotaryEmb')
                apply_fn=next(x for x in apply_cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward_static')
                math_lines={x.lineno:ast.unparse(x) for x in ast.walk(apply_fn) if isinstance(x,ast.Assign)}
                require(math_lines.get(175)=='o1 = x1 * cos - x2 * sin' and math_lines.get(176)=='o2 = x2 * cos + x1 * sin','exact original rotary arithmetic source lines')
                self.target_static_frame=None;self.target_apply_frames={};self.target_apply_output=None;self.target_assertion_actual=None
        tree=ast.parse(spec['official'].read_text());cl=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls) if cls else tree
        f=next(x for x in cl.body if isinstance(x,ast.FunctionDef) and x.name==fn)
        self.assertions=original_assertion_lines(f,self.node)
        if spec.get('official_inference_wrapper'):
            evaluations=sorted(x.lineno for x in ast.walk(f) if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and ast.unparse(x.value.func)=='torch.testing.assert_close')
            if spec.get('original_reference_target'):
                static_sites,active_sites=validate_rope_comparison_sites(spec,tree)
                require(evaluations==static_sites,'all exact static original comparison call sites')
                self.assertions=active_sites
            else:
                require(evaluations==spec.get('comparison_lines',spec['required_assertion_lines']),'exact original comparison call sites')
                self.assertions=sorted(self.assertions+evaluations) if spec.get('comparison_lines') else evaluations
            require(self.assertions==spec['required_assertion_lines'],'all unchanged callspec-active original assertion sites')
        self.types,self.frontend=public_context_modules(sys.modules['torch'])
        self.e=record.setdefault('pooler_node_evidence',dict(node=self.node,parameters=PARAMS[self.node],sources=dict(SOURCES),worker_pid=os.getpid(),calls=0,returns=0,official_returns=0,graph={},execution={},assertion_lines=self.assertions,observed_assertion_lines=[]))
        if spec.get('original_reference_target') or self.node==GEMMA_NODE:
            utilities=sys.modules.get('jittor.compat.torch.installers.utilities');self.rope_assert_close=sys.modules['torch'].testing.assert_close
            source=SITE/'jittor/compat/torch/installers/utilities.py'
            require(utilities is not None and self.rope_assert_close is utilities.assert_close and Path(self.rope_assert_close.__code__.co_filename).resolve()==source and self.rope_assert_close.__code__.co_firstlineno==535,'actual official assert_close object')
            self.rope_assert_frames={};self.e['assert_close_calls']={};self.e['assert_close_source']=dict(path=str(source),sha256=SOURCES[str(source)],line=535)
        if self.node==GEMMA_NODE:
            ir=sys.modules.get('vllm.ir.ops.layernorm');require(ir is not None and Path(ir.__file__).resolve()==GEMMA_IR,'actual IR module source')
            self.gemma_native=ir.rms_norm.impls['native'].impl_fn
            require(sys.modules['vllm.ir.ops'].rms_norm is ir.rms_norm and Path(self.gemma_native.__code__.co_filename).resolve()==GEMMA_IR and self.gemma_native.__code__.co_name=='rms_norm','actual registered native IR function')
            self.gemma_provider_frame=None;self.gemma_native_frame=None;self.gemma_helper_frame=None;self.gemma_native_output=None
        if spec.get('original_inplace') or spec.get('restore_official_default_device'):self.e['restore_original_default_device']=True
        self.copy_frames={}
        if spec.get('storage_copy'):
            self.copy_api=sys.modules['torch'].Tensor.clone
            require(self.copy_api is self.frontend.clone and Path(self.copy_api.__code__.co_filename).resolve()==SITE/'jittor/compat/torch/frontend.py','official public clone API')
            self.e['copy_proof']=dict(input_boundary='original_provider_entry_graph_identity_not_claimed_allocation',public_clone_calls=[],outputs_return={},outputs_execution={},added_tensor_work=False,added_sync=False)
        self.metadata_scope=HostMetadataScope(item,self.types,self.frontend,self.e,snapshot,spec.get('host_metadata_token_ids',False),spec.get('metadata_calls',1)) if spec.get('host_metadata_scope') else None

    @observer_method('capture')
    def capture(self,name,tensor,stage):
        if self.node==HEAD_DTYPE_NODES[3] and name=='output' and stage=='graph':
            import inspect
            require(self.official_frame is not None and self.official_frame.f_code is self.code,
                'same original official frame for passive Mock return')
            module=sys.modules[SPECS[self.node]['module']]
            metadata=passive_linear_mock_return(self.node,name,tensor,stage,
                self.official_frame.f_locals.get('linear_mock'),
                inspect.getattr_static(inspect.getattr_static(module,'F'),'linear'))
            if metadata is not None:
                self.e.setdefault('non_tensor_return_evidence',{})[name]=metadata
                return  # Preserve the real return and let the original assertion run.
        observation={}
        started=time.monotonic_ns()
        math_result=stage=='execution' and name in SPECS[self.node].get('math_result_roles',())
        try:
            row=self.snapshot(tensor,observation,stage,allocation_required=False) if math_result else self.snapshot(tensor,observation,stage)
        finally:
            self.e.setdefault('observations',{}).setdefault(stage,{})[name]=observation
            timings=self.e.setdefault('timing_ns',{})
            timings['metadata_capture']=timings.get('metadata_capture',0)+time.monotonic_ns()-started
        row=dict(row,role=name)
        if math_result:row['allocation_scope']='DEVICE_STORAGE_OBSERVED' if row['location']=='device' else 'NO_STANDALONE_ALLOCATION_OBSERVED'
        self.e[stage][name]=row;validate_identity(row,stage,self.node)

    def debug_copy_tensor(self,tensor):
        jt=sys.modules['jittor']
        require(__import__('inspect').getattr_static(type(tensor),'debug_msg') is __import__('inspect').getattr_static(jt.Var,'debug_msg'),'official native public debug descriptor')
        return parse_var_debug(tensor.debug_msg())

    def observe_public_copy(self,frame,event,arg):
        if frame.f_code is not self.copy_api.__code__:return
        caller=frame.f_back;spec=SPECS[self.node]
        if event=='call' and caller is not None and str(Path(caller.f_code.co_filename).resolve())==str(TOK_METHODS) and caller.f_lineno in spec['sites']:
            require(self.e['calls']==1 and self.e['returns']==0,'clone inside one original provider')
            row=dict(input=self.debug_copy_tensor(frame.f_locals['input']),source=str(TOK_METHODS),line=caller.f_lineno)
            self.copy_frames[id(frame)]=len(self.e['copy_proof']['public_clone_calls']);self.e['copy_proof']['public_clone_calls'].append(row)
        if event=='return' and id(frame) in self.copy_frames:
            index=self.copy_frames.pop(id(frame));require(arg is not None,'original public clone returned')
            self.e['copy_proof']['public_clone_calls'][index]['output']=self.debug_copy_tensor(arg)

    def observe_gemma(self,frame,event,arg):
        if frame.f_code is self.method.__code__:
            if event=='call':
                require(self.gemma_provider_frame is None and frame.f_locals.get('residual') is None,'one original nonresidual Gemma provider')
                self.gemma_provider_frame=frame
            elif event=='return':
                require(frame is self.gemma_provider_frame and arg is self.gemma_native_output,'same actual native/provider output')
                self.e['gemma_native']['same_original_output']=True;self.gemma_provider_frame=None;self.gemma_native_output=None
        if frame.f_code is self.gemma_native.__code__:
            if event=='call':
                provider=self.gemma_provider_frame
                require(provider is not None and self.gemma_native_frame is None and not self.e.get('gemma_native'),'one actual registered native inside original provider')
                ancestor=frame.f_back
                for _ in range(32):
                    if ancestor is provider:break
                    require(ancestor is not None,'native IR not in original provider invocation');ancestor=ancestor.f_back
                require(ancestor is provider and frame.f_locals.get('x') is self.input and frame.f_locals.get('weight') is provider.f_locals.get('weight') and frame.f_locals.get('epsilon')==provider.f_locals['self'].variance_epsilon and frame.f_locals.get('variance_size') is None,'same original native IR arguments')
                self.gemma_native_frame=frame;self.e['gemma_native']=dict(calls=1,returns=0,same_original_input=True,same_provider_effective_weight=True,same_original_output=False,source=str(GEMMA_IR),sha256=SOURCES[str(GEMMA_IR)])
            elif event=='return' and frame is self.gemma_native_frame:
                require(arg is not None,'original native IR returned');self.e['gemma_native']['returns']+=1;self.gemma_native_output=arg;self.gemma_native_frame=None
        if frame.f_code is self.rope_assert_close.__code__:
            caller=frame.f_back
            if event=='call' and caller is not None and caller.f_code is self.code and caller.f_lineno==260:
                require(self.gemma_helper_frame is None and not self.e.get('gemma_comparison') and frame.f_locals.get('actual') is self.output and frame.f_locals.get('expected') is caller.f_locals.get('ref'),'one same-value original Gemma comparison')
                self.gemma_helper_frame=frame;self.e['gemma_comparison']=dict(calls=1,returns=0,same_original_values=True,actual_numpy_completed=False)
            elif event=='return' and frame is self.gemma_helper_frame:
                self.e['gemma_comparison']['returns']+=1;self.gemma_helper_frame=None

    def observe_keynone_static(self,frame,event,arg):
        """Bind the no-key target's natural static helper to the original actual.

        Reference and target share forward_static for key=None. Select only the
        target invocation reached from the official CustomOp route at line 106,
        then preserve its own pre/post native window. No Tensor is evaluated.
        """
        if frame.f_code is self.rope_static.__code__:
            caller=frame.f_back
            wrapper=caller.f_back if caller is not None else None
            if wrapper is None or wrapper.f_code is not self.method.__code__:
                return
            route_caller=wrapper.f_back
            if route_caller is None or route_caller.f_code is not self.rope_oot.__code__:
                return  # The line-105 reference wrapper is intentionally excluded.
            require(original_rope_route(wrapper,self.code,self.rope_forward.__code__,self.rope_oot.__code__)=='target','exact target static call route')
            if event=='call':
                test=route_caller.f_back.f_back
                require(test is not None and test.f_code is self.code and test.f_lineno==106,'static target belongs to original actual call')
                require(frame.f_locals.get('positions') is test.f_locals.get('positions') and frame.f_locals.get('query') is test.f_locals.get('query') and frame.f_locals.get('key') is None,'same official target inputs and None key')
                expected_rotary_dim=keynone_target_rotary_dim(self.node)
                require(frame.f_locals.get('is_neox_style') is SPECS[self.node]['callspec']['is_neox_style'] and frame.f_locals.get('rotary_dim')==expected_rotary_dim and frame.f_locals.get('head_size')==SPECS[self.node]['callspec']['head_size'],'exact frozen original no-key rotary parameters')
                require(self.target_static_frame is None,'single target static invocation')
                self.target_static_frame=frame;self.target_static_output_query=None
                self.e['target_static']=dict(calls=1,returns=0,source=str(ROPE_BASE),line=161,
                    target_route=dict(source=str(self.code.co_filename),line=106),same_original_positions=True,
                    same_original_query=True,key_none=True,rotary_dim=expected_rotary_dim,head_size=SPECS[self.node]['callspec']['head_size'],is_neox_style=SPECS[self.node]['callspec']['is_neox_style'],
                    before=self.history(),math_helper=dict(calls=0,returns=0,source=str(ROPE_COMMON),line=146,
                        math_site_line=175,operation='fused_op'))
                if SPECS[self.node].get('passive_padded_layout'):
                    shape_fn=test.f_locals.get('tensor_shape_fn');query=test.f_locals.get('query')
                    require(callable(shape_fn) and hasattr(shape_fn,'__code__'),'real original padded function')
                    stride=query.stride
                    require(hasattr(stride,'__func__') and Path(stride.__func__.__code__.co_filename).resolve()==SITE/'jittor/compat/torch/installers/tensor/method_api.py' and stride.__func__.__code__.co_firstlineno==1066,'public stride is original passive metadata implementation')
                    layout=dict(shape_function=dict(name=shape_fn.__name__,source=str(Path(shape_fn.__code__.co_filename).resolve()),line=shape_fn.__code__.co_firstlineno,sha256=hashlib.sha256(Path(shape_fn.__code__.co_filename).read_bytes()).hexdigest()),original_query_shape=list(test.f_locals['query_shape']),actual_query_shape=[int(x) for x in query.shape],actual_query_stride=[int(x) for x in stride()],stride_source=dict(path=str(SITE/'jittor/compat/torch/installers/tensor/method_api.py'),line=1066,sha256=hashlib.sha256((SITE/'jittor/compat/torch/installers/tensor/method_api.py').read_bytes()).hexdigest()),same_original_query=query is frame.f_locals.get('query'),added_tensor_work=False,added_sync=False)
                    validate_padded_original_layout(self.node,layout);self.e['target_static']['original_padded_layout']=layout

            elif event=='return' and frame is self.target_static_frame:
                require(type(arg) is tuple and len(arg)==2 and arg[0] is not None and arg[1] is None,'target static returned query and exact None key')
                helper=self.e['target_static']['math_helper']
                require(helper['calls']==helper['returns']==1 and helper.get('same_original_query_rot') is True and
                    frame.f_locals.get('query_rot') is self.target_apply_output,'one original ApplyRotaryEmb result assigned to query_rot')
                self.target_static_output_query=arg[0]
                self.e['target_static']['query_rot_is_helper_result']=True
                self.e['target_static'].update(returns=1,output_key_none=True,after=self.history())
                self.target_static_frame=None
        elif frame.f_code is self.rope_apply_static.__code__ and self.target_static_frame is not None:
            parent=frame.f_back
            if parent is not self.target_static_frame:
                return
            helper=self.e['target_static']['math_helper']
            if event=='call':
                require(helper['calls']==0 and frame.f_locals.get('x') is parent.f_locals.get('query_rot') and
                    frame.f_locals.get('cos') is parent.f_locals.get('cos') and frame.f_locals.get('sin') is parent.f_locals.get('sin') and
                    frame.f_locals.get('is_neox_style') is SPECS[self.node]['callspec']['is_neox_style'],'same original query/cos/sin rotary helper arguments')
                helper['calls']=1;self.target_apply_frames[id(frame)]=True
            elif event=='return' and id(frame) in self.target_apply_frames:
                require(arg is not None,'original rotary helper returned Tensor')
                helper['returns']=1;self.target_apply_output=arg
                helper['same_original_query_rot']=True
                del self.target_apply_frames[id(frame)]

    @observer_method('observe')
    def observe(self,frame,event,arg):
        spec=SPECS[self.node]
        try:
            if self.node in FALSE_KEY_ROPE_NODES:
                self.observe_keynone_static(frame,event,arg)
            if self.node==GEMMA_NODE:self.observe_gemma(frame,event,arg)
            if spec.get('original_reference_target') and frame.f_code is self.rope_assert_close.__code__:
                caller=frame.f_back
                if event=='call' and caller is not None and caller.f_code is self.code and caller.f_lineno in self.assertions:
                    line=str(caller.f_lineno);index=self.assertions.index(caller.f_lineno)
                    require(line not in self.e['assert_close_calls'] and frame.f_locals.get('actual') is self.output[index] and frame.f_locals.get('expected') is self.rope_reference['outputs'][index],'one same-value original comparison call')
                    if self.node in FALSE_KEY_ROPE_NODES and caller.f_lineno==108:
                        target=self.e.get('target_static',{})
                        require(index==0 and self.target_static_output_query is not None and frame.f_locals.get('actual') is self.target_static_output_query and target.get('target_route')==dict(source=str(self.code.co_filename),line=106),'assert_close actual is the target no-key static result')
                        self.target_assertion_actual=frame.f_locals['actual']
                        target['same_original_assertion_actual']=True
                        target['assert_actual_tensor_captured']=True
                    self.e['assert_close_calls'][line]=dict(calls=1,returns=0,same_original_values=True);self.rope_assert_frames[id(frame)]=line
                elif event=='return' and id(frame) in self.rope_assert_frames:
                    self.e['assert_close_calls'][self.rope_assert_frames.pop(id(frame))]['returns']+=1
            if spec.get('original_reference_target') and frame.f_code is self.method.__code__:
                if event=='call':
                    route=original_rope_route(frame,self.code,self.rope_forward.__code__,self.rope_oot.__code__)
                    if route=='reference':
                        require(self.rope_reference is None and self.e['calls']==0,'one original reference before target')
                        self.rope_reference={name:frame.f_locals[name] for name in ('self','positions','query','key')};self.rope_reference_frame_id=id(frame)
                        if spec.get('none_input_args'):
                            require(all(frame.f_locals[name] is None for name in spec['none_input_args'].values()),'original reference key is None')
                            self.e['rope_none_contract']={'reference_key':frame.f_locals['key']}
                        self.e['original_reference']=dict(calls=1,returns=0,source=str(spec['official']),line=105)
                        return
                    require(self.rope_reference is not None and self.e['original_reference']['returns']==1 and all(frame.f_locals[name] is value for name,value in self.rope_reference.items() if name!='outputs'),'same original reference and target arguments')
                    require(getattr(frame.f_locals['self']._forward_method,'__func__',None) is self.rope_oot,'actual OOT forward selection')
                    self.e['original_target_route']=dict(source=str(spec['official']),line=106,dispatch=['CustomOp.forward','CustomOp.forward_oot','installed RotaryEmbedding.forward_native'],reference_and_target_share_product_helper=True,independent_algorithm_oracle=False)
                    if spec.get('none_input_args'):
                        require(all(frame.f_locals[name] is None for name in spec['none_input_args'].values()),'original target key is None')
                        self.e['rope_none_contract']['target_key']=frame.f_locals['key']
                elif event=='return' and id(frame)==self.rope_reference_frame_id:
                    self.e['original_reference_return_metadata']=passive_rope_return_metadata(arg)
                    if arg is None and self.e.get('original_provider_exception'):
                        self.e.setdefault('original_exception',self.e['original_provider_exception'])
                        return  # Preserve the real provider exception; final acceptance still rejects.
                    require(type(arg) is tuple and len(arg)==2 and arg[0] is not None and (arg[1] is None if spec.get('none_input_args') else arg[1] is not None),'original reference tuple and exact optional key')
                    self.rope_reference['outputs']=arg;self.rope_reference_frame_id=None;self.e['original_reference']['returns']+=1
                    if spec.get('none_input_args'):self.e['rope_none_contract']['reference_ref_key']=arg[1]
                    return
            if spec.get('storage_copy'):self.observe_public_copy(frame,event,arg)
            if self.metadata_scope:self.metadata_scope.observe(frame,event,arg)
            if frame.f_code is self.code and event=='call':self.official_frame=frame
            if frame.f_code is self.method.__code__ and event=='call':
                self.e['calls']+=1;require(self.e['calls']<=spec.get('provider_calls',1) and (SPECS[self.node].get('provider_static') is True or type(frame.f_locals['self']) is self.provider),'one exact provider call')
                if spec.get('native_ir_function'):
                    self.e.setdefault('native_calls',[]).append(dict(index=self.e['calls'],source=str(spec['implementation']),function=spec['provider'],target=self.e['calls']==spec['target_call_index']))
                    if self.e['calls']!=spec['target_call_index']:return
                    require(self.native_target_frame is None and self.e.get('native_target_captures',0)==0,
                            'native target call is selected once')
                    self.native_target_frame=frame
                active=self.types.active_device_context();self.e['factory_context_observed']=str(active) if active is not None else None
                require(self.e['factory_context_observed']=='cuda:0','factory context absent')
                if self.e['calls']<spec.get('provider_calls',1) and not spec.get('native_ir_function'):
                    ob={};value=frame.f_locals[spec['input_arg']];row=dict(self.snapshot(value,ob,'graph'),role='input')
                    require(row['shape']==spec['first_unfinished_shape'],'original first chunk shape');validate_identity(row,'graph',self.node)
                    self.e.setdefault('prior_calls',[]).append(dict(graph_input=row,observation=ob))
                    return
                self.input=frame.f_locals[spec['input_arg']]
                if spec.get('passive_padded_layout') and self.node not in FALSE_KEY_ROPE_NODES:
                    official=self.official_frame
                    require(official is not None and official.f_locals.get('query') is self.input and
                        official.f_locals.get('query_shape')==tuple(spec['padded_original_shape']),
                        'same original padded query allocation and sliced provider input')
                    stride=self.input.stride
                    require(hasattr(stride,'__func__') and Path(stride.__func__.__code__.co_filename).resolve()==SITE/'jittor/compat/torch/installers/tensor/method_api.py' and stride.__func__.__code__.co_firstlineno==1066,
                        'public stride is original passive metadata implementation')
                    shape_fn=official.f_locals.get('tensor_shape_fn')
                    require(callable(shape_fn) and hasattr(shape_fn,'__code__'),'real original padded shape function')
                    layout=dict(shape_function=dict(name=shape_fn.__name__,source=str(Path(shape_fn.__code__.co_filename).resolve()),line=shape_fn.__code__.co_firstlineno,sha256=hashlib.sha256(Path(shape_fn.__code__.co_filename).read_bytes()).hexdigest()),
                        original_query_shape=list(official.f_locals['query_shape']),actual_query_shape=[int(x) for x in self.input.shape],
                        actual_query_stride=[int(x) for x in stride()],stride_source=dict(path=str(SITE/'jittor/compat/torch/installers/tensor/method_api.py'),line=1066,sha256=hashlib.sha256((SITE/'jittor/compat/torch/installers/tensor/method_api.py').read_bytes()).hexdigest()),
                        same_original_query=official.f_locals.get('query') is self.input,added_tensor_work=False,added_sync=False)
                    validate_padded_original_layout(self.node,layout);self.e['original_padded_layout']=layout
                if spec.get('storage_copy'):self.e['copy_proof']['input_before']=self.debug_copy_tensor(self.input)
                if spec['semantic']=='list_stack' or spec.get('list_inputs'):
                    require(type(self.input) is list and len(self.input)==spec.get('list_inputs',3),'original list inputs')
                    self.tensors.update({f'input{i}':v for i,v in enumerate(self.input)})
                else:self.tensors['input']=self.input
                for role,name in spec.get('extra_input_args',{}).items():self.tensors[role]=frame.f_locals[name]
                for role,name in spec.get('extra_tensor_attrs',{}).items():self.tensors[role]=getattr(frame.f_locals['self'],name)
                if 'mask' in spec['roles']:self.tensors['mask']=frame.f_locals['sampling_metadata'].allowed_token_ids_mask
                if 'weight' in spec['roles']:
                    if spec.get('weight_arg')=='native':
                        self.tensors['weight']=frame.f_locals['weight']
                    elif spec.get('weight_arg')=='lm_head':
                        self.tensors['weight']=frame.f_locals['lm_head'].weight
                    else:
                        weight_attr=spec.get('weight_attr','projector' if spec['semantic']=='matrix_projection' else None)
                        require(weight_attr in ('projector','classifier'),'fixed original Linear attribute')
                        self.tensors['weight']=getattr(frame.f_locals['self'],weight_attr).weight
                for name,value in self.tensors.items():self.capture(name,value,'graph')
                self.e['before']=self.history()
                if spec.get('required_assertion_lines') is not None:
                    self.e['original_ast_assertion_lines']=self.e['assertion_lines'][:]
                    self.e['assertion_lines']=spec['required_assertion_lines']
                if spec.get('early_line') and spec['implementation']==BAD_WORDS:
                    expected=self.official_frame.f_locals['bad_words_last_tokens']
                    self.e['expected_mask_tokens']={str(k):list(v) for k,v in expected.items()}
                    self.e['target_mask_expected']=any(expected.values())
                    self.e['original_ast_assertion_lines']=self.e['assertion_lines'][:]
                    self.e['assertion_lines']=[448,450] if self.e['target_mask_expected'] else [450]
            if frame.f_code is self.method.__code__ and event=='return':
                self.e['returns']+=1
                native_target_return=spec.get('native_ir_function') and native_target_frame_matches(frame,self.native_target_frame)
                if spec.get('native_ir_function') and not native_target_return:return
                if native_target_return:
                    # Release the strong frame reference as soon as the selected
                    # call returns, including malformed-return/error paths.
                    self.native_target_frame=None
                    require(arg is not None,'native target returned a concrete original output')
                    if spec.get('output_tuple'):
                        require(type(arg) is tuple and len(arg)==spec['list_outputs'],
                                'exact original native output tuple')
                        numpy_target=arg[0]
                    else:
                        numpy_target=arg
                    numpy_method=getattr(type(numpy_target),'numpy',None)
                    require(numpy_method is not None and hasattr(numpy_method,'__code__') and
                        Path(numpy_method.__code__.co_filename).resolve()==NATIVE_NUMPY_SOURCE and
                        numpy_method.__code__.co_firstlineno==954,
                        'original returned Tensor uses the pinned natural NumPy conversion')
                    self.native_numpy_code=numpy_method.__code__
                elif arg is None:return
                if self.e['returns']<spec.get('provider_calls',1) and not spec.get('native_ir_function'):
                    require(type(arg) is list and len(arg)==1 and arg[0] is None,'original first unfinished output')
                    self.e['prior_calls'][-1]['unfinished_output_is_none']=True
                    return
                self.output=arg
                container=tuple if spec.get('output_tuple') else list
                outputs={f'output{i}':v for i,v in enumerate(arg) if i not in spec.get('none_outputs',())} if spec.get('list_outputs') and type(arg) is container else {'output':arg}
                require(not spec.get('list_outputs') or type(arg) is container and len(arg)==spec['list_outputs'] and all(arg[i] is None for i in spec.get('none_outputs',())) and len(outputs)==spec['list_outputs']-len(spec.get('none_outputs',())),'original list outputs and exact unfinished None')
                if spec.get('none_input_args'):
                    require(type(arg) is tuple and len(arg)==2 and arg[0] is not None and arg[1] is None,'original target tuple and exact None output')
                    self.e['rope_none_contract']['target_out_key']=arg[1]
                for name,value in outputs.items():self.tensors[name]=value;self.capture(name,value,'graph')
                if spec.get('native_ir_function'):
                    self.e['native_target_captures']=self.e.get('native_target_captures',0)+1
                    require(self.e['native_target_captures']==1,'native target return captured exactly once')
                if spec.get('storage_copy'):
                    proof=self.e['copy_proof'];proof['outputs_return']={name:self.debug_copy_tensor(value) for name,value in outputs.items()}
                    jt=sys.modules['jittor'];require(jt.dump_all_graphs is jt.core.dump_all_graphs,'official public graph function')
                    graph=jt.dump_all_graphs();proof['return_graph']=dict(nodes_info=list(graph.nodes_info),inputs=[list(v) for v in graph.inputs])
                    try:proof['copy_node_ids']=copy_ancestry(proof)
                    except (RuntimeError,KeyError) as error:
                        # Passive association gaps never replace or interrupt
                        # the remaining original numerical assertions.
                        self.e['copy_proof_error']=dict(type=type(error).__name__,message=str(error),boundary='passive_public_return_graph_validation')
                if spec.get('original_inplace'):require(arg is self.input,'original in-place Sampler identity')
            if frame.f_code is self.code and event=='return':
                self.e['official_returns']+=1
                if self.e.get('original_exception') or (spec.get('original_reference_target') or self.node==GEMMA_NODE) and self.e.get('trace_error'):return
                require(self.e['calls']==self.e['returns']==spec.get('provider_calls',1) and self.e['official_returns']==1,'complete original operation sequence/test')
                self.e['same_original_locals']=frame.f_locals.get(spec['local']) is self.input and (self.output is self.input if spec.get('original_inplace') else original_output_locals(frame,spec,self.output))
                require(self.e['same_original_locals'],'original locals changed')
                if spec.get('original_reference_target'):
                    require(self.e['original_reference']['calls']==self.e['original_reference']['returns']==1 and all(frame.f_locals.get(name) is self.rope_reference['outputs'][i] for i,name in enumerate(('ref_query','ref_key'))),'same original reference result locals')
                require(all(frame.f_locals.get(name) is self.tensors[role] for role,name in spec.get('extra_input_args',{}).items()),'original extra input locals changed')
                require(all(frame.f_locals.get(name) is None for name in spec.get('none_input_args',{}).values()),'original None input locals unchanged')
                if spec.get('list_inputs'):require(all(self.input[i] is self.tensors[f'input{i}'] for i in range(spec['list_inputs'])),'original input list element identities')
                if spec.get('list_outputs'):require(all(self.output[i] is self.tensors[f'output{i}'] for i in range(spec['list_outputs']) if i not in spec.get('none_outputs',())) and all(self.output[i] is None for i in spec.get('none_outputs',())),'original output list element identities')
                if self.metadata_scope:self.metadata_scope.complete()
                if 'mask' in spec['roles']:
                    self.e['same_original_mask']=frame.f_locals.get('mask') is self.tensors['mask']
                    require(self.e['same_original_mask'],'original mask reference changed')
                if spec.get('native_ir_function'):
                    require(self.sealed is not None,
                            'native natural NumPy witness missing')
                elif not spec.get('early_line'):
                    self.e['early_history']=self.history()
                    w=make_witness(self.node,self.e['before'],self.e['early_history'],os.getpid(),self.shared_boundary);self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                require(self.sealed is not None,'first-evaluation witness missing')
                for name,value in self.tensors.items():
                    if spec.get('storage_copy') and name=='input':
                        observation={};row=dict(self.snapshot(value,observation,'graph'),role='input');validate_identity(row,'graph',self.node)
                        self.e['current_original_input_snapshot']=row;self.e.setdefault('observations',{})['current_input_after_original_rebind']=observation
                        self.e['copy_proof']['input_after_original_rebind']=self.debug_copy_tensor(value)
                    else:
                        self.capture(name,value,'execution')
                        if spec.get('storage_copy'):self.e['copy_proof']['outputs_execution'][name]=self.debug_copy_tensor(value)
                if spec.get('storage_copy'):
                    proof=self.e['copy_proof'];require(not self.copy_frames,'all public clone calls returned')
                    require(not self.e.get('copy_proof_error'),'passive copy graph association incomplete')
                    before,after=proof['input_before'],proof['input_after_original_rebind']
                    proof['input_mutation_identity']='VAR_REBOUND' if before['var_id']!=after['var_id'] else ('SAME_VAR_SAME_STORAGE' if before['pointer']==after['pointer'] else 'SAME_VAR_STORAGE_CHANGED')
                    proof['sha256']=hashlib.sha256(canonical(proof)).hexdigest();validate_copy_proof(self.e,self.node)
        except Exception as error:
            self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),event=event,function=frame.f_code.co_name,source=frame.f_code.co_filename,line=frame.f_lineno));raise

    def observe_native_numpy_boundary(self,frame,event,arg):
        spec=SPECS[self.node]
        helper_source=str(NATIVE_COMPARE_TEST)
        utility_source=str(SITE/'jittor/compat/torch/installers/utilities.py')
        if frame.f_code is self.native_compare_helper.__code__:
            caller=frame.f_back
            if event=='call' and caller is not None and caller.f_code is self.code and caller.f_lineno==spec['native_compare_line']:
                require(self.native_compare_frame is None,'one exact original native output comparison call')
                self.native_compare_frame=frame
            return
        if frame.f_code is self.native_torch_assert_code:
            if event=='call':
                helper=frame.f_back
                require(helper is not None and helper.f_code is self.native_compare_helper.__code__ and
                    self.native_compare_frame is not None,
                    'torch comparison is called through the original IR helper')
                cur=helper
                while cur is not None and cur is not self.native_compare_frame:cur=cur.f_back
                require(cur is self.native_compare_frame,'torch comparison belongs to the exact original test call')
                if 'TestFusedAddRMSNorm' in self.node:
                    actual=helper.f_locals.get('actual');expected=helper.f_locals.get('expected')
                    target=(self.output[0] if type(self.output) is tuple and len(self.output)==2 else None)
                    if actual is target:
                        require(frame.f_lineno==535,'first fused output uses the original tolerance helper')
                        self.native_torch_assert_frame=frame
                else:
                    target=self.output
                    if helper.f_locals.get('expected') is target:
                        require(frame.f_lineno==535,'RMS output uses the original tolerance helper')
                        self.native_torch_assert_frame=frame
            elif event=='line' and frame.f_lineno==540 and frame is self.native_torch_assert_frame:
                actual=frame.f_locals.get('actual');expected=frame.f_locals.get('expected')
                require(type(actual).__module__=='numpy' and type(actual).__name__=='ndarray' and
                    type(expected).__module__=='numpy' and type(expected).__name__=='ndarray',
                    'both original comparison operands reached NumPy naturally')
                require(type(self.native_target_numpy) is dict and
                    self.native_target_numpy.get('same_original_target_tensor') is True,
                    'exact target Tensor NumPy call returned before original assertion')
                self.e['early_history']=self.history()
                role='output0' if 'TestFusedAddRMSNorm' in self.node else 'output'
                self.native_comparison=dict(official_source=str(spec['official']),official_line=spec['native_compare_line'],
                    helper_source=helper_source,helper_source_sha256=SOURCES[helper_source],helper_line=spec['native_compare_helper_line'],
                    torch_assert_source=utility_source,torch_assert_source_sha256=SOURCES[utility_source],torch_assert_line=535,
                    target_numpy_source=str(NATIVE_NUMPY_SOURCE),target_numpy_source_sha256=SOURCES[str(NATIVE_NUMPY_SOURCE)],
                    target_numpy_line=954,target_output_role=role,natural_numpy_readback=True,
                    actual_numpy=True,expected_numpy=True,target_output_identity=True,
                    boundary='after_original_target_tensor_numpy_readback_before_numpy_assertion')
                self.e['native_comparison']=self.native_comparison
                self.e['early_boundary']=dict(line=540,source=witness_boundary(spec),official_line=spec['native_compare_line'])
                try:
                    w=make_witness(self.node,self.e['before'],self.e['early_history'],os.getpid(),
                        native_target_numpy=self.native_target_numpy,native_comparison=self.native_comparison)
                    self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                except RuntimeError as error:
                    self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),
                        event='original_target_numpy_readback',source=frame.f_code.co_filename,line=540))
            return
        if frame.f_code is self.native_numpy_code:
            if event=='call':
                caller=frame.f_back
                if caller is None or caller is not self.native_torch_assert_frame:return
                actual=caller.f_locals.get('actual');expected=caller.f_locals.get('expected')
                role='output0' if 'TestFusedAddRMSNorm' in self.node else 'output'
                target=(self.output[0] if role=='output0' and type(self.output) is tuple and len(self.output)==2 else self.output)
                target_side='actual' if 'TestFusedAddRMSNorm' in self.node else 'expected'
                if frame.f_locals.get('self') is not target:return
                require(caller.f_lineno==(538 if target_side=='actual' else 539) and
                    (actual if target_side=='actual' else expected) is target,
                    'native target occupies the source-pinned original comparison operand')
                require(self.native_target_numpy is None,'target natural NumPy conversion captured once')
                self.native_numpy_frame=frame
                self.native_target_numpy=dict(call_index=spec['target_call_index'],source=str(NATIVE_NUMPY_SOURCE),
                    source_sha256=SOURCES[str(NATIVE_NUMPY_SOURCE)],line=954,
                    provider_source=str(spec['implementation']),provider_function=spec['provider'],
                    output_role=role,caller_source=utility_source,caller_line=535,
                    boundary='same_original_target_numpy_call_return',before=self.history(),after=None,
                    returned_ndarray=False,same_original_target_tensor=True)
            elif event=='return' and frame is self.native_numpy_frame:
                require(type(arg).__module__=='numpy' and type(arg).__name__=='ndarray',
                    'original target conversion returned NumPy array')
                self.native_target_numpy['after']=self.history()
                self.native_target_numpy['returned_ndarray']=True
                self.e['native_target_numpy']=dict(self.native_target_numpy)
                self.native_numpy_frame=None

    @observer_method('trace')
    def trace(self,frame,event,arg):
        try:return self._trace(frame,event,arg)
        except Exception as error:
            if SPECS[self.node].get('original_reference_target') or self.node==GEMMA_NODE:
                row=dict(type=type(error).__name__,message=str(error),event=event,function=frame.f_code.co_name,source=frame.f_code.co_filename,line=frame.f_lineno)
                self.e.setdefault('trace_error',row);self.e.setdefault('first_error',row)
            raise

    def _trace(self,frame,event,arg):
        spec=SPECS[self.node]
        if spec.get('native_ir_function'):
            self.observe_native_numpy_boundary(frame,event,arg)
        if spec.get('original_reference_target') and frame.f_code is self.method.__code__:
            if event=='exception':self.e.setdefault('original_provider_exception',passive_rope_exception_metadata(frame,arg))
            return self.trace
        if self.node==GEMMA_NODE:
            if event=='call' and frame.f_code is self.rope_assert_close.__code__ and frame.f_back is not None and frame.f_back.f_code is self.code and frame.f_back.f_lineno==260:return self.trace
            if frame is self.gemma_helper_frame:
                if event=='exception':self.e.setdefault('helper_exception',dict(type=arg[0].__name__,message=str(arg[1])[:1000],line=frame.f_lineno))
                if event=='line' and frame.f_lineno==539:
                    require(not self.e.get('helper_exception') and self.sealed is None and self.e['calls']==self.e['returns']==1,'one naturally evaluated original actual')
                    self.e['gemma_comparison']['actual_numpy_completed']=True
                    self.e['early_history']=self.history();self.e['early_boundary']=dict(line=539,source=witness_boundary(spec))
                    try:
                        w=make_witness(self.node,self.e['before'],self.e['early_history'],os.getpid(),self.shared_boundary);self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                    except RuntimeError as error:
                        self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),event='original_actual_numpy_completed',source=frame.f_code.co_filename,line=539))
                return self.trace
            return super().trace(frame,event,arg)
        if spec.get('list_outputs'):
            if self.node in FALSE_KEY_ROPE_NODES and frame.f_code is self.rope_assert_close.__code__:
                caller=frame.f_back
                if event=='call' and caller is not None and caller.f_code is self.code and caller.f_lineno==108:return self.trace
                if event=='line' and frame.f_lineno==539:
                    try:
                        target=self.e.get('target_static',{})
                        require(self.sealed is None and target.get('calls')==target.get('returns')==1 and
                            target.get('same_original_assertion_actual') is True and self.e.get('assert_close_calls',{}).get('108',{}).get('calls')==1 and
                            self.e.get('assert_close_calls',{}).get('108',{}).get('returns')==0,
                            'target math returned and original query assertion is at actual NumPy boundary')
                        actual_array=frame.f_locals.get('actual')
                        require(self.target_assertion_actual is self.target_static_output_query and
                            frame.f_locals.get('expected') is self.rope_reference['outputs'][0] and
                            type(actual_array).__module__=='numpy' and type(actual_array).__name__=='ndarray',
                            'line539 follows the original target Tensor conversion and precedes reference conversion')
                        self.e['early_history']=self.history()
                        target['actual_numpy_boundary']=dict(line=539,actual_local='out_query',expected_local='ref_query',
                            actual_tensor_captured_at_call=True,actual_is_numpy_array=True,
                            actual_numpy_shape=list(actual_array.shape),expected_is_original_reference=True)
                        self.e['early_boundary']=dict(line=539,source=witness_boundary(spec))
                        w=make_witness(self.node,target['before'],self.e['early_history'],os.getpid(),self.shared_boundary)
                        self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                    except RuntimeError as error:
                        self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),event='original_actual_numpy_completed',source=frame.f_code.co_filename,line=539))
                return self.trace
            if frame.f_code is not self.code:return None
            if spec.get('early_mode')=='first_numerical_assertion' and event=='line' and frame.f_lineno==spec['early_line']:
                try:
                    require(self.sealed is None and self.e['calls']==self.e['returns']==1 and not self.e.get('original_exception') and (self.e.get('assertion_counts',{}).get(str(spec['completed_assertion_line']),0)>=1 if spec.get('original_reference_target') else self.e.get('assertion_counts',{}).get(str(spec['completed_assertion_line']))==1),'one completed original first numerical assertion')
                    require(frame.f_locals.get(spec['local']) is self.input and original_output_locals(frame,spec,self.output),'same original first-evaluation locals')
                    self.e['early_history']=self.history()
                    self.e['early_boundary']=dict(line=frame.f_lineno,completed_assertion_line=spec['completed_assertion_line'],source='after_first_original_numerical_assert_before_next_assert')
                    w=make_witness(self.node,self.e['before'],self.e['early_history'],os.getpid(),self.shared_boundary);self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
                except RuntimeError as error:
                    # Preserve all later unchanged assertions before refusing.
                    self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),event='first_original_numerical_assert',function=frame.f_code.co_name,source=frame.f_code.co_filename,line=frame.f_lineno))
            if event=='line' and frame.f_lineno in self.assertions:
                counts=self.e.setdefault('assertion_counts',{});key=str(frame.f_lineno);counts[key]=counts.get(key,0)+1
                if not spec.get('original_reference_target'):require(counts[key]<=spec['assertion_repeat'],'unexpected repeated list assertion')
                if frame.f_lineno not in self.e['observed_assertion_lines']:self.e['observed_assertion_lines'].append(frame.f_lineno)
            if event=='exception':self.e.setdefault('original_exception',dict(type=arg[0].__name__,message=str(arg[1])[:1000],file=frame.f_code.co_filename,line=frame.f_lineno))
            return self.trace
        if not spec.get('early_line'):return super().trace(frame,event,arg)
        if frame.f_code is not self.code:return None
        if event=='line' and frame.f_lineno in self.assertions:
            if frame.f_lineno not in self.e['observed_assertion_lines']:
                self.e['observed_assertion_lines'].append(frame.f_lineno)
                self.e['observed_assertion_lines'].sort()
        if event=='exception':
            self.e.setdefault('original_exception',dict(type=arg[0].__name__,message=str(arg[1])[:1000],file=frame.f_code.co_filename,line=frame.f_lineno))
        if event=='line' and frame.f_lineno==spec['early_line'] and (('batch_idx' not in frame.f_locals) if spec.get('early_mode')=='post_cpu' else (frame.f_locals.get('token_id')==0 and frame.f_locals.get('batch_idx')==0)):
            require(self.sealed is None and self.e['returns']==1 and frame.f_locals.get('fake_logits') is self.input,'one same-input first original evaluation')
            self.e['early_history']=self.history()
            self.e['early_boundary']=dict(line=frame.f_lineno,batch_idx=0,previous_token_id=(None if spec.get('early_mode')=='post_cpu' else 0),source=('after_original_cpu_before_assertion_loop' if spec.get('early_mode')=='post_cpu' else 'after_first_original_scalar_assert_before_loop_advance'))
            try:
                w=make_witness(self.node,self.e['before'],self.e['early_history'],os.getpid(),self.shared_boundary);self.sealed=canonical(w);self.e['witness']=json.loads(self.sealed)
            except RuntimeError as error:
                # Save first-evaluation raw data immediately; preserve all
                # remaining original numerical assertions before refusing.
                self.e.setdefault('first_error',dict(type=type(error).__name__,message=str(error),event='first_original_scalar_assert',function=frame.f_code.co_name,source=frame.f_code.co_filename,line=frame.f_lineno))
        return self.trace

    @observer_method('complete')
    def complete(self):
        spec=SPECS[self.node]
        if spec.get('native_ir_function'):
            require(self.native_target_frame is None and self.e.get('native_target_captures')==1,
                    'selected native frame released after its one target capture')
        if self.node==GEMMA_NODE:validate_gemma_completion(self.e);require(self.gemma_helper_frame is None and self.gemma_native_frame is None and self.gemma_provider_frame is None,'Gemma original frames all returned')
        if spec.get('original_reference_target'):validate_rope_comparisons(self.e,self.node);require(not self.rope_assert_frames,'all original comparison frames returned')
        elif spec.get('list_outputs'):require(self.e.get('assertion_counts')=={str(line):spec['assertion_repeat'] for line in self.assertions},'all original list assertions and iterations')
        require(self.sealed is not None and self.sealed==canonical(self.e.get('witness')),'independent witness changed')
        validate_evidence(self.e,self.node)


def native_single_tensor_locals_observer_failure(test,node):
    """Recognize the one source-proven RMSNorm return-local observer defect.

    The official test binds the native tensor return directly to local ``out``.
    Older SPECS encoded that singleton tensor as ``output_locals=('out',)``,
    which made original_output_locals index ``out[0]`` and compare a row view
    with the whole returned tensor. This helper only permits continuing after
    that exact observer-only mismatch; it never converts the node to PASS.
    """
    spec=SPECS.get(node,{})
    if node not in NATIVE_LAYERNORM_NODES or not spec.get('native_ir_function') or spec.get('semantic','').startswith('FusedAddRMSNorm_'):
        return False
    if spec.get('output_local')!='out' or spec.get('output_locals'):
        return False
    e=test.get('pooler_node_evidence',{})
    failure=e.get('first_error',{})
    expected_message='Pooler evidence refused: original locals changed'
    if (failure.get('type')!='RuntimeError' or failure.get('message')!=expected_message or
        failure.get('event')!='return' or failure.get('function')!='test_native_semantics' or
        e.get('same_original_locals') is not False or
        e.get('native_target_captures')!=1 or e.get('calls')!=e.get('returns') or
        e.get('calls')!=spec.get('provider_calls') or e.get('returns')!=spec.get('provider_calls') or
        e.get('official_returns')!=1 or e.get('original_exception') is not None or
        e.get('observed_assertion_lines')!=e.get('assertion_lines')):
        return False
    pytest_error=e.get('pytest_call_exception',{})
    if pytest_error.get('type')!='RuntimeError' or pytest_error.get('message')!=expected_message:
        return False
    calls=e.get('native_calls',[])
    if len(calls)!=spec.get('provider_calls'):
        return False
    targets=[c for c in calls if c.get('target') is True]
    if len(targets)!=1 or targets[0].get('index')!=spec.get('target_call_index'):
        return False
    if any(c.get('source')!=str(spec['implementation']) or c.get('function')!=spec['provider'] for c in calls):
        return False
    # Tie the local name to the original class method in the pinned test source.
    parts=node.split('::')
    if len(parts)!=3:
        return False
    tree=ast.parse(spec['official'].read_text())
    observed_source=failure.get('source')
    source_sha=hashlib.sha256(spec['official'].read_bytes()).hexdigest()
    if (observed_source not in e.get('sources',{}) or e['sources'].get(observed_source)!=source_sha or
        not observed_source.endswith('/upstream/vllm/tests/kernels/ir/test_layernorm.py')):
        return False
    cls=next((x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==parts[1]),None)
    fn=next((x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='test_native_semantics'),None) if cls else None
    if fn is None or not any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='out' for t in n.targets) for n in ast.walk(fn)):
        return False
    return failure.get('line')==max(n.end_lineno for n in ast.walk(fn) if hasattr(n,'end_lineno'))


def continuation_decision(test,receipt,outer,node,config,session_clean,stderr):
    """Failure stays failed; decide whether a fresh independent worker is safe.

    This is not L1 acceptance. A controller must also verify unchanged sources,
    Core/stamp, original held lock and a fresh healthy, empty NPU3 snapshot.
    Unknown/native/initialization failures stop; only original assertions and
    the enumerated passive witness gaps are isolated nonfatal outcomes.
    """
    checks={}
    checks['session_clean']=session_clean is True and not outer.get('forced_signals') and not outer.get('session_closeout',{}).get('forced_groups')
    checks['natural_terminal']=receipt.get('test_process_exit_code') in (0,1) and outer.get('process_exit_code') in (0,1) and receipt.get('timed_out') is False and outer.get('timed_out') is False
    checks['private_core']=test.get('core_file')==config['core_file'] and test.get('core_sha256')==config['core_sha256']
    checks['runner']=test.get('runner_sha256')==config['executor_binding']['runner_sha256']
    g=test.get('platform_guard',{})
    checks['platform']=g.get('exact_class_identity') is True and all(g.get('fields',{}).get(k,{}).get('observed')==v and g['fields'][k].get('matches') is True for k,v in dict(device_type='cuda',physical_backend='acl',dist_backend='hccl').items())
    m=test.get('npu_identity',{}).get('sdk_mapping',{})
    try: checks['sdk']=validate_sdk_mapping(m,PHYSICAL_DEVICE) and m.get('logical_device')==EXPECTED_LOGICAL_DEVICE
    except (AssertionError,KeyError,TypeError): checks['sdk']=False
    probe=test.get('probe_tensor',{})
    checks['probe']=probe.get('owner')=='jittor.Var' and probe.get('device')=='npu:0' and probe.get('location')=='device' and probe.get('placement_backend')==2 and probe.get('device_id')==0 and probe.get('tensor_origin',{}).get('contract_matches') is True
    checks['zero_fallback']=test.get('fallback_policy')=='error' and all(test.get(k)==0 for k in ('fallback_before','fallback_after','fallback_after_scope','fallback_finally'))
    reports=test.get('reports',[])
    checks['complete_pytest']=test.get('collected')==[node] and not test.get('collection_errors') and len(reports)==3 and {r.get('when') for r in reports}=={'setup','call','teardown'} and all(r.get('nodeid')==node and not r.get('wasxfail') and (r.get('outcome')=='passed' if r.get('when')!='call' else r.get('outcome') in ('passed','failed')) for r in reports)
    e=test.get('pooler_node_evidence',{})
    checks['existing_cleanup_completed']=e.get('cleanup_completed') is True and not e.get('cleanup_error')
    context=e.get('device_context',{})
    checks['context_restored']=context.get('restored') is True and context.get('before')==context.get('after') and context.get('before',{}).get('active') is None
    try:
        require(set(e.get('graph',{}))==set(SPECS[node]['roles']),'graph missing')
        for t in e['graph'].values():validate_identity(t,'graph',node)
        checks['graph']=True
    except (RuntimeError,KeyError,TypeError):checks['graph']=False
    # A known assertion is not an excuse to hide a device/runtime error emitted
    # during cleanup. Capture only matching markers, not arbitrary log contents.
    fault=re.findall(r'ACL_ERROR\w*|aclError\w*|rtError\w*|\b(?:EZ9999|EH9999|507035|507051|SIGSEGV|SIGABRT)\b|Segmentation fault|device (?:lost|fault)|aclrtSynchronize\w*[^\n]*(?:fail|error)',stderr,re.IGNORECASE)
    checks['no_native_error_markers']=not fault
    result=dict(safe_candidate=False,critical_checks=checks,native_error_markers=fault,reason='CRITICAL_GUARD_OR_CLEANUP_FAILED')
    if not all(checks.values()):return result
    if node_status(test,receipt,outer,node)=='PASS':
        return dict(result,safe_candidate=True,reason='NODE_PASS')
    if test.get('exit_code')!=1 or receipt.get('test_process_exit_code')!=1 or outer.get('process_exit_code')!=1:
        return dict(result,reason='UNEXPECTED_NONPASS_EXIT')
    original=e.get('original_exception',{})
    if original.get('type')=='AssertionError' and e.get('pytest_call_exception',{}).get('type')=='AssertionError' and original.get('file')==str(SPECS[node]['official']) and original.get('line') in e.get('assertion_lines',[]) and e.get('calls')==e.get('returns')==1 and not e.get('first_error'):
        return dict(result,safe_candidate=True,reason='ISOLATED_ORIGINAL_NUMERICAL_ASSERTION')
    error=e.get('first_error',{})
    message=error.get('message','')
    known=((SPECS[node].get('storage_copy') and message=='Pooler evidence refused: passive copy graph association incomplete') or message=='Pooler evidence refused: fresh original '+SPECS[node]['semantic']+' ACL submit missing' or
        message in ['Pooler evidence refused: history incomplete: '+k for k in ('overwritten','unavailable_threads','unrecorded_origin_captures')])
    if error.get('type')=='RuntimeError' and e.get('pytest_call_exception',{}).get('type')=='RuntimeError' and known and not original and e.get('calls')==e.get('returns')==e.get('official_returns')==1 and e.get('same_original_locals') is True:
        return dict(result,safe_candidate=True,reason='ISOLATED_PASSIVE_ACL_WITNESS_GAP')
    if error.get('type')=='RuntimeError' and e.get('pytest_call_exception',{}).get('type')=='RuntimeError' and native_single_tensor_locals_observer_failure(test,node) and not original:
        return dict(result,safe_candidate=True,reason='ISOLATED_NATIVE_OUTPUT_LOCAL_OBSERVER_BUG')
    return dict(result,reason='UNKNOWN_OR_NONISOLATED_FAILURE_STOP')

def execution_tensors_valid(test):
    try:
        node=test['collected'][0];values=test['pooler_node_evidence']['execution']
        require(set(values)==execution_roles(node),'all execution roles')
        for name,row in values.items():
            require(row.get('role')==name,'role label');validate_identity(row,'execution',node)
        return True
    except (KeyError,IndexError,TypeError,RuntimeError):return False

for _relative in ("ops/shape_ops.py","ops/tensor_ops.py"):
 _source=SITE/"jittor"/_relative
 SOURCES[str(_source)]=hashlib.sha256(_source.read_bytes()).hexdigest()

# Next finite original short-sequence core grid. Only source-derived callspec,
# roles and padded storage geometry differ from accepted R112 profiles.
SHORT_CORE_ROPE_NODES=[]
for _head in (80,120):
 for _rotary in (32,None):
  for _neox in (True,False):
   for _shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape'):
    _template=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype1-32-64-17-11-5-{_shape}-False]'
    _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype1-{_rotary}-{_head}-17-11-5-{_shape}-{_neox}]'
    require(_node not in SPECS,'new original selector must not shadow existing evidence profile')
    _base=SPECS[_template];_s=dict(_base)
    _call=dict(_base['callspec'],head_size=_head,rotary_dim=_rotary,is_neox_style=_neox)
    _query=[5,11,17,_head];_width=_head if _rotary is None else _rotary
    _roles=dict(_base['roles'],input=_query,key=_query,output0=_query,output1=_query,cache=[8192,_width])
    _s.update(semantic=f'core_short_rope_head{_head}_rotary{_rotary}_neox{_neox}_{_shape}',callspec=_call,roles=_roles,
              implementation=R112_LAYERS,provider_code_source=R112_LAYERS,sites=[97])
    if _shape=='_get_padded_tensor_shape':
     _s.update(padded_original_shape=[5,11,17,_head+64],expected_query_stride=[11*17*(_head+64),17*(_head+64),_head+64,1])
    SPECS[_node]=_s
    _backing=_head+(64 if _shape=='_get_padded_tensor_shape' else 0)
    _inbytes=5*11*17*_backing*4;_outbytes=5*11*17*_head*4
    _payload={'input':_inbytes,'positions':5*11*4,'cache':8192*_width*4,'output0':_outbytes,'key':_outbytes,'output1':_outbytes}
    PARAMS[_node]=dict(semantic=_s['semantic'],device_context='cuda:0',tensor_shapes=_roles,dtype='torch.float32',
      memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_inbytes,role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
    SHORT_CORE_ROPE_NODES.append(_node)
SHORT_CORE_ROPE_NODES=tuple(SHORT_CORE_ROPE_NODES)
NODES=(*NODES,*SHORT_CORE_ROPE_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*SHORT_CORE_ROPE_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*SHORT_CORE_ROPE_NODES))

def validate_short_core_shapes_scope(nodes):
 require(tuple(nodes)==SHORT_CORE_ROPE_NODES and len(nodes)==16 and len(set(nodes))==16,'exact sixteen new original short core selectors')
 tree=ast.parse(ROPE_TEST.read_text())
 literals={x.targets[0].id:ast.literal_eval(x.value)for x in tree.body if isinstance(x,ast.Assign)and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)and x.targets[0].id in ('HEAD_SIZES','ROTARY_DIMS','SEQ_LENS','BATCH_SIZES','NUM_HEADS')}
 require(all(h in literals['HEAD_SIZES']for h in(80,120))and all(r in literals['ROTARY_DIMS']for r in(32,None))and 11 in literals['SEQ_LENS']and 5 in literals['BATCH_SIZES']and 17 in literals['NUM_HEADS'],'all callspec axes belong to actual original official grid')
 for n in nodes:
  s=SPECS[n];c=s['callspec'];h=c['head_size'];w=h if c['rotary_dim']is None else 32
  require(s['implementation']==s['provider_code_source']==R112_LAYERS and s['sites']==[97]and SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256,'same exact R112 target/provider/native call site')
  require(c['use_key']is True and c['seed']==0 and c['device']=='cuda:0'and c['dtype']=='torch.float32'and h in(80,120)and c['rotary_dim']in(32,None)and type(c['is_neox_style'])is bool and c['seq_len']==11 and c['batch_size']==5 and c['num_heads']==17 and c['tensor_shape_fn']in('_get_batch_tensor_shape','_get_padded_tensor_shape'),'exact unchanged original short callspec')
  require(s['roles']==dict(input=[5,11,17,h],key=[5,11,17,h],positions=[5,11],cache=[8192,w],output0=[5,11,17,h],output1=[5,11,17,h]),'source-derived exact roles')
  require(s['required_assertion_lines']==[108,115]and s['early_line']==114 and s['completed_assertion_line']==108 and s['original_reference_target']is True,'same original query/key comparisons and realized target boundary')
  require(s['compute_ops']==PRIOR_COMPUTE_OPS,'same accepted exact-source operation contract')
  require(s['passive_padded_layout']==(c['tensor_shape_fn']=='_get_padded_tensor_shape'),'same padded geometry contract')
  if s['passive_padded_layout']:
   require(s['padded_original_shape']==[5,11,17,h+64]and s['expected_query_stride']==[11*17*(h+64),17*(h+64),h+64,1],'original padded allocation and slice stride')
 return True

# Resume the two unattempted FP32 tail selectors first, then the exact fourteen
# BF16 counterparts excluding only full-head NeoX=True batch-layout cases.
RESUMED_FP32_TAIL_NODES=SHORT_CORE_ROPE_NODES[-2:]
RESUMED_BF16_ROPE_NODES=[]
_bf16_reference=next(SPECS[n] for n in GENERIC_LAYOUT_ROPE_BF16_NODES
    if SPECS[n]['callspec']['rotary_dim']==32 and
    SPECS[n]['callspec']['tensor_shape_fn']=='_get_batch_tensor_shape')
for _head in (80,120):
 for _rotary in (32,None):
  for _neox in (True,False):
   for _shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape'):
    if _rotary is None and _neox is True and _shape=='_get_batch_tensor_shape':
     continue
    _source=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype1-{_rotary}-{_head}-17-11-5-{_shape}-{_neox}]'
    _node=_source.replace('dtype1-','dtype0-')
    require(_source in SPECS and _node not in SPECS,'new BF16 selector must be original and unprofiled')
    _spec=dict(SPECS[_source]);_call=dict(_spec['callspec'],dtype='torch.bfloat16')
    _role_dtypes=dict(_bf16_reference['role_dtypes'])
    require(set(_role_dtypes)==set(_spec['roles']) and
        _role_dtypes=={'input':'torch.bfloat16','key':'torch.bfloat16','positions':'torch.int32',
                       'cache':'torch.bfloat16','output0':'torch.bfloat16','output1':'torch.bfloat16'},
        'reuse real accepted BF16 RoPE role/cache dtype contract')
    _spec.update(semantic=f"core_short_rope_bf16_head{_head}_rotary{_rotary}_neox{_neox}_{_shape}",
        callspec=_call,dtype_params={'dtype':'torch.bfloat16'},role_dtypes=_role_dtypes)
    SPECS[_node]=_spec
    _width=_head if _rotary is None else 32
    _backing=_head+(64 if _shape=='_get_padded_tensor_shape' else 0)
    _payload_in=5*11*17*_backing*2;_payload_out=5*11*17*_head*2
    _payload={'input':_payload_in,'positions':5*11*4,'cache':8192*_width*2,
        'output0':_payload_out,'key':_payload_out,'output1':_payload_out}
    PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_spec['roles'],
        dtype='torch.bfloat16',role_dtypes=_role_dtypes,
        memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
            original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_payload_in,
            role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),
            allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
    RESUMED_BF16_ROPE_NODES.append(_node)
RESUMED_BF16_ROPE_NODES=tuple(RESUMED_BF16_ROPE_NODES)
RESUMED_BF16_NODES=(*RESUMED_FP32_TAIL_NODES,*RESUMED_BF16_ROPE_NODES)
NODES=(*NODES,*RESUMED_BF16_ROPE_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*RESUMED_BF16_ROPE_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*RESUMED_BF16_ROPE_NODES))

def validate_resumed_bf16_scope(nodes):
 validate_short_core_shapes_scope(SHORT_CORE_ROPE_NODES)
 require(tuple(nodes)==RESUMED_BF16_NODES and len(nodes)==16 and len(set(nodes))==16,
     'exact sixteen resumed selectors: two unrun FP32 tail then fourteen BF16')
 require(tuple(nodes[:2])==SHORT_CORE_ROPE_NODES[-2:] and
     all(SPECS[n]['callspec']['dtype']=='torch.float32' for n in nodes[:2]),
     'resume exactly final two unrun FP32 original selectors')
 require(tuple(nodes[2:])==RESUMED_BF16_ROPE_NODES and len(RESUMED_BF16_ROPE_NODES)==14,
     'exact fourteen selected BF16 original selectors')
 tree=ast.parse(ROPE_TEST.read_text())
 assigned={t.id:x.value for x in tree.body if isinstance(x,ast.Assign)
     for t in x.targets if isinstance(t,ast.Name) and t.id in ('DTYPES','HEAD_SIZES','ROTARY_DIMS','NUM_HEADS','SEQ_LENS','BATCH_SIZES','SEEDS')}
 dtype_source='['+', '.join(ast.unparse(v) for v in assigned['DTYPES'].elts)+']'
 require(dtype_source=='[torch.bfloat16, torch.float]' and ast.literal_eval(assigned['HEAD_SIZES'])==[64,80,120,256]
     and ast.literal_eval(assigned['ROTARY_DIMS'])==[None,32] and ast.literal_eval(assigned['NUM_HEADS'])==[17]
     and ast.literal_eval(assigned['SEQ_LENS'])==[11,8192] and ast.literal_eval(assigned['BATCH_SIZES'])==[5]
     and ast.literal_eval(assigned['SEEDS'])==[0],
     'BF16 dtype and short parameter axes match exact official source declarations')
 expected={(h,r,neox,shape) for h in (80,120) for r in (32,None) for neox in (True,False)
     for shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape')
     if not (r is None and neox is True and shape=='_get_batch_tensor_shape')}
 actual={(SPECS[n]['callspec']['head_size'],SPECS[n]['callspec']['rotary_dim'],
     SPECS[n]['callspec']['is_neox_style'],SPECS[n]['callspec']['tensor_shape_fn']) for n in nodes[2:]}
 require(actual==expected and len(actual)==14,'exact selected 14-point BF16 shape grid and excluded two cases')
 for n in RESUMED_BF16_ROPE_NODES:
  s=SPECS[n];c=s['callspec'];h=c['head_size'];w=h if c['rotary_dim'] is None else 32
  fp32=n.replace('dtype0-','dtype1-');base=SPECS[fp32]
  require(n==fp32.replace('dtype1-','dtype0-') and c==dict(base['callspec'],dtype='torch.bfloat16'),
      'BF16 selector differs only by official dtype axis')
  require(s['implementation']==s['provider_code_source']==R112_LAYERS and s['sites']==[97] and
      SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256,'same exact R112 target/provider/native call site')
  require(c['use_key'] is True and c['seed']==0 and c['device']=='cuda:0' and c['seq_len']==11 and
      c['batch_size']==5 and c['num_heads']==17 and h in (80,120) and c['rotary_dim'] in (32,None) and
      c['is_neox_style'] in (True,False) and c['tensor_shape_fn'] in ('_get_batch_tensor_shape','_get_padded_tensor_shape'),
      'exact original BF16 short callspec')
  require(s['role_dtypes']=={'input':'torch.bfloat16','key':'torch.bfloat16','positions':'torch.int32',
      'cache':'torch.bfloat16','output0':'torch.bfloat16','output1':'torch.bfloat16'},
      'actual accepted BF16 roles including int32 positions and BF16 cache')
  require(s['required_assertion_lines']==[108,115] and s['early_line']==114 and
      s['completed_assertion_line']==108 and s['original_reference_target'] is True,
      'same unchanged original query/key assertions and target boundary')
  require(s['compute_ops']==PRIOR_COMPUTE_OPS and
      s['passive_padded_layout']==(c['tensor_shape_fn']=='_get_padded_tensor_shape'),
      'same observer allow-list and padded-layout contract')
  require(s['roles']==dict(input=[5,11,17,h],key=[5,11,17,h],positions=[5,11],
      cache=[8192,w],output0=[5,11,17,h],output1=[5,11,17,h]),'source-derived BF16 tensor roles')
 return True

# New original full-head64/256 grid, preserving accepted R112 observer/math site.
ROUTINE_FULLHEAD_NODES=[]
for _seq in (11,8192):
 for _shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape'):
  for _head in ((64,256) if _seq==11 else (64,256,80,120)):
   for _dtype_id,_dtype in ((0,'torch.bfloat16'),(1,'torch.float32')):
    _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{_dtype_id}-None-{_head}-17-{_seq}-5-{_shape}-False]'
    _template=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{_dtype_id}-None-120-17-11-5-{_shape}-False]'
    require(_node not in SPECS and _template in SPECS,'new original fullhead profile must be unshadowed')
    import copy as _routine_copy
    _spec=_routine_copy.deepcopy(SPECS[_template]);_call=dict(_spec['callspec'],head_size=_head,seq_len=_seq,rotary_dim=None,is_neox_style=False)
    _q=[5,_seq,17,_head];_roles=dict(_spec['roles'],input=_q,key=_q,positions=[5,_seq],cache=[8192,_head],output0=_q,output1=_q)
    _spec.update(semantic=f'routine_fullhead{_head}_seq{_seq}_dtype{_dtype_id}_{_shape}',callspec=_call,roles=_roles)
    if _shape=='_get_padded_tensor_shape':_spec.update(padded_original_shape=[5,_seq,17,_head+64],expected_query_stride=[_seq*17*(_head+64),17*(_head+64),_head+64,1])
    SPECS[_node]=_spec;_width=2 if _dtype_id==0 else 4;_backing=_head+(64 if _shape=='_get_padded_tensor_shape' else 0);_ib=5*_seq*17*_backing*_width;_ob=5*_seq*17*_head*_width
    _payload=dict(input=_ib,key=_ob,positions=5*_seq*4,cache=8192*_head*_width,output0=_ob,output1=_ob)
    PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_roles,dtype=_dtype,role_dtypes=_spec.get('role_dtypes'),memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',original_query_backing_shape=[5,_seq,17,_backing],original_query_backing_bytes=_ib,role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
    ROUTINE_FULLHEAD_NODES.append(_node)
ROUTINE_FULLHEAD_NODES=tuple(ROUTINE_FULLHEAD_NODES)
NODES=(*NODES,*ROUTINE_FULLHEAD_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*ROUTINE_FULLHEAD_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*ROUTINE_FULLHEAD_NODES))
def validate_routine_fullhead_scope(nodes):
 require(isinstance(nodes,(list,tuple)) and 1<=len(nodes)<=20 and len(set(nodes))==len(nodes) and list(nodes)==[n for n in (*ROUTINE_FULLHEAD_NODES,*ROUTINE_NEOX_LONG_NODES) if n in nodes],'nonempty unique ordered subset of exact reviewed original long RoPE nodes')
 tree=ast.parse(ROPE_TEST.read_bytes());a={t.id:x.value for x in tree.body if isinstance(x,ast.Assign)for t in x.targets if isinstance(t,ast.Name)}
 require(ast.literal_eval(a['HEAD_SIZES'])==[64,80,120,256]and ast.literal_eval(a['ROTARY_DIMS'])==[None,32]and ast.literal_eval(a['SEQ_LENS'])==[11,8192]and ast.literal_eval(a['NUM_HEADS'])==[17]and ast.literal_eval(a['BATCH_SIZES'])==[5]and ast.literal_eval(a['SEEDS'])==[0],'actual official axes')
 for n in nodes:
  s=SPECS[n];c=s['callspec'];h=c['head_size'];seq=c['seq_len'];shape=c['tensor_shape_fn'];q=[5,seq,17,h]
  require(s['implementation']==s['provider_code_source']==R112_LAYERS and s['sites']==[97]and SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256,'same exact R112 target/provider/math source')
  require(c['use_key']is True and c['seed']==0 and c['device']=='cuda:0'and c['batch_size']==5 and c['num_heads']==17 and c['dtype']in('torch.bfloat16','torch.float32'),'original callspec')
  if n in ROUTINE_NEOX_LONG_NODES:require(c['is_neox_style']is True and seq==8192 and h in(80,120)and c['rotary_dim']in(32,None)and not(c['rotary_dim']is None and shape=='_get_batch_tensor_shape'),'exact reviewed NeoX long scope excluding known fullhead batch evidence gaps')
  else:require(c['rotary_dim']is None and c['is_neox_style']is False and h in(64,80,120,256)and seq in(11,8192),'preserved original fullhead scope')
  width=h if c['rotary_dim']is None else c['rotary_dim']
  require(s['roles']==dict(input=q,key=q,positions=[5,seq],cache=[8192,width],output0=q,output1=q),'exact original rotary roles')
  require(s['required_assertion_lines']==[108,115]and s['early_line']==114 and s['completed_assertion_line']==108 and s['original_reference_target']is True and s['compute_ops']==PRIOR_COMPUTE_OPS,'original assertion and ACL witness retained')
  if shape=='_get_padded_tensor_shape':require(s['padded_original_shape']==[5,seq,17,h+64]and s['expected_query_stride']==[seq*17*(h+64),17*(h+64),h+64,1],'source-derived padded geometry')
 return True

# Exact twelve long originals cloned from their accepted matching short profiles.
# Fullhead NeoX batch cases with known uncorrected evidence gaps are excluded.
ROUTINE_NEOX_LONG_NODES=[]
for _head in (80,120):
 for _dtype_id,_dtype in ((0,'torch.bfloat16'),(1,'torch.float32')):
  for _rotary,_shape in ((32,'_get_batch_tensor_shape'),(32,'_get_padded_tensor_shape'),(None,'_get_padded_tensor_shape')):
   _template=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{_dtype_id}-{_rotary}-{_head}-17-11-5-{_shape}-True]'
   _node=_template.replace('-17-11-5-','-17-8192-5-')
   require(_template in SPECS and _node not in SPECS,'exact unshadowed matching short NeoX template')
   _spec=_routine_copy.deepcopy(SPECS[_template]);_spec['callspec']=dict(_spec['callspec'],seq_len=8192);_q=[5,8192,17,_head];_width=_head if _rotary is None else _rotary
   _spec.update(semantic=f'routine_neox_head{_head}_rotary{_rotary}_seq8192_dtype{_dtype_id}_{_shape}',roles=dict(input=_q,key=_q,positions=[5,8192],cache=[8192,_width],output0=_q,output1=_q))
   if _shape=='_get_padded_tensor_shape':_spec.update(padded_original_shape=[5,8192,17,_head+64],expected_query_stride=[8192*17*(_head+64),17*(_head+64),_head+64,1])
   SPECS[_node]=_spec;_bytes=2 if _dtype_id==0 else 4;_backing=_head+(64 if _shape=='_get_padded_tensor_shape'else 0);_ib=5*8192*17*_backing*_bytes;_ob=5*8192*17*_head*_bytes
   _payload=dict(input=_ib,key=_ob,positions=5*8192*4,cache=8192*_width*_bytes,output0=_ob,output1=_ob)
   PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_spec['roles'],dtype=_dtype,role_dtypes=_spec['role_dtypes'],memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',original_query_backing_shape=[5,8192,17,_backing],original_query_backing_bytes=_ib,role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
   ROUTINE_NEOX_LONG_NODES.append(_node)
ROUTINE_NEOX_LONG_NODES=tuple(ROUTINE_NEOX_LONG_NODES)
NODES=(*NODES,*ROUTINE_NEOX_LONG_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*ROUTINE_NEOX_LONG_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*ROUTINE_NEOX_LONG_NODES))

# Four original long-sequence, key-enabled, partial32 layout nodes with
# is_neox_style=False. Keep these in a distinct profile from the existing
# full-head and NeoX-long scopes: the final pytest ID component is a real
# source parameter and part of the exact binding.
ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES=[]
for _head in (80,120):
 for _shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape'):
  _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype0-32-{_head}-17-8192-5-{_shape}-False]'
  _template=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype0-32-64-17-8192-5-{_shape}-False]'
  require(_template in SPECS and _node not in SPECS,'exact existing BF16 partial32 shape template and unshadowed target')
  _spec=_routine_copy.deepcopy(SPECS[_template]);_call=dict(_spec['callspec'],head_size=_head,seq_len=8192,rotary_dim=32,is_neox_style=False)
  _q=[5,8192,17,_head];_roles=dict(input=_q,key=_q,positions=[5,8192],cache=[8192,32],output0=_q,output1=_q)
  _spec.update(semantic=f'routine_neoxfalse_partial32_head{_head}_seq8192_dtype0_{_shape}',callspec=_call,roles=_roles,
      implementation=R112_LAYERS,provider_code_source=R112_LAYERS,sites=[97],passive_padded_layout=(_shape=='_get_padded_tensor_shape'))
  if _shape=='_get_padded_tensor_shape':
   _spec.update(padded_original_shape=[5,8192,17,_head+64],expected_query_stride=[8192*17*(_head+64),17*(_head+64),_head+64,1])
  SPECS[_node]=_spec
  _backing=_head+(64 if _shape=='_get_padded_tensor_shape' else 0);_ib=5*8192*17*_backing*2;_ob=5*8192*17*_head*2
  _payload=dict(input=_ib,key=_ob,positions=5*8192*4,cache=8192*32*2,output0=_ob,output1=_ob)
  PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_roles,dtype='torch.bfloat16',role_dtypes=_spec['role_dtypes'],
      memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',original_query_backing_shape=[5,8192,17,_backing],original_query_backing_bytes=_ib,role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
  ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES.append(_node)
ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES=tuple(ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES)
assert len(ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES)==4 and len(set(ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES))==4
NODES=(*NODES,*ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES))

def validate_routine_neoxfalse_partial32_layout_scope(nodes):
 require(type(nodes) in (list,tuple) and tuple(nodes)==ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES and len(set(nodes))==4,
         'exact four ordered original partial32 NeoX=False batch/padded selectors')
 tree=ast.parse(ROPE_TEST.read_bytes());axes={t.id:x.value for x in tree.body if isinstance(x,ast.Assign) for t in x.targets if isinstance(t,ast.Name)}
 require(ast.literal_eval(axes['HEAD_SIZES'])==[64,80,120,256] and ast.literal_eval(axes['ROTARY_DIMS'])==[None,32] and
         ast.literal_eval(axes['SEQ_LENS'])==[11,8192] and ast.literal_eval(axes['NUM_HEADS'])==[17] and
         ast.literal_eval(axes['BATCH_SIZES'])==[5] and ast.literal_eval(axes['USE_KEY'])==[True,False] and
         ast.literal_eval(axes['IS_NEOX_STYLE'])==[True,False], 'pinned official axes include the exact boolean distinction')
 for node in nodes:
  spec=SPECS[node];call=spec['callspec'];head=call['head_size'];shape=call['tensor_shape_fn'];q=[5,8192,17,head]
  require(node.endswith(f'-{shape}-False]') and call['use_key'] is True and call['is_neox_style'] is False and
      call['rotary_dim']==32 and call['dtype']=='torch.bfloat16' and head in (80,120) and call['seq_len']==8192 and
      call['batch_size']==5 and call['num_heads']==17 and shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape'),
      'exact key=True, BF16, partial32, head80/120, long batch/padded callspec with NeoX=False')
  require(spec['implementation']==spec['provider_code_source']==R112_LAYERS and spec['sites']==[97] and
      SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256 and spec['compute_ops']==PRIOR_COMPUTE_OPS,
      'same pinned R112 implementation, native site, and generic arithmetic allow-list')
  require(spec['roles']==dict(input=q,key=q,positions=[5,8192],cache=[8192,32],output0=q,output1=q) and
      spec['required_assertion_lines']==[108,115] and spec['early_line']==114 and spec['completed_assertion_line']==108 and
      spec['original_reference_target'] is True, 'unchanged original query/key roles and assertions')
  require(spec.get('passive_padded_layout') is (shape=='_get_padded_tensor_shape'), 'shape-specific passive padded observer mode')
  backing=head+(64 if shape=='_get_padded_tensor_shape' else 0)
  if shape=='_get_padded_tensor_shape':
   require(spec.get('padded_original_shape')==[5,8192,17,head+64] and
       spec.get('expected_query_stride')==[8192*17*(head+64),17*(head+64),head+64,1], 'padded allocation and slice stride are source-derived')
  else:
   require('padded_original_shape' not in spec and 'expected_query_stride' not in spec, 'batch view has no padded-layout claim')
  input_bytes=5*8192*17*backing*2;output_bytes=5*8192*17*head*2;payload={'input':input_bytes,'key':output_bytes,'positions':5*8192*4,'cache':8192*32*2,'output0':output_bytes,'output1':output_bytes}
  require(PARAMS[node]['memory_accounting']==dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',original_query_backing_shape=[5,8192,17,backing],original_query_backing_bytes=input_bytes,role_payload_bytes=payload,declared_tensor_payload_bytes=sum(payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'), 'source-visible payload only; allocator peak and workspace remain unknown')
 return True

# Four short, key-enabled full-head padded selectors with the exact official
# NeoX=True route. Clone the accepted flat provider profile; only the official
# shape helper, padded query backing geometry, roles, and payload accounting
# change. No auxiliary tensor or sync is introduced by the observer.
ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES=[]
for _head in (64,256):
 for _dtype_id,_dtype in ((0,'torch.bfloat16'),(1,'torch.float32')):
  _template=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{_dtype_id}-None-{_head}-17-11-5-_get_flat_tensor_shape-True]'
  _node=_template.replace('_get_flat_tensor_shape','_get_padded_tensor_shape')
  require(_template in SPECS and _node not in SPECS,'exact flat NeoX=True full-head source profile and unshadowed padded selector')
  _spec=_routine_copy.deepcopy(SPECS[_template]);_q=[5,11,17,_head]
  _spec.update(semantic=f'routine_neoxtrue_fullhead{_head}_seq11_dtype{_dtype_id}_padded',
      callspec=dict(_spec['callspec'],tensor_shape_fn='_get_padded_tensor_shape'),
      callable_params={'tensor_shape_fn':'_get_padded_tensor_shape'},
      implementation=R112_LAYERS,provider_code_source=R112_LAYERS,sites=[97],compute_ops=PRIOR_COMPUTE_OPS,
      roles=dict(_spec['roles'],input=_q,key=_q,positions=[5,11],cache=[8192,_head],output0=_q,output1=_q),
      passive_padded_layout=True,padded_original_shape=[5,11,17,_head+64],
      expected_query_stride=[11*17*(_head+64),17*(_head+64),_head+64,1])
  SPECS[_node]=_spec
  _itemsize=2 if _dtype_id==0 else 4;_backing=_head+64
  _inbytes=5*11*17*_backing*_itemsize;_outbytes=5*11*17*_head*_itemsize
  _payload={'input':_inbytes,'key':_outbytes,'positions':5*11*4,'cache':8192*_head*_itemsize,'output0':_outbytes,'output1':_outbytes}
  PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_spec['roles'],dtype=_dtype,
      role_dtypes=_spec['role_dtypes'],memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
          original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_inbytes,
          role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),
          allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
  ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES.append(_node)
ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES=tuple(ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES)
assert len(ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES)==4 and len(set(ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES))==4
NODES=(*NODES,*ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES))

def validate_routine_neoxtrue_fullhead_padded_scope(nodes):
 require(type(nodes) in (list,tuple) and tuple(nodes)==ROUTINE_NEOXTRUE_FULLHEAD_PADDED_NODES and len(set(nodes))==4,
     'exact four ordered short key=True NeoX=True full-head padded selectors')
 tree=ast.parse(ROPE_TEST.read_bytes());axes={t.id:x.value for x in tree.body if isinstance(x,ast.Assign) for t in x.targets if isinstance(t,ast.Name)}
 require(ast.literal_eval(axes['HEAD_SIZES'])==[64,80,120,256] and ast.literal_eval(axes['ROTARY_DIMS'])==[None,32] and
     ast.literal_eval(axes['SEQ_LENS'])==[11,8192] and ast.literal_eval(axes['NUM_HEADS'])==[17] and
     ast.literal_eval(axes['BATCH_SIZES'])==[5] and ast.literal_eval(axes['USE_KEY'])==[True,False] and
     ast.literal_eval(axes['IS_NEOX_STYLE'])==[True,False], 'exact original parameter axes')
 for node in nodes:
  spec=SPECS[node];call=spec['callspec'];head=call['head_size'];dtype_id=0 if call['dtype']=='torch.bfloat16' else 1
  require(node==f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[True-cuda:0-0-dtype{dtype_id}-None-{head}-17-11-5-_get_padded_tensor_shape-True]' and
      call==dict(use_key=True,device='cuda:0',seed=0,dtype=call['dtype'],rotary_dim=None,head_size=head,num_heads=17,
          seq_len=11,batch_size=5,tensor_shape_fn='_get_padded_tensor_shape',is_neox_style=True) and
      head in (64,256) and call['dtype'] in ('torch.bfloat16','torch.float32'), 'exact requested original selector/callspec')
  q=[5,11,17,head];itemsize=2 if dtype_id==0 else 4;backing=head+64;inbytes=5*11*17*backing*itemsize;outbytes=5*11*17*head*itemsize
  payload={'input':inbytes,'key':outbytes,'positions':5*11*4,'cache':8192*head*itemsize,'output0':outbytes,'output1':outbytes}
  require(spec['implementation']==R112_LAYERS and spec['provider_code_source']==R112_LAYERS and spec['sites']==[97] and
      SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256 and
      spec['roles']==dict(input=q,key=q,positions=[5,11],cache=[8192,head],output0=q,output1=q) and
      spec['required_assertion_lines']==[108,115] and spec['compute_ops']==PRIOR_COMPUTE_OPS,
      'actual pinned R112 target/source/ACL callsite and both original assertions')
  require(spec.get('passive_padded_layout') is True and spec.get('padded_original_shape')==[5,11,17,head+64] and
      spec.get('expected_query_stride')==[11*17*(head+64),17*(head+64),head+64,1],
      'exact original padded allocation and sliced-query stride')
  require(PARAMS[node]['memory_accounting']==dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
      original_query_backing_shape=[5,11,17,backing],original_query_backing_bytes=inbytes,role_payload_bytes=payload,
      declared_tensor_payload_bytes=sum(payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'),
      'source-visible tensor payload only; allocator peak/workspace remain unknown')
 return True

# Exact two unrun NeoX=False/key=None/partial32 padded BF16 selectors. Their
# existing NeoX=True counterparts are the accepted profile templates. The
# observer's target binding is widened only to these frozen callspec nodes;
# both branches still execute the same original common.py arithmetic and
# original query assertion, with the key return remaining exact None.
KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES=[]
for _head in (64,256):
 _template=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype0-32-{_head}-17-11-5-_get_padded_tensor_shape-True]'
 _node=_template[:-len('-True]')]+'-False]'
 require(_template in SPECS and _node not in SPECS,'accepted NeoX=True key=None padded profile and new exact NeoX=False selector')
 _spec=_routine_copy.deepcopy(SPECS[_template]);_spec.update(
     semantic=f'keynone_neoxfalse_partial32_head{_head}_seq11_dtype0_padded',
     callspec=dict(_spec['callspec'],is_neox_style=False),provider_code_source=R112_LAYERS)
 SPECS[_node]=_spec
 _q=[5,11,17,_head];_itemsize=2;_backing=_head+64
 _inbytes=5*11*17*_backing*_itemsize;_outbytes=5*11*17*_head*_itemsize
 _payload={'input':_inbytes,'positions':5*11*4,'cache':8192*32*_itemsize,'output0':_outbytes}
 PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_spec['roles'],dtype='torch.bfloat16',
     role_dtypes=_spec['role_dtypes'],none_input_args={'key':None},none_output_indices=[1],
     evaluation_boundary='after_original_query_assert_close_before_original_if_use_key_branch',
     memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
         original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_inbytes,
         role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),
         allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
 KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES.append(_node)
KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES=tuple(KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES)
assert len(KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES)==2 and len(set(KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES))==2
FALSE_KEY_ROPE_NODES=(*FALSE_KEY_ROPE_NODES,*KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES)
NODES=(*NODES,*KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES))

def validate_keynone_neoxfalse_partial32_padded_scope(nodes):
 require(type(nodes) in (list,tuple) and tuple(nodes)==KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES and len(set(nodes))==2,
     'exact two ordered key=None NeoX=False partial32 padded BF16 selectors')
 tree=ast.parse(ROPE_TEST.read_bytes());axes={t.id:x.value for x in tree.body if isinstance(x,ast.Assign) for t in x.targets if isinstance(t,ast.Name)}
 require(ast.literal_eval(axes['HEAD_SIZES'])==[64,80,120,256] and ast.literal_eval(axes['ROTARY_DIMS'])==[None,32] and
     ast.literal_eval(axes['SEQ_LENS'])==[11,8192] and ast.literal_eval(axes['NUM_HEADS'])==[17] and
     ast.literal_eval(axes['BATCH_SIZES'])==[5] and ast.literal_eval(axes['USE_KEY'])==[True,False] and
     ast.literal_eval(axes['IS_NEOX_STYLE'])==[True,False], 'exact original official parameter axes')
 for node in nodes:
  spec=SPECS[node];call=spec['callspec'];head=call['head_size'];q=[5,11,17,head];backing=head+64;inbytes=5*11*17*backing*2;outbytes=5*11*17*head*2
  require(node==f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype0-32-{head}-17-11-5-_get_padded_tensor_shape-False]' and
      call==dict(use_key=False,device='cuda:0',seed=0,dtype='torch.bfloat16',rotary_dim=32,head_size=head,num_heads=17,
          seq_len=11,batch_size=5,tensor_shape_fn='_get_padded_tensor_shape',is_neox_style=False) and head in (64,256),
      'exact new official callspec, no broad no-key boolean scope')
  require(spec['implementation']==ROPE_COMMON and spec['provider_code_source']==R112_LAYERS and spec['sites']==[175] and
      spec['compute_ops']==('fused_op',) and spec['roles']==dict(input=q,positions=[5,11],cache=[8192,32],output0=q) and
      SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256 and
      spec['required_assertion_lines']==[108] and spec['original_reference_target'] is True and spec.get('none_input_args')=={'key':'key'} and
      spec.get('none_outputs')==(1,), 'same original no-key query-only path, source-bound helper, and assertion')
  require(call['is_neox_style'] is False and spec['callspec']['is_neox_style'] is call['is_neox_style'] and
      spec.get('passive_padded_layout') is True and spec.get('padded_original_shape')==[5,11,17,head+64] and
      spec.get('expected_query_stride')==[11*17*(head+64),17*(head+64),head+64,1],
      'frozen NeoX=False branch plus exact padded view geometry')
  payload={'input':inbytes,'positions':5*11*4,'cache':8192*32*2,'output0':outbytes}
  require(PARAMS[node]['memory_accounting']==dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
      original_query_backing_shape=[5,11,17,backing],original_query_backing_bytes=inbytes,role_payload_bytes=payload,
      declared_tensor_payload_bytes=sum(payload.values()),allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'),
      'query-only source payload accounting; allocator peak/workspace unknown')
 return True

# Two exact, previously unrun original short head-size boundaries. These are
# a finite continuity proof cohort, not a substitute for new-function coverage.
CONTINUITY_KEYNONE_NODES=[]
for _head in (80,120):
 _template=KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES[0]
 _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype0-32-{_head}-17-11-5-_get_padded_tensor_shape-False]'
 require(_node not in SPECS, 'new exact continuity selector')
 _spec=_routine_copy.deepcopy(SPECS[_template]);_q=[5,11,17,_head];_backing=_head+64
 _spec.update(semantic=f'continuity_keynone_partial32_head{_head}',
     callspec=dict(_spec['callspec'],head_size=_head),
     roles=dict(input=_q,positions=[5,11],cache=[8192,32],output0=_q),
     padded_original_shape=[5,11,17,_backing],
     expected_query_stride=[11*17*_backing,17*_backing,_backing,1])
 SPECS[_node]=_spec
 _params=_routine_copy.deepcopy(PARAMS[_template]);_inbytes=5*11*17*_backing*2;_outbytes=5*11*17*_head*2
 _payload=dict(input=_inbytes,positions=5*11*4,cache=8192*32*2,output0=_outbytes)
 _params.update(semantic=_spec['semantic'],tensor_shapes=_spec['roles'],
     memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
         original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_inbytes,
         role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),
         allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
 PARAMS[_node]=_params;CONTINUITY_KEYNONE_NODES.append(_node)
CONTINUITY_KEYNONE_NODES=tuple(CONTINUITY_KEYNONE_NODES)
FALSE_KEY_ROPE_NODES=(*FALSE_KEY_ROPE_NODES,*CONTINUITY_KEYNONE_NODES)
NODES=(*NODES,*CONTINUITY_KEYNONE_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*CONTINUITY_KEYNONE_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*CONTINUITY_KEYNONE_NODES))

def validate_continuity_keynone_scope(nodes):
 require(tuple(nodes)==CONTINUITY_KEYNONE_NODES, 'only the two exact continuity selectors')
 tree=ast.parse(ROPE_TEST.read_bytes())
 axes={t.id:x.value for x in tree.body if isinstance(x,ast.Assign) for t in x.targets if isinstance(t,ast.Name)}
 require(ast.literal_eval(axes['HEAD_SIZES'])==[64,80,120,256], 'original official heads')
 for head,node in zip((80,120),nodes):
  spec=SPECS[node];q=[5,11,17,head]
  require(spec['callspec']==dict(use_key=False,device='cuda:0',seed=0,dtype='torch.bfloat16',rotary_dim=32,head_size=head,num_heads=17,seq_len=11,batch_size=5,tensor_shape_fn='_get_padded_tensor_shape',is_neox_style=False), 'exact original callspec')
  require(spec['roles']==dict(input=q,positions=[5,11],cache=[8192,32],output0=q) and spec['required_assertion_lines']==[108] and spec['none_outputs']==(1,), 'unaltered official no-key assertions')
  require(keynone_target_rotary_dim(node)==32 and spec['compute_ops']==('fused_op',) and spec['sites']==[175] and spec['implementation']==ROPE_COMMON and spec['provider_code_source']==R112_LAYERS, 'exact source-bound compute')
 return True

# One exact official FP32 head80 boundary, paired with the BF16 shape above.
CONTINUITY_FP32_KEYNONE_NODES=(CONTINUITY_KEYNONE_NODES[0].replace('-dtype0-','-dtype1-'),)
_node=CONTINUITY_FP32_KEYNONE_NODES[0];_template=CONTINUITY_KEYNONE_NODES[0]
_spec=_routine_copy.deepcopy(SPECS[_template])
_spec.update(semantic='continuity_keynone_partial32_head80_fp32',
    callspec=dict(_spec['callspec'],dtype='torch.float32'),
    dtype_params={'dtype':'torch.float32'},
    role_dtypes={k:('torch.int32' if k=='positions' else 'torch.float32') for k in _spec['roles']})
SPECS[_node]=_spec
_params=_routine_copy.deepcopy(PARAMS[_template]);_params.update(semantic=_spec['semantic'],dtype='torch.float32',role_dtypes=_spec['role_dtypes'])
_account=_params['memory_accounting']
_account['original_query_backing_bytes']*=2
_account['role_payload_bytes']={k:(v if k=='positions' else v*2) for k,v in _account['role_payload_bytes'].items()}
_account['declared_tensor_payload_bytes']=sum(_account['role_payload_bytes'].values())
PARAMS[_node]=_params
FALSE_KEY_ROPE_NODES=(*FALSE_KEY_ROPE_NODES,*CONTINUITY_FP32_KEYNONE_NODES)
NODES=(*NODES,*CONTINUITY_FP32_KEYNONE_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*CONTINUITY_FP32_KEYNONE_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*CONTINUITY_FP32_KEYNONE_NODES))

# Exact unrun original short key=None/NeoX=False boundary selectors. The
# full-head grid covers all four official heads, both dtypes and the original
# batch/padded shape functions. Three additional FP32 partial32 padded nodes
# complete that small dtype boundary. These remain the original query-only
# common.py path and carry no synthesized key tensor or extra computation.
LUNA_SHORT_KEYNONE_NODES=[]
_luna_template=KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES[0]
for _dtype_id,_dtype in ((0,'torch.bfloat16'),(1,'torch.float32')):
 for _head in (64,80,120,256):
  for _shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape'):
   _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype{_dtype_id}-None-{_head}-17-11-5-{_shape}-False]'
   require(_node not in SPECS,'exact new original short full-head selector')
   _q=[5,11,17,_head];_backing=_head+(64 if _shape=='_get_padded_tensor_shape' else 0)
   _spec=_routine_copy.deepcopy(SPECS[_luna_template])
   _spec.update(semantic=f'luna_keynone_fullhead{_head}_seq11_dtype{_dtype_id}_{_shape}',
       callspec=dict(_spec['callspec'],dtype=_dtype,rotary_dim=None,head_size=_head,
           tensor_shape_fn=_shape,is_neox_style=False),
       dtype_params={'dtype':_dtype},
       role_dtypes={k:('torch.int32' if k=='positions' else _dtype) for k in ('input','positions','cache','output0')},
       callable_params={'tensor_shape_fn':_shape},
       roles=dict(input=_q,positions=[5,11],cache=[8192,_head],output0=_q))
   if _shape=='_get_padded_tensor_shape':
    _spec.update(passive_padded_layout=True,padded_original_shape=[5,11,17,_backing],
        expected_query_stride=[11*17*_backing,17*_backing,_backing,1])
   else:
    _spec.pop('passive_padded_layout',None);_spec.pop('padded_original_shape',None);_spec.pop('expected_query_stride',None)
   SPECS[_node]=_spec
   _width=2 if _dtype_id==0 else 4
   _ib=5*11*17*_backing*_width;_ob=5*11*17*_head*_width
   _payload={'input':_ib,'positions':5*11*4,'cache':8192*_head*_width,'output0':_ob}
   PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_spec['roles'],
       dtype=_dtype,role_dtypes=_spec['role_dtypes'],none_input_args={'key':None},none_output_indices=[1],
       evaluation_boundary='after_original_query_assert_close_before_original_if_use_key_branch',
       memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
           original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_ib,
           role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),
           allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
   LUNA_SHORT_KEYNONE_NODES.append(_node)
LUNA_SHORT_KEYNONE_NODES=tuple(LUNA_SHORT_KEYNONE_NODES)

# Three exact, original FP32/partial32/padded/query-only heads. No additional
# head sizes or sequence lengths are inferred from these selectors.
LUNA_SHORT_PARTIAL32_FP32_NODES=[]
for _head in (64,120,256):
 _node=f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype1-32-{_head}-17-11-5-_get_padded_tensor_shape-False]'
 require(_node not in SPECS,'exact unrun original FP32 partial32 padded selector')
 _template=KEYNONE_NEOX_FALSE_PARTIAL32_PADDED_NODES[0]
 _q=[5,11,17,_head];_backing=_head+64
 _spec=_routine_copy.deepcopy(SPECS[_template])
 _spec.update(semantic=f'luna_keynone_partial32_head{_head}_seq11_fp32_padded',
     callspec=dict(_spec['callspec'],dtype='torch.float32',head_size=_head),
     dtype_params={'dtype':'torch.float32'},
     role_dtypes={k:('torch.int32' if k=='positions' else 'torch.float32') for k in ('input','positions','cache','output0')},
     roles=dict(input=_q,positions=[5,11],cache=[8192,32],output0=_q),
     padded_original_shape=[5,11,17,_backing],
     expected_query_stride=[11*17*_backing,17*_backing,_backing,1],passive_padded_layout=True)
 SPECS[_node]=_spec;_ib=5*11*17*_backing*4;_ob=5*11*17*_head*4
 _payload={'input':_ib,'positions':5*11*4,'cache':8192*32*4,'output0':_ob}
 PARAMS[_node]=dict(semantic=_spec['semantic'],device_context='cuda:0',tensor_shapes=_spec['roles'],
     dtype='torch.float32',role_dtypes=_spec['role_dtypes'],none_input_args={'key':None},none_output_indices=[1],
     evaluation_boundary='after_original_query_assert_close_before_original_if_use_key_branch',
     memory_accounting=dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
         original_query_backing_shape=[5,11,17,_backing],original_query_backing_bytes=_ib,
         role_payload_bytes=_payload,declared_tensor_payload_bytes=sum(_payload.values()),
         allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'))
 LUNA_SHORT_PARTIAL32_FP32_NODES.append(_node)
LUNA_SHORT_PARTIAL32_FP32_NODES=tuple(LUNA_SHORT_PARTIAL32_FP32_NODES)
LUNA_SHORT_NODES=(*LUNA_SHORT_KEYNONE_NODES,*LUNA_SHORT_PARTIAL32_FP32_NODES)
assert len(LUNA_SHORT_KEYNONE_NODES)==16 and len(LUNA_SHORT_PARTIAL32_FP32_NODES)==3
assert len(LUNA_SHORT_NODES)==19 and len(set(LUNA_SHORT_NODES))==19
FALSE_KEY_ROPE_NODES=(*FALSE_KEY_ROPE_NODES,*LUNA_SHORT_NODES)
NODES=(*NODES,*LUNA_SHORT_NODES)
GENERIC_LAYOUT_ROPE_NODES=(*GENERIC_LAYOUT_ROPE_NODES,*LUNA_SHORT_NODES)
TARGET_VISIBLE_MATH_NODES=frozenset((*TARGET_VISIBLE_MATH_NODES,*LUNA_SHORT_NODES))

def validate_luna_short_scope(nodes):
 require(type(nodes) in (tuple,list) and tuple(nodes)==LUNA_SHORT_NODES,
     'exact ordered 16 full-head plus 3 FP32 partial32 original short selectors')
 tree=ast.parse(ROPE_TEST.read_bytes())
 axes={t.id:x.value for x in tree.body if isinstance(x,ast.Assign) for t in x.targets if isinstance(t,ast.Name)}
 require(ast.literal_eval(axes['HEAD_SIZES'])==[64,80,120,256] and
     ast.literal_eval(axes['ROTARY_DIMS'])==[None,32] and ast.literal_eval(axes['SEQ_LENS'])==[11,8192] and
     ast.literal_eval(axes['NUM_HEADS'])==[17] and ast.literal_eval(axes['BATCH_SIZES'])==[5] and
     ast.literal_eval(axes['USE_KEY'])==[True,False] and ast.literal_eval(axes['IS_NEOX_STYLE'])==[True,False],
     'official pinned parameter axes')
 for node in nodes:
  spec=SPECS[node];call=spec['callspec'];head=call['head_size'];dtype_id=1 if call['dtype']=='torch.float32' else 0
  partial=call['rotary_dim']==32;shape=call['tensor_shape_fn'];q=[5,11,17,head]
  require(call['dtype'] in ('torch.bfloat16','torch.float32') and
      call==dict(use_key=False,device='cuda:0',seed=0,dtype=call['dtype'],rotary_dim=(32 if partial else None),
      head_size=head,num_heads=17,seq_len=11,batch_size=5,tensor_shape_fn=shape,is_neox_style=False) and
      dtype_id in (0,1) and (not partial or (dtype_id==1 and shape=='_get_padded_tensor_shape' and head in (64,120,256))) and
      (partial or head in (64,80,120,256) and shape in ('_get_batch_tensor_shape','_get_padded_tensor_shape')),
      'only original short key=None/NeoX=False parameter combinations')
  width=32 if partial else head;roles=dict(input=q,positions=[5,11],cache=[8192,width],output0=q)
  require(spec['roles']==roles and spec['implementation']==ROPE_COMMON and spec['provider_code_source']==R112_LAYERS and
      spec['sites']==[175] and spec['compute_ops']==('fused_op',) and spec['required_assertion_lines']==[108] and
      spec['none_input_args']=={'key':'key'} and spec['none_outputs']==(1,) and
      SOURCES[str(R112_LAYERS)]==R112_LAYERS_SHA256,'same query-only original common.py and bound R112 provider')
  backing=head+(64 if shape=='_get_padded_tensor_shape' else 0)
  if shape=='_get_padded_tensor_shape':
   require(spec.get('passive_padded_layout') is True and spec['padded_original_shape']==[5,11,17,backing] and
       spec['expected_query_stride']==[11*17*backing,17*backing,backing,1], 'exact sliced padded query strides')
  else:require('passive_padded_layout' not in spec and 'expected_query_stride' not in spec,'contiguous batch selector has no padded-view claim')
  itemsize=2 if call['dtype']=='torch.bfloat16' else 4;inbytes=5*11*17*backing*itemsize;outbytes=5*11*17*head*itemsize
  payload={'input':inbytes,'positions':5*11*4,'cache':8192*width*itemsize,'output0':outbytes}
  require(PARAMS[node]['none_input_args']=={'key':None} and PARAMS[node]['none_output_indices']==[1] and
      PARAMS[node]['memory_accounting']==dict(contract='SOURCE_VISIBLE_TENSOR_PAYLOAD_SUM_NOT_ALLOCATOR_PEAK',
          original_query_backing_shape=[5,11,17,backing],original_query_backing_bytes=inbytes,
          role_payload_bytes=payload,declared_tensor_payload_bytes=sum(payload.values()),
          allocator_peak_bytes='UNKNOWN',workspace_bytes='UNKNOWN'),
      'exact None contracts and source-visible bytes; peak/workspace unknown')
 return True

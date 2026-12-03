"""Genuine CPU Tensor/upstream vocabulary regressions; not ACL acceptance."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import jittor as jt
from jittor.compat.torch import namespace_owner
from jittor_vllm import acl_vocab_load as loader
import vllm.model_executor.layers.vocab_parallel_embedding as vocab

pytestmark = pytest.mark.runtime


def embedding(rows=65, width=8):
    assert namespace_owner(torch) is jt
    return vocab.VocabParallelEmbedding(rows, width, params_dtype=torch.float32, disable_tp=True)


def test_actual_checkpoint_full_vocabulary_and_tied_identity(trace_environment):
    checkpoint = Path(os.environ['JITTOR_TRACE_OPT_MODEL']) / 'pytorch_model.bin'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == '2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9'
    with torch.no_grad():
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        source = weights['model.decoder.embed_tokens.weight']
        assert tuple(source.shape) == (50272, 768)
        expected = source.float().numpy().copy()
        assert hashlib.sha256(expected.tobytes()).hexdigest() == '80dbe48efee029ed6a5fee99caf8ab430da570e351e7586f0d1101599cb22264'
        layer = embedding(50272, 768)
        head = vocab.ParallelLMHead(50272, 768, params_dtype=torch.float32, disable_tp=True)
        head.tie_weights(layer)
        parameter = layer.weight
        assert head.weight is parameter
        assert tuple(parameter.shape) == (50304, 768)
        original_loader = vocab.VocabParallelEmbedding.weight_loader
        loader.verify_original(vocab, original_loader)
        assert loader.eligible(vocab, layer, parameter)
        # The genuine original loader remains the independent CPU oracle.
        layer.weight_loader(parameter, source)
        original = parameter.numpy().copy()
        np.testing.assert_array_equal(original[:50272], expected)
        np.testing.assert_array_equal(original[50272:], 0)
        # Install under the actual Trace gate (GREEDY_ENGINE=0), then build
        # fresh real layers so the Parameter captures the installed callback.
        from jittor.compat.transaction import runtime_hook
        with runtime_hook('vllm.trace.vocab.checkpoint.cpu') as transaction:
            try:
                assert loader.selected()
                assert loader.patch_vocab_weight_loader(vocab)
                layer = embedding(50272, 768)
                head = vocab.ParallelLMHead(50272, 768, params_dtype=torch.float32, disable_tp=True)
                head.tie_weights(layer)
                parameter = layer.weight
                assert parameter.weight_loader.__func__ is vocab.VocabParallelEmbedding.weight_loader
                assert parameter.weight_loader.__func__.__wrapped__ is original_loader
                parameter.fill_(-3)
                parameter.weight_loader(parameter, source)
                actual = parameter.numpy().copy()
            finally:
                transaction.rollback()
        np.testing.assert_array_equal(actual, original)
        np.testing.assert_array_equal(actual[:50272], expected)
        np.testing.assert_array_equal(actual[50272:], np.zeros((32, 768), dtype=np.float32))
        assert head.weight is layer.weight is parameter
        receipt = os.environ.get('JITTOR_VLLM_VOCAB_RECEIPT')
        if receipt:
            Path(receipt).write_text(json.dumps({
                'status': 'PASS_REAL_TRACE_ENV_INSTALLED_PARAMETER_LOADER_FULL_CPU_CHECKPOINT',
                'Trace_environment_gate': True, 'GREEDY_ENGINE': os.environ['JITTOR_VLLM_ACL_GREEDY_ENGINE'],
                'actual_parameter_callback_is_installed_wrapper': True,
                'source_shape': list(source.shape), 'parameter_shape': list(parameter.shape),
                'source_fp32_sha256': hashlib.sha256(expected.tobytes()).hexdigest(),
                'valid_fp32_sha256': hashlib.sha256(actual[:50272].tobytes()).hexdigest(),
                'valid_nonzero': int(np.count_nonzero(actual[:50272])),
                'padding_rows': 32, 'padding_nonzero': int(np.count_nonzero(actual[50272:])),
                'tied_same_parameter': head.weight is layer.weight is parameter,
                'original_loader_exact_equal': bool(np.array_equal(actual, original)),
                'actual_framework': '242b11e8b4f5e4ad56ccf9387ca50534044b72d4',
                'target_framework': '3b97c9c653a21d3382e9a88d6749883bd74cb792',
                'Core': jt.core.__file__, 'NPU_calls': 0, 'Core_builds': 0,
                'scope': 'Genuine CPU checkpoint and original vLLM objects; not ACL acceptance'
            }, indent=2) + '\n')
        assert jt.core.backend_fallback_count() == 0


def test_nonmatching_layouts_keep_original_loader():
    layer = embedding()
    parameter = layer.weight
    assert loader.eligible(vocab, layer, parameter)
    for name, value in [('packed_dim', 0), ('output_dim', None)]:
        old = getattr(parameter, name, None)
        setattr(parameter, name, value)
        assert not loader.eligible(vocab, layer, parameter)
        if old is None:
            delattr(parameter, name)
        else:
            setattr(parameter, name, old)
    layer.tp_size = 2
    assert not loader.eligible(vocab, layer, parameter)
    layer.tp_size = 1
    class OtherQuantization(vocab.UnquantizedEmbeddingMethod):
        pass
    layer.quant_method = OtherQuantization()
    assert not loader.eligible(vocab, layer, parameter)


def test_nonmatching_source_and_callable_are_rejected(tmp_path, monkeypatch):
    original = vocab.VocabParallelEmbedding.weight_loader
    loader.verify_original(vocab, original)
    with pytest.raises(RuntimeError, match='callable changed'):
        loader.verify_original(vocab, lambda self, param, loaded_weight: None)
    path = tmp_path / 'vocab.py'
    path.write_text('raise AssertionError("unreviewed source")\n')
    monkeypatch.setattr(vocab, '__file__', str(path))
    with pytest.raises(RuntimeError, match='source changed'):
        loader.verify_original(vocab, original)


@pytest.fixture
def trace_environment(monkeypatch):
    # Exact Trace profile metadata, using the real environment gate. No SDK,
    # device query, module substitute or Tensor method patch is involved.
    from jittor_vllm import trace_acl_engine as engine
    values = {'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
              engine.FLAG: '1', 'JITTOR_VLLM_TRACE_REPLAY_COMPONENT': '1',
              'VLLM_USE_V2_MODEL_RUNNER': '1', 'VLLM_ENABLE_V1_MULTIPROCESSING': '0',
              'JT_AUTO_GRAPH_REPLAY': '0', 'JITTOR_VLLM_ACL_PHYSICAL_DEVICES': '4',
              'ASCEND_RT_VISIBLE_DEVICES': '4', 'JT_HCCL_LOCAL_RANK': '0'}
    for name in ('JITTOR_VLLM_TRACE_CPU_ENGINE', 'JITTOR_VLLM_ACL_BASIC_ENGINE',
                 'JITTOR_VLLM_ACL_GREEDY_ENGINE', 'JITTOR_VLLM_ACL_POOLING_ENGINE',
                 'JITTOR_VLLM_ACL_PRIVATE_GENERATOR', 'JITTOR_VLLM_ACL_HTTP'):
        values[name] = '0'
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    for name in ('JT_HCCL_WORLD_SIZE', 'JT_HCCL_RANK', 'JT_NCCL_WORLD_SIZE', 'JT_NCCL_RANK'):
        monkeypatch.delenv(name, raising=False)
    assert engine.require_environment()
    return engine


def test_real_trace_loader_registration_dispatch_and_rollback(trace_environment):
    from jittor.compat.transaction import runtime_hook
    original = vocab.VocabParallelEmbedding.weight_loader
    # The real Trace environment requires GREEDY_ENGINE=0. Actual tensors
    # remain CPU; this validates host selection/installation, not ACL compute.
    assert os.environ['JITTOR_VLLM_ACL_GREEDY_ENGINE'] == '0'
    assert loader.selected()
    with runtime_hook('vllm.vocab.cpu.regression') as transaction:
        try:
            assert loader.patch_vocab_weight_loader(vocab)
            assert not loader.patch_vocab_weight_loader(vocab)
            with torch.no_grad():
                layer = embedding()
                source = torch.arange(65 * 8, dtype=torch.float32).reshape(65, 8) + 1
                layer.weight_loader(layer.weight, source)
                np.testing.assert_array_equal(layer.weight.numpy()[:65], source.numpy())
                np.testing.assert_array_equal(layer.weight.numpy()[65:], 0)
                # No output_dim is the original replicated-parameter branch.
                del layer.weight.output_dim
                full = torch.ones_like(layer.weight) * 9
                layer.weight_loader(layer.weight, full)
                np.testing.assert_array_equal(layer.weight.numpy(), full.numpy())
        finally:
            transaction.rollback()
    assert vocab.VocabParallelEmbedding.weight_loader is original
    assert not getattr(vocab.VocabParallelEmbedding, loader._MARKER, False)

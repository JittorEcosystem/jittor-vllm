"""Host contracts for the opt-in single-device decoder."""
from hashlib import sha256
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest
from jittor.compat import transaction
from jittor_vllm import qwen35


def _config():
    text = NS(model_type="qwen3_5_text", hidden_size=2560, intermediate_size=9216,
              num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
              head_dim=256, linear_num_key_heads=16, linear_num_value_heads=32,
              linear_key_head_dim=128, linear_value_head_dim=128,
              linear_conv_kernel_dim=4, vocab_size=248320, rms_norm_eps=1e-6,
              hidden_act="silu")
    return NS(model_config=NS(hf_text_config=text, dtype="torch.bfloat16",
                              multimodal_config=NS(language_model_only=True),
                              enforce_eager=True),
              parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
              cache_config=NS(enable_prefix_caching=False),
              attention_config=NS(backend=NS(name="TRITON_ATTN")), use_v2_model_runner=True,
              lora_config=None, quant_config=None, speculative_config=None)


@pytest.mark.parametrize("attribute,value", [
    ("model_config.hf_text_config.model_type", "qwen3_5_moe_text"),
    ("model_config.hf_text_config.linear_key_head_dim", 64),
    ("model_config.hf_text_config.intermediate_size", 8192),
    ("model_config.hf_text_config.rms_norm_eps", 1e-5),
    ("model_config.multimodal_config.language_model_only", False),
    ("model_config.dtype", "torch.float16"),
    ("parallel_config.tensor_parallel_size", 2),
    ("parallel_config.pipeline_parallel_size", 2),
    ("parallel_config.data_parallel_size", 2),
    ("cache_config.enable_prefix_caching", True),
    ("attention_config.backend.name", "FLASH_ATTN"),
    ("use_v2_model_runner", False), ("model_config.enforce_eager", False),
    ("quant_config", object()), ("lora_config", object()), ("speculative_config", object()),
])
def test_rejects_other_layouts_and_workflows(attribute, value):
    config = _config()
    assert qwen35._eligible(config)
    owner = config
    *path, key = attribute.split(".")
    for name in path:
        owner = getattr(owner, name)
    setattr(owner, key, value)
    assert not qwen35._eligible(config)


def test_source_and_version_before_dispatch(tmp_path, monkeypatch):
    expected = sha256(b"reviewed").hexdigest()
    monkeypatch.setattr(qwen35, "_SOURCES", {"source.py": expected})
    with pytest.raises(RuntimeError, match="0.29.0"):
        qwen35._check_sources(tmp_path, "0.29.1")
    (tmp_path / "source.py").write_bytes(b"different")
    with pytest.raises(RuntimeError, match="source changed"):
        qwen35._check_sources(tmp_path, "0.29.0")
    (tmp_path / "source.py").write_bytes(b"reviewed")
    qwen35._check_sources(tmp_path, "0.29.0")


def test_runner_scopes_and_restores_async_fetch(monkeypatch):
    class Runner:
        def sample_tokens(self):
            return qwen35.active()

        def execute_model(self):
            assert qwen35.active()
            raise ValueError("interrupted")

    module = NS(GPUModelRunner=Runner)
    monkeypatch.delenv("JITTOR_VLLM_QWEN35_MODE", raising=False)
    assert not qwen35.install_runner(module)
    assert not qwen35.install(NS())
    monkeypatch.setenv("JITTOR_VLLM_QWEN35_MODE", "graph")
    runner = Runner()
    original = Runner.sample_tokens
    with transaction.runtime_hook("hybrid-" + uuid4().hex) as hook:
        assert qwen35.install_runner(module)
        assert not qwen35.install_runner(module)
        assert not runner.sample_tokens()
        runner.model = NS(_jittor_qwen35_mode="graph")
        assert runner.sample_tokens()
        with pytest.raises(ValueError, match="interrupted"):
            runner.execute_model()
        assert not qwen35.active()
    hook.rollback()
    assert Runner.sample_tokens is original


def test_async_readback_owns_both_arrays(monkeypatch):
    import numpy as np
    import jittor as jt
    from jittor_vllm import async_output, buffers

    calls = []
    queued = []
    monkeypatch.setattr(jt, "fetch", lambda *args: queued.append(args), raising=False)
    monkeypatch.setattr(jt, "sync_all", lambda sync: calls.append(sync), raising=False)
    monkeypatch.setattr(buffers, "_native_cuda_active", lambda framework: True)
    monkeypatch.setattr(qwen35, "active", lambda: True)
    monkeypatch.setenv("JITTOR_VLLM_UVA_COPY_SYNC", "1")
    source = NS(sampled_token_ids=object(), logprobs_tensors=None, num_nans=None,
                sampling_mask_tensors=None)
    runner = NS(prompt_logprobs_dict={})
    result = NS()
    assert async_output._queue_simple_output(result, runner, source, 2, False, None)
    assert len(queued) == 1 and queued[0][:2] == (source.sampled_token_ids, 2)
    assert calls == [False]
    assert not result.copy_event.query()
    tokens, counts = np.array([[4], [8]]), np.array([1, 1])
    queued[0][-1](tokens, counts)
    tokens.fill(-1)
    counts.fill(-1)
    assert result.sampled_token_ids.tolist() == [[4], [8]]
    assert result.num_sampled_tokens_np.tolist() == [1, 1]
    assert result.copy_event.query()
    source.logprobs_tensors = object()
    assert not async_output._queue_simple_output(NS(), runner, source, 2, False, None)
    assert len(queued) == 1


def test_rotary_cache_uses_placement_of_upstream_arange(monkeypatch):
    from jittor_vllm import layers
    import jittor as jt
    from contextlib import nullcontext

    class Rotary:
        dtype = "torch.bfloat16"
        rotary_dim = 64

        def forward_native(self, *args):
            return args

        def _compute_inv_freq(self, base):
            return ("metadata", base)

    torch = NS(arange=lambda *args, **kwargs: NS(is_cuda=False), float="fp32")
    monkeypatch.setattr(layers, "HAS_KERNEL_FRONTEND", True)
    monkeypatch.setattr(layers, "_native_cuda_active", lambda framework: True)
    monkeypatch.setattr(jt, "no_grad", nullcontext, raising=False)
    module = NS(RotaryEmbedding=Rotary, torch=torch)
    with transaction.runtime_hook("rope-placement-" + uuid4().hex) as hook:
        assert layers.patch_rotary_embedding(module)
        assert Rotary()._compute_inv_freq(10000) == ("metadata", 10000)
    hook.rollback()


def _tool(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "tools" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_prompts_have_fixed_length_and_refresh():
    benchmark = _tool("benchmark_qwen35")
    tokenizer = NS(encode=lambda text, **kwargs: [ord(c) for c in text[::4]])
    batches = [benchmark.prompts(tokenizer, questions) for questions in benchmark.QUESTIONS]
    assert all(len(batch) == 4 and all(len(row["prompt_token_ids"]) == 128 for row in batch)
               for batch in batches)
    assert all(a != b for i, a in enumerate(batches) for b in batches[i + 1:])


def test_comparison_requires_same_cuda_workload_and_full_histories(tmp_path):
    import json
    from copy import deepcopy

    compare = _tool("compare_qwen35").compare
    left, right = tmp_path / "native", tmp_path / "jittor"
    left.mkdir()
    right.mkdir()
    row = dict(inputs=[dict(prompt_token_ids=[1])], token_ids=[[1, 2]],
               request_metrics=[dict(request_id="0", finish="length", stop=None)])
    runs = dict(backend="native", worker=dict(gpu_uuid="gpu", runner="runner", model="model",
                 parameters=330, native_binary="torch.so"), mode="graph", vllm="0.29.0",
                versions=dict(transformers="version", triton="version"),
                revision="model", shards={}, tool_sha256="test", workload="chat", warmup=1,
                config=dict(max_num_seqs=1, dtype="bfloat16"), sampling=dict(max_tokens=2),
                audit=False, records=[dict(row, index=i, seconds=s)
                                      for i, s in enumerate((100, 3, 2, 4), -1)])
    (left / "result.json").write_text(json.dumps(runs))
    candidate = deepcopy(runs)
    candidate.update(backend="jittor")
    candidate["worker"].pop("native_binary")
    candidate["worker"].update(core="jittor", fallback=0)
    for record in candidate["records"]:
        record["seconds"] /= 2

    def evaluate(updated):
        (right / "result.json").write_text(json.dumps(updated))
        return compare(left, right)

    result = evaluate(candidate)
    assert result["exact_tokens"] == 6 and result["speedup"] == 2
    assert result["output_tokens_per_second"]["native"] == 2 / 3
    for key, value in (("gpu_uuid", "different"), ("fallback", 1)):
        with pytest.raises(ValueError):
            evaluate(dict(candidate, worker=dict(candidate["worker"], **{key: value})))
    with pytest.raises(ValueError, match="incompatible engine settings"):
        evaluate(dict(candidate, config=dict(candidate["config"], dtype="float16")))
    with pytest.raises(ValueError, match="audit"):
        evaluate(dict(candidate, audit=True))
    candidate["records"][-1]["token_ids"] = [[1, 3]]
    with pytest.raises(ValueError, match="token mismatch"):
        evaluate(candidate)
    diagnostic = compare(left, right, throughput_only=True)
    assert diagnostic["comparison_scope"] == "throughput_only"
    assert diagnostic["exact_sequences"] == 2 and diagnostic["total_sequences"] == 3
    assert "exact_tokens" not in diagnostic
    for folder, record in ((left, runs), (right, candidate)):
        (folder / "result.json").write_text(json.dumps(dict(record, audit=True)))
    with pytest.raises(ValueError, match="audit requires strict"):
        compare(left, right, throughput_only=True)


def test_audit_aligns_live_request_order_and_rejects_altered_scores(tmp_path):
    import json
    import numpy as np

    compare = _tool("compare_qwen35")
    log = tmp_path / "logits"
    log.mkdir()
    # Runner row zero is the second request. External ordinals survive the
    # independent random suffixes added by each vLLM engine.
    values = np.zeros((2, 248320), dtype=np.float32)
    values[0, 3], values[1, 8] = 5, 7
    meta = dict(shape=values.shape, argmax=[3, 8], requests=["4-0a0b0c0d", "3-01010101"],
                lengths=[4, 2], sha256=sha256(values.tobytes()).hexdigest())
    run = dict(config=dict(max_num_seqs=2), sampling=dict(max_tokens=[1, 1]))
    record = dict(request_metrics=[dict(request_id="3"), dict(request_id="4")],
                  inputs=[dict(prompt_token_ids=[0, 1]), dict(prompt_token_ids=[2, 3, 4, 5])],
                  token_ids=[[8], [3]])
    np.save(log / "00000.npy", values, allow_pickle=False)
    identity = log / "00000.json"
    identity.write_text(json.dumps(meta))
    actual = compare._logits(tmp_path, run, record, 0)
    assert actual.argmax(axis=1).tolist() == [8, 3]
    identity.write_text(json.dumps(dict(meta, lengths=[2, 4])))
    with pytest.raises(ValueError, match="history length"):
        compare._logits(tmp_path, run, record, 0)
    identity.write_text(json.dumps(meta))
    values[0, 14] = 1
    np.save(log / "00000.npy", values, allow_pickle=False)
    with pytest.raises(ValueError, match="logit hash"):
        compare._logits(tmp_path, run, record, 0)


def test_decoder_rebinds_all_request_inputs_and_limits_capture_cache(monkeypatch):
    """Exercise only scheduling and ownership. No kernel or model is asserted here."""
    from collections import OrderedDict
    import importlib.util
    from pathlib import Path
    import sys

    class Delta:
        name = "delta"

    class Full:
        name = "full"

    # Load the scheduler in isolation, without importing vLLM or Triton.
    with monkeypatch.context() as scope:
        scope.setitem(sys.modules, "torch", NS())
        scope.setitem(sys.modules, "jittor.kernels", NS(cublas_linear=None))
        scope.setitem(sys.modules, "jittor_vllm.qwen35_attention", NS(GatedAttention=Full))
        scope.setitem(sys.modules, "jittor_vllm.qwen35_gdn", NS(DeltaNet=Delta))
        scope.setitem(sys.modules, "jittor_vllm.qwen35_norm", NS(fused_norm=None))
        spec = importlib.util.spec_from_file_location(
            "jittor_vllm._test_qwen35_step", Path(qwen35.__file__).with_name("qwen35_step.py"))
        step = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(step)

    created = []

    class Replay:
        def __init__(self, fn):
            self.invalidated = False
            created.append(self)

        def __call__(self, *args):
            assert not self.invalidated
            return args

        def invalidate(self):
            self.invalidated = True

    def tensor(*shape):
        value = NS(shape=shape, ndim=len(shape), numel=lambda: shape[0])
        value.contiguous = lambda: value
        return value

    def batch(size):
        delta = NS(num_actual_tokens=size, num_prefills=0, num_decodes=size,
                   num_spec_decodes=0, spec_sequence_masks=None,
                   non_spec_state_indices_tensor=tensor(size))
        full = NS(num_actual_tokens=size, seq_lens=tensor(size), max_query_len=1,
                  causal=True, use_cascade=False, num_par_softmax_segments=16,
                  mm_prefix_range_tensor=None, rswa_window=None, query_start_loc=tensor(size + 1),
                  block_table=tensor(size, 3), slot_mapping=tensor(size))
        return tensor(size), tensor(3, size), dict(delta=delta, full=full)

    step.jt = NS(capture_step=Replay)
    decoder = step.Decoder.__new__(step.Decoder)
    decoder.blocks = [(None, None, op, None, None) for op in (Delta(), Full())]
    decoder.plans = OrderedDict()
    decoder.tiles = {}
    decoder.capture = True
    decoder.counts = dict(prefill=0, decode=0, upstream=0)
    decoder.model = lambda **kwargs: "ordinary"

    for _ in range(2):
        ids, positions, metadata = batch(4)
        bound = decoder(ids, positions, metadata)
        full = metadata["full"]
        expected = (ids, positions, metadata["delta"].non_spec_state_indices_tensor,
                    full.query_start_loc, full.seq_lens, full.block_table, full.slot_mapping)
        assert len(bound) == len(expected) and all(a is b for a, b in zip(bound, expected))
    assert len(created) == 1
    for key, value in (("use_cascade", True), ("max_query_len", 2), ("causal", False),
                       ("num_actual_tokens", 1), ("num_par_softmax_segments", 8)):
        ids, positions, metadata = batch(4)
        setattr(metadata["full"], key, value)
        assert decoder(ids, positions, metadata) == "ordinary"
    ids, positions, metadata = batch(4)
    metadata["delta"].num_spec_decodes = 1
    assert decoder(ids, positions, metadata) == "ordinary"
    assert decoder(*batch(9)) == "ordinary"
    assert len(created) == 1
    for size in (1, 2, 3, 5, 6, 7):
        decoder(*batch(size))
    assert len(decoder.plans) == 6 and created[0].invalidated
    decoder.close()
    assert not decoder.plans and all(plan.invalidated for plan in created)

    # Different prefill lengths, including a partial final convolution tile.
    # A shorter sequence may also have an earlier chunk in the cache.
    step.torch = NS(int32="int32")

    def ragged(initial=False, available=True):
        ids, positions, metadata = batch(2)
        full = metadata["full"]
        full.num_actual_tokens = 73
        full.max_query_len = full.max_seq_len = 48
        full.slot_mapping = tensor(73)
        delta = metadata["delta"]
        delta.num_actual_tokens = delta.num_prefill_tokens = 73
        delta.num_decodes, delta.num_prefills = 0, 2
        delta.chunk_indices, delta.chunk_offsets = tensor(2, 2), tensor(3)
        delta.prefill_query_start_loc, delta.prefill_state_indices = tensor(3), tensor(2)
        delta.prefill_has_initial_state = NS(shape=(2,), any=lambda: NS(item=lambda: initial))
        table = dict(tot=10, mlist_len=10)
        published = []
        for key in ("mlist", "offsetlist"):
            source, destination = tensor(10), tensor(10)

            def upload(device, dtype, result=destination):
                assert (device, dtype) == ("cuda", "int32")
                return result

            source.to = upload
            table[key] = source
            published.append(destination)
        delta.nums_dict = {8: table} if available else None
        return (tensor(73), tensor(3, 73), metadata), published

    for _ in range(2):
        arguments, published = ragged()
        result = decoder(*arguments)
        assert result[6] is published[0] and result[7] is published[1]
    assert len(decoder.plans) == 1
    for initial, available in [(True, True), (False, False)]:
        arguments, _ = ragged(initial, available)
        assert decoder(*arguments) == "ordinary"
    arguments, _ = ragged()
    arguments[2]["delta"].nums_dict[8]["tot"] = 9
    assert decoder(*arguments) == "ordinary"
    decoder.close()
    assert not decoder.plans and all(plan.invalidated for plan in created)



def test_mixed_and_agent_request_shapes():
    tool = _tool("benchmark_qwen35")

    def chat(messages, **kwargs):
        assert kwargs["enable_thinking"] is False and kwargs["tokenize"]
        return list(messages[0]["content"].encode())

    tok = NS(encode=lambda text, **kwargs: list(text.encode()[::4]), apply_chat_template=chat)
    for name, expected, lengths in (("mixed", [16, 32, 64, 128], [128, 256, 384, 512]),
                                    ("agent", [32, 32], [2048, 2048]),
                                    ("long-answer", [256] * 4, [128] * 4)):
        batches, limits = tool.workload(tok, name)
        assert limits == expected
        assert [len(p["prompt_token_ids"]) for p in batches[0]] == lengths
    batches, limits = tool.workload(tok, "natural")
    assert limits == [64] * 4
    assert [bytes(p["prompt_token_ids"]).decode() for p in batches[0]] == list(tool.NATURAL)
    assert tool.workload(tok, "chat", 2)[1] == [64, 64]


def test_audit_accepts_only_remaining_active_requests(tmp_path):
    import json
    import numpy as np

    compare = _tool("compare_qwen35")
    log = tmp_path / "logits"
    log.mkdir()
    values = np.zeros((1, 248320), dtype=np.float32)
    values[0, 6] = 3
    meta = dict(shape=values.shape, argmax=[6], requests=["7-0a0b0c0d"],
                lengths=[4], sha256=sha256(values.tobytes()).hexdigest())
    run = dict(config=dict(max_num_seqs=2), sampling=dict(max_tokens=[1, 2]))
    record = dict(request_metrics=[dict(request_id="6"), dict(request_id="7")],
                  inputs=[dict(prompt_token_ids=[1]), dict(prompt_token_ids=[1, 2, 3])],
                  token_ids=[[4], [5, 6]])
    np.save(log / "00001.npy", values, allow_pickle=False)
    identity = log / "00001.json"
    identity.write_text(json.dumps(meta))
    assert compare._logits(tmp_path, run, record, 1).argmax(axis=1).tolist() == [6]
    identity.write_text(json.dumps(dict(meta, requests=["6-0a0b0c0d"])))
    with pytest.raises(ValueError, match="request order"):
        compare._logits(tmp_path, run, record, 1)


def test_weight_layout_respects_budget_device_and_opt_out(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_QWEN35_PACKED", raising=False)
    kernels = NS(prepare_bf16_linear=lambda weight, *, vector_lanes=None: None)
    cuda = NS(get_device_capability=lambda: (8, 9), mem_get_info=lambda: (14 << 30, 24 << 30),
              get_device_properties=lambda _: NS(multi_processor_count=128))
    choose = qwen35.choose_projection_layout
    assert choose(kernels, cuda, 512, 4) == ("packed", True)
    assert choose(kernels, cuda, 512, 1) == ("partial", True)
    assert choose(NS(), cuda, 512, 4) == ("dense", False)
    cuda.mem_get_info = lambda: (10 << 30, 24 << 30)
    assert choose(kernels, cuda, 512, 4) == ("packed", True)
    assert choose(kernels, cuda, 4096, 4) == ("dense", False)
    cuda.get_device_capability = lambda: (7, 5)
    assert choose(kernels, cuda, 512, 4) == ("dense", False)
    monkeypatch.setenv("JITTOR_VLLM_QWEN35_PACKED", "0")
    assert choose(kernels, None, 512, 4) == ("dense", False)
    monkeypatch.setenv("JITTOR_VLLM_QWEN35_PACKED", "unexpected")
    with pytest.raises(ValueError, match="PACKED"):
        choose(kernels, cuda, 512, 4)


def test_weight_layout_budget_thresholds_and_legacy_api(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_QWEN35_PACKED", raising=False)
    choose = qwen35.choose_projection_layout
    reserve = (2 << 30) + (512 << 20)
    cuda = NS(get_device_capability=lambda: (8, 9),
              get_device_properties=lambda _: NS(multi_processor_count=128))
    kernels = NS(prepare_bf16_linear=lambda weight, *, vector_lanes=None: None)
    for size, expected in [(5061298175, "dense"), (5061298176, "partial"),
                           (6833473535, "partial"), (6833473536, "packed")]:
        cuda.mem_get_info = lambda: (reserve + size, 24 << 30)
        assert choose(kernels, cuda, 512, 4) == (expected, expected != "dense")
    cuda.get_device_properties = lambda _: NS(multi_processor_count=60)
    assert choose(kernels, cuda, 512, 4) == ("packed", False)
    assert choose(kernels, cuda, 512, 1) == ("dense", False)
    cuda.get_device_properties = lambda _: NS(multi_processor_count=128)
    legacy = NS(prepare_bf16_linear=lambda weight: None)
    assert choose(legacy, cuda, 512, 4) == ("packed", False)
    assert choose(legacy, cuda, 512, 1) == ("dense", False)
    assert qwen35._VECTOR_LANES[(248320, 2560)] == 16
    assert qwen35._VECTOR_LANES[(18432, 2560)] == 32
    assert (2560, 9216) not in qwen35._VECTOR_LANES
    assert (2560, 4096) not in qwen35._VECTOR_LANES


def test_projection_layout_uses_core_storage_estimate(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_QWEN35_PACKED", raising=False)
    kernels = NS(prepare_bf16_linear=lambda weight, *, vector_lanes=None: None,
                 prepared_bf16_linear_bytes=lambda n, k: (n * k // 1024) * 385 * 4)
    cuda = NS(get_device_capability=lambda: (8, 9),
              get_device_properties=lambda _: NS(multi_processor_count=128))
    for size, expected in [(4683571199, "dense"), (4683571200, "partial"),
                           (6323609599, "partial"), (6323609600, "packed")]:
        cuda.mem_get_info = lambda: (size + (2 << 30) + (512 << 20), 24 << 30)
        assert qwen35.choose_projection_layout(kernels, cuda, 512, 4) == (expected, expected != "dense")

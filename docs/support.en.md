# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Start with executed tests and their scope. Adapter host tests check registration, versions and tooling: run `python tools/run_host_tests.py`; they do not establish CPU inference. Official records below remain bound to their recorded source baseline, not every later installation. Commands, node IDs and baseline commits: [testing](testing.en.md).

| Official test group | Jittor passed / failed / skipped | Native PyTorch passed / failed / skipped | Scope |
|---|---|---|---|
| Parameters and data structures | 71 / 0 / 0 | 71 / 0 / 0 | Host contracts, not model forward |
| Output contracts and comparison count | 14 / 0 / 0 | 14 / 0 / 0 | Mixed CPU structures and RTX 4090 CUDA operations; not every node is a CUDA numerical test |

These are the same selected nodes in two runtimes, not twice as many capabilities. Matching official assertions is not a complete intermediate-tensor comparison. Collected files, skips, xfails and discovery entries are not passes. [Original evidence](../support/results.json) is preserved; no new device execution is claimed here.

## What counts as verified?

Unverified means no matching evidence for the requested feature, version, model/input, dtype, chip and acceptance depth. It can mean never run, only host-tested, insufficient numerical coverage, or evidence that needs revalidation. It does not mean unsupported. A run without errors establishes only L1.

| Depth | Required evidence |
|---|---|
| Host contracts | Tooling, registration and controlled fixtures pass. No model/device acceptance. |
| L1: runnable | The real official API executes the declared workload on the actual device with output/shape/dtype checks. Import or collection alone is insufficient. |
| L2: numerical parity | Independent native PyTorch oracle, same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss and, when differentiable/training is claimed, all relevant input and parameter gradients. |
| L3: training | L2 plus multiple optimizer steps: compare loss, parameter and optimizer-state trajectories. Verify checkpoint save/resume if claimed. A decreasing loss alone is insufficient. |
| L4: performance | Correctness first; realistic shapes and batches, identical configuration, synchronized warmed-up latency/throughput and peak memory against a named baseline. Declare the target threshold; recording a duration alone is not a performance pass. |

Numerical equality means a declared dtype/workload-specific atol and rtol, error statistics, and checks for missing gradients (None versus zero), NaN/Inf patterns and finite values. Bitwise equality is not the default. Discrete outputs, masks and shapes need their own exact assertions. Inference-only or non-differentiable features may mark backward not applicable with a reason; they must not claim backward support. For vLLM, test logits/logprobs and cache/state transitions as relevant; matching generated text alone is insufficient.

Actual device placement and zero silent fallback are required at every level, not an optional final badge. Compare CPU with native CPU, and each accelerator with its own native backend on the same hardware; a parent probe does not prove worker/test-node placement. CUDA, ROCm and Ascend require separate evidence, including explicit multi-GPU topology when claimed.

Before a new claim, specify the target level, exact nodes, input/model dimensions, dtype, tolerances, hardware, version/source identity and limitations. Numerical inference claims normally need L2; training claims need L3; performance claims also need L4. These are acceptance requirements, not newly implemented or executed harnesses.

| Displayed state | Meaning |
|---|---|
| Passed / supported / bounded_pass | Only the recorded assertions and hardware passed. Existing rows are not automatically L2, L3 or whole-model support; consult their evidence and limitations. |
| Partial | Only the explicitly stated subset passed; list the remaining gaps. |
| Unverified | Evidence for the required combination/depth is absent or incomplete. |
| Unsupported | A confirmed missing capability, with a reason/reproducer. |
| Blocked / failed run | Record the prerequisite or failing assertion separately; neither counts as a pass. |
| Not applicable | This check does not apply to the declared feature; explain why. It is not a passed check. |

## Official tests

Rows identify pinned files or explicitly bounded test subsets, not whole-library support. A module row does not mean all its nodes or devices passed. Expand a directory to inspect each target.

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Sampling parameter validation / 采样参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [RequestOutput forward compatibility / 输出对象前向兼容](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Logprob data structures / logprob 数据结构](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Trace replay parameter validation / trace 参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Request input bounds / 请求输入边界](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Scalar type bounds / 标量类型数值范围](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Attention backend registry / 注意力后端注册](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [CUDA comparison count / CUDA 比较计数](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | unverified | supported<br>NVIDIA GeForce RTX 4090 | unverified | unverified |
| [Output conversion and sampling masks / 输出转换与采样掩码](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | unverified | supported<br>NVIDIA GeForce RTX 4090 | unverified | unverified |

<details>
<summary>tests</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/test_access_log_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_access_log_filter.py) | unverified | unverified | unverified | unverified |
| [tests/test_audio_media_size_precheck.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_audio_media_size_precheck.py) | unverified | unverified | unverified | unverified |
| [tests/test_cmake_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_cmake_utils.py) | unverified | unverified | unverified | unverified |
| [tests/test_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_config.py) | unverified | unverified | unverified | unverified |
| [tests/test_connections.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_connections.py) | unverified | unverified | unverified | unverified |
| [tests/test_embedded_commit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_embedded_commit.py) | unverified | unverified | unverified | unverified |
| [tests/test_envs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_envs.py) | unverified | unverified | unverified | unverified |
| [tests/test_force_first_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_force_first_config.py) | unverified | unverified | unverified | unverified |
| [tests/test_fxgraphcache_pickle_patch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_fxgraphcache_pickle_patch.py) | unverified | unverified | unverified | unverified |
| [tests/test_logger.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logger.py) | unverified | unverified | unverified | unverified |
| [tests/test_pooling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_pooling_params.py) | unverified | unverified | unverified | unverified |
| [tests/test_quantization_revision_pin.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_quantization_revision_pin.py) | unverified | unverified | unverified | unverified |
| [tests/test_ray_env.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_ray_env.py) | unverified | unverified | unverified | unverified |
| [tests/test_ray_env_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_ray_env_utils.py) | unverified | unverified | unverified | unverified |
| [tests/test_regression.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_regression.py) | unverified | unverified | unverified | unverified |
| [tests/test_sequence.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sequence.py) | unverified | unverified | unverified | unverified |
| [tests/test_tensorizer_revision_pin.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_tensorizer_revision_pin.py) | unverified | unverified | unverified | unverified |
| [tests/test_triton_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_triton_utils.py) | unverified | unverified | unverified | unverified |
| [tests/test_version.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_version.py) | unverified | unverified | unverified | unverified |
| [tests/test_vllm_port.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_vllm_port.py) | unverified | unverified | unverified | unverified |
| [tests/test_zen_cpu_platform_detection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_zen_cpu_platform_detection.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/basic_correctness</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/basic_correctness/test_basic_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/basic_correctness/test_basic_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/basic_correctness/test_cpu_offload.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/basic_correctness/test_cpu_offload.py) | unverified | unverified | unverified | unverified |
| [tests/basic_correctness/test_mem.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/basic_correctness/test_mem.py) | unverified | unverified | unverified | unverified |
| [tests/basic_correctness/test_prefetch_offload.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/basic_correctness/test_prefetch_offload.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/benchmarks</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/benchmarks/sweep/test_param_sweep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/sweep/test_param_sweep.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_audio_dataset.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_audio_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_bench_startup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_bench_startup.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_bfcl_dataset.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_bfcl_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_custom_dataset_chat_template_kwargs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_custom_dataset_chat_template_kwargs.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_custom_dataset_seed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_custom_dataset_seed.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_custom_image_dataset.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_custom_image_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_latency_cli.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_latency_cli.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_plot_filters.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_plot_filters.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_random_dataset.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_random_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_random_multimodal_dataset_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_random_multimodal_dataset_video.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_rust_bench_cli_parity.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_rust_bench_cli_parity.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_sampling_params.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_serve_cli.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_serve_cli.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_skip_tokenizer_init.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_skip_tokenizer_init.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_throughput_cli.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_throughput_cli.py) | unverified | unverified | unverified | unverified |
| [tests/benchmarks/test_txt_slices_dataset.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/benchmarks/test_txt_slices_dataset.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/compile</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/compile/correctness_e2e/test_async_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/correctness_e2e/test_async_tp.py) | unverified | unverified | unverified | unverified |
| [tests/compile/correctness_e2e/test_sequence_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/correctness_e2e/test_sequence_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_basic_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_basic_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_full_cudagraph.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_full_cudagraph.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_full_graph.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_full_graph.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_multimodal_compile.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_multimodal_compile.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_multiple_graphs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_multiple_graphs.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_simple.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_simple.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fullgraph/test_toy_llama.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fullgraph/test_toy_llama.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fusions_e2e/test_tp1_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fusions_e2e/test_tp1_quant.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fusions_e2e/test_tp2_ar_rms.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fusions_e2e/test_tp2_ar_rms.py) | unverified | unverified | unverified | unverified |
| [tests/compile/fusions_e2e/test_tp2_async_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/fusions_e2e/test_tp2_async_tp.py) | unverified | unverified | unverified | unverified |
| [tests/compile/h100/test_startup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/h100/test_startup.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/distributed/test_async_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/distributed/test_async_tp.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/distributed/test_fusion_all_reduce.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/distributed/test_fusion_all_reduce.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/distributed/test_sequence_parallelism.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/distributed/test_sequence_parallelism.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/ir/test_clone_cleanup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/ir/test_clone_cleanup.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/ir/test_inplace_functionalization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/ir/test_inplace_functionalization.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/ir/test_lowering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/ir/test_lowering.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_double_aiter_rms_quant_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_double_aiter_rms_quant_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_functionalization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_functionalization.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_fuse_act_padding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_fuse_act_padding.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_fuse_mla_dual_rms_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_fuse_mla_dual_rms_norm.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_fusion_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_fusion_attn.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_mla_attn_quant_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_mla_attn_quant_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_mla_rope_kvcache_cat_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_mla_rope_kvcache_cat_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_noop_elimination.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_noop_elimination.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_pass_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_pass_manager.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_qk_norm_rope_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_qk_norm_rope_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_rmsnorm_reshape_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_rmsnorm_reshape_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_rocm_aiter_qk_norm_rope_kvcache_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_rocm_aiter_qk_norm_rope_kvcache_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_rope_kvcache_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_rope_kvcache_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_scatter_split_replace.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_scatter_split_replace.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_silu_mul_quant_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_silu_mul_quant_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_split_coalescing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_split_coalescing.py) | unverified | unverified | unverified | unverified |
| [tests/compile/passes/test_vllm_fusion_pattern_matcher_pass.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/passes/test_vllm_fusion_pattern_matcher_pass.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_aot_compile.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_aot_compile.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_codegen.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_codegen.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_compile_ranges.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_compile_ranges.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_config.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_decorator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_decorator.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_deepstack_input_contract.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_deepstack_input_contract.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_dynamic_shapes_compilation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_dynamic_shapes_compilation.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_graph_partition.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_graph_partition.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_inductor_fallback_allow_list_patch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_inductor_fallback_allow_list_patch.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_rotary_embedding_compile.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_rotary_embedding_compile.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_sequence_parallelism_threshold.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_sequence_parallelism_threshold.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_structured_logging.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_structured_logging.py) | unverified | unverified | unverified | unverified |
| [tests/compile/test_wrapper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/compile/test_wrapper.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/config</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/config/test_bailing_mtp_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_bailing_mtp_config.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_config_generation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_config_generation.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_config_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_config_utils.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_model_arch_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_model_arch_config.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_mp_reducer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_mp_reducer.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_multimodal_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_multimodal_config.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_speculative_draft_hf_overrides.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_speculative_draft_hf_overrides.py) | unverified | unverified | unverified | unverified |
| [tests/config/test_speculative_draft_max_position_embeddings.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/config/test_speculative_draft_max_position_embeddings.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/cuda</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/cuda/test_cuda_compatibility_path.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/cuda/test_cuda_compatibility_path.py) | unverified | unverified | unverified | unverified |
| [tests/cuda/test_cuda_context.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/cuda/test_cuda_context.py) | unverified | unverified | unverified | unverified |
| [tests/cuda/test_platform_no_cuda_init.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/cuda/test_platform_no_cuda_init.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/detokenizer</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/detokenizer/test_check_stop_strings.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/detokenizer/test_check_stop_strings.py) | unverified | unverified | unverified | unverified |
| [tests/detokenizer/test_disable_detokenization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/detokenizer/test_disable_detokenization.py) | unverified | unverified | unverified | unverified |
| [tests/detokenizer/test_min_tokens.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/detokenizer/test_min_tokens.py) | unverified | unverified | unverified | unverified |
| [tests/detokenizer/test_stop_reason.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/detokenizer/test_stop_reason.py) | unverified | unverified | unverified | unverified |
| [tests/detokenizer/test_stop_string_while_stop_model_terminates.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/detokenizer/test_stop_string_while_stop_model_terminates.py) | unverified | unverified | unverified | unverified |
| [tests/detokenizer/test_stop_strings.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/detokenizer/test_stop_strings.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/distributed</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/distributed/test_ca_buffer_sharing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_ca_buffer_sharing.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_comm_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_comm_ops.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_context_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_context_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_custom_all_gather_reduce_scatter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_custom_all_gather_reduce_scatter.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_custom_all_reduce.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_custom_all_reduce.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_dcp_a2a.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_dcp_a2a.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_dcp_direct_a2a_lse_reduce.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_dcp_direct_a2a_lse_reduce.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_distributed_oot.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_distributed_oot.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_elastic_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_elastic_ep.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_algo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_algo.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_events.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_events.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_execute.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_execute.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_fused_moe_layer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_fused_moe_layer.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_fused_moe_layer_dep_nvfp4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_fused_moe_layer_dep_nvfp4.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_quant_scale_consistency.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_quant_scale_consistency.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_spec_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_spec_decode.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_eplb_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_eplb_utils.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_events.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_events.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_expert_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_expert_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_expert_placement.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_expert_placement.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_file_store.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_file_store.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_kimi_linear_context_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_kimi_linear_context_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_kv_cache_events.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_kv_cache_events.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_kvlayout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_kvlayout.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_mnnvl_alltoall.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_mnnvl_alltoall.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_mq_connect_ip.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_mq_connect_ip.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_multi_node_assignment.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_multi_node_assignment.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_multiproc_executor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_multiproc_executor.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_nccl_symm_mem.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_nccl_symm_mem.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_node_count.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_node_count.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_packed_tensor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_packed_tensor.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_pipeline_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_pipeline_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_pipeline_partition.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_pipeline_partition.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_pp_cudagraph.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_pp_cudagraph.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_pynccl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_pynccl.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_quick_all_reduce.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_quick_all_reduce.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_ray_v2_executor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_ray_v2_executor.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_ray_v2_executor_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_ray_v2_executor_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_rocm_aiter_custom_ar.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_rocm_aiter_custom_ar.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_rocm_quick_reduce.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_rocm_quick_reduce.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_same_node.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_same_node.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_sharded_rdt_plan.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_sharded_rdt_plan.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_sharded_rdt_producer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_sharded_rdt_producer.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_sharded_rdt_trainer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_sharded_rdt_trainer.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_shm_broadcast.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_shm_broadcast.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_shm_buffer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_shm_buffer.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_shm_storage.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_shm_storage.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_split_group.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_split_group.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_symm_mem_allreduce.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_symm_mem_allreduce.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_torchrun_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_torchrun_example.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_torchrun_example_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_torchrun_example_moe.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/distributed/test_weight_transfer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/distributed/test_weight_transfer.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/engine</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/engine/test_arg_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/engine/test_arg_utils.py) | unverified | unverified | unverified | unverified |
| [tests/engine/test_short_mm_context.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/engine/test_short_mm_context.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/entrypoints</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/entrypoints/anthropic/test_anthropic_messages_conversion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/anthropic/test_anthropic_messages_conversion.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/anthropic/test_messages.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/anthropic/test_messages.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/anthropic/test_protocol_exports.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/anthropic/test_protocol_exports.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_api_router.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_api_router.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_chat_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_chat_v2.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_cohere_chat_message.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_cohere_chat_message.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_protocol.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_protocol.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_registry_and_args.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_registry_and_args.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_serving_conversion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_serving_conversion.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/cohere/test_serving_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_serving_streaming.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/generate/generative_scoring/test_generative_scoring.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/generate/generative_scoring/test_generative_scoring.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/generate/generative_scoring/test_generative_scoring_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/generate/generative_scoring/test_generative_scoring_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/api_server/test_api_server_process_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/api_server/test_api_server_process_manager.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/api_server/test_multi_api_servers.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/api_server/test_multi_api_servers.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/test_cli_args.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_cli_args.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/test_dp_supervisor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_dp_supervisor.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/test_launch_cli.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_launch_cli.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/test_run_batch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_run_batch.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/test_shutdown.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_shutdown.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/launchers/test_ssl_cert_refresher.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_ssl_cert_refresher.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/offline_mode/test_offline_mode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/offline_mode/test_offline_mode.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_accuracy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_accuracy.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_chat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_chat.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_collective_rpc.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_collective_rpc.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_generate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_generate.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_gpu_utilization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_gpu_utilization.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_prompt_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_prompt_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/llm/test_struct_output_generate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_struct_output_generate.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/llm/test_chat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_chat.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/llm/test_mm_cache_external_injection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_mm_cache_external_injection.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/llm/test_mm_cache_stats.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_mm_cache_stats.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/llm/test_mm_embeds_only.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_mm_embeds_only.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/llm/test_mm_processor_kwargs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_mm_processor_kwargs.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_audio.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_audio_in_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_audio_in_video.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_chat_completion_with_image_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_chat_completion_with_image_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_chat_completion_with_mixed_audio_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_chat_completion_with_mixed_audio_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_chat_completion_with_mixed_image_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_chat_completion_with_mixed_image_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_default_mm_loras.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_default_mm_loras.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_video.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/chat_completion/test_vision_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_vision_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/multimodal/openai/responses/test_image.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/responses/test_image.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_batched_chat_completions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_batched_chat_completions.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_chat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_chat.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_chat_completion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_chat_completion.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_chat_completion_with_prompt_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_chat_completion_with_prompt_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_chat_echo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_chat_echo.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_chat_error.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_chat_error.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_chat_logit_bias_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_chat_logit_bias_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_completion_with_function_calling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_completion_with_function_calling.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_enable_force_include_usage.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_enable_force_include_usage.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_extra_content_fields.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_extra_content_fields.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_include_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_include_reasoning.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_logprob_token_ids.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_logprob_token_ids.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_non_object_body_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_non_object_body_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_root_path.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_root_path.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_serving_chat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_serving_chat.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_thinking_token_budget.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_thinking_token_budget.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/chat_completion/test_thinking_token_budget_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_thinking_token_budget_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_completion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_completion.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_completion_error.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_completion_error.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_completion_with_prompt_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_completion_with_prompt_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_lora_resolvers.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_lora_resolvers.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_prompt_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_prompt_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_tensorizer_entrypoint.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_tensorizer_entrypoint.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/completion/test_token_in_token_out.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_token_in_token_out.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/correctness/test_lmeval.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/correctness/test_lmeval.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/models/test_models.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/models/test_models.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/parser/test_harmony_render_parity.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/parser/test_harmony_render_parity.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/parser/test_harmony_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/parser/test_harmony_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_basic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_basic.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_errors.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_errors.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_function_call.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_function_call.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_function_call_parsing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_function_call_parsing.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_harmony.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_harmony.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_harmony_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_harmony_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_mcp_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_mcp_tools.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_namespace_tool_separator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_namespace_tool_separator.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_parsable_context.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_parsable_context.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_parsable_context_unit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_parsable_context_unit.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_protocol.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_protocol.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_response_input_to_harmony.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_response_input_to_harmony.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_responses_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_responses_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_sampling_params.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_serving_responses.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_serving_responses.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_simple.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_simple.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_stateful.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_stateful.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_streaming_events.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_streaming_events.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/responses/test_structured_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_structured_output.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_async_tokenization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_async_tokenization.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_chunked_prompt.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_chunked_prompt.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_openai_schema.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_openai_schema.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_reasoning_enable_thinking.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_reasoning_enable_thinking.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_render_parity.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_render_parity.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_render_token_offsets.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_render_token_offsets.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_return_routed_experts.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_return_routed_experts.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_return_token_ids.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_return_token_ids.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_return_tokens_as_ids.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_return_tokens_as_ids.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_session_id.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_session_id.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_sse_keep_alive.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_sse_keep_alive.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_stop_token_ids.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_stop_token_ids.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_tool_calls_serialization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_tool_calls_serialization.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/openai/test_tool_choice_content_none.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_tool_choice_content_none.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/basic/test_encode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/basic/test_encode.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/basic/test_tiling_engine.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/basic/test_tiling_engine.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/basic/test_truncation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/basic/test_truncation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/classify/test_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/classify/test_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/classify/test_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/classify/test_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/classify/test_online_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/classify/test_online_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_cohere_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_cohere_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_cohere_online_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_cohere_online_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_cohere_openai_parity.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_cohere_openai_parity.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_correctness_mteb.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_correctness_mteb.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_io_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_io_processor.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_online_dimensions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_online_dimensions.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_online_long_text.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_online_long_text.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_online_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_online_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/embed/test_protocol.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_protocol.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/reward/test_token_reward_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/reward/test_token_reward_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/reward/test_token_reward_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/reward/test_token_reward_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_bi_encoder_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_bi_encoder_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_bi_encoder_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_bi_encoder_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_cross_encoder_correctness_mteb.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_cross_encoder_correctness_mteb.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_cross_encoder_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_cross_encoder_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_cross_encoder_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_cross_encoder_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_cross_encoder_online_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_io_processor_unit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_io_processor_unit.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_jina_ranking_io_processor_unit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_jina_ranking_io_processor_unit.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_late_interaction_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_late_interaction_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_late_interaction_offline_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_late_interaction_offline_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_late_interaction_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_late_interaction_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_late_interaction_online_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_late_interaction_online_vision.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/scoring/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/test_factories.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/test_factories.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/test_io_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/test_io_processor.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/token_classify/test_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_classify/test_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/token_classify/test_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_classify/test_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/token_embed/test_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_embed/test_offline.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/pooling/token_embed/test_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_embed/test_online.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/derender/test_derender.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/derender/test_derender.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/derender/test_derender_parity.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/derender/test_derender_parity.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/derender/test_derender_stream.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/derender/test_derender_stream.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/render/test_launch_render.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/render/test_launch_render.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/render/test_render.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/render/test_render.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/render/test_render_multimodal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/render/test_render_multimodal.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_generate_stream.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_generate_stream.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_mm_serde.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_mm_serde.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_protocol.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_protocol.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_return_routed_experts.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_return_routed_experts.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_serving_multimodal_tokens.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_serving_multimodal_tokens.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_serving_tokens.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_serving_tokens.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/scale_out/token_in_token_out/test_tokens_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_tokens_logprobs.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/dev/rlhf/state_transitions/test_pause_resume.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/dev/rlhf/state_transitions/test_pause_resume.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/dev/rpc/test_collective_rpc.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/dev/rpc/test_collective_rpc.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/dev/test_sleep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/dev/test_sleep.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/exception_handling/test_error_sanitization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/exception_handling/test_error_sanitization.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/exception_handling/test_http_status_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/exception_handling/test_http_status_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/exception_handling/test_validation_exception_handler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/exception_handling/test_validation_exception_handler.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/instrumentator/test_basic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/instrumentator/test_basic.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/instrumentator/test_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/instrumentator/test_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/instrumentator/test_orca_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/instrumentator/test_orca_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/instrumentator/test_uds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/instrumentator/test_uds.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/lora/test_lora_adapters.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/lora/test_lora_adapters.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/lora/test_serving_models.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/lora/test_serving_models.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/middleware/test_authentication_middleware.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/middleware/test_authentication_middleware.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/middleware/test_optional_middleware.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/middleware/test_optional_middleware.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/sagemaker/test_sagemaker_handler_overrides.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/sagemaker/test_sagemaker_handler_overrides.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/sagemaker/test_sagemaker_lora_adapters.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/sagemaker/test_sagemaker_lora_adapters.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/sagemaker/test_sagemaker_middleware_integration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/sagemaker/test_sagemaker_middleware_integration.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/sagemaker/test_sagemaker_stateful_sessions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/sagemaker/test_sagemaker_stateful_sessions.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/tokenize/test_serving_tokenization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/tokenize/test_serving_tokenization.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/tokenize/test_tokenization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/tokenize/test_tokenization.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/tokenize/test_tokenization_vlm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/tokenize/test_tokenization_vlm.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/tokenize/test_tokenize_then_chat_vlm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/tokenize/test_tokenize_then_chat_vlm.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/utils/test_api_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/utils/test_api_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/utils/test_fingerprint.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/utils/test_fingerprint.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/serve/utils/test_request_logger.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/utils/test_request_logger.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/correctness/test_transcription_api_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/correctness/test_transcription_api_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/realtime/test_realtime_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/realtime/test_realtime_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/test_speech_to_text_cancellation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/test_speech_to_text_cancellation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/test_upload_size_limit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/test_upload_size_limit.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/transcription/test_chunk_timestamp_offset.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_chunk_timestamp_offset.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/transcription/test_enable_force_include_usage.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_enable_force_include_usage.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_qwen3_asr_sanitize_prompt.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/transcription/test_transcription_inter_chunk_spacing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_transcription_inter_chunk_spacing.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/transcription/test_transcription_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_transcription_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/transcription/test_transcription_validation_whisper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_transcription_validation_whisper.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/speech_to_text/translation/test_translation_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/translation/test_translation_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/test_offline_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/test_offline_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/tool_parsers/test_granite4_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/tool_parsers/test_granite4_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/tool_parsers/test_hermes_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/tool_parsers/test_hermes_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/tool_parsers/test_openai_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/tool_parsers/test_openai_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/unit_tests/test_chat_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_chat_utils.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/unit_tests/test_context.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_context.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/unit_tests/test_grpc_health.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_grpc_health.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/unit_tests/test_non_object_body_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_non_object_body_validation.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/unit_tests/test_remote_vllm_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_remote_vllm_server.py) | unverified | unverified | unverified | unverified |
| [tests/entrypoints/weight_transfer/test_weight_transfer_llm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/weight_transfer/test_weight_transfer_llm.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/evals</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/evals/gpt_oss/test_gpqa_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/evals/gpt_oss/test_gpqa_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/evals/gsm8k/test_gsm8k_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/evals/gsm8k/test_gsm8k_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/evals/gsm8k/test_gsm8k_offloading.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/evals/gsm8k/test_gsm8k_offloading.py) | unverified | unverified | unverified | unverified |
| [tests/evals/mrcr/test_mrcr_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/evals/mrcr/test_mrcr_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/evals/qwen4_exp/test_accuracy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/evals/qwen4_exp/test_accuracy.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/fusion</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/fusion/test_quant_activation_contract.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/fusion/test_quant_activation_contract.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/ir</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/ir/test_inplace_op.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/ir/test_inplace_op.py) | unverified | unverified | unverified | unverified |
| [tests/ir/test_op.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/ir/test_op.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/jit_monitor</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/jit_monitor/test_hooks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/jit_monitor/test_hooks.py) | unverified | unverified | unverified | unverified |
| [tests/jit_monitor/test_hooks_gpu.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/jit_monitor/test_hooks_gpu.py) | unverified | unverified | unverified | unverified |
| [tests/jit_monitor/test_no_runtime_jit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/jit_monitor/test_no_runtime_jit.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/kernels</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/kernels/attention/test_amx_mla.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_amx_mla.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_attention_selector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_attention_selector.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_cache.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_cascade_flash_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_cascade_flash_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_cpu_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_cpu_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_cutlass_mla_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_cutlass_mla_decode.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_deepgemm_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_deepgemm_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_flash_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_flash_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_flashinfer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_flashinfer.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_flashinfer_mla_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_flashinfer_mla_decode.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_flashinfer_trtllm_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_flashinfer_trtllm_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_flashmla.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_flashmla.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_flashmla_sparse.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_flashmla_sparse.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_kimi_k3_mla_fused_epilogue.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_kimi_k3_mla_fused_epilogue.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_kimi_k3_mla_key_concat_kv_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_kimi_k3_mla_key_concat_kv_cache.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_lightning_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_lightning_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_merge_attn_states.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_merge_attn_states.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_mha_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_mha_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_minimax_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_minimax_m3.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_minimax_m3_msa_cutlass_sparse_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_minimax_m3_msa_cutlass_sparse_decode.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_mixed_causal_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_mixed_causal_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_mla_cross_layer_kernel_equivalence.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_mla_cross_layer_kernel_equivalence.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_mla_decode_cpu.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_mla_decode_cpu.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_pack_unpack_triton.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_pack_unpack_triton.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_prefix_prefill.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_prefix_prefill.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_fa.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_fa.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_causal_verify_mask.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_causal_verify_mask.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_decode.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_decode_metadata.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_decode_metadata.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_fp8_prefill.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_fp8_prefill.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_fp8_support.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_fp8_support.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_head_padding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_head_padding.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_op_registration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_op_registration.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_mla_sparse_metadata_sync.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_mla_sparse_metadata_sync.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_aiter_unified_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_aiter_unified_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_attention_selector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_attention_selector.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_rocm_triton_attn_dsv4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_rocm_triton_attn_dsv4.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_triton_decode_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_triton_decode_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_triton_prefill_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_triton_prefill_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_triton_unified_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_triton_unified_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_triton_unified_attention_diffkv.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_triton_unified_attention_diffkv.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_trtllm_kvfp8_dequant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_trtllm_kvfp8_dequant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_use_trtllm_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_use_trtllm_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/attention/test_xpu_mla_sparse.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_xpu_mla_sparse.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_activation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_activation.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_apply_rotary_emb.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_apply_rotary_emb.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_batched_weight_rms_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_batched_weight_rms_norm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_cpu_activation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_cpu_activation.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_allreduce_gemma_rms_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_allreduce_gemma_rms_norm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_embed_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_embed_norm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_q_kv_rmsnorm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_q_kv_rmsnorm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_qk_norm_rope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_qk_norm_rope.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_quant_layernorm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_quant_layernorm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_rms_norm_gated.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_rms_norm_gated.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_fused_silu_mul_block_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_fused_silu_mul_block_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_layernorm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_layernorm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_minimax_reduce_rms.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_minimax_reduce_rms.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_opcheck.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_opcheck.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_permute_cols.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_permute_cols.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_pos_encoding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_pos_encoding.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_rocm_aiter_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_rocm_aiter_ops.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_rotary_embedding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_rotary_embedding.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_rotary_embedding_mla_cache_fused.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_rotary_embedding_mla_cache_fused.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_uva.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_uva.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_vit_bilinear_pos_embed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_vit_bilinear_pos_embed.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_vit_fp8_attn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_vit_fp8_attn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_vit_fp8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_vit_fp8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_vit_fp8_scaling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_vit_fp8_scaling.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/core/test_vocab_parallel_embedding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_vocab_parallel_embedding.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_autotune.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_autotune.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_benchmark_script.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_benchmark_script.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_case_key.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_case_key.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_config_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_config_manager.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_dynamic_per_token_scaled_fp8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_dynamic_per_token_scaled_fp8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_fused_qk_norm_rope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_fused_qk_norm_rope.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_helion_available.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_helion_available.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_pattern_matching.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_pattern_matching.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_per_token_group_fp8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_per_token_group_fp8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_register.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_register.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_rms_norm_dynamic_per_token_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_rms_norm_dynamic_per_token_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_rms_norm_per_block_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_rms_norm_per_block_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_silu_and_mul_per_block_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_silu_and_mul_per_block_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_silu_mul_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_silu_mul_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/helion/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/helion/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/ir/test_ir_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/ir/test_ir_ops.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/ir/test_layernorm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/ir/test_layernorm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/cpu/test_cpu_gdn_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/cpu/test_cpu_gdn_ops.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_causal_conv1d.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_causal_conv1d.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_cpu_short_conv.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_cpu_short_conv.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_gdn_forward_core_split.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_gdn_forward_core_split.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_gdn_fused_mtp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_gdn_fused_mtp.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_gdn_prefill_cutedsl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_gdn_prefill_cutedsl.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_mamba_mixer2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_mamba_mixer2.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_mamba_ssm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_mamba_ssm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_mamba_ssm_configs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_mamba_ssm_configs.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_mamba_ssm_ssd.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_mamba_ssm_ssd.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_memcpy_u64_tiled.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_memcpy_u64_tiled.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_precopy_mamba_align.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_precopy_mamba_align.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_replayssm_prefill_decode_equivalence_mamba2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_replayssm_prefill_decode_equivalence_mamba2.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_replayssm_standard_decode_mamba2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_replayssm_standard_decode_mamba2.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/mamba/test_ssu_dispatch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/mamba/test_ssu_dispatch.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_b12x.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_b12x.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_batched_deepgemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_batched_deepgemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_batched_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_batched_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_block_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_block_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_block_int8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_block_int8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_count_expert_num_tokens.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_count_expert_num_tokens.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_cpu_fused_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_cpu_fused_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_cpu_int4_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_cpu_int4_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_cpu_quant_fused_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_cpu_quant_fused_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_cutedsl_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_cutedsl_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_cutlass_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_cutlass_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_deepep_deepgemm_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_deepep_deepgemm_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_deepep_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_deepep_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_deepep_v2_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_deepep_v2_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_deepgemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_deepgemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_flashinfer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_flashinfer.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_flashinfer_b12x_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_flashinfer_b12x_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_flashinfer_cutedsl_layout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_flashinfer_cutedsl_layout.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_flashinfer_cutedsl_nvfp4_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_flashinfer_cutedsl_nvfp4_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_flashinfer_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_flashinfer_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_flydsl_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_flydsl_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_fused_topk.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_fused_topk.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_gemma4router.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_gemma4router.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_gpt_oss_triton_kernels.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_gpt_oss_triton_kernels.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_grouped_topk.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_grouped_topk.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_marlin_vs_trtllm_mxint4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_marlin_vs_trtllm_mxint4.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_modular_kernel_combinations.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_modular_kernel_combinations.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_modular_oai_triton_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_modular_oai_triton_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe_align_block_size.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe_align_block_size.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe_fused_mul_sum.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe_fused_mul_sum.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe_kernel_oracle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe_kernel_oracle.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe_layer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe_layer.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe_permute_unpermute.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe_permute_unpermute.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_moe_weight_loading_padded.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_moe_weight_loading_padded.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_mxfp4_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_mxfp4_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_mxfp8_aiter_backend_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_mxfp8_aiter_backend_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_nvfp4_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_nvfp4_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_ocp_mx_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_ocp_mx_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_profile_modular_kernel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_profile_modular_kernel.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_rocm_aiter_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_rocm_aiter_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_rocm_aiter_topk.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_rocm_aiter_topk.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_routed_experts_capture_monolithic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_routed_experts_capture_monolithic.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_routing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_routing.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_routing_simulator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_routing_simulator.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_shared_fused_moe_routed_transform.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_shared_fused_moe_routed_transform.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_situ_mul_fp8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_situ_mul_fp8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_topk_softplus_sqrt.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_topk_softplus_sqrt.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_triton_moe_no_act_mul.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_triton_moe_no_act_mul.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_triton_moe_ptpc_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_triton_moe_ptpc_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_trtllm_bf16_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_trtllm_bf16_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_trtllm_nvfp4_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_trtllm_nvfp4_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_unquantized_backend_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_unquantized_backend_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_zen_cpu_fused_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_zen_cpu_fused_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_zen_cpu_int8_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_zen_cpu_int8_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/moe/test_zero_expert_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/moe/test_zero_expert_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_aiter_hipb_mm_linear_kernel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_aiter_hipb_mm_linear_kernel.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_allspark_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_allspark_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_awq.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_awq.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_awq_triton.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_awq_triton.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_block_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_block_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_cpu_fp8_scaled_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_cpu_fp8_scaled_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_cutlass_scaled_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_cutlass_scaled_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_cutlass_w4a8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_cutlass_w4a8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_cutlass_w4a8_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_cutlass_w4a8_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_flashinfer_mxfp8_trtllm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_flashinfer_mxfp8_trtllm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_flashinfer_nvfp4_scaled_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_flashinfer_nvfp4_scaled_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_flashinfer_scaled_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_flashinfer_scaled_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_fp8_min_max_helper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_fp8_min_max_helper.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_fp8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_fp8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_fp8_quant_group.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_fp8_quant_group.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_gptq.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_gptq.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_hadacore.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_hadacore.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_int4_emulation_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_int4_emulation_moe.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_int8_kernel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_int8_kernel.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_int8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_int8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_machete_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_machete_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_marlin_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_marlin_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_marlin_tile_padding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_marlin_tile_padding.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_mxfp4_kernel_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_mxfp4_kernel_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_mxfp4_qutlass.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_mxfp4_qutlass.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_mxfp4_triton_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_mxfp4_triton_ep.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_mxfp6_kernel_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_mxfp6_kernel_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_nvfp4_emulation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_nvfp4_emulation.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_nvfp4_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_nvfp4_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_nvfp4_qutlass.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_nvfp4_qutlass.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_nvfp4_scaled_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_nvfp4_scaled_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_per_token_group_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_per_token_group_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_quant_op_schema.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_quant_op_schema.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_quantized_embedding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_quantized_embedding.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rdna3_compile_guards.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rdna3_compile_guards.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rdna3_moe_w4a16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rdna3_moe_w4a16.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rdna3_w4a16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rdna3_w4a16.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rdna3_w4a16_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rdna3_w4a16_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rdna_hybrid_w4a16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rdna_hybrid_w4a16.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rocm_aiter_grouped_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rocm_aiter_grouped_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rocm_compressed_tensors_w4a16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rocm_compressed_tensors_w4a16.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rocm_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rocm_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rocm_mxfp4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rocm_mxfp4.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_rocm_skinny_gemms.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_rocm_skinny_gemms.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_scaled_mm_kernel_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_scaled_mm_kernel_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_silu_mul_nvfp4_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_silu_mul_nvfp4_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_triton_scaled_mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_triton_scaled_mm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_triton_w4a16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_triton_w4a16.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/quantization/test_w4a16_kernel_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/quantization/test_w4a16_kernel_selection.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_apply_repetition_penalties.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_apply_repetition_penalties.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_awq_int4_to_int8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_awq_int4_to_int8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_bf16_skinny_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_bf16_skinny_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_bf16x3_router_gemm_cutedsl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_bf16x3_router_gemm_cutedsl.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_cache_kernels.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_cache_kernels.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_compressor_kv_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_compressor_kv_cache.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_concat_mla_q.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_concat_mla_q.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_cp_gather_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_cp_gather_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fla_layernorm_guard.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fla_layernorm_guard.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_flashinfer_bf16_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_flashinfer_bf16_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_flex_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_flex_attention.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fp32_router_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fp32_router_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_deepseek_v32_norm_rope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_deepseek_v32_norm_rope.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_gdn_post_conv.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_gdn_post_conv.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_indexer_q_rope_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_indexer_q_rope_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_inv_rope_fp8_quant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_inv_rope_fp8_quant.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_minimax_m3_qknorm_rope_kv_insert.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_minimax_m3_qknorm_rope_kv_insert.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_qk_norm_rope_gate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_qk_norm_rope_gate.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_quant_activation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_quant_activation.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_recurrent_packed_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_recurrent_packed_decode.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_fused_sigmoid_gating_delta_rule.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_fused_sigmoid_gating_delta_rule.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_gate_linear_rocm_dispatch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_gate_linear_rocm_dispatch.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_kimi_k3_gemm_rs_ar.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_kimi_k3_gemm_rs_ar.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_ll_bf16_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_ll_bf16_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_mhc_kernels.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_mhc_kernels.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_mhc_tilelang_jit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_mhc_tilelang_jit.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_minimax_m3_amd_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_minimax_m3_amd_ops.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_minimax_m3_sparse_attn_fp8_scale.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_minimax_m3_sparse_attn_fp8_scale.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_onednn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_onednn.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_shuffle_rows.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_shuffle_rows.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/test_top_k_per_row.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_top_k_per_row.py) | unverified | unverified | unverified | unverified |
| [tests/kernels/turboquant/test_flydsl_turboquant_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/turboquant/test_flydsl_turboquant_decode.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/lora</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/lora/test_add_lora.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_add_lora.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_chatglm3_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_chatglm3_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_deepseekv2_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_deepseekv2_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_default_mm_loras.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_default_mm_loras.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_fused_moe_lora_kernel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_fused_moe_lora_kernel.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_gemma4_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_gemma4_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_gptoss_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_gptoss_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_layers.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_layers.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_layers_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_layers_utils.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_llama_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_llama_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_lora_checkpoints.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_lora_checkpoints.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_lora_functions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_lora_functions.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_lora_huggingface.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_lora_huggingface.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_lora_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_lora_manager.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_lora_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_lora_utils.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_minicpmv_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_minicpmv_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_mixtral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_mixtral.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_moe_lora_align_sum.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_moe_lora_align_sum.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_moe_lora_ep_load.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_moe_lora_ep_load.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_olmoe_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_olmoe_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_peft_helper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_peft_helper.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_punica_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_punica_ops.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_punica_ops_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_punica_ops_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_punica_xpu_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_punica_xpu_ops.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_quant_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_quant_model.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_qwen35_densemodel_lora.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_qwen35_densemodel_lora.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_qwen36_moe_lora.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_qwen36_moe_lora.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_qwen3_unembed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_qwen3_unembed.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_qwen3_with_multi_loras.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_qwen3_with_multi_loras.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_qwen3moe_tp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_qwen3moe_tp.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_qwenvl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_qwenvl.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_resolver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_resolver.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_transformers_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_transformers_model.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_whisper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_whisper.py) | unverified | unverified | unverified | unverified |
| [tests/lora/test_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/lora/test_worker.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/model_executor</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/model_executor/kernels/test_b12x_linear.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/kernels/test_b12x_linear.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/layers/test_fused_shared_expert.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_fused_shared_expert.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/layers/test_mla_short_prefill_indexer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_mla_short_prefill_indexer.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/layers/test_pooler_activations.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_pooler_activations.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/layers/test_pooler_heads.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_pooler_heads.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/layers/test_pooler_methods.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_pooler_methods.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/layers/test_rocm_unquantized_gemm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_rocm_unquantized_gemm.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/fastsafetensors_loader/test_fastsafetensors_loader.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/fastsafetensors_loader/test_fastsafetensors_loader.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/fastsafetensors_loader/test_weight_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/fastsafetensors_loader/test_weight_utils.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/instanttensor_loader/test_instanttensor_loader.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/instanttensor_loader/test_instanttensor_loader.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/instanttensor_loader/test_weight_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/instanttensor_loader/test_weight_utils.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/runai_streamer_loader/test_runai_model_streamer_loader.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/runai_streamer_loader/test_runai_model_streamer_loader.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/runai_streamer_loader/test_runai_model_streamer_s3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/runai_streamer_loader/test_runai_model_streamer_s3.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/runai_streamer_loader/test_runai_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/runai_streamer_loader/test_runai_utils.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/runai_streamer_loader/test_weight_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/runai_streamer_loader/test_weight_utils.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/tensorizer_loader/test_tensorizer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/tensorizer_loader/test_tensorizer.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_checkpoint_weight_patch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_checkpoint_weight_patch.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_ep_weight_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_ep_weight_filter.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_filter_duplicate_safetensors.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_filter_duplicate_safetensors.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_gpt_oss_weight_loading.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_gpt_oss_weight_loading.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_modelexpress_loader.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_modelexpress_loader.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_mtp_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_mtp_validation.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_registry.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_reload.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_reload.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_sharded_state_loader.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_sharded_state_loader.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/model_loader/test_weight_tying.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_weight_tying.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_b12x_warmup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_b12x_warmup.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_cpu_unquantized_gemm_dispatch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_cpu_unquantized_gemm_dispatch.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_eagle_quantization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_eagle_quantization.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_enabled_custom_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_enabled_custom_ops.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_ernie45_vl_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_ernie45_vl_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_gemma_hidden_act.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_gemma_hidden_act.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_jit_warmup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_jit_warmup.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_keye_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_keye_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_keye_vl1_5_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_keye_vl1_5_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_mistral_large_3_eagle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_mistral_large_3_eagle.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_model_load_with_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_model_load_with_params.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_nemotron_h_quantization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_nemotron_h_quantization.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_oink_integration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_oink_integration.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_paddleocr_vl_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_paddleocr_vl_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_plamo3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_plamo3.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_qwen3_5_quantization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_qwen3_5_quantization.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_qwen3_asr_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_qwen3_asr_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_qwen3_omni.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_qwen3_omni.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_qwen3_vl_mrope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_qwen3_vl_mrope.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_routed_experts_capture.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_routed_experts_capture.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_sleep_mode_tensor_ownership.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_sleep_mode_tensor_ownership.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/model_executor/test_weight_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/test_weight_utils.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/models</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/models/deepseek_v32/test_sequence_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/deepseek_v32/test_sequence_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/rocm/test_model_alignment.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/rocm/test_model_alignment.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/rocm/test_mxfp4_load.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/rocm/test_mxfp4_load.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/rocm/test_rel_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/rocm/test_rel_attention.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/rocm/test_rocm_mtp_input_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/rocm/test_rocm_mtp_input_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/rocm/test_sconv_cache_layout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/rocm/test_sconv_cache_layout.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_contract_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_contract_validation.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_fa4_rel_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_fa4_rel_attention.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_fa4_warmup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_fa4_warmup.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_mm_towers.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_mm_towers.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_moe_weight_layout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_moe_weight_layout.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_mtp_input_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_mtp_input_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_qkvr_prep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_qkvr_prep.py) | unverified | unverified | unverified | unverified |
| [tests/models/inkling/test_sconv_metadata.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/inkling/test_sconv_metadata.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_amd_attn_res.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_amd_attn_res.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_amd_kda_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_amd_kda_decode.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_amd_latent_moe_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_amd_latent_moe_runner.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_attn_res.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_attn_res.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_aux_attn_res_stream.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_aux_attn_res_stream.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_eagle3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_eagle3.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_kda.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_kda.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_kda_metadata.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_kda_metadata.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_latent_moe_tail.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_latent_moe_tail.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_mla_prefill_context.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_mla_prefill_context.py) | unverified | unverified | unverified | unverified |
| [tests/models/kimi_k3/test_sequence_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/kimi_k3/test_sequence_parallel.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_common.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_common.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_gdn_sleep_wake.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_gdn_sleep_wake.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_gemma.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_gemma.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_granite.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_granite.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_hybrid.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_hybrid.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_mistral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_mistral.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation/test_phimoe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation/test_phimoe.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation_ppl_test/test_gemma.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation_ppl_test/test_gemma.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation_ppl_test/test_gpt.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation_ppl_test/test_gpt.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/generation_ppl_test/test_qwen.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/generation_ppl_test/test_qwen.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_all_pooling_plus_chunked_prefill.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_all_pooling_plus_chunked_prefill.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_auto_prefix_cache_support.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_auto_prefix_cache_support.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_bge_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_bge_m3.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_classification.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_classification.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_colbert.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_colbert.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_embedding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_embedding.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_extract_hidden_states.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_extract_hidden_states.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_head_dtype.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_jina_embeddings_v5.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_jina_embeddings_v5.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_jina_reranker_v3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_jina_reranker_v3.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_max_tokens_per_doc.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_max_tokens_per_doc.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_mm_classifier_conversion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_mm_classifier_conversion.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_multi_vector_retrieval.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_multi_vector_retrieval.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_multilabel_classification_support.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_multilabel_classification_support.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_nomic_max_model_len.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_nomic_max_model_len.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_pooler_config_init_behaviour.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_pooler_config_init_behaviour.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_reward.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_reward.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_splade_sparse_pooler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_splade_sparse_pooler.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_token_classification.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_token_classification.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling/test_truncation_control.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling/test_truncation_control.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_baai.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_baai.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_bge_reranker_v2_gemma.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_bge_reranker_v2_gemma.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_cross_encoder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_cross_encoder.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_gte.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_gte.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_intfloat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_intfloat.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_jina.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_jina.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_modernbert_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_modernbert_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_mxbai_rerank.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_mxbai_rerank.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_nemotron.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_nemotron.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_nomic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_nomic.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_qwen3_reranker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_qwen3_reranker.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_snowflake_arctic_embed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_snowflake_arctic_embed.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_st_projector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_st_projector.py) | unverified | unverified | unverified | unverified |
| [tests/models/language/pooling_mteb_test/test_voyage.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/language/pooling_mteb_test/test_voyage.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_audioflamingo3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_audioflamingo3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_common.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_common.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_gemma_ragged_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_gemma_ragged_audio.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_granite_speech.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_granite_speech.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_interleaved.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_interleaved.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_keye.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_keye.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_maverick.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_maverick.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_memory_leak.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_memory_leak.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_mm_prefix_lm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_mm_prefix_lm.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_moondream3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_moondream3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_moondream3_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_moondream3_moe.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_moss_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_moss_audio.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_nemotron_parse.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_nemotron_parse.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_phi4mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_phi4mm.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_phi4siglip.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_phi4siglip.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_pixtral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_pixtral.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_qwen2_5_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_qwen2_5_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_qwen2_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_qwen2_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_transformers_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_transformers_audio.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_ultravox.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_ultravox.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_vit_cudagraph.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_vit_cudagraph.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_voxtral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_voxtral.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_voxtral_realtime.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_voxtral_realtime.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation/test_whisper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation/test_whisper.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/generation_ppl_test/test_qwen.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/generation_ppl_test/test_qwen.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_clip.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_clip.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_colmodernvbert.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_colmodernvbert.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_colpali.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_colpali.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_colqwen3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_colqwen3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_colqwen3_5.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_colqwen3_5.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_dse_qwen2_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_dse_qwen2_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_dual_encoder_routing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_dual_encoder_routing.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_intern_vit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_intern_vit.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_jinavl_reranker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_jinavl_reranker.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_llama_nemotron_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_llama_nemotron_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_llava_next.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_llava_next.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_phi3v.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_phi3v.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_prithvi_mae.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_prithvi_mae.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_qwen3_asr_forced_aligner.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_radio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_radio.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/pooling/test_siglip.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/pooling/test_siglip.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_audio_in_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_audio_in_video.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_audioflamingo3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_audioflamingo3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_common.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_common.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_cosmos3_edge.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_cosmos3_edge.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_deepseek_ocr.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_deepseek_ocr.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_gemma3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_gemma3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_gemma4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_gemma4.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_gemma4_unified.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_gemma4_unified.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_glm4_1v.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_glm4_1v.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_h2ovl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_h2ovl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_idefics3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_idefics3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_internvl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_internvl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_llama4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_llama4.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_llava_next.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_llava_next.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_llava_next_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_llava_next_video.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_llava_onevision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_llava_onevision.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_llava_onevision2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_llava_onevision2.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_minicpmv.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_minicpmv.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_minimax_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_minimax_m3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_mistral3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_mistral3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_mllama4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_mllama4.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_molmo2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_molmo2.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_moondream3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_moondream3.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_moss_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_moss_audio.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_moss_transcribe_diarize.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_moss_transcribe_diarize.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_nemotron_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_nemotron_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_openvla.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_openvla.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_phi3v.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_phi3v.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_phi4mm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_phi4mm.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_qwen2_5_omni_embed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_qwen2_5_omni_embed.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_qwen2_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_qwen2_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_qwen3_omni.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_qwen3_omni.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_qwen3_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_qwen3_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_smolvlm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_smolvlm.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_step3_vl_image_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_step3_vl_image_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_tensor_schema.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_tensor_schema.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_transformers_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_transformers_audio.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/processing/test_transformers_image.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/processing/test_transformers_image.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/test_mapping.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/test_mapping.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/test_mimo_v2_omni.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/test_mimo_v2_omni.py) | unverified | unverified | unverified | unverified |
| [tests/models/multimodal/test_nano_nemotron_vl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/multimodal/test_nano_nemotron_vl.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_awq.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_awq.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_fp8_per_channel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_fp8_per_channel.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_gpt_oss.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_gpt_oss.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_gptq_marlin.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_gptq_marlin.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_modelopt.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_modelopt.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_mxfp4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_mxfp4.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_mxfp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_mxfp8.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_nvfp4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_nvfp4.py) | unverified | unverified | unverified | unverified |
| [tests/models/quantization/test_per_token_kv_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/quantization/test_per_token_kv_cache.py) | unverified | unverified | unverified | unverified |
| [tests/models/qwen4_exp/test_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/qwen4_exp/test_config.py) | unverified | unverified | unverified | unverified |
| [tests/models/qwen4_exp/test_hc_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/qwen4_exp/test_hc_ops.py) | unverified | unverified | unverified | unverified |
| [tests/models/qwen4_exp/test_ple.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/qwen4_exp/test_ple.py) | unverified | unverified | unverified | unverified |
| [tests/models/qwen4_exp/test_qsa_amd.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/qwen4_exp/test_qsa_amd.py) | unverified | unverified | unverified | unverified |
| [tests/models/qwen4_exp/test_qsa_pre_indexer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/qwen4_exp/test_qsa_pre_indexer.py) | unverified | unverified | unverified | unverified |
| [tests/models/qwen4_exp/test_qsa_reference.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/qwen4_exp/test_qsa_reference.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_adapters.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_adapters.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_deepseek_v4_fi_moe_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_deepseek_v4_fi_moe_ep.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_deepseek_v4_mega_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_deepseek_v4_mega_moe.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_deepseek_v4_rocm_compressor_gemm_fusion.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_deepseek_v4_rocm_compressor_gemm_fusion.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_dspark_mla.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_dspark_mla.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_initialization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_initialization.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_language_model_cache_is_weak.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_language_model_cache_is_weak.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_qwen3_5_mtp_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_qwen3_5_mtp_config.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_registry.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_terratorch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_terratorch.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_vision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/test_vision.py) | unverified | unverified | unverified | unverified |
| [tests/models/transformers/fusers/test_linear.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/transformers/fusers/test_linear.py) | unverified | unverified | unverified | unverified |
| [tests/models/transformers/fusers/test_mla.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/transformers/fusers/test_mla.py) | unverified | unverified | unverified | unverified |
| [tests/models/transformers/fusers/test_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/transformers/fusers/test_moe.py) | unverified | unverified | unverified | unverified |
| [tests/models/transformers/fusers/test_rms_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/transformers/fusers/test_rms_norm.py) | unverified | unverified | unverified | unverified |
| [tests/models/transformers/test_backend.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/transformers/test_backend.py) | unverified | unverified | unverified | unverified |
| [tests/models/transformers/test_layer_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/models/transformers/test_layer_registry.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/multimodal</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/multimodal/media/test_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/media/test_audio.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/media/test_base.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/media/test_base.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/media/test_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/media/test_connector.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/media/test_image.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/media/test_image.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/media/test_unprocessable_entity_error.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/media/test_unprocessable_entity_error.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/media/test_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/media/test_video.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_audio.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_audio.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_cache.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_embedding_shape_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_embedding_shape_validation.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_embedding_shape_validation_unit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_embedding_shape_validation_unit.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_gpu_ipc_memory.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_gpu_ipc_memory.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_hasher.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_hasher.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_image.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_image.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_inputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_inputs.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_parse.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_parse.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_processing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_processing.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_registry.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_sparse_tensor_validation_unit.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_sparse_tensor_validation_unit.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_vidcom2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_vidcom2.py) | unverified | unverified | unverified | unverified |
| [tests/multimodal/test_video.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/multimodal/test_video.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/parser</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/parser/engine/test_deepseek_v32.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_deepseek_v32.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_deepseek_v4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_deepseek_v4.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_delegating_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_delegating_replay.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_engine.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_engine.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_gemma4_streaming_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_gemma4_streaming_reasoning.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_inkling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_inkling.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_ling3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_ling3.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_minimax_m2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_minimax_m2.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_nemotron_v3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_nemotron_v3.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_parser_engine.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_parser_engine.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_qwen3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_qwen3.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_qwen3_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_qwen3_reasoning.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_replay.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_seed_oss.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_seed_oss.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_token_id_scanner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_token_id_scanner.py) | unverified | unverified | unverified | unverified |
| [tests/parser/engine/test_ufffd_reasoning_transition.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/engine/test_ufffd_reasoning_transition.py) | unverified | unverified | unverified | unverified |
| [tests/parser/mistral/test_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/mistral/test_reasoning.py) | unverified | unverified | unverified | unverified |
| [tests/parser/mistral/test_tool_calls.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/mistral/test_tool_calls.py) | unverified | unverified | unverified | unverified |
| [tests/parser/test_harmony.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/test_harmony.py) | unverified | unverified | unverified | unverified |
| [tests/parser/test_include_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/test_include_reasoning.py) | unverified | unverified | unverified | unverified |
| [tests/parser/test_parse.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/test_parse.py) | unverified | unverified | unverified | unverified |
| [tests/parser/test_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/parser/test_streaming.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/platforms</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/platforms/test_cpu.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/platforms/test_cpu.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/plugins_tests</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/plugins_tests/bitsandbytes/test_bitsandbytes.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/bitsandbytes/test_bitsandbytes.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/bitsandbytes/test_transformers.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/bitsandbytes/test_transformers.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/gguf/test_gguf_plugin_generate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/gguf/test_gguf_plugin_generate.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/gguf/test_gguf_plugin_multimodal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/gguf/test_gguf_plugin_multimodal.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/lora_resolvers/test_filesystem_resolver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/lora_resolvers/test_filesystem_resolver.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/lora_resolvers/test_hf_hub_resolver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/lora_resolvers/test_hf_hub_resolver.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_bge_m3_sparse_io_processor_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_bge_m3_sparse_io_processor_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_colbert_query_io_processor_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_colbert_query_io_processor_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_endpoint_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_endpoint_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_io_processor_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_io_processor_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_oot_registration_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_oot_registration_offline.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_oot_registration_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_oot_registration_online.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_platform_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_platform_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_scheduler_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_scheduler_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_stats_logger_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_stats_logger_plugins.py) | unverified | unverified | unverified | unverified |
| [tests/plugins_tests/test_terratorch_io_processor_plugins.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/plugins_tests/test_terratorch_io_processor_plugins.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/quantization</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/quantization/test_auto_awq.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_auto_awq.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_auto_gptq.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_auto_gptq.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_auto_round.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_auto_round.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_blackwell_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_blackwell_moe.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_compressed_tensors.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_compressed_tensors.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_configs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_configs.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_cpu_offload.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_cpu_offload.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_cpu_w8a8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_cpu_w8a8.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_cpu_wna16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_cpu_wna16.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_cutlass_w4a16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_cutlass_w4a16.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_experts_int8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_experts_int8.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_fp8_per_channel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_fp8_per_channel.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_gfx950_moe.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_gfx950_moe.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_gptq_dynamic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_gptq_dynamic.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_gptq_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_gptq_v2.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_humming_ignore.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_humming_ignore.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_humming_mxfp4_block_fp8.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_humming_mxfp4_block_fp8.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_int8_moe_oracle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_int8_moe_oracle.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_lm_head.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_lm_head.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_mixed_precision.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_mixed_precision.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_modelopt.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_modelopt.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_moe_wna16.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_moe_wna16.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_online.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_online_mxfp4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_online_mxfp4.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_per_token_kv_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_per_token_kv_cache.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_quantization_config_args.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_quantization_config_args.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_quark.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_quark.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_register_quantization_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_register_quantization_config.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_torchao.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_torchao.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_trtllm_nvfp4_hidden_dim_padding.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_trtllm_nvfp4_hidden_dim_padding.py) | unverified | unverified | unverified | unverified |
| [tests/quantization/test_turboquant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/quantization/test_turboquant.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/reasoning</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/reasoning/test_base_thinking_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_base_thinking_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_cohere_command_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_cohere_command_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_deepseekr1_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_deepseekr1_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_deepseekv3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_deepseekv3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_ernie45_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_ernie45_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_gemma4_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_gemma4_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_glm4_moe_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_glm4_moe_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_gptoss_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_gptoss_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_granite_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_granite_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_holo2_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_holo2_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_hunyuan_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_hunyuan_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_hy_v3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_hy_v3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_kimi_k2_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_kimi_k2_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_kimi_k3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_kimi_k3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_minimax_m2_append_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_minimax_m2_append_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_minimax_m2_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_minimax_m2_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_minimax_m3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_minimax_m3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_nemotron_v3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_nemotron_v3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_olmo3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_olmo3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_qwen3_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_qwen3_reasoning_parser.py) | unverified | unverified | unverified | unverified |
| [tests/reasoning/test_step3p5_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/reasoning/test_step3p5_reasoning_parser.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/renderers</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/renderers/inputs/test_preprocess.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/inputs/test_preprocess.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_chat_utils_prompt_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_chat_utils_prompt_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_cohere.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_cohere.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_completions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_completions.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_gemma4_chat_template.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_gemma4_chat_template.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_hf.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_hf.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_inkling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_inkling.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_kimi_k3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_kimi_k3.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_mistral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_mistral.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_process_multi_modal_uuids.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_process_multi_modal_uuids.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_sparse_tensor_concurrent_race.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_sparse_tensor_concurrent_race.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_sparse_tensor_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_sparse_tensor_validation.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_token_offsets.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_token_offsets.py) | unverified | unverified | unverified | unverified |
| [tests/renderers/test_warmup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/renderers/test_warmup.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/samplers</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/samplers/test_beam_search.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/samplers/test_beam_search.py) | unverified | unverified | unverified | unverified |
| [tests/samplers/test_beam_search_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/samplers/test_beam_search_online.py) | unverified | unverified | unverified | unverified |
| [tests/samplers/test_ignore_eos.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/samplers/test_ignore_eos.py) | unverified | unverified | unverified | unverified |
| [tests/samplers/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/samplers/test_logprobs.py) | unverified | unverified | unverified | unverified |
| [tests/samplers/test_no_bad_words.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/samplers/test_no_bad_words.py) | unverified | unverified | unverified | unverified |
| [tests/samplers/test_non_finite_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/samplers/test_non_finite_params.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/spec_decode</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/spec_decode/test_custom_proposer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/spec_decode/test_custom_proposer.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/tokenizers_</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/tokenizers_/test_basic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tokenizers_/test_basic.py) | unverified | unverified | unverified | unverified |
| [tests/tokenizers_/test_deepseek_v4.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tokenizers_/test_deepseek_v4.py) | unverified | unverified | unverified | unverified |
| [tests/tokenizers_/test_detokenize.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tokenizers_/test_detokenize.py) | unverified | unverified | unverified | unverified |
| [tests/tokenizers_/test_hf.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tokenizers_/test_hf.py) | unverified | unverified | unverified | unverified |
| [tests/tokenizers_/test_mistral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tokenizers_/test_mistral.py) | unverified | unverified | unverified | unverified |
| [tests/tokenizers_/test_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tokenizers_/test_registry.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/tool_parsers</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/tool_parsers/test_apertus_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_apertus_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_cohere_command_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_cohere_command_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_deepseekv31_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_deepseekv31_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_deepseekv32_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_deepseekv32_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_deepseekv3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_deepseekv3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_deepseekv4_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_deepseekv4_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_dots_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_dots_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_ernie45_moe_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_ernie45_moe_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_functiongemma_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_functiongemma_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_gemma4_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_gemma4_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_gigachat3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_gigachat3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_glm47_moe_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_glm47_moe_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_glm4_moe_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_glm4_moe_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_granite4_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_granite4_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_granite_20b_fc_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_granite_20b_fc_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_granite_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_granite_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_hermes_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_hermes_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_hunyuan_a13b_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_hunyuan_a13b_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_hy_v3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_hy_v3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_internlm2_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_internlm2_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_jamba_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_jamba_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_kimi_k2_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_kimi_k2_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_kimi_k3_named_tool_choice.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_kimi_k3_named_tool_choice.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_lfm2_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_lfm2_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_llama3_json_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_llama3_json_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_llama4_pythonic_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_llama4_pythonic_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_longcat_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_longcat_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_minicpm5xml_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_minicpm5xml_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_minimax_m2_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_minimax_m2_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_minimax_m3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_minimax_m3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_olmo3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_olmo3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_phi4mini_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_phi4mini_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_poolside_v1_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_poolside_v1_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_pythonic_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_pythonic_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_qwen3coder_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_qwen3coder_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_rust_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_rust_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_step3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_step3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_step3p5_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_step3p5_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_structural_tag_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_structural_tag_registry.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/tool_parsers/test_xlam_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_parsers/test_xlam_tool_parser.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/tool_use</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/tool_use/mistral/test_mistral_tool_calls.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/mistral/test_mistral_tool_calls.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_chat_completion_request_validations.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_chat_completion_request_validations.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_chat_completions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_chat_completions.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_gemma4_responses_adjust_request.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_gemma4_responses_adjust_request.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_kimi_k3_tool_parser.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_kimi_k3_tool_parser.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_muse_glimmer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_muse_glimmer.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_muse_glimmer_parse_delta.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_muse_glimmer_parse_delta.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_parallel_tool_calls.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_parallel_tool_calls.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_responses_request_validations.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_responses_request_validations.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_tool_calls.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_tool_calls.py) | unverified | unverified | unverified | unverified |
| [tests/tool_use/test_tool_choice_required.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tool_use/test_tool_choice_required.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/tools</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/tools/test_config_validator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tools/test_config_validator.py) | unverified | unverified | unverified | unverified |
| [tests/tools/test_docker_build_metadata_args.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tools/test_docker_build_metadata_args.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/tracing</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/tracing/test_loading_tracing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/tracing/test_loading_tracing.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/transformers_utils</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/transformers_utils/processors/test_pixtral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/processors/test_pixtral.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/processors/test_voxtral.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/processors/test_voxtral.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_config.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_config_parser_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_config_parser_registry.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_dspark_mla_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_dspark_mla_config.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_hf_overrides_model_type.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_hf_overrides_model_type.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_muse_glimmer_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_muse_glimmer_config.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_processor.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_repo_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_repo_utils.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_speculators_dspark_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_speculators_dspark_config.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_speculators_override.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_speculators_override.py) | unverified | unverified | unverified | unverified |
| [tests/transformers_utils/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/transformers_utils/test_utils.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/utils_</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/utils_/test_argparse_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_argparse_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_async_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_async_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_cache.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_collection_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_collection_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_func_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_func_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_gc_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_gc_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_gpu_sync_debug.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_gpu_sync_debug.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_hashing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_hashing.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_import_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_import_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_jsontree.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_jsontree.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_mem_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_mem_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_network_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_network_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_numa_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_numa_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_ray_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_ray_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_serial_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_serial_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_spawn_decorator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_spawn_decorator.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_system_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_system_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_tensor_schema.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_tensor_schema.py) | unverified | unverified | unverified | unverified |
| [tests/utils_/test_torch_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_torch_utils.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/v1</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/v1/attention/test_attention_backends.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_attention_backends.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_attention_backends_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_attention_backends_selection.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_attention_splitting.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_attention_splitting.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_backend_per_kind.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_backend_per_kind.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_batch_reordering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_batch_reordering.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_chunked_local_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_chunked_local_attention.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_cpu_mla_backend.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_cpu_mla_backend.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_cuda_backend_probe_errors.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_cuda_backend_probe_errors.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_dspark_noncausal_sparse_mla.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_dspark_noncausal_sparse_mla.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_flashinfer_dcp_spec_reorder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_flashinfer_dcp_spec_reorder.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_flashinfer_mla_dcp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_flashinfer_mla_dcp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_flashinfer_sparse_mla_sm120_api.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_flashinfer_sparse_mla_sm120_api.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_gdn_metadata_builder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_gdn_metadata_builder.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_group_head_counts.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_group_head_counts.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_group_sliding_window.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_group_sliding_window.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_indexer_dcp_localize.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_indexer_dcp_localize.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_indexer_native_next_n.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_indexer_native_next_n.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_kv_head_stride_canonicalization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_kv_head_stride_canonicalization.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_linear_attention_metadata_builder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_linear_attention_metadata_builder.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mla_backends.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_backends.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mla_context_chunks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_context_chunks.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mla_noncausal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_noncausal.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mla_prefill_quant_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_quant_output.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mla_prefill_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_registry.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mla_prefill_selector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_selector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_mm_prefix.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mm_prefix.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_replayssm_metadata_builder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_replayssm_metadata_builder.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_rocm_aiter_mla_fp8_decode_routing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_rocm_aiter_mla_fp8_decode_routing.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_rocm_aiter_mla_mtp_split.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_rocm_aiter_mla_mtp_split.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_rocm_attention_backends_selection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_rocm_attention_backends_selection.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_sparse_mla_backends.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_sparse_mla_backends.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_sparse_mla_mask.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_sparse_mla_mask.py) | unverified | unverified | unverified | unverified |
| [tests/v1/attention/test_trtllm_attention_integration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_trtllm_attention_integration.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_async_scheduler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_async_scheduler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_contiguous_kv_packing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_contiguous_kv_packing.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_deferred_block_free.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_deferred_block_free.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_encoder_cache_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_encoder_cache_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_kv_cache_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_kv_sharing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_sharing.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_mamba_align_chunk_split.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_mamba_align_chunk_split.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_output.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_prefix_caching.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_prefix_caching.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_priority_preemption_bug.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_priority_preemption_bug.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_priority_scheduler_random.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_priority_scheduler_random.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_repetition_detection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_repetition_detection.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_reset_prefix_cache_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_reset_prefix_cache_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_scheduler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_scheduler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_scheduler_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_scheduler_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_single_type_kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_single_type_kv_cache_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_swa_inflight_window_free.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_swa_inflight_window_free.py) | unverified | unverified | unverified | unverified |
| [tests/v1/core/test_worker_slot_overflow.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_worker_slot_overflow.py) | unverified | unverified | unverified | unverified |
| [tests/v1/cudagraph/test_breakable_cudagraph.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/cudagraph/test_breakable_cudagraph.py) | unverified | unverified | unverified | unverified |
| [tests/v1/cudagraph/test_cudagraph_dispatch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/cudagraph/test_cudagraph_dispatch.py) | unverified | unverified | unverified | unverified |
| [tests/v1/cudagraph/test_cudagraph_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/cudagraph/test_cudagraph_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/cudagraph/test_cudagraph_mode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/cudagraph/test_cudagraph_mode.py) | unverified | unverified | unverified | unverified |
| [tests/v1/cudagraph/test_encoder_cudagraph.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/cudagraph/test_encoder_cudagraph.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_batch_invariance.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_batch_invariance.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_batch_invariance_vlm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_batch_invariance_vlm.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_cutlass_batch_invariance.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_cutlass_batch_invariance.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_matmul_batch_invariant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_matmul_batch_invariant.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_nvfp4_batch_invariant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_nvfp4_batch_invariant.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_online_batch_invariance.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_online_batch_invariance.py) | unverified | unverified | unverified | unverified |
| [tests/v1/determinism/test_rms_norm_batch_invariant.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/determinism/test_rms_norm_batch_invariant.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_async_llm_dp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_async_llm_dp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_dbo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_dbo.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_dense_dp_world_size.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_dense_dp_world_size.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_eagle_dp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_eagle_dp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_external_lb_dp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_external_lb_dp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_hybrid_lb_dp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_hybrid_lb_dp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_internal_lb_dp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_internal_lb_dp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/distributed/test_pp_dp_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/distributed/test_pp_dp_v2.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_async_scheduling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_async_scheduling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_attention_backend_per_kind.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_attention_backend_per_kind.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_cascade_attention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_cascade_attention.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_context_length.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_context_length.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_correctness_sliding_window.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_correctness_sliding_window.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_kv_sharing_fast_prefill.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_kv_sharing_fast_prefill.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_mamba_prefix_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_mamba_prefix_cache.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_min_tokens.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_min_tokens.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_pooling_chunked_prefill.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_pooling_chunked_prefill.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_rocm_aiter_custom_ar.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_rocm_aiter_custom_ar.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_sharded_sampling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_sharded_sampling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/general/test_streaming_input.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/general/test_streaming_input.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/acceptance_rates/dflash/test_dflash.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/acceptance_rates/dflash/test_dflash.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_medusa.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_medusa.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_mtp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_mtp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_synthetic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_synthetic.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/draft_model/test_async.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/draft_model/test_async.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/draft_model/test_draft_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/draft_model/test_draft_model.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/draft_model/test_lora.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/draft_model/test_lora.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/eagle/test_eagle_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/eagle/test_eagle_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/mtp/test_mtp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/mtp/test_mtp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/ngram_suffix/test_ngram_suffix.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/ngram_suffix/test_ngram_suffix.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/speculators/test_speculators.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/speculators/test_speculators.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/test_mtp_parallel_load.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/test_mtp_parallel_load.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/spec_decode/test_sharded_sampling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/spec_decode/test_sharded_sampling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/test_cpu_linear_attn_chunked_prefix.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/test_cpu_linear_attn_chunked_prefix.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/test_hybrid_chunked_prefill.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/test_hybrid_chunked_prefill.py) | unverified | unverified | unverified | unverified |
| [tests/v1/e2e/test_replayssm_decode.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/e2e/test_replayssm_decode.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/integration/test_epd_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/integration/test_epd_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/cpu/scheduler/test_embedding_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/cpu/scheduler/test_embedding_cache.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/cpu/scheduler/test_scheduler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/cpu/scheduler/test_scheduler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/cpu/test_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/cpu/test_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/cpu/test_ec_shared_region.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/cpu/test_ec_shared_region.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/cpu/worker/test_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/cpu/worker/test_worker.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_ec_cpu_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_ec_cpu_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_ec_example_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_ec_example_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_ec_output_aggregator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_ec_output_aggregator.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_ec_transfer_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_ec_transfer_params.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_epd_proxy_round_robin.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_epd_proxy_round_robin.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_metadata.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_metadata.py) | unverified | unverified | unverified | unverified |
| [tests/v1/ec_connector/unit/test_worker_ec_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/ec_connector/unit/test_worker_ec_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_abort_final_step.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_abort_final_step.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_admission_control.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_admission_control.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_async_llm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_async_llm.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_core_engine_actor_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_core_engine_actor_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_dp_placement_node_allowlist.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_dp_placement_node_allowlist.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_engine_args.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_engine_args.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_engine_core.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_engine_core.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_engine_core_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_engine_core_client.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_fast_incdec_prefix_err.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_fast_incdec_prefix_err.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_init_error_messaging.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_init_error_messaging.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_input_processor_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_input_processor_trace_replay.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_iteration_logging.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_iteration_logging.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_llm_engine.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_llm_engine.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_llm_engine_finalizer_is_weak.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_llm_engine_finalizer_is_weak.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_logprobs_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_logprobs_processor.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_output_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_output_processor.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_parallel_sampling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_parallel_sampling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_preprocess_error_handling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_preprocess_error_handling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/engine/test_startup_watch_processes.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_startup_watch_processes.py) | unverified | unverified | unverified | unverified |
| [tests/v1/executor/test_executor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/executor/test_executor.py) | unverified | unverified | unverified | unverified |
| [tests/v1/executor/test_multiproc_executor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/executor/test_multiproc_executor.py) | unverified | unverified | unverified | unverified |
| [tests/v1/executor/test_multiproc_executor_timeout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/executor/test_multiproc_executor_timeout.py) | unverified | unverified | unverified | unverified |
| [tests/v1/executor/test_ray_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/executor/test_ray_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/executor/test_vllm_net_devices.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/executor/test_vllm_net_devices.py) | unverified | unverified | unverified | unverified |
| [tests/v1/fault_tolerance/test_fault_tolerance_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/fault_tolerance/test_fault_tolerance_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/extract_hidden_states_integration/test_extraction.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/extract_hidden_states_integration/test_extraction.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/mooncake_integration/test_accuracy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/mooncake_integration/test_accuracy.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_accuracy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_accuracy.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_disagg_accuracy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_disagg_accuracy.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_edge_cases.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_edge_cases.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_mamba_prefix_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_mamba_prefix_cache.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_multi_connector_edge_cases.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_multi_connector_edge_cases.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_nixl_imports.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_nixl_imports.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/nixl_integration/test_spec_decode_acceptance.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/nixl_integration/test_spec_decode_acceptance.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_canonical_mapping.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_canonical_mapping.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_config.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_events.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_events.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_worker.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/offloading_connector/test_worker_metadata.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/offloading_connector/test_worker_metadata.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_bidirectional_kv_transfer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_bidirectional_kv_transfer.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_cache_pollution_prevention.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_cache_pollution_prevention.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_config.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_decode_bench_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_decode_bench_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_error_propagation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_error_propagation.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_example_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_example_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_flexkv_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_flexkv_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_handshake_pp_aggregation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_handshake_pp_aggregation.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_hf3fs_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_hf3fs_client.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_hf3fs_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_hf3fs_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_hf3fs_metadata_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_hf3fs_metadata_server.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_hidden_states_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_hidden_states_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_hma_auto_config.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_hma_auto_config.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_invalid_blocks_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_invalid_blocks_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_kv_connector_lifecycle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_kv_connector_lifecycle.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_lmcache_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_lmcache_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_lmcache_integration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_lmcache_integration.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_connector_hma.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_connector_hma.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_connector_hybrid_mamba.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_connector_hybrid_mamba.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_stats.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_stats.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_store_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_store_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_store_prepare_values.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_store_prepare_values.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_mooncake_store_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_mooncake_store_worker.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_kv_layout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_kv_layout.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_proxy_routing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_proxy_routing.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_routing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_routing.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_routing_fairness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_routing_fairness.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_toy_proxy_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_toy_proxy_server.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_tp_ack.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_tp_ack.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_moriio_unmap.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_moriio_unmap.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_multi_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_multi_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_connector_hma.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_connector_hma.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_desc_geometry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_desc_geometry.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_heartbeat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_heartbeat.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_push_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_push_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_rocm_gpu_mem_diag.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_rocm_gpu_mem_diag.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_nixl_simple_cpu_offload.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_nixl_simple_cpu_offload.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_offloading_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_offloading_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_output_aggregator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_output_aggregator.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_remote_decode_lifecycle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_remote_decode_lifecycle.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_remote_prefill_lifecycle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_remote_prefill_lifecycle.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_scheduler_kv_connector_override.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_scheduler_kv_connector_override.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_tp_mapping.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_tp_mapping.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_connector/unit/test_transfer_topology_sharded.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_connector/unit/test_transfer_topology_sharded.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/policies/test_factory.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/policies/test_factory.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/test_canonical_layout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/test_canonical_layout.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/test_gpu_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/test_gpu_worker.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/test_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/test_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/test_shared_offload_region.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/test_shared_offload_region.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/test_swap_blocks_batch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/test_swap_blocks_batch.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/cpu/test_swap_blocks_triton.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/cpu/test_swap_blocks_triton.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/test_factory.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/test_factory.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/test_file_mapper.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/test_file_mapper.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/p2p/test_data_transport.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/p2p/test_data_transport.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/p2p/test_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/p2p/test_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/p2p/test_sessions.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/p2p/test_sessions.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/p2p/test_zmq_transport.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/p2p/test_zmq_transport.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/test_async_lookup.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/test_async_lookup.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/test_factory.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/test_factory.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/test_fs_tier.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/test_fs_tier.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/test_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/test_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/test_obj_tier.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/test_obj_tier.py) | unverified | unverified | unverified | unverified |
| [tests/v1/kv_offload/tiering/test_tiering_offloading.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/kv_offload/tiering/test_tiering_offloading.py) | unverified | unverified | unverified | unverified |
| [tests/v1/logits_processors/test_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/logits_processors/test_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/v1/logits_processors/test_custom_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/logits_processors/test_custom_offline.py) | unverified | unverified | unverified | unverified |
| [tests/v1/logits_processors/test_custom_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/logits_processors/test_custom_online.py) | unverified | unverified | unverified | unverified |
| [tests/v1/metrics/test_engine_logger_apis.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/metrics/test_engine_logger_apis.py) | unverified | unverified | unverified | unverified |
| [tests/v1/metrics/test_metrics_reader.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/metrics/test_metrics_reader.py) | unverified | unverified | unverified | unverified |
| [tests/v1/metrics/test_perf_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/metrics/test_perf_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/v1/metrics/test_ray_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/metrics/test_ray_metrics.py) | unverified | unverified | unverified | unverified |
| [tests/v1/metrics/test_stats.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/metrics/test_stats.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_head_dtype.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_logprobs.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_logprobs_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_logprobs_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_rejection_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_rejection_sampler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_sampler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_sampling_params_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_sampling_params_e2e.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_thinking_budget_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_thinking_budget_state.py) | unverified | unverified | unverified | unverified |
| [tests/v1/sample/test_topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_topk_topp_sampler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/shutdown/test_delete.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/shutdown/test_delete.py) | unverified | unverified | unverified | unverified |
| [tests/v1/shutdown/test_forward_error.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/shutdown/test_forward_error.py) | unverified | unverified | unverified | unverified |
| [tests/v1/shutdown/test_processor_error.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/shutdown/test_processor_error.py) | unverified | unverified | unverified | unverified |
| [tests/v1/shutdown/test_startup_error.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/shutdown/test_startup_error.py) | unverified | unverified | unverified | unverified |
| [tests/v1/simple_kv_offload/test_hip_mem_ops.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/simple_kv_offload/test_hip_mem_ops.py) | unverified | unverified | unverified | unverified |
| [tests/v1/simple_kv_offload/test_integration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/simple_kv_offload/test_integration.py) | unverified | unverified | unverified | unverified |
| [tests/v1/simple_kv_offload/test_scheduler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/simple_kv_offload/test_scheduler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/simple_kv_offload/test_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/simple_kv_offload/test_worker.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_acceptance_length.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_acceptance_length.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_adaptive_verification.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_adaptive_verification.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_backup_token_async_spec.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_backup_token_async_spec.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dflash2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dflash2.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dflash_causality.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dflash_causality.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dflash_lookahead.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dflash_lookahead.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dflash_prepare_inputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dflash_prepare_inputs.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dspark_topk.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dspark_topk.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dynamic_sd.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dynamic_sd.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_dynamic_sd_cug.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_dynamic_sd_cug.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_eagle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_eagle.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_eagle_draft_attn_metadata.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_eagle_draft_attn_metadata.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_eagle_step_kernel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_eagle_step_kernel.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_extract_hidden_states.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_extract_hidden_states.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_llm_base_proposer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_llm_base_proposer.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_llm_base_proposer_sampling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_llm_base_proposer_sampling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_max_len.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_max_len.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_mtp.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_mtp.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_mtp_structured_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_mtp_structured_output.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_ngram.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_ngram.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_rejection_sampler_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_rejection_sampler_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_request_acceptance.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_request_acceptance.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_speculators_correctness.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_speculators_correctness.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_speculators_eagle3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_speculators_eagle3.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_synthetic_rejection_sampler_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_synthetic_rejection_sampler_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/spec_decode/test_vocab_mapping.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/spec_decode/test_vocab_mapping.py) | unverified | unverified | unverified | unverified |
| [tests/v1/streaming_input/test_async_llm_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/streaming_input/test_async_llm_streaming.py) | unverified | unverified | unverified | unverified |
| [tests/v1/streaming_input/test_gpu_model_runner_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/streaming_input/test_gpu_model_runner_streaming.py) | unverified | unverified | unverified | unverified |
| [tests/v1/streaming_input/test_gpu_model_runner_v2_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/streaming_input/test_gpu_model_runner_v2_streaming.py) | unverified | unverified | unverified | unverified |
| [tests/v1/streaming_input/test_scheduler_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/streaming_input/test_scheduler_streaming.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_backend_guidance.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_backend_guidance.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_backend_xgrammar_stop_tokens.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_backend_xgrammar_stop_tokens.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_mistral_common_tokenizer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_mistral_common_tokenizer.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_outlines_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_outlines_cache.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_reasoning_structured_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_reasoning_structured_output.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_regex_compilation_timeout.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_regex_compilation_timeout.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/structured_output/test_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/structured_output/test_validation.py) | unverified | unverified | unverified | unverified |
| [tests/v1/test_kv_cache_spec_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_kv_cache_spec_registry.py) | unverified | unverified | unverified | unverified |
| [tests/v1/test_oracle.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_oracle.py) | unverified | unverified | unverified | unverified |
| [tests/v1/test_request.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_request.py) | unverified | unverified | unverified | unverified |
| [tests/v1/test_serial_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_serial_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/test_tensor_ipc_queue.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_tensor_ipc_queue.py) | unverified | unverified | unverified | unverified |
| [tests/v1/tracing/test_tracing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/tracing/test_tracing.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_attn_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_attn_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_cp_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_cp_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_dsv4_packed_zeroer_geometry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_dsv4_packed_zeroer_geometry.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_encoder_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_encoder_runner.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_autoregressive_speculator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_autoregressive_speculator.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_bad_words.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_bad_words.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_batch_ordering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_batch_ordering.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_batch_shard.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_batch_shard.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_block_table.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_extract_hidden_states_speculator.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_extract_hidden_states_speculator.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_gumbel_sample.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_gumbel_sample.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_input_batch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_input_batch.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_input_batch_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_input_batch_v2.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_kv_connector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_kv_connector.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_logit_bias.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_logit_bias.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_model_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_model_runner_mm_gather.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner_mm_gather.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_model_runner_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner_v2.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_model_runner_v2_cudagraph_profiling.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner_v2_cudagraph_profiling.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_model_runner_v2_eplb.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner_v2_eplb.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_pcp_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_pcp_manager.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_profiler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_profiler.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_rejection_sampler_chunking.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_rejection_sampler_chunking.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_rejection_sampler_i64.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_rejection_sampler_i64.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_sampler_flags.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_sampler_flags.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_thinking_budget.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_thinking_budget.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_trace_replay.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_warmup_blocks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_warmup_blocks.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_worker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_worker.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_gpu_worker_weight_transfer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_worker_weight_transfer.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_jit_warmup_migration.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_jit_warmup_migration.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_kv_block_zeroer.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_kv_block_zeroer.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_kv_cache_allocation_scope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_kv_cache_allocation_scope.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_late_interaction_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_late_interaction_runner.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_mamba_hybrid_model_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_mamba_hybrid_model_state.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_mamba_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_mamba_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_mixed_warmup_gate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_mixed_warmup_gate.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_mrope_prompt_embeds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_mrope_prompt_embeds.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_prompt_embeds_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_prompt_embeds_state.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_sleep_mode_backend.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_sleep_mode_backend.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_worker_memory_snapshot.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_worker_memory_snapshot.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_workspace.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_workspace.py) | unverified | unverified | unverified | unverified |
| [tests/v1/worker/test_xpu_model_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_xpu_model_runner.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>tests/weight_loading</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/weight_loading/test_weight_loading.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/weight_loading/test_weight_loading.py) | unverified | unverified | unverified | unverified |

</details>

## Official examples

Rows identify pinned files or explicitly bounded test subsets, not whole-library support. A module row does not mean all its nodes or devices passed. Expand a directory to inspect each target.

<details>
<summary>examples/applications</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/applications/api_server/client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server/client.py) | unverified | unverified | unverified | unverified |
| [examples/applications/api_server/server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server/server.py) | unverified | unverified | unverified | unverified |
| [examples/applications/chatbot/gradio_openai_chatbot_webserver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot/gradio_openai_chatbot_webserver.py) | unverified | unverified | unverified | unverified |
| [examples/applications/chatbot/gradio_webserver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot/gradio_webserver.py) | unverified | unverified | unverified | unverified |
| [examples/applications/rag/retrieval_augmented_generation_with_langchain.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag/retrieval_augmented_generation_with_langchain.py) | unverified | unverified | unverified | unverified |
| [examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py) | unverified | unverified | unverified | unverified |
| [examples/applications/chatbot/streamlit_openai_chatbot_webserver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot/streamlit_openai_chatbot_webserver.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/basic</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Offline generation / 离线生成](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | unverified | unverified | unverified | unverified |
| [Offline chat / 离线聊天](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | unverified | unverified | unverified | unverified |
| [HTTP chat / 聊天服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | unverified | unverified | unverified | unverified |
| [HTTP completions / 补全服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | unverified | unverified | unverified | unverified |
| [examples/basic/offline_inference/basic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/basic.py) | unverified | unverified | unverified | unverified |
| [examples/basic/offline_inference/classify.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/classify.py) | unverified | unverified | unverified | unverified |
| [examples/basic/offline_inference/embed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/embed.py) | unverified | unverified | unverified | unverified |
| [examples/basic/offline_inference/score.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/score.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/deployment</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/deployment/async_llm_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py) | unverified | unverified | unverified | unverified |
| [examples/deployment/llm_engine_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py) | unverified | unverified | unverified | unverified |
| [examples/deployment/sagemaker-entrypoint.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/disaggregated</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_encoder/disagg_1e1pd_example.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder/disagg_1e1pd_example.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_serving/kv_events.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/kv_events.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/ec_both_encoder/ec_both_encoder.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder/ec_both_encoder.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/example_connector/decode_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector/decode_example.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/example_connector/prefill_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector/prefill_example.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/kv_load_failure_recovery_offline/decode_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline/decode_example.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/kv_load_failure_recovery_offline/prefill_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline/prefill_example.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache/cpu_offload_lmcache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache/cpu_offload_lmcache_mp.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache_mp.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_proxy_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_proxy_server.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_vllm_launcher.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_vllm_launcher.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/mooncake_connector/run_mooncake_connector.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector/run_mooncake_connector.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/example_connector/run.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector/run.sh) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/kv_load_failure_recovery_offline/run.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline/run.sh) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/features</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Data parallel / 数据并行](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/automatic_prefix_caching/prefix_caching_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching/prefix_caching_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/batch_invariance/reproducibility_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance/reproducibility_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/context_extension/context_extension_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension/context_extension_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/data_parallel/multi_instance_data_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/multi_instance_data_parallel.py) | unverified | unverified | unverified | unverified |
| [examples/features/kv_events/kv_events_subscriber.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events/kv_events_subscriber.py) | unverified | unverified | unverified | unverified |
| [examples/features/logits_processor/custom.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/custom.py) | unverified | unverified | unverified | unverified |
| [examples/features/logits_processor/custom_req.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/custom_req.py) | unverified | unverified | unverified | unverified |
| [examples/features/logits_processor/custom_req_init.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/custom_req_init.py) | unverified | unverified | unverified | unverified |
| [examples/features/lora/lora_with_quantization_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora/lora_with_quantization_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/lora/multilora_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora/multilora_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/pause_resume/data_parallel_pause_resume.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume/data_parallel_pause_resume.py) | unverified | unverified | unverified | unverified |
| [examples/features/pause_resume/pause_resume_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume/pause_resume_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/profiling/run_one_batch_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling/run_one_batch_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/profiling/simple_profiling_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling/simple_profiling_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py) | unverified | unverified | unverified | unverified |
| [examples/features/prompt_embed/prompt_embed_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed/prompt_embed_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/reset_kv/reset_kv_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv/reset_kv_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/sharded_state/load_sharded_state_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state/load_sharded_state_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/sharded_state/save_sharded_state_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state/save_sharded_state_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/speculative_decoding/mlpspeculator_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/mlpspeculator_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/speculative_decoding/spec_decode_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/spec_decode_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/structured_outputs/structured_outputs_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs/structured_outputs_client.py) | unverified | unverified | unverified | unverified |
| [examples/features/structured_outputs/structured_outputs_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs/structured_outputs_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/tensorize_vllm_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | unverified | unverified | unverified | unverified |
| [examples/features/torchrun/torchrun_dp_example_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun/torchrun_dp_example_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/torchrun/torchrun_example_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun/torchrun_example_offline.py) | unverified | unverified | unverified | unverified |
| [examples/features/speculative_decoding/extract_hidden_states_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/extract_hidden_states_offline.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/generate</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/generate/batched_chat_completions_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/audio_language_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/audio_language_offline.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/encoder_decoder_multimodal_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/encoder_decoder_multimodal_offline.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/mistral-small_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/mistral-small_offline.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/qwen2_5_omni/only_thinker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/qwen2_5_omni/only_thinker.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/qwen3_omni/only_thinker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/qwen3_omni/only_thinker.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/vision_language_multi_image_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/vision_language_multi_image_offline.py) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal/vision_language_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/vision_language_offline.py) | unverified | unverified | unverified | unverified |
| [examples/generate/qwen_1m_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/qwen_1m_offline.py) | unverified | unverified | unverified | unverified |
| [examples/generate/trace_replay_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/observability</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/observability/metrics/offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics/offline.py) | unverified | unverified | unverified | unverified |
| [examples/observability/opentelemetry/dummy_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry/dummy_client.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/pooling</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/pooling/classify/classification_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/classification_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/classify/vision_classification_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/embed_jina_embeddings_v3_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embed_jina_embeddings_v3_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/embed_matryoshka_fy_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embed_matryoshka_fy_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/embedding_requests_base64_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embedding_requests_base64_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/embedding_requests_bytes_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embedding_requests_bytes_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/openai_embedding_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_client.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/openai_embedding_long_text/client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text/client.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/openai_embedding_long_text/service.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text/service.sh) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/openai_embedding_matryoshka_fy_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_matryoshka_fy_client.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/vision_embedding_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed/vision_embedding_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/plugin/prithvi_geospatial_mae_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin/prithvi_geospatial_mae_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/plugin/prithvi_geospatial_mae_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin/prithvi_geospatial_mae_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/reward/sequence_reward_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/sequence_reward_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/reward/sequence_reward_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/sequence_reward_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/reward/token_reward_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/reward/token_reward_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/cohere_rerank_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/cohere_rerank_client.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/colbert_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colbert_rerank_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/colmodernvbert_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colmodernvbert_rerank_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/colqwen3_5_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colqwen3_5_rerank_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/colqwen3_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colqwen3_rerank_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/convert_model_to_seq_cls.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/convert_model_to_seq_cls.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/qwen3_reranker_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/qwen3_reranker_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/qwen3_reranker_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/qwen3_reranker_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/rerank_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/rerank_api_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/score_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/score_api_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/using_template_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/using_template_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/using_template_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/using_template_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/vision_rerank_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/vision_rerank_api_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/vision_reranker_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/vision_reranker_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/score/vision_score_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/vision_score_api_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_classify/forced_alignment_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_classify/forced_alignment_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_classify/ner_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/ner_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_classify/ner_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/ner_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed/colqwen3_token_embed_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/colqwen3_token_embed_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed/jina_embeddings_v4_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/jina_embeddings_v4_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed/jina_reranker_v3_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/jina_reranker_v3_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed/jina_reranker_v3_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/jina_reranker_v3_online.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed/multi_vector_retrieval_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/multi_vector_retrieval_offline.py) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed/multi_vector_retrieval_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/multi_vector_retrieval_online.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/ray_serving</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/ray_serving/elastic_ep/bench.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep/bench.sh) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/elastic_ep/scale.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep/scale.py) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/elastic_ep/serve_deepseek_v2.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep/serve_deepseek_v2.sh) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/ray_serve_deepseek.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/ray_serve_deepseek.py) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/batch_llm_inference.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/multi-node-serving.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/multi-node-serving.sh) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/run_cluster.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/run_cluster.sh) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/reasoning</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py) | unverified | unverified | unverified | unverified |
| [examples/reasoning/openai_chat_completion_with_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_chat_completion_with_reasoning.py) | unverified | unverified | unverified | unverified |
| [examples/reasoning/openai_chat_completion_with_reasoning_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_chat_completion_with_reasoning_streaming.py) | unverified | unverified | unverified | unverified |
| [examples/reasoning/openai_responses_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_responses_client.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/rl</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/rl/rlhf_http_ipc.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_http_ipc.py) | unverified | unverified | unverified | unverified |
| [examples/rl/rlhf_http_nccl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_http_nccl.py) | unverified | unverified | unverified | unverified |
| [examples/rl/rlhf_ipc_fsdp_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_ipc_fsdp_ep.py) | unverified | unverified | unverified | unverified |
| [examples/rl/rlhf_nccl_fsdp_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_nccl_fsdp_ep.py) | unverified | unverified | unverified | unverified |
| [examples/rl/rlhf_sharded_rdt_small_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_sharded_rdt_small_ep.py) | unverified | unverified | unverified | unverified |
| [examples/rl/rlhf_sparse_nccl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_sparse_nccl.py) | unverified | unverified | unverified | unverified |
| [examples/rl/routed_experts_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py) | unverified | unverified | unverified | unverified |
| [examples/rl/skip_loading_weights_in_engine_init.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py) | unverified | unverified | unverified | unverified |
| [examples/rl/rlhf_async_new_apis.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_async_new_apis.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/scale_out</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/scale_out/example_mm_serve.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out/example_mm_serve.py) | unverified | unverified | unverified | unverified |
| [examples/scale_out/token_generation_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out/token_generation_client.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/speech_to_text</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/speech_to_text/openai/openai_transcription_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai/openai_transcription_client.py) | unverified | unverified | unverified | unverified |
| [examples/speech_to_text/openai/openai_translation_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai/openai_translation_client.py) | unverified | unverified | unverified | unverified |
| [examples/speech_to_text/realtime/openai_realtime_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime/openai_realtime_client.py) | unverified | unverified | unverified | unverified |
| [examples/speech_to_text/realtime/openai_realtime_microphone_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime/openai_realtime_microphone_client.py) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>examples/tool_calling</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [examples/tool_calling/chat_with_tools_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/chat_with_tools_offline.py) | unverified | unverified | unverified | unverified |
| [examples/tool_calling/openai_chat_completion_client_with_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools.py) | unverified | unverified | unverified | unverified |
| [examples/tool_calling/openai_chat_completion_client_with_tools_required.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools_required.py) | unverified | unverified | unverified | unverified |
| [examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py) | unverified | unverified | unverified | unverified |
| [examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py) | unverified | unverified | unverified | unverified |
| [examples/tool_calling/openai_responses_client_with_mcp_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py) | unverified | unverified | unverified | unverified |
| [examples/tool_calling/openai_responses_client_with_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_tools.py) | unverified | unverified | unverified | unverified |

</details>

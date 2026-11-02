# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

先看实际执行的测试及其范围。Adapter host 单测检查注册、版本与工具，可运行 `python tools/run_host_tests.py`；它们不证明 CPU 模型推理。下列官方记录只绑定原记录的源码基线，不代表之后每次安装均已重验。执行命令、节点和基线提交见[测试与验证](testing.md)。

| 官方测试分组 | Jittor 通过 / 失败 / 跳过 | 原生 PyTorch 通过 / 失败 / 跳过 | 验证范围 |
|---|---|---|---|
| 参数与数据结构 | 71 / 0 / 0 | 71 / 0 / 0 | host 契约，不是模型前向 |
| 输出契约与比较计数 | 14 / 0 / 0 | 14 / 0 / 0 | 混合 CPU 结构与 RTX 4090 CUDA 运算；并非每个节点都是 CUDA 数值测试 |

两侧执行的是同一组选定节点，不能相加为两倍能力数。相同官方断言通过，不等于完整中间张量对拍；收集文件数、skip、xfail 和发现条目都不是通过数。[原始证据](../support/results.json)保留，本页调整不新增设备执行结论。

## 什么才算验证通过？

“未验证”表示缺少与功能、版本、模型/输入、dtype、芯片及所需验收深度匹配的证据：可能未运行、仅有 host 测试、数值覆盖不足，或旧证据需要重验。它不等于“未支持”。运行不报错最多证明 L1。

| 深度 | 通过标准 |
|---|---|
| Host 契约 | 工具、注册和受控 fixture 的断言通过，不授予模型或设备支持。 |
| L1：可运行 | 真实官方 API 在实际设备完成指定工作负载，并检查输出、shape、dtype；仅导入或收集不足。 |
| L2：数值一致 | 与独立原生 PyTorch 对拍：相同上游版本、checkpoint、全部参数/buffer、输入、seed、dtype 和设备。比较前向输出/logits/loss；声明可微或训练能力时，还需比较所有相关输入梯度与参数梯度。 |
| L3：可训练 | 在 L2 上增加多步优化，比较 loss、参数和优化器状态轨迹；声称支持保存/恢复时还需检查 checkpoint。仅 loss 下降不够。 |
| L4：性能验收 | 先满足正确性；在真实尺寸、batch 和相同配置下，对指定基线比较同步、预热后的延迟/吞吐及峰值显存，事先声明达标阈值。仅记录耗时不算性能达标。 |

数值“一致”使用事先声明的 dtype/工作负载对应 atol、rtol 和误差统计，同时检查缺失梯度（None 与零梯度）、NaN/Inf 分布及有限值；默认不要求逐位相同。离散输出、mask、shape 等另作精确断言。纯推理或不可微功能可说明原因后将反向标为不适用，不能因此声称反向已支持。vLLM 按场景比较 logits/logprobs、缓存和状态转换；只看生成文本相同不够。

每一级都必须确认真实设备执行、无静默 fallback，不把设备验证放到最后才做。CPU 对原生 CPU；每种加速卡对同一硬件上的原生后端。父进程探针不能证明 worker 或每个测试节点的放置；CUDA、ROCm、Ascend 独立验收，声称多卡时还需注明拓扑。

新增支持前，应明确目标等级、测试节点、模型/输入尺寸、dtype、容差、硬件、版本/源码身份和限制。数值推理通常需 L2，训练需 L3，性能声明另需 L4。这是验收要求，不表示相应 harness 已实现或已执行。

| 页面状态 | 含义 |
|---|---|
| 通过 / supported / bounded_pass | 仅记录的断言在记录硬件上通过。旧行不自动升级为 L2、L3 或完整模型支持，需查看原证据与限制。 |
| 部分 | 仅明确列出的子集通过，需列出剩余缺口。 |
| 未验证 | 缺少所需组合或深度的充分证据。 |
| 未支持 | 已确认缺少能力，需有原因或复现。 |
| 阻塞 / 运行失败 | 单独记录环境前置或失败断言，均不能计为通过。 |
| 不适用 | 该检查不适用于所声明功能，需解释原因；不算通过。 |

## 支持表

单测合并为一项，具体节点和执行范围见链接中的测试说明。“部分”表示已有选定断言通过，尚不代表全套单测通过；example 按任务目录汇总；具体脚本和模型/后端变体保留在链接目录与逐目标记录中。

示例任务按事先选定的代表配置验收，不要求目录下所有脚本都运行。记录实际脚本、模型、精度和芯片；未选配置或硬件不足的配置保留未验证，不阻塞已选配置验收。表中的“部分”描述覆盖范围，不等于代表配置验收失败，已测结果也不外推到其他模型或芯片。

| 项目 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | 部分 | 部分 | 未验证 | 未验证 |
| [examples/applications/api_server](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/chatbot](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/rag](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/basic/offline_inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/basic/online_serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/deployment](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_encoder](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/ec_both_encoder](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/example_connector](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/flexkv_connector](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/kv_load_failure_recovery_offline](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/mooncake_connector](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/automatic_prefix_caching](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/batch_invariance](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/context_extension](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/data_parallel](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/kv_events](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/logits_processor](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/lora](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/pause_resume](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/profiling](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/prompt_embed](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/reset_kv](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/sharded_state](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/speculative_decoding](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/structured_outputs](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/tensorize_vllm_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/torchrun](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/observability/metrics](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/observability/opentelemetry](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/classify](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/plugin](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/reward](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_classify](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/elastic_ep](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/reasoning](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scale_out](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/speech_to_text/openai](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/speech_to_text/realtime](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling) | 未验证 | 未验证 | 未验证 | 未验证 |

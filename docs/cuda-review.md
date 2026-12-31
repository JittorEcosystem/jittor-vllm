# CUDA 验收进度 · RC1 · vLLM 0.29.0

[中文](cuda-review.md) · [English](cuda-review.en.md) · [发布基线](support.md)

截至 2027-01-01，**17/69 项**在约定范围内通过，其中 14 项直接实测、3 项经复核继承。另有 16 项只完成了部分配置。

RC1 使用独立的框架、适配器和 Core 构建。此页不改变 main 的安装版本或通过状态。历史列记录旧版已通过的范围。横线表示本次没有可引用的通过记录，可能尚未测试、待核或失败。

历史 36 项按原验收范围统计。入口按脚本和配置去重，实测 55 条、继承 13 条。部分入口由多项共用。eager 表示显式关闭编译，不能据此推断默认编译、设备图或性能。

**开发包历史入口覆盖**　同一个开发包已跑通 68/76 个历史入口，覆盖 31/36 组的全部历史脚本。共用脚本去重后为 63/71 个。这里只统计已核对的功能范围，不计入 RC1，也不代表默认编译、全部模型或性能通过。

| 编号 | 官方任务 | 历史通过 | RC1 | RC1 已核配置数 | Dev 历史入口 |
|---:|---|---|---|---:|---:|
| 1 | 单测 | 部分节点 | 部分继承 | — | — |
| 2 | [离线推理](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference) | 原范围通过 | 部分通过 （见下） | 6 | 5/5 |
| 3 | [在线推理服务](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving) | 原范围通过 | 实测通过 | 2 | 2/2 |
| 4 | [批量对话接口](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py) | 原范围通过 | 部分通过，另有失败 | 1 | 1/1 |
| 5 | [OpenAI Batch 文件推理](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch) | 原范围通过 | 实测通过 | 1 | 1/1 |
| 6 | [结构化输出](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs) | 原范围通过 | 部分通过 | 1 | 2/2 |
| 7 | [工具调用](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling) | 部分入口 | 部分通过，另有失败 | 3 | — |
| 8 | [推理模型输出](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning) | 原范围通过 | 实测通过 | 4 | 4/4 |
| 9 | [LoRA 适配器推理](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora) | — | — | — | — |
| 10 | [多模态生成](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal) | — | — | — | — |
| 11 | [文本向量提取](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed) | 原范围通过 | 部分通过 （见下） | 10 | 9/10 |
| 12 | [匹配评分与重排](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score) | — | 部分通过 | 4 | — |
| 13 | [自动前缀缓存](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching) | 原范围通过 | 有失败记录 | — | 2/2 |
| 14 | [推测解码](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding) | 部分入口 | 部分通过 | 1 | — |
| 15 | [长上下文扩展](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension) | — | — | — | — |
| 16 | [聊天机器人](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot) | 原范围通过 | 实测通过 | 3 | 3/3 |
| 17 | [检索增强生成](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag) | 原范围通过 | 实测通过 | 2 | 0/2 |
| 18 | [API 服务示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server) | — | — | — | — |
| 19 | [图像与多模态向量提取](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py) | 原范围通过 | 部分通过 | 1 | 1/1 |
| 20 | [长文本分块向量提取](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text) | 原范围通过 | 继承通过 | 2 | 2/2 |
| 21 | [序列分类](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify) | 原范围通过 | 部分通过 | 1 | 1/1 |
| 22 | [图像分类](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py) | — | — | — | — |
| 23 | [序列奖励评分](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward) | 原范围通过 | 部分通过，另有失败 | 2 | 4/4 |
| 24 | [逐 Token 奖励评分](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py) | 原范围通过 | 有失败记录 | — | 1/1 |
| 25 | [语音转写与翻译](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai) | 原范围通过 | 实测通过 | 2 | 0/2 |
| 26 | [实时语音识别](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime) | 原范围通过 | — | — | 0/2 |
| 27 | [提示词向量输入](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed) | 原范围通过 | 部分通过 | 2 | 2/2 |
| 28 | [自定义 logits 处理](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor) | 原范围通过 | 有失败记录 | — | 3/3 |
| 29 | [暂停与恢复生成](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume) | 原范围通过 | — | — | 2/2 |
| 30 | [重置 KV 缓存](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv) | 原范围通过 | 部分通过 | 1 | 1/1 |
| 31 | [分片权重保存与加载](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state) | — | — | — | — |
| 32 | [MCP 工具调用](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py) | — | — | — | — |
| 33 | [异步流式推理引擎](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py) | 原范围通过 | 实测通过 | 1 | 1/1 |
| 34 | [同步推理引擎接入](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py) | 原范围通过 | 部分通过 （见下） | 1 | 1/1 |
| 35 | [推理指标监控](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics) | 原范围通过 | 部分通过 （见下） | 1 | 1/1 |
| 36 | [推理日志配置](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md) | 原范围通过 | 继承通过 | 2 | 1/1 |
| 37 | [Prometheus 与 Grafana 监控部署](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/prometheus_grafana) | 原范围通过 | 实测通过 | 2 | 1/1 |
| 38 | [推理监控面板](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/dashboards) | 原范围通过 | 实测通过 | 4 | 3/3 |
| 39 | [数据并行推理](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel) | — | — | — | — |
| 40 | [多进程推理启动](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun) | — | — | — | — |
| 41 | [Ray 批量离线推理](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py) | — | — | — | — |
| 42 | [Ray 推理服务](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving) | — | — | — | — |
| 43 | [推理服务横向扩展](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out) | 原范围通过 | 实测通过 （见下） | 2 | 2/2 |
| 44 | [Kubernetes Helm 部署](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/chart-helm) | — | — | — | — |
| 45 | [训练与推理之间的权重同步](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl) | — | — | — | — |
| 46 | [预填充与解码分离服务](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving) | — | — | — | — |
| 47 | [编码器分离部署](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder) | — | — | — | — |
| 48 | [LMCache KV 缓存卸载](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py) | — | — | — | — |
| 49 | [LMCache KV 缓存共享](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py) | — | — | — | — |
| 50 | [LMCache 预填充与解码分离](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1) | — | — | — | — |
| 51 | [Mooncake 缓存接入](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector) | — | — | — | — |
| 52 | [FlexKV 缓存接入](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector) | — | — | — | — |
| 53 | [弹性专家并行服务](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep) | — | — | — | — |
| 54 | [SageMaker 服务部署](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh) | 原范围通过 | 实测通过 | 1 | 1/1 |
| 55 | [Token 与多向量提取](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed) | — | — | — | — |
| 56 | [命名实体识别](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify) | 原范围通过 | 继承通过 | 4 | 4/4 |
| 57 | [语音文本强制对齐](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py) | 原范围通过 | 实测通过 | 1 | 1/1 |
| 58 | [解码轨迹回放](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py) | 原范围通过 | 部分通过，另有失败 | 1 | 1/1 |
| 59 | [推理性能分析](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling) | — | — | — | — |
| 60 | [批次变化下的结果一致性](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance) | — | 部分通过 | 1 | — |
| 61 | [缓存事件订阅](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events) | 原范围通过 | 实测通过 | 1 | 1/1 |
| 62 | [分布式链路追踪](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry) | 原范围通过 | 实测通过 | 1 | 1/1 |
| 63 | [MoE 专家路由采集](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py) | — | — | — | — |
| 64 | [延迟加载推理权重](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py) | — | — | — | — |
| 65 | [缓存加载失败恢复](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline) | — | — | — | — |
| 66 | [编码缓存读写复用](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder) | 原范围通过 | — | — | 0/1 |
| 67 | [缓存连接器示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector) | 原范围通过 | — | — | 3/3 |
| 68 | [模型权重序列化](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | — | — | — | — |
| 69 | [池化处理插件](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin) | — | — | — | — |

## 历史通过但 RC1 尚未完整确认

| 编号 | 缺口与定向复验 |
|---:|---|
| 2 | RC1 通过 6 个 eager 配置。向量入口仍依赖开发版修复。开发版保留旧回放开关时，生成、对话和 OPT 共 29 个请求的 464 个 token 一致。同一套新开发包分别通过 E5-small-v2 的 V1、V2 eager 对照。两组使用相同的 4 条输入，各输出 384 维向量，最大绝对误差分别为 0.000087 和 0.000090（四舍五入）。 |
| 4 | 开发版批量对话 9/9 输出一致，两端各回放 525 次。 |
| 6 | 开发版 Qwen3-0.6B 的 4 种约束均通过，两端各回放 180 次。未覆盖原例 3B 权重。 |
| 11 | 开发包在 eager 下通过 Jina 普通向量、压缩向量和在线接口的双端对照。原包默认编译在读取张量尺寸时失败。加上编译和嵌入层修复后，普通向量已验证图回放，压缩向量的图回放仍待验证。视觉入口与 #19 共用。 |
| 13 | RC1 两个示例都在编译时丢失张量共享存储关系。还需验证缓存命中与输出。另一个开发版用 Qwen3-0.6B FP32 验证了缓存命中，双端 11 个请求的 344 个 token 一致，各回放完整图 243 次、分段图 29 次，未记录回退。原示例权重仍待验证。 |
| 19 | 开发版和原版均完成 3 个视觉模型请求，各注册 58 个图。请求长度超过默认上限，两端都没有实际回放。 |
| 21 | 普通分类已过，视频分类缺模型与输入的配套验证。 |
| 23 | 开发版逐 token 的离线和在线结果已匹配，仍需统一版本验证。 |
| 24 | 与 #23 共用逐 token 离线入口，复用该次验证。 |
| 26 | 两条实时语音入口涉及张量布局变化，保留原生对照。 |
| 27 | 开发版按默认编译配置完成离线和在线验证，输出一致，两端分别回放 30 次和 10 次。RC1 尚未通过相同配置。 |
| 28 | RC1 三个示例都在编译时失败。修复版与原版 12 条输出一致，三个脚本均有实际回放。 |
| 29 | 离线与四路并行分别验证。旧并行测试依赖额外分布式补丁，RC1 曾触发显存保护。 |
| 30 | 开发版两端各回放 268 次。5 条序列有 4 条一致，另 1 条随机采样有差异。 |
| 34 | 开发版引擎接口 4/4 输出一致，两端各回放 44 次。 |
| 35 | 开发版指标示例 4/4 输出一致，两端各回放 44 次。 |
| 58 | RC1 默认捕获失败。修复版两种请求的 token 一致，双方各回放 14 次，概率和排序仍有差异。 |
| 66 | 编码缓存已采集误差，依赖单独的旋转编码和计算补丁。 |
| 67 | RC1 已记录缓存命中和加载，但四条请求的首个生成 token 均与原版不同。独立开发版的 8 条输出文本和 token 一致，两端各记录 4 次外部缓存命中。扣除共享前缀后各仅 2 次新增命中，跨端缓存文件字节仍有差异。 |

## 范围与限制

- 单测按原始节点去重。历史多版本、多后端至少通过 35,860 个，其中 23,313 个有完整 CUDA 证据。RC1 已复核继承 170 个节点，未将历史总数计入。
- #4 的 eager 配置通过 5 次 HTTP 请求、9 条输出和 4 个整数字段的对照。RC1 默认完整图捕获失败。#7 部分客户端已过，另一次工具调用测试超出显存限制，Jittor 引擎退出异常。
- #11 的 Jina v3 在线请求输出 32 维向量。#30 重置缓存后，贪心生成的两条序列一致，随机采样的三条有差异。#60 的 Qwen3 测试 12 组文本和 token 一致。以上只覆盖指定的 eager 配置。
- #23 的序列评分结果不涵盖逐 token 评分。#23/#24 涉及的逐 token 路径未满足原精确比较要求，离线、在线最大绝对误差分别约为 0.000060 和 0.000131。 单独的开发版修复在离线 26 行和在线 20 行均与 Native 完全一致，尚未纳入 RC1。
- 下列开发版结果来自同一份注意力代码，使用独立构建的 Core。#4、#6、#30、#34、#35 使用指定模型和资源参数，保留默认编译。#23/#24 另验 eager。各项只覆盖注明的入口，未计入 RC1，也未宣称性能或数值完全等价。
- 其他候选的整模记录中，E5、Jina 和 BGE 默认采用分段图，Qwen3 采用混合图。显式 eager 关闭编译和设备图。尚无足够整模证据确认 STOCK_TORCH_COMPILE、DYNAMO_TRACE_ONCE、纯 FULL 或 FULL_DECODE_ONLY。
- 与 #2 向量复验相同的开发包还通过了 #11 的长文本服务和客户端对照。E5-small-v2 在 V1 eager 下完成 9 次请求，分成 94 块，最长输入 14,002 个 token。17 条向量的最大绝对误差约为 0.000090，未记录回退。该范围不含示例默认的大模型或默认编译。
- #39 的离线数据并行脚本在独立开发版上用 Granite 3.1 1B-A400M、FP16、两卡、eager 和专家并行完成 400 条请求。两端输入一致，随机采样时 372 条输出文本及 token 完全相同，另 28 条均达到设定长度。未记录回退。未验证默认模型、多实例脚本或整体质量等价。
- #11 在独立开发环境用 Jina v3 的 6 个原始输入运行默认编译。普通向量输出为 6×1024，最大绝对误差约 0.000027。Native 和 Jittor 均执行 VLLM_COMPILE 和 PIECEWISE，各注册 4 档、回放 25 次，未记录计算回退。结果限于带修复的环境。
- #11 的 Jina v3 压缩向量输出为 6×32，最大绝对误差约 0.000072。两端均注册 4 档分段图，Native 回放 25 次，Jittor 本次回放 0 次。数值对照通过，Jittor 图回放待验证。以上两项均未计入 RC1。
- 12 月 30 日的同一开发包完成了 #2 的 6 个 eager 入口（含分类）对照。E5 离线请求返回 4 个 384 维向量，最大绝对误差约 0.00009。#11 的 E5 在线客户端及两种传输入口也通过对照，后两项共 45 次请求。按实际安装包复核了旧脚本报错的版本标识。以上均为 FP32 eager 范围，不覆盖默认编译或图像输入。
- #67 在同一开发包上通过 Qwen3-0.6B 的原始 10 项检查。两端各有 4 次外部缓存命中，均实际加载了 56 个缓存文件。若另要求每条请求都新增加载，只有 2/4 满足。该范围使用 FP32 eager 和 Triton Attention。
- 开发包的 #11 已核对 9/10 个历史入口。与 #19 共用的离线图像脚本用 Qwen3-VL-2B-Instruct 转为向量模式，BF16 eager，两端各得到 3 个 2048 维有限向量。在线图像入口另加修复才通过，未计入这 9 项。未验证原生向量模型的默认路径。
- 开发包 #16 的三个聊天脚本通过本机界面回调和真实服务检查，使用 Qwen3-0.6B FP32 eager。七次请求的首步分数有六次完全一致，旧版 Gradio 第二轮最大绝对差约 0.00536。未检查浏览器渲染或公网分享。
- 同一开发包通过 #23 的四个 FP32 eager 奖励评分脚本，逐词及整句评分的离线和在线结果与原版一致。#36 的四种日志配置均通过原始条件及服务可用性检查。
- 开发包 #61 的缓存事件字段及 7 次生成请求的文本和词元均一致。#62 通过全部 10 项追踪协议检查。两项使用 FP32 eager，不计作默认编译或性能验收。
- 开发包 #54 以 Qwen3-0.6B FP32 eager 运行官方本地 SageMaker 入口，文本补全及对话各测流式与非流式。两端 52 个词元和文本一致，返回的概率分数有差异。所有进程正常退出。未在云上部署。
- 开发包 #3 在 eager 模式下运行补全、聊天的流式与非流式客户端，双端 6 条结果的文本和词元均相同。原版服务和子进程正常退出，额外的空卡检查因其他进程在场失败。仅记录原客户端功能，不含默认编译或性能。
- 开发包 #56 已测离线和在线实体识别。两端 14 个标签一致，518 个分数的最大绝对差约为 0.000026。这两项均使用 FP32 eager，不含语音对齐。
- 开发包 #29 的 OPT-125M 单卡 FP16 eager 暂停和恢复功能通过，两端各生成 30 个词元。输出序列不同，跨暂停的词元间隔为原版 3.041 秒、Jittor 26.306 秒。未验证性能对等或多卡路径。
- 另一个隔离候选在 #66 以 FP16 eager 完成 8 个图像请求，重启服务后各自从磁盘读回两次缓存。两端 8 条原始文本均有差异，重启后 2 条中 1 条词元序列相同。仅验证选定请求的缓存流程，未签收模型质量或完整功能。
- 开发版 #8 完成 4 个推理脚本，9 次请求中 6 次的输出词元完全一致。另一次 128 词元对照中，对数概率最大绝对差为 0.01203。保留不同输出，未据此认定全面数值一致。
- 开发版 #12 的 Qwen3 离线重排在 CUDA FP32 eager 下完成两条评分，最大绝对差小于 0.000002。分类模型转换另做 CPU 对照，不能代替 GPU 评分或其他入口。
- 开发版 #15 配置了 131072 的上下文上限，实际输入 37 个词元，两端输出的 12 个词元一致。未测满长度。#31 分片保存和加载的 16 个分片内容对照通过，16 个输出词元一致。两项均仅记录功能范围。
- #17 使用含额外矩阵乘法修复的独立版本。LangChain 文本模式和 LlamaIndex 的 6 次问答中，检索结果和回答词元一致。此结果不计入未加修复的开发包。
- 开发包 #56 已完成实体识别及语音对齐的在线和离线脚本。对齐样例用 5 秒静音和两个单词，两端时间戳及 73 个最大分值位置一致。每个入口比较 365000 个分数，最大绝对差低于 0.000277。未测试真实语音准确率。
- #66 在另一个整合安装包上再次完成 8 张图片请求及两次磁盘缓存读取。首次服务的 8 条文本均有差异，重启后两条中仅一条词元相同。仅确认缓存流程，不主张输出质量一致。
- 开发包 #37 在独立部署的 Prometheus 和 Grafana 上满足原 11 项条件，27 个面板查询都有数据。4 条请求的文字和词元相同，首步 151936 个分数相同。未覆盖 Docker 部署。
- 开发包 #29 的四卡暂停和恢复也已完成，43 个流式事件的文本一致。恢复接口返回后，原版约 0.009 秒再次输出，Jittor 约 22.535 秒。程序没有记录词元编号。此结果只确认调度功能。
- #56 与 #57 共用离线语音对齐脚本，复用同一份实测记录。在各自后端内，在线和离线的 365000 个分数全部一致。
- 开发包 #12 另测了 BGE 的两个在线重排客户端。三个请求的排序一致，9 个分数最大绝对差小于 0.000001，原始模型输出最大绝对差约 0.0010934。
- 开发包 #5 的四种批处理方式均通过 FP32 eager 验证。复用同卡原版对照，8 条输出文本和 32 个生成词元一致。所选词元和前两名的对数概率最大绝对差分别约为 0.005468 和 0.016814。
- 开发包 #43 已核对单卡文本 HTTP 客户端。FP32 eager 下，16 个生成词元和首步 151936 个分数完全一致。此记录不包括多模态服务或多机测试。
- 开发包 #12 的 E5 在线评分使用 FP32 eager。三个请求共五个分数，最大绝对差小于 0.000014。九条 384 维向量的最大绝对差小于 0.000089。
- 开发包 #38 以 FP32 eager 执行，4 条输出的文字和词元均一致。Grafana 的 70 条查询和 Perses 的 86 条查询均通过。Perses 直接提交原文件返回 HTTP 400，按约定的 API 格式封装后导入成功。修正 Grafana 插件目录后复用了本次采集的数据。
- 开发包 #12 新增 ColBERT 在线重排与评分。FP32 eager 下六个分数的最大绝对差小于 0.000064，排序一致。该组已覆盖 15 个入口中的 7 个，包含一个单独核验的 CPU 模型转换入口。
- 开发包 #55 覆盖六个入口中的 E5 离线和在线检索。FP32 eager 下，两端 30 × 384 的向量矩阵最大绝对差小于 0.000142。两种入口的 MaxSim 排序均一致，分数最大绝对差小于 0.000208。此记录不含 Jina。
- #10 的两个 Whisper-tiny 离线入口使用带零丢弃率修复的独立候选，FP16 eager，缓存 256 MiB。三个音频结果中两个文本和词元完全相同，另一个从第 31 个词元开始不同。首步 51,865 个分数的最大绝对差为 0.0078125。两端正常退出，Jittor 无回退。仅记录该修复候选的功能。
- 开发包 #55 新增 Jina v3 离线和在线入口，连同 E5 已覆盖六个入口中的四个。FP32 eager 下显式指定 512 MiB 缓存，离线 12 个分数与在线 4 个分数的排序均一致，最大绝对差分别小于 6×10⁻⁸ 和 1.5×10⁻⁸。默认配置仍待验证。
- 开发包 #60 复验 Qwen3-0.6B 的 FP16 eager 路径。两端各 12 个请求，输出词元、文本和结束原因一致。四条固定种子的输入按批和单独执行均一致。首步 151,936 个分数的最大绝对差为 0.017822265625。短时构建复查未采到显存峰值，两端模型运行均有独立显存记录。此处未测默认 OPT。
- #43 的多模态 HTTP 示例在另一套整合包上用 Qwen3-VL-2B、BF16 eager 通过。两端返回相同的两个词元，首步 151,936 个分数最大绝对差 0.486328125。请求的键排列有差异，解码后的输入张量和元数据一致。文本入口使用了不同版本，整组仍待核定。
- 另一套整合包在 #10 用 Qwen3-VL-2B 执行了单图离线示例，FP16 eager。复用同卡 Native 对照，两端均生成 64 个词元，第 34 个开始不同。首步 151,936 个分数最大绝对差 1.0625。仅确认该配置能完成请求，未确认模型质量等价。
- #26 的独立修复候选仍未通过实时界面检查。文件和麦克风输入的最终传输文本与 Native 相同，但用户停止录音后 Jittor 仍有 27 条结果晚到，最后一条晚约 3.48 秒。Native 没有晚到结果。
- 同一开发包已补齐 #43 的多模态 HTTP 客户端。Qwen3-VL-2B 在 BF16 eager 下，两端返回的两个词元一致，首步分数最大绝对差为 0.40625。此结果仅覆盖单卡本地客户端，未验证多机部署。
- 同一开发包跑齐了 36 项历史功能中 31 项的旧脚本。核对执行模式和现有入口后，28 项覆盖原验收范围。#2、#19 缺默认路径，#21 缺在线图像分类。#67 通过原有 10 项检查，另列的新增缓存加载检查两端均为 2/4。RC1 正式签收数不变。
- 新开发包在 #13 两个前缀缓存示例上完成 11 个请求。Native 和 Jittor 的输出和缓存命中长度均一致。使用 Qwen3-0.6B、FP32、单卡、指定 Triton 注意力及同步调度，调整了长度和缓存预算。省略编译参数，两端均为 O2、VLLM_COMPILE 和 FULL_AND_PIECEWISE，记录到 FULL 回放，Jittor 计算回退为零。首次汇总把 2 个请求误按 9 个检查，保存的原始输出已按各示例的 2 和 9 个请求重新核对。仅覆盖该配置。
- 同一新开发包在 #10 使用 Qwen3-VL-2B 和限定图片输入。FP16 eager 离线单图、双图生成和双图对话的 64、127、147 个输出词元及文本分别与 Native 一致。BF16 eager 在线两种图片输入均能返回，但随机采样在第 22 和第 12 个词元出现差异。未签收整个多模态功能组。
- 新开发包在 #34 引擎示例用 Qwen3-0.6B FP32 运行。Native 与 Jittor 均使用 VLLM_COMPILE 和 FULL_AND_PIECEWISE，各成功回放 44 次。3 个请求产生的 4 份文本及词元全部一致，双方正常退出。
- 同一新开发包在 #17 用 E5-small 和 Qwen3-0.6B 验证两个脚本的 4 种用法。FP32 eager 下，6 组检索与问答结果均一致。每端检查 242 个向量，最小余弦相似度超过 0.999999。
- 同一新开发包在 #33 按示例显式使用 eager。Qwen3-0.6B FP32 的 3 个流式请求输出词元和文本一致，首轮预填充抽取的 455808 个数值全部一致。
- 同一新开发包验证了 #35 指标示例。Qwen3-0.6B FP32 使用默认 VLLM_COMPILE 和 FULL_AND_PIECEWISE，双方各回放 44 次，4 份输出的文本与词元均一致。
- 新开发包在 #24 离线示例使用 InternLM2-1.8B FP32 eager，26 个公开分数与对应原始分数均与 Native 一致。
- 新开发包在 #28 用 OPT-125M FP32 跑完 3 个示例，沿用 vLLM 默认编译和设备图配置，12 个请求输出一致。只使用 vLLM 图管理，未启用额外的自动图回放和独立解码回放。
- 新开发包在 #25 使用 Whisper tiny FP32 eager。转写和翻译的同步与流式调用都完成。4 组中 3 组词元完全一致，同步翻译长度分别为 95 和 92。
- 新开发包在 #66 首次冷启动超时。预热编译后，磁盘缓存写入与读取功能跑通，重新加载后 2 条输出一致，暖运行的 8 条文本均有差异。完整质量尚未通过。
- 新开发包复验 #67 的 3 个原始入口，原范围 10 项条件满足，8 条输出一致。按新增加载统计，两端均为 2/4，缓存文件字节有差异。此补充检查仍为部分完成。
- Dev8 显式 eager 跑通四个奖励评分入口，覆盖在线和离线。离线序列评分在两端分批一致时匹配，改变分批方式后原版评分也有变化。未验证跨批次稳定性。
- Dev8 同卡复验补全和对话客户端，包括流式与非流式。六条结果的文本与生成编号均一致，两端引擎正常退出并释放设备。
- Dev8 同一套安装包完成文本和多模态两个本地客户端的双端验证。范围限本地请求，集群部署和多副本性能尚未验证。
- Dev8 显式 eager 复验单卡和四卡的暂停恢复调度。单卡两端输出的 30 个词元一致。四卡只核对调度协议，恢复接口返回至再次输出约为原版 0.009 秒、Jittor 4.378 秒。两端协调进程均收到 SIGTERM，未采集每个子进程的退出码。不声明性能对等。
- Dev8 FP32 eager 复验缓存事件订阅，覆盖实时事件、回放、逐出和重置。12 个条件满足，7 条请求的文本和词元及事件字段一致。
- Dev8 FP32 eager 复验 OTLP gRPC，10 个条件满足，3 路生成结果均一致。首轮 50,272 个分数最大绝对差 0.000845，供参考，未验收可视化界面。
- Dev8 以 E5-small-v2、FP32、V1 和显式 eager 复验长文本服务入口。原版和 Jittor 均正常退出。17 条向量的最大绝对差约 0.000092，最低余弦相似度超过 0.9999998。仅覆盖指定的服务别名。
- 复核 Dev8 重置 KV 缓存入口的原始记录。已核实启动器额外启用的私有挂载隔离。4 次请求、5 条序列的 416 个词元一致，双方各有 268 次 FULL 图回放。数值审计保留 4 处排名变化。
- Dev8 的 Jina v3 离线默认编译复核覆盖两种输出。普通向量 6×1024，两端各回放分段图 25 次。压缩向量 6×32 的最大绝对差约 0.000096，该次原版回放 25 次，Jittor 未观察到回放，保留缺口。
- Dev8 在 Qwen3-0.6B FP32 eager 下复核分片保存和加载。8 次检查中，每次 339 项逻辑状态均一致，并检查了共享权重。
- Dev8 在本地验证 SageMaker 入口。原版和 Jittor 都完成补全和对话的流式与非流式请求。覆盖 Qwen3-0.6B FP32 eager，未在云端部署。
- Dev8 复核 #56 的在线和离线实体识别，离线 518 个分数最大绝对差约 0.000026。两项共用的离线语音对齐脚本在 5 秒静音输入上得到一致的时间戳，73 个位置的最高分索引均一致。该输入不代表真实语音质量。
- Dev8 双端默认编译复验了 Qwen3-0.6B FP32 的 5 次批量对话请求。9 条返回内容与用量一致，共生成 813 个词元。首步 1,367,424 个分数的最大绝对差为 0.018905。
- Dev8 使用 Qwen3-8B FP16、V2 和 eager 跑完 4 个推理客户端的 9 个流程。6 个流程的词元序列完全一致，保留另外 3 个流程的差异。未验证默认编译。
- Dev8 在线及离线视觉向量入口采用 Qwen3-VL-2B-Instruct 转换为向量模型，BF16、V1、eager。文本、图像及图文各输出 2,048 维，双端最低余弦相似度为 0.99975379。未覆盖原默认权重。SDK、序列化和另一在线入口的取证失败仍保留。
- Dev8 在线语音对齐使用 5 秒静音和 Hello world，FP32、eager。365,000 个分数的最大绝对差为 0.000277，73 个位置的最高分标签和最终时间戳均一致。
- Dev8 默认编译下，Qwen3-0.6B BF16 的正常运行及轨迹回放共 16 个词元一致。公开概率审计仍记录 1 处候选集合变化、6 处排名变化。
- Dev8 已补测此前取证失败的在线向量接口、SDK 和序列化请求。Native 与 Jittor 均正常退出，未记录计算回退。在线接口与 SDK 输出最大绝对差分别为 0.00004788 和 0.00006080，45 组序列化对照的最大绝对差为 0.0078125。无请求 ID 的 bytes_only 按同步顺序配对，仅覆盖选定配置。离线可变维度向量功能通过，图回放仍缺失（Native 25 次，Jittor 0 次）。
- Dev8 的向量功能在选定配置下通过了 10 个历史入口。离线可变维度向量请求的两批输入分别为 25 和 26 个词元，均超过已录制图的上限 8。轨迹回放示例使用默认编译，双端各回放 14 次完整设备图。后续 Dev9 复验中，Jittor 的批量对话、离线可变维度向量与轨迹回放在录图时失败，结构化输出因子进程加载旧版适配器失败。上述开发结果均未计入 RC1。

## 已核入口

编号列列出共用同一配置的项目。下表记录配置声明，未记录的模式不推定为默认。摘要为复核文件 SHA-256 的前 12 位，完整摘要见[脱敏索引](../support/cuda-review.json)。

| 编号 | 入口 | 模型 | 精度 | 模式 | 来源 | 摘要 |
|---|---|---|---|---|---|---|
| 2 | `classify.py` | local checkpoint | float32 | eager | 实测通过 | `de477cd0bcf9` |
| 2 | `generate.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `dd172677c625` |
| 2 | `chat.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `3140b83e802b` |
| 2 | `basic.py` | facebook/opt-125m | float32 | eager | 实测通过 | `912f67738183` |
| 2 | `generate.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `e8f71056a1ad` |
| 2 | `score.py` | intfloat/e5-small-v2 | float32 | eager | 实测通过 | `49a67219f913` |
| 3 | `openai_chat_completion_client.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `af381a1f6b21` |
| 3 | `openai_completion_client.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `af381a1f6b21` |
| 4 | `batched_chat_completions_online.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `00bec024495d` |
| 5 | `openai_batch/README.md` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `79e3d437b22a` |
| 6 | `structured_outputs_client.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `addd809402ca` |
| 7 | `openai_chat_completion_client_with_tools.py` | Qwen3-0.6B | float16 | eager | 实测通过 | `a6ee40229e67` |
| 7 | `openai_chat_completion_client_with_tools_required.py` | Qwen3-0.6B | float16 | eager | 实测通过 | `a6ee40229e67` |
| 7 | `openai_responses_client_with_tools.py` | Qwen3-0.6B | float16 | eager | 实测通过 | `a6ee40229e67` |
| 8 | `openai_chat_completion_tool_calls_with_reasoning.py` | Qwen/Qwen3-8B | float16 | eager | 实测通过 | `327612da0865` |
| 8 | `openai_chat_completion_with_reasoning.py` | Qwen/Qwen3-8B | float16 | eager | 实测通过 | `327612da0865` |
| 8 | `openai_chat_completion_with_reasoning_streaming.py` | Qwen/Qwen3-8B | float16 | eager | 实测通过 | `327612da0865` |
| 8 | `openai_responses_client.py` | Qwen/Qwen3-8B | float16 | eager | 实测通过 | `327612da0865` |
| 11 | `embed_jina_embeddings_v3_offline.py` | jinaai/jina-embeddings-v3 | float32 | eager | 实测通过 | `229b84c69c82` |
| 11 | `embed_matryoshka_fy_offline.py` | jinaai/jina-embeddings-v3 | float32 | eager | 实测通过 | `6f5f503cb280` |
| 11 | `embedding_requests_base64_online.py` | intfloat/e5-small-v2 | float32 | eager | 继承通过 | `4caaa2a2071f` |
| 11 | `embedding_requests_bytes_online.py` | intfloat/e5-small-v2 | float32 | eager | 继承通过 | `4caaa2a2071f` |
| 11 | `openai_embedding_client.py` | intfloat/e5-small-v2 | float32 | eager | 继承通过 | `4caaa2a2071f` |
| 11 | `openai_embedding_matryoshka_fy_client.py` | jinaai/jina-embeddings-v3 | float32 | eager | 实测通过 | `d82dbbdfae59` |
| 11, 19 | `vision_embedding_offline.py` | Qwen/Qwen3-VL-2B-Instruct | bfloat16 | eager | 实测通过 | `fe46207a25cc` |
| 11 | `vision_embedding_online.py` | Qwen/Qwen3-VL-2B-Instruct | bfloat16 | eager | 实测通过 | `c663f683cc07` |
| 11, 20 | `client.py` | intfloat/e5-small-v2 | float32 | eager | 继承通过 | `09a13011da1a` |
| 11, 20 | `service.sh` | intfloat/e5-small-v2 | float32 | eager | 继承通过 | `09a13011da1a` |
| 12 | `cohere_rerank_client.py` | BAAI/bge-reranker-base | float32 | eager | 实测通过 | `94fa854ed86f` |
| 12 | `qwen3_reranker_online.py` | Qwen/Qwen3-Reranker-0.6B | float32 | eager | 实测通过 | `c663f683cc07` |
| 12 | `rerank_api_online.py` | BAAI/bge-reranker-base | float32 | eager | 实测通过 | `94fa854ed86f` |
| 12 | `score_api_online.py` | intfloat/e5-small-v2 | float32 | eager | 实测通过 | `c663f683cc07` |
| 14 | `ngram (selected scope)` | UNKNOWN | UNKNOWN | — | 实测通过 | `17152a04fe97` |
| 16 | `gradio_openai_chatbot_webserver.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `e4d9775c3f61` |
| 16 | `gradio_webserver.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `e4d9775c3f61` |
| 16 | `streamlit_openai_chatbot_webserver.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `e4d9775c3f61` |
| 17 | `retrieval_augmented_generation_with_langchain.py` | UNKNOWN | float32 | eager | 实测通过 | `4f66ad798478` |
| 17 | `retrieval_augmented_generation_with_llamaindex.py` | UNKNOWN | float32 | eager | 实测通过 | `4f66ad798478` |
| 21 | `classification_online.py` | philschmid/tiny-bert-sst2-distilled | float32 | eager | 实测通过 | `de477cd0bcf9` |
| 23 | `sequence_reward_offline.py` | Skywork/Skywork-Reward-V2-Qwen3-0.6B | float32 | eager | 实测通过 | `2815989cc580` |
| 23 | `sequence_reward_online.py` | Skywork/Skywork-Reward-V2-Qwen3-0.6B | float32 | eager | 实测通过 | `2815989cc580` |
| 25 | `openai_transcription_client.py` | openai/whisper-tiny | float32 | eager | 实测通过 | `ea9fb0709676` |
| 25 | `openai_translation_client.py` | openai/whisper-tiny | float32 | eager | 实测通过 | `ea9fb0709676` |
| 27 | `prompt_embed_inference_with_openai_client.py` | Qwen/Qwen3-0.6B | float16 | eager | 实测通过 | `f94625257146` |
| 27 | `prompt_embed_offline.py` | Qwen/Qwen3-0.6B | float16 | eager | 实测通过 | `f94625257146` |
| 30 | `reset_kv_offline.py` | Qwen3-0.6B | float32 | eager | 实测通过 | `9c90efad35f9` |
| 33 | `async_llm_streaming.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `b2fbe9bb98b1` |
| 34 | `llm_engine_example.py` | Qwen3-0.6B | float32 | eager | 继承通过 | `b9cd6f944c06` |
| 35 | `offline.py` | Qwen3-0.6B | float32 | eager | 继承通过 | `8f2932ceda16` |
| 36 | `logging_configuration.md` | UNKNOWN | UNKNOWN | — | 继承通过 | `f871be6e42e9` |
| 36 | `logging_configuration.md` | Qwen/Qwen3-0.6B | float32 | eager | 继承通过 | `4ea0d2b9837a` |
| 37 | `prometheus_grafana/README.md` | Qwen3-0.6B | float32 | eager | 实测通过 | `bc9fdf9fe503` |
| 37 | `prometheus_grafana/README.md` | UNKNOWN | UNKNOWN | — | 继承通过 | `ebe89c332ebf` |
| 38 | `dashboards/README.md` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `9d3f69806d42` |
| 38 | `grafana/README.md` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `9d3f69806d42` |
| 38 | `perses/README.md` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `9d3f69806d42` |
| 38 | `perses/README.md` | UNKNOWN | UNKNOWN | — | 继承通过 | `cdf66d7838ec` |
| 43 | `example_mm_serve.py` | Qwen/Qwen3-VL-2B-Instruct | bfloat16 | eager | 实测通过 | `f8b841dfbabe` |
| 43 | `token_generation_client.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `f8b841dfbabe` |
| 54 | `sagemaker-entrypoint.sh` | Qwen3-0.6B | float32 | eager | 实测通过 | `1d08319a18a4` |
| 56, 57 | `forced_alignment_offline.py` | Qwen/Qwen3-ForcedAligner-0.6B | float32 | eager | 实测通过 | `24d4e66e7a62` |
| 56 | `forced_alignment_online.py` | Qwen/Qwen3-ForcedAligner-0.6B | float32 | eager | 实测通过 | `24d4e66e7a62` |
| 56 | `ner_offline.py` | boltuix/NeuroBERT-NER | float32 | eager | 继承通过 | `49af46ae7b0a` |
| 56 | `ner_online.py` | boltuix/NeuroBERT-NER | float32 | eager | 继承通过 | `49af46ae7b0a` |
| 58 | `trace_replay_offline.py` | Qwen/Qwen3-0.6B | bfloat16 | eager | 实测通过 | `bf237ece3106` |
| 60 | `reproducibility_offline.py` | Qwen/Qwen3-0.6B | float16 | eager | 实测通过 | `486256eacfe5` |
| 61 | `kv_events_subscriber.py` | Qwen/Qwen3-0.6B | float32 | eager | 实测通过 | `fe84e145b85f` |
| 62 | `dummy_client.py` | facebook/opt-125m | float32 | eager | 实测通过 | `0ddf1290c610` |

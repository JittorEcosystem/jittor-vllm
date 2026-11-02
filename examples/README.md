# 上游 API 与命令示例

[English](README.en.md) · [完整安装步骤](../docs/quickstart.md)

按安装指南正常安装 adapter 2.0.0.dev4，pip 自动取得 vLLM 0.29.0 和固定提交的
Jittor / jittor-torch 2.0.2，再配置 Torch shim；无需手动打补丁。
核心集成 PR #18059 已合入主仓，安装后无需手动补丁。

- 离线：[offline_inference.py](offline_inference.py) 直接使用官方 `LLM` / `SamplingParams` / `LLM.generate()`；运行方式见安装指南。
- 服务：使用官方 `vllm serve "$MODEL_DIR"`，完整 CUDA/eager 参数见安装指南。
- [chat_client.py](chat_client.py)：官方 OpenAI SDK，普通与流式聊天，Qwen3 示例关闭 thinking。
- [HTTP 基准](../tools/benchmark_http.py)：真实 SSE、usage 和失败记录。

该版本没有 `vllm generate`；`vllm run-batch` 存在，但尚未验收。本仓不另建推理 CLI。
旧 `jittor-vllm generate/serve` 保留用于复现历史验证，不作为推荐用户入口。

已有单卡 CUDA/float32/Qwen3-0.6B 证据来自维护者工具调用真实上游引擎和 HTTP 实现；
2026-11-01 另行通过官方入口复验，具体结果见下方记录。既有结果保留原核心基线；新依赖身份需单独复验。多卡、量化及未测模型不在
验收范围内；小型合成 checkpoint 用于数值回归，不代表预训练语言能力。

2026-11-01 官方入口复验已通过：直接 API 回归 1 项、HTTP 回归 7 项，生成前后均确认 Jittor CUDA 参数归属和零回退。见[验证记录](../docs/validation.md)。

官方教程与功能索引：[固定版本官方指南](../docs/upstream-guide.md)。功能支持范围与证据模板：[维护规则](../docs/support-scope.md)。

[功能支持范围表](../docs/support-matrix.md)

当前 2.0.2 前置已完成限定范围的[官方测试验收](../docs/official-tests-2026-11-02.md)；模型/服务示例保留历史 2.0.1 证据，不重标为本轮完整模型验收。

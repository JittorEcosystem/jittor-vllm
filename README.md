# Jittor vLLM Adapters

[English](README.en.md) · [安装与运行](docs/quickstart.md) · [实测结果](docs/validation.md)

在 Jittor Torch 前端上运行真实 vLLM。当前开发版 **2.0.0.dev2** 已在单卡 CUDA 上验证
Qwen3-0.6B 的文本生成，以及官方 OpenAI 兼容服务。这个仓库只维护 vLLM 集成。

| 功能 | 当前交付 |
|---|---|
| 环境诊断 | `jittor-vllm doctor` 检查依赖、插件和模型；`--runtime` 实际检查设备、内存、cumsum、KV视图和零回退 |
| 离线生成 | `generate` 支持本地模型、文本/token输入、长度、seed、logprobs和JSON结果 |
| OpenAI API | `serve` 复用官方异步引擎和HTTP服务；启动前校验真实子进程worker |
| 已实测接口 | health、模型列表、completion、chat、SSE流式输出、批量prompt、logprobs、未知模型拒绝 |
| 客户端示例 | [官方OpenAI SDK示例](examples/chat_client.py) |
| 性能测量 | [HTTP基准](tools/benchmark_http.py)：TTFT、延迟分位数、真实token吞吐，保留失败记录 |
| 回归与版本管理 | host/runtime/integration分层；源码指纹、版本矩阵和独立打包检查 |

**依赖前提：需要配套的 Jittor 核心修复。** 已验证的核心代码为
`40d4414f45b89b7cb7f5efdc06ca622b674d772a`，当前位于独立本地分支，尚未合入/推送主仓。
不能仅凭安装了版本号为2.0.0的旧wheel就认为具备这些能力。构建和安装步骤见
[核心前置](docs/framework-prerequisites.md)。

## 快速使用

先按[安装指南](docs/quickstart.md)准备候选环境、完整CUDA工具链和本地模型。
`MODEL_DIR`指向固定revision的Qwen3-0.6B快照；缓存和输出放在仓外。

```bash
jittor-vllm doctor --runtime --device cuda

jittor-vllm generate --experimental --model "$MODEL_DIR" \
  --prompt "The capital of France is" --max-tokens 12 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728

jittor-vllm serve --experimental --model "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728 \
  --evidence-output "$STATE/worker.json"
```

实测生成：`Paris. The capital of Italy is Rome...`；中文chat返回`法国首都是巴黎。`。
服务在同一已验证worker上处理多次请求，模型只加载一次。

```bash
python examples/chat_client.py --model qwen3-jittor \
  --message "请用一句话回答：法国首都是哪里？" --stream

python tools/benchmark_http.py --model qwen3-jittor \
  --prompt "The capital of France is" --warmup 1 --requests 4 \
  --concurrency 2 --max-tokens 16 --output "$STATE/benchmark.json"
```

## 支持范围

本轮配置为 Linux/Python3.11、vLLM0.29.0固定源码、CUDA单设备、float32、eager、TP1、
TRITON_ATTN，使用配套核心补丁。tiny Qwen3的三个token与独立PyTorch一致，完整128词表
logprobs最大绝对误差`4.77e-7`；预训练模型与服务验证记录见[验证页](docs/validation.md)。

这不是全模型/全设备支持声明。多卡、NPU、量化、LoRA和生产吞吐尚未验收；FlashAttention
旧适配不适用于此0.29 KV布局。性能工具报告实测值，不承诺速度优势。

Python包`jittor_vllm_adapters`通过`jittor.module_patches`的`jittor_vllm`入口接入前端：
before-import准备扩展入口，after-import绑定库级适配，使用公开事务管理所有权和回滚。
服务另通过`vllm.general_plugins`验证worker，通用框架实现不复制到本仓。

## 开发

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

真实模型与HTTP回归需要显式前置条件，见[测试与验证](docs/validation.md)。wheel只含
`jittor_vllm_adapters`实现，sdist保留测试、示例和文档。通用张量/Torch能力修复留在核心，
本仓负责库专属协议与用户流程。[版本矩阵](compatibility.json) · [设计](docs/repository-design.md)
· [迁移边界](docs/migration.md) · [许可证](LICENSE.txt)

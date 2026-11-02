# Jittor vLLM Adapters

[English](README.en.md) · [安装与运行](docs/quickstart.md) · [实测结果](docs/validation.md)

为固定版本 **vLLM 0.29.0** 提供 `jittor.compat` 适配。用户继续使用官方
`vllm serve` 和 Python `LLM.generate()`；本仓不提供另一套推理产品或替换 `vllm` 命令。
当前 adapter 版本为 **2.0.0.dev4**，每个下游项目独立维护自己的 adapter 仓库。

| 本仓维护的内容 | 用户入口或验证方式 |
|---|---|
| vLLM 专属适配 | 安装插件，由 Jittor Torch 前端发现并加载 |
| 固定版本准入 | 激活前要求 `vllm==0.29.0`；私有导入另有源码指纹检查 |
| 离线生成示例 | [offline_inference.py](examples/offline_inference.py)，直接调用官方 `LLM.generate()` |
| OpenAI 服务 | 官方 `vllm serve`，使用已限定的运行参数 |
| 客户端示例 | [官方 OpenAI SDK 示例](examples/chat_client.py) |
| 诊断与性能测量 | `jittor-vllm doctor`、[HTTP 基准](tools/benchmark_http.py) |
| 维护与回归 | host/runtime/integration 分层、版本矩阵和打包检查 |

**正常安装会自动安装配套 Jittor 核心与前端 2.0.2，无需手动打补丁。**
依赖锁定官方仓库提交 `10eee84f7f7ab6af26f0e96415297dc40ed3ab9e` 的源码归档。
[核心集成 PR #18059](https://github.com/Jittor/jittor/pull/18059) 已合并到 `2.0-refactor`；
2.0.2 的安装升级与 85 项官方测试已复验；官方 API/服务的历史记录保留 2.0.1 基线，见[核心前置](docs/framework-prerequisites.md)。

## 使用上游入口

先按[安装指南](docs/quickstart.md)准备固定版本依赖、Jittor Torch shim、完整 CUDA 工具链
和本地模型。安装 adapter 不会自动把任意已有 PyTorch 环境切换成 Jittor。

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 python examples/offline_inference.py \
  --model "$MODEL_DIR" --prompt "The capital of France is" --max-tokens 12 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728

VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --dtype float32 --enforce-eager --compilation-config '{"mode":0}' \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --tensor-parallel-size 1 --pipeline-parallel-size 1 --data-parallel-size 1 \
  --api-server-count 1 --max-num-seqs 1 --max-num-batched-tokens 128 \
  --no-enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling \
  --disable-custom-all-reduce --max-model-len 128 \
  --kv-cache-memory-bytes 134217728 --seed 7
```

0.29.0 没有 `vllm generate` 子命令；离线接口是 `LLM.generate()`。
该版还提供 `vllm run-batch`，本仓尚未验收。历史 `jittor-vllm generate/serve` 仅保留作
既有验证工具，不作为用户接入方式，也不替代官方入口。

## 实测范围

既有验证通过维护者工具运行了真实 vLLM 引擎和官方 HTTP 实现：单卡 CUDA、float32、
eager、TP1、TRITON_ATTN、Qwen3-0.6B。生成结果为 `Paris. The capital of Italy is Rome...`，
中文 chat 返回 `法国首都是巴黎。`；tiny Qwen3 与独立 PyTorch 的完整 128 词表 logprobs
最大绝对误差为 `4.77e-7`。详见[验证页](docs/validation.md)。

2026-11-01 已另行通过官方入口复验：直接 API 1 项、HTTP 7 项，生成前后均为 Jittor CUDA 执行、零回退。
多卡、NPU、量化、LoRA、全模型支持和生产吞吐尚未验收。0.29 的 KV 布局不适用旧
FlashAttention 适配；当前配方使用 TRITON_ATTN。

Python 包通过 `jittor.module_patches` 的 `jittor_vllm` 入口接入：before-import 准备扩展，
after-import 绑定库级适配，使用公开事务管理所有权和回滚。`vllm.general_plugins` 提供
运行时 guard。通用张量和 Torch 语义修复仍由 Jittor / jittor.compat 维护。

## 开发

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

wheel 只包含 adapter 实现；sdist 保留测试、示例与文档。原始日志、模型和缓存放仓外。
[版本矩阵](compatibility.json) · [设计](docs/repository-design.md) · [迁移](docs/migration.md)
· [许可证](LICENSE.txt)

官方教程与功能索引：[固定版本官方指南](docs/upstream-guide.md)。功能支持范围与证据模板：[维护规则](docs/support-scope.md)。

[功能支持范围表](docs/support-matrix.md)

本轮：[85 项官方测试结果](docs/official-tests-2026-11-02.md)。

# Jittor vLLM

[English](README.en.md) · [使用文档](docs/index.md)

让固定版本的 **vLLM** 通过 **Jittor + jittor.compat** 运行。安装并启用 Jittor 前端后，继续使用官方 Python API、`vllm serve` 和客户端代码。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| vLLM | 0.29.0 |
| Jittor / jittor-compat | 2.0.2 |
| 本 adapter | 2.0.0.dev6（开发版） |

当前图模式回归覆盖 **Qwen3-0.6B FP32、单卡 NVIDIA RTX 4090** 的 prefill 与 decode 图重放，包括相同形状更换输入、混合长度及 batch 变化；与独立原生 PyTorch 对比完整生成 token 和选定步骤的全词表 logits。其他模型、精度、芯片和服务并发分别验收，详见[功能与芯片支持](docs/support.md)。

本开发版固定的核心源码包含尚待合入的修复，安装会自动取得配套提交。既有 85 项官方测试及其他旧版结果保留原始身份；升级核心后不自动计入新版通过状态，见[验证记录](docs/validation.md)。

## 开始使用

1. 按[安装与运行](docs/quickstart.md)安装配套依赖并启用 Jittor 前端。核心修复随依赖安装，无需手动补丁。
2. 使用[固定版本的官方教程](docs/upstream-guide.md)，保持官方 API 与命令入口。
3. 部署后按[测速指南](docs/benchmarks.md)测量常用任务。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装并尝试运行 | [安装与运行](docs/quickstart.md) |
| 查询某功能、某芯片是否支持 | [功能与芯片支持](docs/support.md) |
| 运行测试、查看当前验收 | [测试与验证](docs/testing.md) |
| 查看已选配置与验证证据 | [验证记录](docs/validation.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 升级适配或创建其他库的 adapter | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_vllm/  vLLM 专属适配代码
upstream/            固定版本的官方测试、示例与来源校验
tests/               adapter 自身测试
examples/            最小接入示例
support/             支持声明、当前测试证据及场景模板
tools/               测试、测速和维护工具
docs/                面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。本仓的目录职责与维护方式可作为其他 adapter 的参考，支持声明必须由各项目自己的测试产生。

[许可证](LICENSE.txt) · [官方 vLLM](https://github.com/vllm-project/vllm)

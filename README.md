# Jittor vLLM

[English](README.en.md) · [使用文档](docs/index.md)

让固定版本的 **vLLM** 通过 **Jittor + jittor.compat** 运行。安装并启用 Jittor 前端后，继续使用官方 Python API、`vllm serve` 和客户端代码。

[查看 CUDA 候选验收进度与历史记录](docs/cuda-review.md) · 单独列出实测、继承和部分通过的入口。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| vLLM | 0.29.0 |
| Jittor / jittor-compat | 2.0.2 |
| 本 adapter | 2.0.0.dev6（开发版） |

历史基线的验证覆盖 **85 项官方测试**，涵盖 host 参数与数据结构契约、部分 CUDA 运算。实测平台为 Linux x86_64 与 NVIDIA RTX 4090；其他芯片、完整模型推理及生产性能需分别验收。详见[功能与芯片支持](docs/support.md)。

[昇腾 NPU 验收进度](docs/ascend-support.md) 按 69 项任务分别列出历史通过、候选版本可沿用的结果、局部验证和剩余缺口。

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

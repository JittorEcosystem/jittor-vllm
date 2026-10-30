# 一个项目一个适配仓库

[English](repository-design.en.md) · [首页](../README.md)

采用`jittor-<下游库>-adapters`命名：本仓为`jittor-vllm-adapters`；其他项目未来分别建立
`jittor-verl-adapters`、`jittor-transformers-adapters`等仓库。本次只调整vLLM仓库，
不额外创建这些远端仓库。

每仓独立拥有代码、配套测试、版本配置、示例、CI、issue与发行节奏。各Python发行包使用
不相交的import命名空间，因此多个适配包可以同时安装，不覆盖对方的`__init__.py`。
公共插件协议由`jittor-torch`提供；通用算子/梯度/设备功能仍由Jittor提供。

| 内容 | 本仓位置 | 责任 |
|---|---|---|
| 实现 | `jittor_vllm_adapters/` | 私有vLLM协议，不复制框架数学 |
| 测试 | `tests/` | 保留全部原vLLM测试，host/runtime显式分层 |
| 版本与场景 | `compatibility.json`、`profiles/` | 包版本、下游版本/SHA、设备与证据范围分别记录 |
| 示例 | `examples/` | 固定官方入口、模型/数据身份、命令和实际验收边界 |
| 文档 | `docs/` | 设计、升级、迁出和验证说明 |
| 工具/CI | `tools/`、`.github/workflows/` | 本项目独立验证，不从其他adapter仓库借源码 |

实现中的`registration`负责插件入口，`bootstrap`负责导入/回滚，`backend`与
`runner_policy`负责运行策略，`custom_ops`/`aten_ops`负责接口映射，`layers`/
`flash_attn`负责层适配，`buffers`负责缓冲与异步生命周期，`model_loader`负责加载。

先维护一个发行包，不在单个vLLM仓库中再按不同版本复制整套实现。新增上游版本时新增
profile或更新经验证的guard，关联自己的证据；已有版本的历史结果不覆盖。
完整推理/HTTP服务示例必须取得模型、环境、设备与端到端证据后才标成可运行。

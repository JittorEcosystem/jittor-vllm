# 独立适配仓库设计：以 vLLM 为例

[English](repository-design.en.md) · [vLLM 维护入口](integrations/vllm.md)

## 组织原则

采用一个统一的 `jittor-torch-adapters` 仓库，各下游库是独立维护单元。共享安装、事务、
版本检查、测试工具和CI入口；每个库拥有自己的版本配置、配套测试和示例。开始时不把每个
adapter再拆成单独发行包，避免多个包复制相同工具和公共协议。

代码保持标准Python包布局，教程通过“按库索引”将相关内容串起来。所有内容同仓提交，
不要求代码、fixture、教程都物理塞进一个可安装包。

```text
jittor-torch-adapters/
├── README.md / README.en.md       用户入口和支持边界
├── pyproject.toml                 adapter发行版本、核心依赖、entrypoints
├── compatibility.json            全仓兼容矩阵与历史证据
├── jittor_adapters/
│   ├── _common.py                 公共版本/补丁机制
│   └── vllm/                      可安装实现
├── tests/
│   ├── _support/                  独立测试支持，不能借主仓helpers
│   └── vllm/                      宿主契约与真实运行时测试
├── profiles/
│   └── vllm/
│       └── decoder-primitives-0.29.0.json
├── examples/
│   ├── vllm/                      示例入口、验证状态与运行前提
│   ├── verl/grpo/                 官方GRPO来源与验收教程
│   ├── flash-attention/           桥接使用指南与来源
│   └── minimax-h3/                Omni示例历史来源
├── docs/
│   ├── integrations/vllm.md       按库维护入口
│   ├── versioning.md              版本策略
│   ├── validation.md              本仓实际验证结论
│   └── migration.md               主仓最终迁出边界
├── tools/                         host测试、版本一致性、打包检查
├── requirements/                  开发工具依赖
├── provenance/                    原始代码/指南的来源与哈希
└── .github/workflows/ci.yml        独立CI
```

现有其他adapter内嵌测试暂时保留原自足单元布局，并从wheel排除；后续迁到`tests/<库>/`
需要保持测试收集、fixture、进程模式和seed。vLLM已经采用上述分离布局。

## vLLM 实现内部怎么分

| 文件 | 责任 |
|---|---|
| `registration.py` | 唯一插件注册入口，公开entrypoint契约 |
| `bootstrap.py` | before-import发现与扩展表面接入、事务回滚 |
| `backend.py`、`runner_policy.py` | 后端选择、runner行为边界 |
| `custom_ops.py`、`aten_ops.py` | vLLM私有算子接口到公开Jittor能力的映射 |
| `layers.py`、`flash_attn.py` | 层和attention适配，不复制核心数学实现 |
| `buffers.py` | 缓冲区、异步拷贝、slot/采样生命周期 |
| `model_loader.py` | 模型加载与权重对接 |
| `__init__.py` | 薄导出，import本包不激活vLLM |

通用张量、attention数学、device/stream、autograd缺陷仍回Jittor修复；通用Torch API
语义回`jittor.compat.torch`。本仓只承担下游私有协议，不能让每个库各带一份核心修复。

## 五个版本坐标

1. adapter发行版，例如本候选`2.0.0.dev1`。
2. Jittor与frontend发行版及必要源码基线，本候选依赖`jittor-torch==2.0.0`。
3. 下游版本与完整commit；同版本改源码仍需重新检查指纹。
4. 每个场景的candidate/oracle依赖锁、驱动、工具链；不能用一份大requirements混装所有库。
5. 模型、数据、tokenizer的revision与文件哈希；完整推理/训练示例必须有这些身份。

`compatibility.json`为事实索引，运行时版本守卫仍在代码中；profile引用证据ID并明确自己的
用途。检查器拒绝profile与矩阵版本/SHA不一致。空锁或缺失身份表示尚未准备，不能隐含成latest。

## 每个库的最小交付单元

- 使用入口：安装方式、适配范围、已知限制、退出/回滚方式。
- 版本配置：实际版本、源码SHA、依赖环境与设备声明。
- host测试：版本拒绝、源变更、导入生命周期、所有权和错误处理。
- runtime测试：真实下游、真实张量、独立oracle、相关设备和零回退证据。
- 示例：官方入口优先；本仓维护必要启动配置和前置检查，不复制上游训练框架。
- 结果：精确提交、安装包、模型、设备、命令和复现数据身份。

未知/未验收的完整引擎或服务不会因为host通过就进入支持列表。vLLM 0.29.0当前仅有历史
三个原语的L2证据，**完整LLM.generate、HTTP serving与性能尚未在独立仓库验收**。

## CI与发布

PR默认运行host契约、版本/profile一致性与wheel/sdist边界检查。真实库CPU、CUDA/NPU和
端到端示例各自使用独立环境与硬件任务；当前只有host/打包CI配置，不声称已配置硬件runner。
核心公开接口变更触发跨仓回归，adapter版本升级在本仓完成。

发行wheel只含实现；sdist包含测试、profile、示例与文档。GitHub建仓和代码推送不等于
PyPI发布。本候选保留开发版本，硬件/完整示例验收完成前不改写为稳定支持。

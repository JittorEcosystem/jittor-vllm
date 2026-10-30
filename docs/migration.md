# 独立仓库迁移边界

[English](migration.en.md) · [版本矩阵](versioning.md)

这是从[Jittor固定快照](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/adapters)导出的本地候选。主仓尚未删除相应文件；本页说明交付边界和最终移除条件，不声称已发布、已切换CI或已获得新的硬件验收。提取来源记录在本仓`provenance/`；历史结果保留原测量身份，详见[版本文档](versioning.md)。

## 各自拥有的内容

| 留在Jittor核心 / jittor-torch | 由独立adapters仓库拥有 |
|---|---|
| Var/Op、自动微分、dtype、存储/alias、设备放置、原生算子、优化器及通信能力 | 特定下游库的私有probe、helper、导入顺序、源码变换与精确版本/hash约束 |
| 通用Torch API、独立shim、公开的module patch/transaction/runtime hook机制 | `jittor_adapters/`和六个`jittor.module_patches` entry points |
| 通用nested tensor、pytree、checkpoint、FSDP与gradient-task公开接口及其回归 | 各adapter的宿主契约、真实下游用例、库专属oracle/collector、demo和操作教程 |
| 核心CPU/CUDA/ACL/ROCm/Corex算子与设备回归、通用Torch语义回归 | 固定下游版本/来源、candidate与独立oracle环境、安装来源证明、库级nightly |

缺失的框架能力仍修核心；已有能力的Torch拼写/签名差异仍修compat；只有库私有实现细节落在adapter。独立仓不复制第二套张量/分片/优化器数学，也不靠修改`jittor`或`torch`全局属性让库通过。现有公开机制应通过安装的`jittor-torch==2.0.0`消费。[原分层准则](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/compatibility/principles.md)

## 本仓布局与导入契约

- `jittor_adapters/`：可安装实现；现有库内`tests/`是原来的自足单元，若重排到顶层tests须更新fixture路径，不能改变测试含义。
- `tests/`：安装/entrypoint/rollback和库级契约。原仓测试helper必须迁出、局部替换或明确改为独立开发依赖；不允许默默回到原checkout导入。
- `examples/`：库专属最小demo与教程入口，不包含下载的checkpoint、下游checkout、JIT缓存或数值产物。通用`import torch`教程仍属于jittor-torch。
- `tools/`：本仓维护的安装来源校验、数值比较、collector和运行入口。库专属脚本可收敛到这里，不能保留指向原仓`agent/skills/...`的执行依赖。
- `docs/`和`compatibility.json`：版本/证据/使用边界。旧报告用固定SHA永久链接，不复制整段历史。

Python导入名和entrypoint组不变。安装后由compat发现插件；库缺席不能伪装成applied。真实版本/hash不匹配应明确失败。原宿主测试的`JITTOR_COMPAT_SOURCE`只允许指向另外安装的compat源码，不意味着用户必须拥有Jittor monorepo。用于真实训练的环境必须导入实际core/frontend，不能用宿主测试stub替代。

## 主仓后续应移除或改线的具体位置

以下为交接清单，**本次没有在主仓执行删除**。移除以独立仓已拥有等价入口、消费者已改线且相关验证通过为前提。

| 主仓位置 | 操作 |
|---|---|
| `adapters/` | 独立包、tests和说明完整接管后移除；主仓不再分发adapter源码。 |
| `compat/tests/torch/test_ecosystem_*.py`及`_ecosystem_*` | 库级builder、harness、runner与三阶段训练转到本仓。按实际依赖拆分；通用进程模式、设备选择和结果解析契约应保留其必要核心覆盖，不能按glob直接删。 |
| `compat/tests/torch/test_torchmetrics_compat.py`、`test_tensordict_compat.py` | 真实第三方库的集成部分迁出；nested tensor/storage等通用契约留compat并保留独立回归。 |
| `compat/tests/torch/test_deepspeed_public_dependencies.py` | 测的是公共Torch语义的部分留compat；DeepSpeed安装/版本/Engine路径迁出。文件名不是删除依据。 |
| `tools/run_{accelerate,diffusers,metric_td,openmmlab,peft,transformers}_gate.py`、`tools/provision_ecosystem_nightly.py` | 实际存在的库级入口与profile随库门禁迁到本仓；安装闭包与源码身份不降级为裸pytest。 |
| `agent/skills/torch-compat-repo-runbook/scripts/`、FlashAttention/TRELLIS/Omni库专属collector | 已成正式门禁依赖的脚本迁为本仓tools；原skill改成新入口链接或退役。通用核心验证skill留主仓。 |
| `tests/tools/test_*`中的downstream/scorecard/registry/installed-source/nightly协议测试 | 与迁出的实现一起迁移；同时修静态加载路径。其余核心build/release/tool测试不动。 |
| `noxfile.py`的`ecosystem*`会话、`.github/workflows/ecosystem.yml` | 库级nightly在本仓重建；主仓去掉adapter本地安装和库级矩阵，必要的插件协议smoke使用独立发行物或fixture。 |
| `examples/notebooks/torch_ecosystem.md`及库专属demo段落 | 库专属示例归本仓；`torch_compat.md`、`torch_compat_migration.md`等通用前端教程留主仓并链接。 |
| 主仓`pyproject.toml`、MANIFEST、layout门禁、测试选择器、文档索引 | 更新对`adapters/`与迁移路径的假设；重新生成源码manifest并检查wheel/sdist边界。不能删掉结构断言以掩盖缺失实现。 |

同一套harness可能同时服务有adapter与无adapter的库。迁出的是下游集成职责，不表示每个库都需要新增adapter；Diffusers/PEFT等通过通用Torch API的场景仍应零额外适配。

## 完成条件

1. 在没有Jittor monorepo的干净目录里构建wheel和sdist；检查成员，不把tests、fixture、原始数据误装进运行时wheel。
2. 用独立安装的core/frontend完成entrypoint发现、缺库/未知版本/hash拒绝、import前后生效与rollback契约；source fixture通过只记host结果。
3. 新仓的真实库门禁记录本仓SHA、wheel及core/frontend身份，先独立CPU oracle，再所声明的CUDA/NPU等设备；保留完整梯度、原预算、多步轨迹和zero fallback证据。
4. demos明确依赖pin、资源需求和是否下载模型；教程不把tiny组件写成完整训练或serving。
5. 主仓去掉adapter源码后，core/compat门禁仍成立；本仓库级nightly完整收尾。两个仓的验证结论按各自提交记录，旧结果不重标。
6. 确定远端地址和发布版本后才更新公开安装入口、发布包与移除主仓源码；本地提取本身不等于完成发布。

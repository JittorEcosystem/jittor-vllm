# Jittor Torch Adapters

[English](README.en.md) | 中文

[仓库设计（以 vLLM 为例）](docs/repository-design.md) · [私有 GitHub 仓库](https://github.com/uyzhang/jittor-torch-adapters)
独立维护下游库专有的 Jittor Torch 适配、配套测试与使用示例。通过
`jittor.module_patches` entry point 接入已安装的 `jittor-torch`，不把适配实现放回
Jittor 核心，也不要求在 Jittor 源码目录旁边检出本仓库。

**当前状态：独立仓库候选 `2.0.0.dev1`，尚未发布发行版。** 初始实现从 Jittor
`2772b88f5a40cf0130e89d8256556ed2893d4d68` 提取，来源与逐文件哈希见
[提取清单](provenance/extraction.json)。原主仓库尚未删除对应文件；最终切换清单见
[迁移边界](docs/migration.md)。

## 归属

- 本仓库：Transformers、TorchMetrics、TensorDict、VERL、vLLM、DeepSpeed 的版本专属适配，配套契约/集成测试、示例、版本矩阵与验收记录。
- Jittor 核心：张量、算子、自动微分、设备、编译器和执行器。
- `jittor.compat.torch`：通用 Torch API 语义和公开扩展机制。
- 上游库：训练算法、模型、trainer 和官方示例；优先固定上游提交并调用官方入口，避免复制一套训练框架。

适配安装包含 before-import 发现与 after-import 模块补丁两个阶段，均通过公开的事务和
运行时所有权机制管理；清理时保留外部替换并报告所有权冲突。

## 版本与安装

发行版本、Jittor/Jittor-Torch 版本、下游库版本、源码 SHA 与设备验收状态分别记录。
**版本 guard 接受不等于整库支持；组件数值测试不等于完整训练通过。**

- [版本政策与兼容矩阵](docs/versioning.md)
- [机器可读矩阵](compatibility.json)
- [示例索引](examples/index.md)，含固定来源的 [VERL GRPO](examples/verl/grpo/README.md)

先准备匹配的 `jittor==2.0.0` 与 `jittor-torch==2.0.0` 安装产物，再在独立环境安装：

```bash
python -m pip install .
```

下游依赖由每个集成/示例的独立环境管理，不在基础安装中一次性安装所有库。
不同库组合若要求不同 Torch/Transformers/NumPy 版本，应分环境验证，不能覆盖 oracle。
当前 package runtime 保留原来的 Python >=3.7 声明；本次独立仓库工具与 host 契约验证使用
Python 3.11，未新增其他 Python/设备支持声明。

## 测试与发行

测试有三个不同层次：不运行张量的 host 契约、真实库/设备的数值集成、完整训练示例。
每层分别报告，不能用 host 全绿替代 CUDA/NPU 或 GRPO 训练验收。

host 契约只从已安装 `jittor-torch` 的 distribution metadata 定位公开机制源码，不导入
Jittor 核心。开发时可显式设置 `JITTOR_COMPAT_SOURCE` 指向对应源码；不自动猜邻接主仓库。
测试入口及执行范围以 `tools/run_host_tests.py --help` 为准。

```bash
python -m pip install -r requirements/host-test.txt
python tools/run_host_tests.py
python tools/check_compatibility.py

python -m pip install -r requirements/build.txt
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

将 `ARTIFACT_DIR` 设为仓外输出目录。wheel 只包含 adapter 实现；测试、fixture、教程与
来源记录进入源码发行物。构建/host CI 会从精确的 Jittor 提交构建 frontend 依赖作为
过渡验证，不替代未来对正式发行版本的集成测试。

VERL GRPO 当前没有 Jittor 完整训练验收；教程明确区分官方 PyTorch 路径与候选适配路径。
请勿将历史 VERL 组件协议的通过状态套用到 Ray、rollout、FSDP 或完整 GRPO。

## 维护

新增或改动 adapter 必须说明为何属于下游私有实现细节；仅使用公开扩展接口；未知版本或
源码 guard 不匹配时明确失败。每个示例绑定上游版本/SHA、模型与数据来源、依赖环境、设备
前提、运行命令和验收边界。主仓库的通用能力缺陷应回主仓修复。

[验证记录](docs/validation.md)列出本次实际执行结果与未执行范围。原始日志、模型和缓存
不入仓。许可证见 [LICENSE.txt](LICENSE.txt)；提取保留原有版权和来源信息。

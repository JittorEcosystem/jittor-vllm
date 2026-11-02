# 开发与维护

[English](development.en.md) · [文档首页](index.md)

## 代码边界

每个下游库独立发行 adapter。通用算子、存储和设备能力归 Jittor；Torch 公共接口与语义归 compat；本仓只维护 vLLM 特有的接入。

`jittor.module_patches` 提供 before-import / after-import 注册，使用公开事务处理所有权与回滚。`vllm.general_plugins` 提供 worker 运行检查。不得修改框架命名空间来伪装支持。

## 仓库作为模板

复用目录职责、测试分层、支持记录格式和校验流程，不复制本仓的支持声明、模型结果或源码哈希。新仓库替换包名、入口、上游版本与固定提交，然后从自己的实际测试生成支持表。无需建立一次性迁出记录、历史 profiles 或日期报告树；历史由 Git、issue 和 PR 管理。

| 内容 | 唯一维护位置 |
|---|---|
| 安装版本与源码约束 | `pyproject.toml`、`compatibility.json`（CI 核对一致） |
| 上游原件与来源 | `upstream/vllm/`、`upstream/lock.json` |
| 上游来源目录 | `upstream/catalog.json` |
| 功能 × 芯片声明 | `support/scope.json` |
| 当前验收节点与版本 | `support/results.json` |
| 人可读支持表 | 自动生成的 `docs/support.md` / `support.en.md` |
| 原始日志、缓存、模型、测速结果 | 仓外运行目录 |

JSON 供工具读取，不是面向用户的教程。字段用途见 [support 说明](../support/README.md)。docs 仅保存文档。

## 更新流程

1. 同步远端并保留本地修改，记录源码基线。
2. 固定上游版本及提交；更新官方快照时保留原断言、fixtures 和许可证，以逐文件哈希校验。
3. 运行最小复现，把缺口修到正确仓库。不同后端使用独立缓存，首次 JIT 串行执行。
4. 在目标芯片上执行真实测试，参考使用独立原生框架。未拿到硬件记未验证，不能用 CPU 回退授予支持。
5. 更新当前 `results.json` 与对应场景的 backend 记录，注明硬件、版本和测试节点。旧证据不扩展到其他设备。
6. 运行下面的检查，提交变更；历史结果通过 Git 追溯。

```bash
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/check_compatibility.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

wheel 仅携带运行实现；sdist 携带测试、文档和支持配置。新增 backend 时同时更新证据格式、表格、设备执行器和负向测试，不能只加一个“支持”标签。

支持表将官方单测汇总为一项，与各个可运行示例脚本并列；模块与节点明细保留在测试记录中。文档、配置文件和模型注册声明保留作参考，不列为支持项。静态入口识别不等于执行通过；host 工具测试保留在验收摘要。维护目录可保留来源元数据，不再将其发布为功能。

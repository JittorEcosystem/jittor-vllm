# 支持记录：给维护工具使用

[English](README.en.md) · [人可读支持表](../docs/support.md)

普通使用者查看文档即可，不需要编辑 JSON。本目录只维护当前状态；旧版本通过 Git 查看。

| 文件 | 回答什么问题 | 如何更新 |
|---|---|---|
| `scope.json` | 哪个场景在哪种芯片上通过了哪些测试？ | 按 backend 分别填写状态、硬件和 run_id |
| `results.json` | 当前支持声明对应哪次真实执行？ | 实测后更新版本、节点、结果和仓外证据摘要 |
| `case.template.json` | 新增一个场景要填什么？ | 复制为 scope 的一个场景，再补充条件与证据 |
| `upstream-suites.json` | 常用测试命令选哪些官方节点？ | 更新选择清单，不因此自动获得支持 |

场景的 `catalog_refs` 连接官方测试/可运行示例，`test_nodes` 是确切 pytest 节点。`backends` 分别列 CPU、CUDA、ROCm、Ascend；通过记录必须带具体 `hardware` 与结果中的 `run_id`。版本、测试节点和硬件必须与结果一致，跨平台复制证据会被 CI 拒绝。

`results.json` 的 `runs` 保存各组实际节点和结果，`installation` 保存安装版本、源码提交及文件摘要；`raw_artifact`/`raw_sha256` 标识仓外原始证据。它不是测速配置，也不会自动重跑测试。

修改后运行 `python tools/support_matrix.py --update` 和 `python tools/upstream_inventory.py`。一项功能可能要按芯片、模型、精度分别建多个场景；未列出的组合始终为未验证。

`installation.component_versions` 按核心（`core`）、兼容层（`compat`）、集成包（`integration`）记录实测版本；这些键是组件角色，不是 pip 包名。`component_sources` 保存对应源码来源，`versions` 保存第三方依赖版本。支持声明以实测提交为准，不随当前安装版本自动更新。

支持表将官方单测汇总为一项，与各个可运行示例脚本并列；模块与节点明细保留在测试记录中。文档、配置文件和模型注册声明保留作参考，不列为支持项。静态入口识别不等于执行通过；host 工具测试保留在验收摘要。维护目录可保留来源元数据，不再将其发布为功能。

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

支持表将官方单测汇总为一项，与各个示例任务目录并列；模块与节点明细保留在测试记录中。文档、配置文件和模型注册声明保留作参考，不列为支持项。静态入口识别不等于执行通过；host 工具测试保留在验收摘要。维护目录可保留来源元数据，不再将其发布为功能。

<a id="validation-template"></a>

## 验证模板约定

`tasks.json` 只保存简短的中英文任务名（最多 80 字符），键必须与实际发现的任务分组完全一致，不得在这里填写状态。

现有 `scope.json` 与 `results.json` 是支持表和验证文档的唯一状态来源。每个任务固定一个稳定锚点、一张设备摘要表；有实际证据时才显示配置明细。未验证任务不虚填选型或结果。

| 记录 | 必填内容 |
|---|---|
| 选定范围 | `official_examples` / `test_nodes`：只列实际选择的代表配置 |
| 配置 | `models`、`parameters`：checkpoint 身份、dtype、输入规模和相关参数 |
| 对照 | `oracle`、`tolerances`、`device_execution`：独立参考、目标验收等级、误差阈值和实际设备放置 |
| 证据 | 匹配 backend 的 `run_id`、芯片和源码提交；原始结果与仓外产物摘要 |
| 未覆盖范围 | `limitations`：只写具体未覆盖配置或实际限制，不重复通用免责声明 |

计划选型不等于通过。芯片状态只能在实际证据通过既有源码、设备和节点校验后更新。“部分验证”表示所选配置已有实测覆盖，不表示目录内所有脚本或更高验收等级均通过；不能由一个模型推导整个任务全部支持。

运行 `python tools/support_matrix.py --update` 同时生成两份中英文文档，再不带 `--update` 检查一致性。CI 同时检查任务名覆盖、稳定链接和证据边界。禁止手改生成页、临时加列、日期报告、流水账或额外结果文档。其他仓库复用时只替换任务发现、名称和真实证据，不复制 vLLM 的通过声明。

登记代表配置计划时，在 `backends.<device>.selection` 中仅填写 `reason`、`target_level`（Host 或 L1–L4）、`command`、`reference_command`，执行前状态仍为未验证。脚本/测试选择放在 `official_examples` / `test_nodes`，模型/checkpoint 放在 `models`，精度/输入放在 `parameters.dtype` / `parameters.input`。计划与阻塞记录会显示，但不授予通过。新增示例通过记录必须具备这些字段及匹配的执行证据。实际失败或未覆盖变体写进 `limitations`，不适用也必须有理由；部分负面结果不能把整个任务判为不支持。

面向读者的证据链接必须指向 `docs/validation.md` 中生成的执行摘要，不直接指向 JSON。机器记录与原始产物引用保留在本维护说明中；摘要的数量、版本和源码身份必须来自同一份执行记录。

支持页只保留一段简短状态说明、验证/测试文档链接和矩阵。执行统计归验证文档，验收标准和复现方法归测试文档，不再将这些章节复制到支持表前。

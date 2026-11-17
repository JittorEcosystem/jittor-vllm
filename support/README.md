# 支持记录：给维护工具使用

[English](README.en.md) · [人可读支持表](../docs/support.md)

普通使用者查看文档即可，不需要编辑 JSON。本目录只维护当前状态；旧版本通过 Git 查看。

| 文件 | 回答什么问题 | 如何更新 |
|---|---|---|
| `scope.json` | 哪个场景在哪种芯片上通过了哪些测试？ | 按 backend 分别填写状态、硬件和 run_id |
| `results.json` | 当前支持声明对应哪次真实执行？ | 实测后更新版本、节点、结果和仓外证据摘要 |
| `case.template.json` | 新增一个场景要填什么？ | 复制为 scope 的一个场景，再补充条件与证据 |
| `upstream-suites.json` | 常用测试命令选哪些官方节点？ | 更新节点选择清单 |

场景的 `catalog_refs` 连接官方测试/可运行示例，`test_nodes` 是确切 pytest 节点，`official_examples` 是实际执行的官方脚本或文档工作流；两者分别用原件证据核验，不得虚构节点。`backends` 分别列 CPU、CUDA、ROCm、Ascend；通过记录必须带具体 `hardware` 与结果中的 `run_id`。CI 校验版本、测试节点和硬件与结果一致。

`results.json` 的 `runs` 保存各组实际节点和结果，`installation` 保存安装版本、源码提交及文件摘要；`raw_artifact`/`raw_sha256` 标识仓外原始证据。

升级核心或适配层安装约束后，不把旧版 PASS 当成新版通过。受影响的 backend 回到 `unverified`，`previous_baseline` 保留原始声明，原 run、源码身份和证书不改写；重新执行后另记新 run。`baseline_transition.historical_run_ids` 标记历史执行，文档继续展示它们的原始计数，但不计入当前支持。

集成仓库自己的测试需要显式填写 `test_repository`、`source_adapter_commit` 和 `test_source_sha256`。工具核验实际测试文件字节，并把链接指向集成仓库；它们不能冒充官方测试或官方示例执行。当前图模式检查使用独立原生进程和冻结的逐元素容差；描述性误差统计另列，不替代此门槛。源码证书仍同时绑定运行时代码和安装约束，不通过放宽校验复用旧结果。

描述性 L2 使用 `backends.<device>.l2_audit.status` 记录 `not_evaluated`、有理由的 `not_applicable` 或 `descriptive_complete`。最后一种状态仅表示该字段注明的输出、位置和配置已审计；对应 `results.runs[run_id].l2_audit` 必须含独立 Native run_id、匹配配置身份、原始产物哈希、各输出的 Max/Mean/P99/RMSE 与相对误差、离散输出和非有限值、fallback 与退出码。未收集的输出和位置在 `scope`/`limitations` 中保留，不能把局部 L2 审计当成整组 PASS。

修改后运行 `python tools/support_matrix.py --update` 和 `python tools/upstream_inventory.py`。一项功能可能要按芯片、模型、精度分别建多个场景；未列出的组合始终为未验证。

`installation.component_versions` 按核心（`core`）、兼容层（`compat`）、集成包（`integration`）记录实测版本；`component_sources` 保存对应源码来源，`versions` 保存第三方依赖版本。支持声明以实测提交为准。

支持表按单测与示例任务分组，配置明细和设备证据见验证记录。

<a id="validation-template"></a>

源码树等价复用必须保留每个 run 的实际提交。`source_equivalence` 保留历史同源证明；当前的 `adapter_source_validation` 登记各版本的完整实现文件、依赖和上游锁文件内容摘要，并重新核对当前源码。不同摘要不得称为源码树相同。复用已改变源码的旧证据时，必须逐场景登记精确文件差异、影响说明、适用范围及真实当前版本回归 run_id；`cuda-fp32` 仅接受 FP32 CUDA 回归；`cuda-recorded-dtype` 必须显式记录 `float16` 或 `bfloat16`，且场景与真实当前版本回归的 dtype 完全相同。两者均须匹配 CUDA、TP1、TRITON_ATTN、零 fallback、成功退出及精确源码变更；不能跨 dtype 外推。未受影响的 API 契约仍单独审查。未知提交、未审查场景、dtype 不符、失败回归、摘要变更或运行与场景提交不符均拒绝。历史原始证据不会被改写成新版本运行。 对源码已变而尚无受影响路径回归的旧成功配置，可使用 `historical-only` 保留原始证据；它必须为 `partial` 且 `coverage_complete=false`，不能贡献当前版本整组 PASS，仍须通过来源摘要和当前回归身份校验。

## 验证模板约定

`tasks.json` 只保存简短的中英文任务名（最多 80 字符），键必须与实际发现的任务分组完全一致，状态维护在 scope 中。

现有 `scope.json` 与 `results.json` 是支持表和验证文档的唯一状态来源。每个任务固定一个稳定锚点、一张设备摘要表；有实际证据时才显示配置明细。

| 记录 | 必填内容 |
|---|---|
| 选定范围 | `official_examples` / `test_nodes`：只列实际选择的代表配置 |
| 配置 | `models`、`parameters`：checkpoint 身份、dtype、输入规模和相关参数 |
| 对照 | `oracle`、`tolerances`、`device_execution`：独立参考、目标验收等级、描述性误差统计（定量阈值须经维护者批准）和实际设备放置 |
| 证据 | 匹配 backend 的 `run_id`、芯片和源码提交；原始结果与仓外产物摘要 |
| 未覆盖范围 | `limitations`：只写具体未覆盖配置或实际限制，不重复通用免责声明 |

芯片状态在执行证据通过源码、设备和节点校验后更新。“部分验证”表示所选配置已有实测覆盖，具体范围与验收等级见配置记录。

运行 `python tools/support_matrix.py --update` 同时生成两份中英文文档，再不带 `--update` 检查一致性。CI 同时检查任务名覆盖、稳定链接和证据边界。禁止手改生成页、临时加列、日期报告、流水账或额外结果文档。其他仓库复用时只替换任务发现、名称和真实证据，不复制 vLLM 的通过声明。

登记代表配置计划时，在 `backends.<device>.selection` 中仅填写 `reason`、`target_level`（Host 或 L1–L4）、`command`、`reference_command`，执行前状态仍为未验证。脚本/测试选择放在 `official_examples` / `test_nodes`，模型/checkpoint 放在 `models`，精度/输入放在 `parameters.dtype` / `parameters.input`。新增示例通过记录必须具备这些字段及匹配的执行证据。实际失败或未覆盖变体写进 `limitations`，不适用也必须有理由。

面向读者的证据链接必须指向 `docs/validation.md` 中生成的执行摘要。机器记录与原始产物引用保留在本维护说明中；摘要的数量、版本和源码身份必须来自同一份执行记录。

支持页只保留一段简短状态说明、验证/测试文档链接和矩阵。执行统计归验证文档，验收标准和复现方法归测试文档。

任务优先级由 `tasks.json` 的键顺序维护：单测固定第一，其后先打通离线生成和服务，再扩展常用能力、规模化与专项集成。两种语言的支持表与验证页使用同一顺序。新增任务须明确安排位置，不按名称或验证状态自动排序。排序是维护建议，可根据用户需求调整。

公开支持表只展示 CUDA、ROCm、Ascend 三列。证据结构、验证记录和内部回归工具继续保留 CPU；`SUPPORT_DEVICES` 独立控制展示，不能据此缩减证据校验设备集合。加速卡示例验收不要求每个示例先完成 CPU 验收。

任务粒度以实际工作流为准：独立算法、用途或子场景分别列项；同一任务的模型、设备、在线/离线配置可合并。上游有场景目录时链接目录，平铺脚本则链接真实代表文件，不虚构目录。`tools/example_tasks.py` 明确每个可运行示例的唯一归属；新增脚本须重新分类，不能自动并入父目录。内部检查与辅助文件不单列为用户任务。

示例发现同时覆盖脚本和仅提供操作文档/配置的工作流（如 Batch 文件推理、Helm 与监控部署）。文档任务单独标记，不要求伪造 Python 入口；对应状态仍按实际验收更新。

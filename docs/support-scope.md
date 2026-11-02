# 功能支持范围与持续验收

[English](support-scope.en.md) · [官方索引](upstream-guide.md)

官方快照和能力目录不自动授予支持。当前已完成 [85 项官方测试验收](official-tests-2026-11-02.md)，尚未执行整套官方测试。已有有限 CUDA 推理与服务证据仍以 [验证记录](validation.md) 的原基线为准。

## 文件职责

- `upstream/vllm/`：固定提交的完整 `tests/`（包含 fixtures）、requirements、examples、功能/入门文档、原版 pytest 配置、许可证和模型注册源码。测试不改断言；保留 Apache-2.0 许可证与原有版权声明。该快照不是可安装的完整 vLLM，运行时需要正常安装匹配版本。
- `upstream/lock.json`：提交、版本、下载归档摘要与逐文件 SHA256。源码来自官方 codeload；归档摘要用于后续复核，并非独立签名认证。
- `upstream/catalog.json`：从快照生成的功能文档、示例、测试文件和静态模型声明清单。测试文件数不是参数化 node 数；模型字典之间有重复，静态目录也不覆盖动态插件。
- `support/scope.json`：人工维护的验收场景。所有官方功能文档均有待评审条目，并补入基础使用场景；这些发现条目仍为未验证，已通过的限定测试场景单独登记；未列出的目录项同样为未验证。
- `support/case.template.json`：新增场景时复制的模板。一个功能可以有多个设备、模型或精度场景，不能用一个布尔值代替。

## 如何发现功能

先浏览[官方功能文档](upstream-guide.md)，再结合示例、测试、模型注册、CLI/API 参数和上游发布说明补充场景。四种自动目录分别统计，不能相加成为“支持率”。参数、环境变量、动态注册和功能组合仍需要人工评审；本工具没有声称自动穷举全部功能。

优先补齐安装、离线生成、在线服务、流式/并发、采样参数、KV cache、常用精度、长上下文、多卡、量化、LoRA、MoE、多模态及资源恢复。每项拆出实际边界，例如多卡需要区分 TP/PP/DP，量化需要区分具体格式和 kernel。

## 模板怎么填

为场景填写稳定 ID、关联目录条目、框架/adapter/上游提交、环境（Python、依赖、硬件、驱动）、模型 revision、参数、可执行测试 node、独立 oracle、容差、设备执行证据、性能结果和限制。证据引用已有报告及仓外产物哈希，不提交原始日志或模型。

状态使用 `unverified`（未验证）、`supported`（限定条件通过）、`partial`（部分通过）、`unsupported`（确认未支持）、`blocked`（环境阻塞）、`not_applicable`（有明确理由不适用）。`supported` 与 `partial` 必须有关联测试、环境和证据；通过 JSON 校验只代表记录结构有效，证据仍需人工审阅和真实运行。旧证据不能自动升级到新版本。

不要把“未验证”改写成“不支持”；也不要把 skip 改写成通过。测试报告应分别记录收集错误、通过、失败、skip、xfail、未选择项及原因，保留参数化 node 清单。新目录项默认未验证，不扩大承诺。

## 执行与更新

```bash
python tools/upstream_inventory.py
# 在已经安装匹配 vLLM 和测试依赖的隔离环境中，显式选择文件：
python tools/run_upstream_tests.py --backend jittor --device cuda -- tests/<path>/test_<name>.py --collect-only -q
python tools/run_upstream_tests.py --backend jittor --device cuda -- tests/<path>/test_<name>.py -q
```

尖括号路径须替换成目录里的真实测试文件。执行器使用上游自己的配置与 conftest，返回原始 pytest 退出状态；不会安装依赖、自动启用后端或自动认可支持。收集测试也会导入真实依赖，失败不应吞掉。它不是完整的双环境对拍或设备认证系统。分别准备原生 PyTorch 与 Jittor 环境，按本仓安装说明启用 shim；官方测试含参考模型时，审查参考端是否被 shim 一起替换，必要时拆成独立进程对拍。

不要直接在候选环境无审查安装上游全部 requirements，以免覆盖前端依赖。某些测试依赖未包含的完整上游工具/资源，需要在仓外固定提交的完整 checkout 中执行；记为依赖/执行范围问题，不能删断言或算通过。

升级时先同步远端并保留本地修改；在独立分支审查版本守卫与差异，显式替换旧快照后，从新提交的官方归档重新运行 `tools/upstream_inventory.py --archive <archive.tar.gz>`。工具拒绝覆盖现有快照；重建目录但保留人工 scope，逐项复核失效引用和过期证据，再执行受影响测试。上游快照、模板和所有 fixtures 随 sdist 保留，wheel 不携带它们。CI 校验字节完整性、目录一致性和支持记录，不代表 GPU 验收。

官方教程按固定提交链接，优先沿用其业务代码。安装步骤使用本仓说明；需要更换模型、限制精度、关闭功能或改变默认参数时，记录为场景差异。只有真正执行过的原版示例才能标记通过。

## 更新可读表格

修改支持记录或更新能力目录后，运行 `python tools/support_matrix.py --update`。工具补充新增功能文档条目，保留既有证据和旧条目，失效引用需显式复核。不带 `--update` 时检查一致性，供 CI 使用。查看[功能支持范围表](support-matrix.md)。

执行器要求显式指定 `--backend jittor|torch` 与 `--device cpu|cuda`，在运行 pytest 的同一进程中核对 Tensor 归属并执行设备探针。Jittor 模式禁止后端回退，并核对前后计数。`--evidence <仓外新文件.json>` 保存实际收集节点、各阶段结果和收集错误；文件不得已存在。该记录不把同进程参考自动视为独立 PyTorch 对拍。

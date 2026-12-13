# B1 官方批量单测 Harness：供 NPU 工作线参考

此目录提供 CUDA B1 已实际使用的调度器代码快照，便于另一台服务器直接查阅。它是**参考分支**中的独立目录；不改变产品实现、main、Framework pin 或正式 Support。

## 阅读顺序

| 文件 | 作用 |
|---|---|
| `test_harness.py` | SQLite 任务/批次账本、任务唯一身份、结果校验、状态查询、停止和恢复 |
| `inventory_refill.py` | 从 inventory 自动补充队列、历史去重及可执行性筛选 |
| `test_harness_host.py` | 不依赖真实设备的隔离调度合同测试 |
| `execution_backend_cached.py` | 执行后端参考：Native/Jittor 子进程、真实收据、资源门禁接入、缓存租约及计时 |
| `config.cuda-reference.json` | 去除机器私有路径与身份的配置结构模板；不是可直接启动的配置 |

前四份 Python 文件与 CUDA 运行版逐字节一致。原文件位于运行目录而非 Git checkout；本次发布 Commit 才是这份参考快照的 Git 身份，不能用被测 Adapter 或 Framework Commit 代替。源码 SHA256 与模板变换见 `SOURCE_MANIFEST.json`；完整文件校验见 `SHA256SUMS`。

## 在新机器上验证阅读副本

进入本目录，在 Python 3.11 环境运行：

```bash
sha256sum -c SHA256SUMS
PYTHONDONTWRITEBYTECODE=1 python3 -B test_harness_host.py
```

此测试使用私有临时目录及模拟执行后端，不启动 CUDA/NPU，也不建立官方节点 PASS。控制器的 CLI 及参数可用 `python3 -B test_harness.py --help` 查看。

## NPU 适配边界

- 先复用 inventory、SQLite 状态机、分批、收据检查、去重、失败归档及断点恢复。RAW PASS、严格退出0/fallback0 PASS 与 BLOCKED 应分别登记。
- 设备健康、可用内存、进程归属、协作锁、Native/Jittor 启动器和完成/清理证据需替换为 NPU 的真实实现；CUDA 的资源数值不是 NPU 门限。
- 后端仍引用 CUDA 环境中的 runner、owner guard、`b1_compile_cache` 和计时模块，且保留原运行版的 `LEDGER` 绝对路径。这些依赖不在本次五文件分享范围内；**不要直接在 NPU 上执行原 backend 或配置**，应先接入 NPU 独立路径、锁、账本和运行器。
- 不共用 CUDA B1 的活跃数据库、缓存、协调锁或源码。示例模板刻意使用未填身份，以免未经核验启动。
- 编译缓存按源码/Framework/Core/环境/角色/架构隔离；不能跨版本继承测试 PASS。普通断言失败可以继续，资源安全和系统性执行器故障必须保留阻塞。

## 验收范围

历史 CUDA 的具体实测结果仍属于各自原版本，本目录不带模型、数据库、原始数组/日志、缓存或二进制；也不声明已经完成 NPU 适配、通用部署或完整 Harness 依赖打包。

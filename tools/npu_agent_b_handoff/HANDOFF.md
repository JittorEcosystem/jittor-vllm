# NPU B1/B2工作交接（2026-12-16）

[English](HANDOFF.en.md) · [人工操作](MANUAL_RUN.md)

## 当前结论

本次只做代码保全、推送和交接，没有新开NPU实验。原长期Goal尚未完成。主机只读进程检查未发现B1/B2测试Worker、控制器或资源等待器；不要把状态文件内的历史PID当作活进程。

| 独立账本 | 当前正式结果 |
|---|---|
| Support | 11 PASS、10 PARTIAL、2 FAIL、46 BLOCKED，共69组 |
| 官方真实NPU节点 | 456个不同节点：433 PASS、23 FAIL |
| 固定200集合 | 159 PASS、19 FAIL、22 BLOCKED |
| 最近B1 SCREENING阶段 | 121/121筛查断言通过；119个新节点、2个历史FAIL复验；不计正式PASS |
| 最近严格Native/Jittor配对 | 新增0 |

正式账本三份SHA和证据路径见`SERVER_ARTIFACTS.json`。Support原文件的历史summary存在1 FAIL/47 BLOCKED旧值；按69组逐条状态核对是2 FAIL/46 BLOCKED，不改写冻结文件。已完整通过组为2、18、28、30、31、34、35、58、59、62、68，不重复运行。

## 代码与分支

推送仓库为`https://github.com/JittorEcosystem/jittor-vllm`，交接分支`tools/npu-agent-b-handoff-20261216`。最终Commit及远端核验见服务器交接目录的`PUSH_RECEIPT.json`。没有合并正式PR、没有改main，也没有将Framework代码混入Adapter。

交接工作目录：

```text
/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/worktrees/agent-b-handoff-20261216
```

此分支从已获取的远端main `711d73060e2bfe02f853f871fea2cb3dc3aba63f`建立，仅新增`tools/npu_agent_b_handoff/`。源码快照保留原字节，不代表在新位置重新验收；不要安装交接分支的产品代码冒充下列候选。

| 用途 | Framework及compat（Jittor/jittor） | Adapter（JittorEcosystem/jittor-vllm） | 当前状态 |
|---|---|---|---|
| 已跑121项B1 | f2b5739f149f80c13d696f45f6c282bcee115296 | 9456fed63b973ebd082163bb52016c11a1cf1c0e | 复用旧Core、阶段耗尽 |
| 第55组已执行构建 | 21dbcb6687ef125004f5419cb7901360cbcc1e18 | 5df0cd310cef37bb7ca4d811607a878f7a2f72f6 | 尚无可加载Core |
| 第4组已构建及待批续跑 | 955e57ffac13514a4523bb3ee8df35029fc0f1ac | 29a074a2f9c8ef882080d850f2a7f702231c6b20 | 新Core资格通过，HTTP NOT_RUN |

Framework仓库`https://github.com/Jittor/jittor`；本地`/beegfs/home/tuser028/qwen35-jittor/third_party/jittor`。compat随同Framework精确提交，不独立猜测版本。从零拉代码时，交接源码用本分支；产品源码按上表选择精确commit，不能把不同阶段拼接成一个候选。新机器仍需正式安装/来源门禁、匹配Core及适用授权，不能拷贝旧stamp省略构建身份核验。

2026-12-16远端核对：Adapter PR #237 `task/acl-jina-matryoshka-r85`为OPEN/Draft，HEAD `64e34b0b9b50f512067825772bba342c7d2675d6`；PR #234 `task/acl-v2-trace-r83`为OPEN/Draft，HEAD `6156a9c5bb18d70953b45c41440c2f750b5a5bf9`。这些HEAD不等于上表冻结候选。Framework各冻结提交对应PR当前状态本轮未核对，不宣称已合并。

旧B1 worktree：调度器`agent-b-npu-screening-scheduler-20261208`在`agent-b/automated-npu-screening-20261208`、SHA `f8fa40d811a1c6563c7f55b02033bc65701f8785`；短批执行器`agent-b-npu4-short-batch-20261209`在`agent-b/npu4-short-batch-20261209`、SHA `4a67d04c374a783e99f1328558287f9477e7d66d`，二者检查时干净。它们的origin是服务器本地路径，不能将其误当GitHub已推送证明。

人工worktree `agent-b-native-witness-boundary-fix-20261209`在`agent-b/native-witness-boundary-fix-20261209`、SHA `5adaf4106b8a3db5b6c7421abe00b809b8461821`，有未提交的`tools/basic_batch.py`。已原样复制至快照`manual_unaccepted/`，差异保存在服务器`UNCOMMITTED_BASIC_BATCH.patch`。原有tar包及manual-backup保留原位，未上传，不删除。未将此修改追认为已测实现。

## B1最近实际执行

服务器根目录统一记为：

```text
LAB=/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab
ST=LAB/_state
```

权威执行包为`$ST/b1-9456-alias-merge-reception-20261215`。同一历史控制器PID2641199在物理NPU0自动运行1、1、50、50、19五批；历史Worker为2643495、2650279、2657271、2663661、2669771，均已退出。Core重新构建0、进程导入5、fallback0，自然退出、V2释放、缓存审核通过。原始断言未改。

120项来自`TestFusedAddRMSNorm::test_inplace_semantics`，1项来自`test_merge_attn_states_both_empty`，仅2个文件/函数。**没有完成跨3个测试族、500新节点或严格双端配对。** 本轮没有实际普通FAIL，不能以此声称已实测普通FAIL后自动续批；该负例机制目前主要有Host验证。

吞吐：控制器完整481.779秒，121项约904.15节点/小时，119新节点约889.20/小时；三批大批次119项/270.417秒约1584.22/小时，仅短样本。五批间隔总127.234秒；资源检查/观察项43.160秒包含主动安全观察，不全是外部占卡。pytest区间约203.082秒、监督子进程区间313.250秒，均不等同纯NPU算子时间。旧state里的`supervised_worker_seconds_total`口径与PROCESS_TERMINAL不同，以独立结果报告说明为准。

从用户批准到B1完成约9132.886秒，119新节点端到端约46.91/小时，包含B2构建及空档。第4组结束到B1启动约90分钟空档，未证明是设备或授权等待；跨B1/B2阶段自动调度尚未实现，不能隐藏为空闲资源问题。

`physical0/run/state.json`为QUEUE_EXHAUSTED，节点/5次导入预算已用完。现有同控制器自动续批是真实实现；动态补队列父阶段`b1-parent-producer-refill-v4-20261215`仍是Host草案，未获执行授权，仅4个已审定selector，不能宣称已具备1000个可运行节点。其Request为`524eb4dcf43d05766c0a3b5812370926686dd41e11a420a6226c82aa2f44e93d`，未批准。

Native环境在`$ST/manual-native-npu-20261209/venv`，历史torch2.10.0+cpu/torch-npu2.10.0/CANN9.0.1烟测通过。Native v6在收集时因llguidance依赖失败，官方CALL=0，许可已耗；v7 grammar修订仅Host方案，未批；原目录`$ST/b1-native-paired-20261213/native-runner-v7-grammar-20261215`，11份源码也保全在`snapshots/b1_native_v7_pending/`。不能将compat内部参考或CPU比较写成独立Native-NPU严格PASS。

## B2最近实际执行和下一步

**第55组：** 包`$ST/b2-g55-21db-core-offline-request-20261214`。构建事务已尝试1次，Core加载0，原离线入口0。资格子进程在1495.04秒被自己的Host租约截止机制终止，不是数值FAIL；外层`timed_out=false`不代表完整成功。保留315个已完成.o、1012个部分产物文件/56,238,277字节，未链接出Core.so。原安全监管清理自有组，无剩余进程，旧缓存保持。不可用该半成品运行模型，也不可复用消耗的构建授权。即便原单离线CASE通过也只覆盖第55组6入口中的1项。

**第4组：** 包`$ST/b2-http955e-bootstrap-corrected-request-20261214`。新Core实际构建1次成功；bootstrap及validator共2次导入尝试，资格来源通过，SDK物理0/逻辑0/用户0互相映射、fallback0。bootstrap约1459.7秒，整个阶段1535.90秒。剩余批准时间不足完整HTTP1080秒封套，控制器正确拒绝；HTTP执行0、Token0，没有HTTP/shutdown验收。不是“HTTP复验失败”，也不是Support PASS。Core保全，不再重建。

最优先恢复项是**第4组零构建HTTP续跑**：`$ST/b2-http955e-zero-build-continuation-request-20261215`。14项Host回归和Root独立4923输入哈希/69 Python语法核验已完成；不重复在冻结目录运行会改写时间戳的Host回归。

- Manifest `edadc49fd395ebe11df711429628f115532e55da1f0a2867ee3c6383aea99776`
- Request `0376c6b067c587a8ca1fec90d27450696e58b4de4e78873d2578bae6776d7550`
- **尚未获用户明确批准，ROOT_GO及USER_AUTHORIZATION未创建，本次push请求不等于执行批准。**
- Core构建0、qualification Runtime0、API及EngineCore导入最多2；仅物理NPU0。
- 原始5请求/9会话，每请求60秒、shutdown60秒不延长；HTTP设备1080秒；Host前检120、收尾120，总1320秒，外层kill封套最多1330秒；重试0。
- 最低空闲HBM49152MiB，自有监测阈值24576MiB，分类共享准入及V2锁、严格Core/源码/缓存约束不变。
- 非产品修复：修正接收器原先固定逻辑设备1的检查，必须与实际资格映射0相等；两个不匹配方向仍拒绝。

旧三项批准Request（B1 `049066cf…`、G55 `5bc37907…`、G4 `8ec673cc…`）均已使用，不能因为24小时尚未届满就再次执行。新续跑须独立批准、工具审批及最新资源准入；不能手工改旧GO、复制预算或跳过审批拒绝。

## Core与环境保全

B1原Python：`$ST/b1-f2b-ce3-host-reception-20261205/env311/bin/python`，Python3.11.17。原CANN脚本`/beegfs/home/tuser028/qwen35-jittor/.cann/9.0.1/cann-9.0.1/set_env.sh`。实际运行使用原CONFIG/ENVIRONMENT的完整环境字典；不要在个人shell猜设PYTHONPATH或将Host说明混入环境变量。

B1 Core路径与stamp在原`physical0/CONFIG.json`的`Core`/`stamp`字段：

- Core SHA `4b71c408c7a5a49eb795f6ced095b520d9cf2d0114a39b34b9d8629c4106b11d`
- stamp SHA `d1a96f10de688edfd4cdfd022a084c586e0e5a7444fb411ebf0bc149404389a4`

G4新Core在`$ST/b2-http955e-bootstrap-corrected-request-20261214/private/jittor-home/.cache/jittor/jt2.0/g++10.3.1/py3.11.17/Linux-5.10.0-3xc6/aarch64/6825796b7e15/http955e-bootstrap-corrected-independent-20261214/cfg0a6005be/jittor_core.cpython-311-aarch64-linux-gnu.so`：

- Core SHA `1730853857164364beb1a04cbd3aa998fd64eece6e619e92771b736c5606dc02`
- stamp SHA `afa86f3e634b1bee6159d7840fea10afd0de9bd4d1efafbcf9b0cbafe27e8997`

不要搬动Framework安装目录、compiler wrapper、cache-name或stamp。G4 provenance的原路径及构建输入是验收组成部分。新请求`QUALIFIED_CORE_PROVENANCE.json`记录完整路径和来源。

V2合同SHA `d3e5020cb16c7b2e105e29ba62ff5bb2a60f61bda18b5f193c441f397349b1fe`。实际绑定在`$ST/npu-test-coordination-20261118/lock-v2-activation-20261129/bindings/B/lock_binding.py`。禁止删除或换锁。NPU3历史507033/AICPU/TSD/HDC故障未证明恢复前不使用。NPU2/4/5/6/7低显存driver身份缺证仍有管理员取证请求；不能仅凭Health OK/0%放行，也不能一概因存在进程拒绝。所有新运行须即时检查，不沿用历史显存快照；不干扰外部UID/进程。

## 其他恢复队列

1. 第11组：saved-QKV严格门禁仍1/24576 FAIL，索引[4,923]；NPU 0.00189208984375，Native CPU BF16 0.00189971923828125，差7.629e-6，大于原阈值约3.057e-6。FP64/精确有理数参考支持NPU，但ACL累加路径尚未充分证明，不自行改容差、不重读已取数组。
2. 第12组：3/16 CASE，其中2项NPU、1项CPU；待批准资产下载及剩余入口，不能把转换CPU CASE当NPU。旧501MB权重不重复下载。
3. 第29组：`$ST/b2-g29-64e34-host-reception-20261215`已完成63文件安装/Git一致和55项Host检查；候选Framework955e/Adapter64e34…，尚无该精确设备执行授权，不能沿用G4许可；DP4不在单卡范围。
4. 第55组：先提交基于保全部分产物的有限增量构建申请，不盲目重建；补齐全部6入口合同。
5. B1后续：新有限阶段授权、合格跨族队列、缓存转换审定、自动补队列真实验证；保留普通FAIL续批与独立Native配对验证缺口。

失败汇总沿用`failure_inbox.py`/A_INBOX；当前121项没有产品FAIL，失败队列为空，收据`NO_FAILURE_CANDIDATES`且`A_ACK:false`，不能声称A已确认接收新缺陷。不要把G55超时或G4预算拒绝误交为产品数值错误。

## 交接停止范围

本次代码推送/交接完成不代表原NPU Goal完成。没有安装后台守护或跨IDE恢复服务；关闭会话后不会自动继续测试。

- STOP_REASON：用户要求进行工作交接；当前交付源码快照、证据索引及操作手册。
- STOP_SCOPE：LOCAL（本次推送交接阶段完成，不将原Goal标为完成）。
- REMAINING_ACTIONABLE_TASKS：原三项已批设备阶段内为0；长期队列仍未完成。
- ALL_TASKS_COMPLETED：FALSE（长期NPU Goal）；本次推送交接以PUSH_RECEIPT为准。
- RESUME_CONDITION：阅读本文件与V51、确认新精确许可和工具审批、检查即时设备/V2/Core/缓存门禁。
- NEXT_TASK：第4组复用955e合格Core的零构建HTTP续跑申请。

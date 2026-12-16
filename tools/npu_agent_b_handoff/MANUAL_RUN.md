# NPU人工交接操作手册

[English](MANUAL_RUN.en.md) · [背景与限制](HANDOFF.md)

以下命令在已有VS Code/SSH终端的`cscg-hw00`、用户`tuser028`执行。登录别名/IP本轮未核实，不编造新的ssh命令；保留当前已有登录方式。当前没有测试运行，不需要杀进程或清理锁。

## 1. 必做：进入工作区、核对版本

```bash
LAB=/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab
ST="$LAB/_state"
cd "$LAB/worktrees/agent-b-handoff-20261216"
hostname
id -u
git status --short --branch
git log -1 --format='%H %s'
python3 tools/npu_agent_b_handoff/verify_archive.py --check-server-sources
```

预期机器`cscg-hw00`、UID10028、分支`tools/npu-agent-b-handoff-20261216`，核验输出`SOURCE_ARCHIVE_IDENTITY_AND_SYNTAX_PASS`、343个源码文件。命令已实际执行；不调用NPU。源码原文件有后续合法更新时，原文件对比会拒绝，应先核对变更，不能改哈希掩盖。

从另一台机器取交接源码（不包含服务器环境，未在新机器实际运行验证）：

```bash
git clone --branch tools/npu-agent-b-handoff-20261216 https://github.com/JittorEcosystem/jittor-vllm.git jittor-vllm-npu-handoff
cd jittor-vllm-npu-handoff
python3 tools/npu_agent_b_handoff/verify_archive.py
```

Commit以服务器`$ST/npu-agent-b-handoff-20261216/PUSH_RECEIPT.json`为准。不要在已有脏工作区直接切分支。无需重装产品、重编Core或下载模型来查看交接。

## 2. 必做：查看B1实际状态、速度及逐节点结果

```bash
B1PKG="$ST/b1-9456-alias-merge-reception-20261215"
B1PY="$ST/b1-f2b-ce3-host-reception-20261205/env311/bin/python"
"$B1PY" -B "$B1PKG/runtime/host_check_entry.py" --config "$B1PKG/physical0/CONFIG.json" status
cat "$B1PKG/ACTUAL_FIXED121_CONTINUOUS_SCREENING_RESULT_V2_20261215.json"
less "$B1PKG/ACTUAL_SCREENING_121_NODES_20261215.tsv"
```

已在服务器验证status退出0，输出pytest7.4.4及QUEUE_EXHAUSTED、batches5、Core_imports5、121个SCREENING、nodes_remaining空。**它没有正在运行，也不能用旧ROOT_GO恢复已耗尽阶段。** 904.15节点/小时是完整控制器样本；不是独立Native配对速度，也不是纯算子速度。

历史日志：

```bash
less "$B1PKG/physical0/run/batch-003/execution/worker.stdout"
less "$B1PKG/physical0/run/batch-003/execution/worker.stderr"
cat "$B1PKG/physical0/run/batch-005/execution/PROCESS_TERMINAL.json"
```

原始断言、fallback、ACL窗口证据、自然退出和缓存审核必须一起审查。SCREENING_ASSERTIONS_PASS_ACL_WINDOW不是正式账本PASS；不得手工给正式账本加121。

## 3. 必做：查看B2结果及待批申请

```bash
G55="$ST/b2-g55-21db-core-offline-request-20261214"
G4="$ST/b2-http955e-bootstrap-corrected-request-20261214"
NEXT="$ST/b2-http955e-zero-build-continuation-request-20261215"
cat "$G55/ACTUAL_QUALIFICATION_TIMEOUT_DISPOSITION_V2_20261215.json"
cat "$G4/ACTUAL_CORE_PASS_HTTP_NOT_RUN_DISPOSITION_20261215.json"
cat "$NEXT/PERMISSION_REQUEST.json"
sha256sum "$NEXT/RUN_MANIFEST.json" "$NEXT/PERMISSION_REQUEST.json"
```

预期Manifest `edadc49f…`、Request `0376c6b0…`，完整SHA见HANDOFF。第55组Core未链接，不可加载；第4组Core成功但HTTP=0。新申请尚未批准，无ROOT_GO，不得自行生成批准记录。

## 4. 可选：只读检查当前自有进程及设备

```bash
ps -u 10028 -o pid,ppid,etime,args --width 200 | rg 'screening_controller|screening_worker|phase_controller|native_controller|native_worker|g55_worker|received_engine_worker' || true
npu-smi info
```

ps命令用于观察，不发送信号。输出包含查询命令本身时不代表Worker存在，结合PID、PPID、启动时间和完整argv核对。`npu-smi`仅是实时管理快照，不能代替分类共享合同/完整持续负载观察、V2、Core/缓存及授权检查；本次交接没有重新进行设备准入。NPU3历史故障不因Health OK自动恢复。

## 5. 可选：Host核对Core文件，不加载Runtime

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib,json
s=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state')
b=json.loads((s/'b1-9456-alias-merge-reception-20261215/physical0/CONFIG.json').read_text())
g=json.loads((s/'b2-http955e-zero-build-continuation-request-20261215/QUALIFIED_CORE_PROVENANCE.json').read_text())
for record in (b['Core'],b['stamp'],g['newCore'],g['stamp']):
    p=Path(record['path'])
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],str(p)
    print('IDENTITY_MATCH',p,record['sha256'])
PY
```

四项已实际核验匹配。文件存在/哈希相等不代表实际Core加载、NPU健康或测试PASS。异常立即停止对应设备任务；不改stamp、不复制旧Core冒充新候选。

## 6. 下一项真实执行：必须先批准新G4精确申请

当前**没有合法可立即重跑的设备命令**，原因是原三份一次性阶段均已用完，新HTTP续跑未批。不要复用旧ROOT_GO，也不要通过命令手工伪造授权。下一接手者取得用户针对新Request的直接批准及正式工具审批后，由原冻结流程建立独立ROOT_GO、USER_AUTHORIZATION，完成最新资源/V2/源码/缓存门禁，再执行Manifest原入口。

下面是已核对文件存在和Manifest argv的命令，**续跑本身尚未执行验证，仅供批准后使用**；保持注释，避免误启动：

```bash
# 当前禁止执行：仅在新精确批准和工具审批完成、ROOT_GO合法建立后使用。
# /usr/bin/timeout --signal=TERM --kill-after=10s 1320s \
#   /beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/bin/python -I -B \
#   "$NEXT/phase_controller.py" --execute --root-go "$NEXT/ROOT_GO.json"
```

控制器自己使用冻结ENVIRONMENT、V2及守护；不要另外启动validator --check-only、手动重编Core、改60秒HTTP超时、另开并发B1。历史自动审批拒绝保留，不通过换入口绕过。

运行时日志和结果将写入`$NEXT/execution/PHASE_RESULT.json`及`$NEXT/http-packet/`（尚未创建，属预计路径，以正式控制器materialize结果为准）。客户端、Core来源、Token/响应、fallback0、逐进程自然退出、shutdown、锁释放及旧缓存全部通过，才能交完整Support合同独立审定。进程退出0或Core资格通过不能自动给Support加一。

## 7. 停止与恢复规则

现无运行任务，无需停止。B1原控制器具备批次边界stop/resume，但当前阶段耗尽，不能演示为可续跑；下列只说明**未来新阶段**已有的命令形式：

```bash
# 新阶段仍有效且有剩余预算时，使用其精确CONFIG和ROOT_GO：
# "$B1PY" -B "$B1PKG/runtime/host_check_entry.py" --config "$B1PKG/physical0/CONFIG.json" stop
# "$B1PY" -B "$B1PKG/runtime/host_check_entry.py" --config "$B1PKG/physical0/CONFIG.json" --grant "$B1PKG/physical0/ROOT_GO.json" resume
```

不能把上面的旧路径直接用于新阶段；必须按新正式绑定提供对应入口。停止在安全批次边界生效，不杀外部进程，不删锁/数据库/缓存。B2用原控制器及原有进程组监管自然收尾；紧急异常交接时先核对自有PID/启动身份，不能使用`pkill python`或`killall`。没有为本次交接安装后台服务，窗口关闭后不保证任务继续或自动恢复。

## 8. 结果判定与人工可处理范围

- PASS：对应完整合同均实际满足；本项目单端筛查另列SCREENING。
- FAIL：实际执行后断言或合同不满足，保留首错；不得擅自改容差。
- PARTIAL：仅部分入口/CASE满足；不能增加完整Support PASS。
- BLOCKED：资源、权限、依赖或产品先决条件阻止完成，标明范围。
- NOT_RUN：未实际执行，不能因收集/编译/Host通过改为PASS。

人工可安全做只读status、日志、SHA比对、向接手者提供完整Request与首错。正式新授权生成、缓存桥接、设备身份变更、Core重建、未知进程处理或数值合同变更，应按原门禁交接；不要靠猜测手工修改。所有原始证据和模型保留原位。

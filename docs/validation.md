# 独立提取验证记录

[English](validation.en.md) · [版本矩阵](versioning.md)

- 日期：2026-10-30。
- 状态：本地提取与宿主契约已验证；未发布，主仓切换尚未完成。
- 来源提交：`2772b88f5a40cf0130e89d8256556ed2893d4d68`。
- 环境：Python 3.11.16、pytest 7.4.4、NumPy 1.26.4；工具依赖见 requirements/。
- 维护归属：adapter仓库维护者。
- 复查条件：adapter代码、版本/source guard、公开compat机制、测试策略或打包规则变化。

## 实际执行范围

`python tools/run_host_tests.py`：**439 passed，53 deselected**，无失败。
53项为39个实际运行时用例、14个外部VERL oracle用例；另外14个纯运行时测试文件在导入前
明确排除。所有测试文件必须在显式分类清单中，新文件或缺文件导致错误。原始396个test函数名
与所有测试文件保留；新增7个独立测试支持的回归用例。此数量不能当作真实下游/设备覆盖率。

未设置`JITTOR_COMPAT_SOURCE`，没有Jittor主仓PYTHONPATH。先从固定来源提交的独立compat
快照构建wheel，再以`--no-deps`安装到host工具环境，测试通过发行元数据定位其中的公开机制。
这套环境刻意不初始化原生核心：**不是完整数值依赖闭包，不声称pip check或真库训练通过**。
测试使用真实的纯Pythontransaction/tensor-state机制与显式的非数值host替身。

缺少`JITTOR_VERL_ORACLE_BOOTSTRAP`时，显式选择oracle套件返回错误码4；没有将外部脚本
缺失转换成成功skip。相应bootstrap在来源树中也未提供，不捏造替代来源。

## 版本、来源与发行边界

- `python tools/check_compatibility.py`：8个适配scope、17个源码模块的版本/hash常量与矩阵一致；同时检查包版本、依赖与entrypoint。
- `python examples/verl/grpo/check.py --metadata-only`：元数据结构通过。
- `python examples/verl/grpo/check.py --require-training`：预期返回2，完整GRPO未验证。
- `python -m build --no-isolation --outdir "$ARTIFACT_DIR"`：构建独立sdist以及从该sdist生成的wheel。
- `python tools/check_artifacts.py "$ARTIFACT_DIR"`：wheel的Python成员精确等于33个运行时源文件，无tests/conftest；sdist保留测试、fixtures、教程、版本矩阵和来源。

构建输出和原始日志保存在仓外未版本化状态目录。固定上游GRPO脚本与14个来源文件已在线
核实并保存SHA256；未执行官方脚本、未下载权重或数据。默认运行其训练检查会明确拒绝授予
完整训练通过状态。

## 尚未完成

- CUDA、Ascend、多卡、真实下游端到端数值与性能复验。
- 完整VERL GRPO的Ray worker身份、rollout、更新权重同步、reward和checkpoint恢复。
- 原主仓库中库专属生态harness/collector/nightly的全部迁出与双仓CI切换，详见[迁移清单](migration.md)。
- Python发行物发布以及主仓旧副本删除。GitHub私有仓库已创建，代码推送与默认分支由远端核验。

历史报告的版本、提交和设备身份保留，不将它们改写成新仓库已经执行的结果。

补充：从sdist解包到另一目录、取消源码覆盖环境后，host套件再次得到439 passed、53 deselected。已安装adapter wheel的隔离导入确认6个entrypoint且无tests/conftest。33个运行时Python实现与提取前逐字节一致；错误包版本和错误源码guard两个反例均被矩阵检查拒绝。

## vLLM仓库设计检查

同日新增版本profile与维护文档；host套件442 passed、53 deselected。新增三个profile用例覆盖合法历史范围、错误源码SHA和未取得证据的引擎声明。版本/源码矩阵与profile一致性检查通过，仍无新设备或完整vLLM引擎验收。GitHub仓库可见性已通过API核对为private。

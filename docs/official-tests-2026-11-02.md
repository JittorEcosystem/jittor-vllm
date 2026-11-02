# 官方 vLLM 测试：第一轮有界验收

[English](official-tests-2026-11-02.en.md) · [逐节点证据](official-tests-2026-11-02.json) · [支持表](support-matrix.md)

- 状态：限定场景通过，非整库支持。
- 日期：2026-11-02；维护者：Jittor maintainers。
- vLLM：0.29.0，提交 `98dff2a81d747d1dba01a47f939f48c3526d4206`。
- 核心/compat：2.0.2，安装源码提交 `10eee84f7f7ab6af26f0e96415297dc40ed3ab9e`。
- adapter：2.0.0.dev4，运行代码与测试入口基线 `ee603d7`；完整提交、源码及安装包摘要见机器记录。
- 复验条件：框架、前端、adapter、上游、依赖、设备、测试或证据采集方式变化。

## 实际范围

| 官方测试 | 用例数 | 验收内容 |
|---|---:|---|
| `tests/test_sampling_params.py` | 11 | 参数校验，非完整采样生成 |
| `tests/test_outputs.py` | 1 | 输出对象新增字段兼容 |
| `tests/test_logprobs.py` | 7 | logprob 数据结构 |
| `tests/v1/sample/test_trace_replay_params.py` | 12 | trace 参数、clone 与非法输入 |
| `tests/test_request_input_bounds.py` | 24 | 请求输入边界 |
| `tests/test_scalartype.py` | 12 | 标量类型 min/max 元数据 |
| `tests/test_attention_backend_registry.py` | 4 | 后端注册，非注意力数值执行 |
| `tests/v1/test_outputs.py` | 13 | 输出转换、logprob 切片与采样掩码 |
| `test_batched_count_greater_than_correctness` | 1 | 真实 CUDA 比较计数，预期 `[2, 2]` |

Jittor 与独立原生 PyTorch 环境各通过 **85/85 个选定节点，零 skip、零失败**。前七个文件构成 71 项 host 组；最后两行构成 14 项输出组。输出组既有明确 CUDA 运算，也有 CPU 数据结构，不能称为 14 个 GPU kernel。

这是八个完整测试文件加第九个文件的一个明确节点；快照共有 1,468 个测试文件，未选择部分没有变成“已支持”。同文件的 Dynamo 不重编译测试未纳入，不能由比较计数结果推导编译器支持。

两边独立执行相同官方断言。固定预期值的用例有外部预期，部分用例仅验证候选内部一致性；此次没有跨进程导出所有中间张量对拍，不授予完整数值一致性等级。未新增模型生成、HTTP 服务、训练、量化、多卡、长上下文或性能声明；历史 Qwen/HTTP 记录仍保留原 2.0.1 基线。

## 修复与安装复验

[主仓 PR #18060](https://github.com/Jittor/jittor/pull/18060) 修复官方 conftest 对 `torch._inductor.utils.fresh_cache` 的导入阻塞。Jittor 没有 Inductor：导入可用，实际调用明确抛出 `NotImplementedError`，不伪造成功缓存隔离。

普通 pip 安装实验发现：只换源码 URL、保留 2.0.1 版本会沿用旧安装。[主仓 PR #18061](https://github.com/Jittor/jittor/pull/18061) 将核心和前端同步升级到 2.0.2，adapter dev4 固定该源码。隔离升级夹具从只读可见的核心/前端 2.0.1、adapter dev3 开始，普通 pip 自动安装三个新版本，未使用 `--no-deps`、强制重装或手工源码补丁。

最终 85 项 Jittor 验收使用实际安装包，已移除开发源码覆盖。PEP 610 来源指向固定官方提交，关键核心/compat 文件及全部 16 个 adapter 运行文件与预期源码一致。两组父进程均核对 Jittor Tensor 归属、设备探针和零回退计数；这不替代每个测试及子进程的设备证明。

原始失败没有删除：缺少 tblib、缺少 fresh_cache 导入、同版本升级未替换，以及参考环境的交叉依赖污染，均记录为未通过的尝试。参考环境污染在执行测试前被拒绝；切断依赖后重新完成原生 PyTorch 85 项验证。

## 复现与维护

环境：Linux x86_64、Python 3.11.16、RTX 4090、驱动 580.178.04、CUDA 工具链 13.0.88、Triton 3.7.1、NumPy 2.3.5；原生参考 PyTorch 2.13.0+cu130。候选与参考使用独立解释器和缓存，参考不继承 shim 路径，也不引用候选可变的 site-packages。

按[安装说明](quickstart.md)配置候选，额外安装 `requirements/upstream-smoke.txt`，在仓外新路径保存证据：

```bash
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite host-contracts --evidence "$STATE/host.json" -- -q
python tools/run_upstream_tests.py --backend jittor --device cuda \
  --suite output-contracts --evidence "$STATE/outputs.json" -- -q
```

原生环境使用相同命令，将 backend 改为 `torch`。选择清单在 `support/upstream-suites.json`；不得改上游 conftest、断言或用 shim 充当参考。执行器保存收集节点、各阶段结果及失败阶段，证据文件不可覆盖。

维护者门禁：adapter host 325 passed；主仓原修复 core 327 passed / 45 skipped / 1 xfailed，编译回归与结构检查 1605 passed / 4 skipped；2.0.2 版本调整后编译 fidelity 与结构检查 1582 passed / 4 skipped；布局检查通过。本轮未重跑全量 smoke。

原始日志、编译缓存和完整运行 JSON 位于 `$JITTOR_LAB_ROOT/_state/vllm-official-tests/20261102/`，不版本化；此页及机器记录保存范围、节点、来源和摘要。支持表只新增九条限定断言场景，原有 60 项能力发现条目仍待逐项验收。未配置或声称已运行远端 GPU nightly。

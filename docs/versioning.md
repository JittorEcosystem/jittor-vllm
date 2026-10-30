# 版本与验证范围

[English](versioning.en.md) · [迁移边界](migration.md) · [机器可读矩阵](../compatibility.json)

本地拆分候选版本为 **`jittor-torch-adapters==2.0.0.dev1`**，依赖 **`jittor-torch==2.0.0`**。它不是已发布的发行版，也不表示拆分后重新完成了数值或硬件验收。Python 包名仍为 `jittor_adapters`，通过 `jittor.module_patches` 注册六个库的入口；安装本包不会自动安装各下游库或真实 PyTorch。

代码从 [Jittor固定快照](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/adapters) 提取。原仓的包版本是2.0.0；新候选使用开发版本区分新发行来源。尚未发布的候选可调整版本，但发布过的版本不得覆盖内容。将来升级core/frontend或增加下游版本时，更新依赖、矩阵、守卫和实际验收记录，不能仅扩大版本范围。

## 三种不同的“支持”

1. **版本/源码守卫接受**：私有函数签名、源文件或源码哈希符合已知形态。这不是数值通过。
2. **历史数值证据**：原框架提交、原上游版本、明确device和用例在报告中通过。提取文件不使旧结果成为新仓结果。
3. **本仓实测**：应绑定本仓提交、实际安装wheel、core/frontend来源、独立oracle、设备与完整测试协议。本次提取尚没有这类数值证据。

[compatibility.json](../compatibility.json) 把 `adapters`（当前守卫）和 `historical_evidence`（原测量）分开；`source_contracts` 记录17个模块中的显式版本/SHA256常量及原源码永久链接。源码中的守卫是执行权威，矩阵是可审查的快照。`null`、空device列表或缺少upstream commit表示没有该信息/验收，不是“所有版本/所有设备”。

共同守卫读取实际导入模块的 `__version__`；预导入时可由已检查的源码版本提供，已加载的模块版本优先。只去掉 `+local` 后缀，随后逐字匹配集合；**不是**宽泛的主版本兼容、PEP440范围匹配或任意`.dev`归一化。源码哈希检查照常生效，因此同版本号的修改版仍可能拒绝。[实现](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/adapters/jittor_adapters/_common.py)

## Adapter版本矩阵

| 入口/范围 | 守卫接受的基础版本 | 额外源码约束 | 历史证据和当前边界 |
|---|---|---|---|
| Transformers公共探针 | 4.56.2、5.5.3、5.9.0、5.13.0 | 私有probe签名/归属 | 4.56.2有CPU/CUDA限定十场景L3；5.13.0有tiny GPT-2三步与pytree契约。不能把这些结论分配给其余版本。 |
| Transformers materialized loading | 5.9.0 | `get_init_context`、`no_init_weights`精确SHA256 | `JITTOR_TRANSFORMERS_MATERIALIZED_INIT=1`显式选择；完整CPU实体化消耗模型内存，不是meta实现。排除量化、DeepSpeed、remote/custom code及hub kernels。尚无本仓模型/device验收。 |
| Transformers Qwen3.5 recurrent | 5.9.0 | 两个gated-delta fallback源码SHA256 | 只替换recurrent；chunk helper仍供历史对照但不安装。cached recurrence、NPU、实例中已保存的callable及完整PPO需要另验。 |
| TorchMetrics | 1.7.4 | 必需helper存在性 | CPU/CUDA只为MAE、MSE和输入梯度提供L2；零参数，不是训练验收或整个classification支持。 |
| TensorDict | 0.10.0 | 部分jagged rebuild/transport函数SHA256 | CPU/CUDA的TensorDict/lazy_stack+Linear三步L3仅覆盖组件；不是所有私有jagged patch、memmap或多轴packed序列化通过。 |
| VERL私有adapter | 0.9.1 | 上游`1876b06d0a3e4e71e06230be10af14492ca8a75b`，模块/函数哈希 | 部分NPU入口还要求Transformers5.9.0。host fixture不能证明Ray、rollout、完整PPO或NPU训练。0.10dev组件报告不能用于批准这一行。 |
| vLLM | **没有统一版本守卫** | 不存在可据此承诺的整库版本白名单 | 0.29.0只在固定上游的三个原语CPU/CUDA L2中有证据；不是引擎/服务支持。见下一节。 |
| DeepSpeed | 0.19.7（可带`+local`） | 上游`f5af15c2b4da10411e340850c00ba0cb5b14fd87`，六个模块SHA256与源码版本元数据 | 历史CPU/CUDA ZeRO1/2双rank BF16 Engine L3；不授完整库、ZeRO3、offload、DeepCompile、elastic或NPU支持。导入DeepSpeed前激活。 |

未列出的ROCm/Corex/NPU场景均未由此矩阵验证。一个API在CPU上返回数值或CUDA走CPU fallback，都不能补上真实设备的一格。

## 不能合并的版本与证据

**VERL有两个不同对象。** adapter针对0.9.1及`1876b06…`私有实现。原[组件训练报告](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-verl-registered-component-oracles.md)使用`e5a627cf55c94d85406556854c2c1a22db4ff5e7`，模块版本0.10.0.dev、实际wheel0.10.0.dev0，并明确**没有使用adapter**。其CPU/CUDA L3只包含GAE+vanilla PPO loss与packed k3蒸馏的三步SGD。后续[CPU nightly](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-16-verl-maintained-cpu-nightly.md)也不覆盖完整trainer或0.9.1 adapter。

**vLLM没有“支持所有0.x”。** 原[新来源重放](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-vllm-component-scorecards.md)在0.29.0、上游`98dff2a81d747d1dba01a47f939f48c3526d4206`、框架`c9978992512024a4951a139e4c3d221aaa2584b1`上验证了SiluAndMul/RMSNorm/RotaryEmbedding的原生路径和四个输入梯度：CustomOps **3/40**，模型族 **0/376**。未验证`_C` kernel、engine或serving，完整引擎依赖的pip-check闭包也未满足。更旧的`51a99565…` checkout中0.11.0是非权威本地元数据；0.20.2的Ascend记录依赖本树没有的外部platform/worker包。不能把三个身份写成同一版本范围。本仓没有`vllm.platform_plugins`入口。

**DeepSpeed的版本号不足以批准源码。** 六个模块哈希、实际源码路径和版本元数据都参与守卫。历史[配对Engine报告](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-deepspeed-paired-protocol.md)是332个BF16参数元素、两rank、GAS2、三次更新及checkpoint续跑的有界协议。CPU用MPI、CUDA用NCCL；它不证明native Gloo或CPU `jtrun`。DeepCompile/elastic被显式拒绝，PyTorch二进制共享内存扩展不提供。

## 证据入口与版本升级

| 原证据 | 版本/device/深度 | 不可扩张的边界 |
|---|---|---|
| [Transformers主线来源矩阵](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-16-transformers-main-source-training.md) | 4.56.2；CPU/CUDA；L3 | 十个case、九模型族；无Trainer、生成、checkpoint、BF16、多rank或L4声明。 |
| [Transformers5.13](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-pytree-transformers-513.md) | 5.13.0；CPU/CUDA；tiny GPT-2三步 | 报告没有给出上游Git pin；矩阵诚实保留null，不借用4.56.2 pin。 |
| [Metrics/TensorDict来源矩阵](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-16-metrics-tensordict-installed-source.md) | 1.7.4/L2、0.10.0/L3；CPU/CUDA | 分别2/105、2/60公共API；不同组件协议不能拼成全库支持。 |

这些永久链接固定的是保存报告的原仓快照；**报告内测量SHA**才是计算执行基线，二者不可互换。完整原始日志和数组不随本包分发，缺失时应标记为不可复核并重新执行。

版本升级需要：检查私有源码变化；先独立CPU oracle，再目标device；检查完整请求梯度与多步更新；记录实际驻留和zero fallback；复验安装/rollback及缺库与未知版本错误；更新矩阵的本仓commit/wheel身份。框架公开`module_patcher`、`transaction`、`owned_runtime_hook`、nested helpers或gradient-task接口变化，也触发重验。L3表示有界多步轨迹，**不自动表示完整库训练**；L4/L5分别需要性能和真实设备证据。

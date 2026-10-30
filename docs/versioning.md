# vLLM版本与验证范围

[English](versioning.en.md) · [矩阵](../compatibility.json)

本仓候选发行版为`jittor-vllm-adapters==2.0.0.dev1`，依赖`jittor-torch==2.0.0`。
Python包名为`jittor_vllm_adapters`；插件发现名称`jittor_vllm`保持不变。

当前vLLM实现没有统一的运行时版本白名单。profile中的`0.29.0`与commit
`98dff2a81d747d1dba01a47f939f48c3526d4206`是历史组件对拍身份，不能据此声称完整
adapter、LLM.generate或HTTP服务支持该版本。profile检查不是运行时版本guard。

历史证据：CPU/CUDA的SiluAndMul、RMSNorm、RotaryEmbedding原生路径及四个输入梯度，
L2，CustomOps 3/40、模型族0/376。原框架测量提交为
`c9978992512024a4951a139e4c3d221aaa2584b1`。
[固定报告](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-vllm-component-scorecards.md)
保留原身份；拆仓及命名空间迁移不构成新设备验收。

无`_C` kernel、完整engine、serving或性能验收，完整引擎依赖闭包也未完成。
未列出的设备和版本为未验证，不取latest填补空缺。

升级需固定vLLM版本/commit，检查私有API差异和必需算子，先host负例与独立CPU oracle，
再目标device与完整用例。分别记录adapter/core/frontend版本、下游源码、环境锁、
模型/tokenizer/data revision，以及实际device/fallback/输出/性能。未知版本拒绝
机制尚未统一实现，不能仅修改JSON就声称新增支持。

# vLLM 示例入口

[English](README.en.md) · [维护入口](../../docs/integrations/vllm.md)

本单元先提供版本/来源检查与现有测试入口。**尚无在本独立仓库验收的完整vLLM推理服务demo。**

```bash
python tools/check_compatibility.py --profile profiles/vllm/decoder-primitives-0.29.0.json
python tools/run_host_tests.py -- tests/vllm -q
```

从仓库根执行。前者检查版本与证据一致性，不安装依赖或下载模型；输出会明确显示
`ready_to_run=false`。后者运行host契约，不执行真实模型/设备计算。

历史原语对拍范围是SiluAndMul、RMSNorm、RotaryEmbedding，来自固定vLLM0.29.0源码。
详细来源见[profile](../../profiles/vllm/decoder-primitives-0.29.0.json)和
[版本矩阵](../../docs/versioning.md)。旧MiniMax-H3/vLLM-Omni说明单独保存在
[其来源单元](../minimax-h3/README.md)，不能与vLLM0.29.0原语结论混用。

未来增加`offline-generation`或`http-serving`示例时，每个示例目录必须同时提供：固定
官方入口/commit、完整candidate/oracle环境锁、模型/tokenizer revision、运行命令、
实际设备和预期输出、成功/失败检查以及验收记录。没有完整引擎证据之前，不放一个看似
可直接运行的LLM.generate脚本来暗示已支持。

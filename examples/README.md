# vLLM示例入口

[English](README.en.md) · [版本范围](../docs/versioning.md)

从仓库根检查固定来源与运行host契约：

```bash
python tools/check_compatibility.py --profile profiles/decoder-primitives-0.29.0.json
python tools/run_host_tests.py
```

profile输出明确显示`ready_to_run=false`。本仓尚无验收通过的完整生成或HTTP服务demo，
host契约不是张量/模型运行。未来示例应按offline-generation、http-serving等场景同目录
维护官方固定入口、candidate/oracle环境锁、模型revision、命令和真实验收记录。
本仓不收纳VERL GRPO、通用FlashAttention或MiniMax-H3/Omni教程；它们由各自项目维护。

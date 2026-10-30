# 示例与教程

[English](index.en.md) | 中文

每个示例是一个可整体搬走的单元：说明、官方来源、依赖输入、检查命令与验证状态同目录维护。
adapter 单元测试通过不等于完整模型或训练流水线通过。

| 教程 | 官方入口 | 本仓验证状态 |
| --- | --- | --- |
| [VERL GRPO：Qwen3-4B + GSM8K](verl/grpo/README.md) | 固定 VERL 0.9.1 提交的官方 FSDP/vLLM 脚本 | 来源已核实；Jittor 完整 GRPO **未验证** |

教程内的 `check.py --metadata-only` 只检查本地来源记录；默认运行或 `--require-training`
在缺少完整训练验收时返回非零。已验证的教程应补齐同目录的真实运行证据与可复现环境，
不能仅修改状态字段。

| 历史示例 | 独立仓库状态 |
| --- | --- |
| [FlashAttention](flash-attention/README.md) | 原指南与来源已保留，完整版本锁和独立验收待补 |
| [MiniMax-H3 / vLLM-Omni](minimax-h3/README.md) | 原指南与来源已保留，完整版本锁和独立验收待补 |

- [vLLM 版本配置与示例入口](vllm/README.md)：host契约可运行；完整引擎/服务尚未验收。

# VERL GRPO：从官方示例到 Jittor 验收

[English](README.en.md) | [示例索引](../../index.md)

**状态：官方来源已核实；Jittor 完整 GRPO 未验证。** 本单元准备的是官方训练入口、可核验的来源与完成验收的步骤；没有已通过的 Jittor 训练脚本。2026-10-30 核实，未安装训练环境、下载模型/数据或启动训练。

## 固定官方入口

选择官方 VERL 提交 `1876b06d0a3e4e71e06230be10af14492ca8a75b`，源码版本为 `0.9.1`，与本仓 VERL adapter 的版本及 TensorDict helper 源文件指纹匹配。

- [官方 Qwen3-4B FSDP GRPO 脚本](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_4b_fsdp.sh)
- [官方 GSM8K 预处理](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/gsm8k.py)
- [固定版本安装说明](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/start/install.rst)
- [固定版本 GRPO 说明](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/grpo.md)

选择4B脚本是因为它单独使用 GSM8K，并允许用 `TRAIN_FILE`、`TEST_FILE`、`MODEL_PATH` 指向本地产物。上游默认 GPU 配置是8卡、rollout tensor parallel 2、每个 prompt 生成5个回答；这不是本项目测得的最低硬件配置。上游 NPU 分支直接改为16卡，并包含设备专用环境设置，因此本教程**不提供 NPU 启动承诺**。

来源、14个文件的 SHA256、许可证及未验收项见 [upstream.json](upstream.json)。上游为 Apache-2.0；本单元只引用官方源码，没有复制其训练脚本。模型与数据的许可证及使用条件需分别记录，不由 VERL 的代码许可证覆盖。

## 两套证据不能混用

| 材料 | 上游身份 | 已证明的范围 |
| --- | --- | --- |
| 本仓 adapter | `0.9.1` / `1876b06d…` | 指定私有接口的来源与适配契约；主机单测不是完整训练 |
| 历史组件对拍 | `0.10.0.dev`（wheel `0.10.0.dev0`）/ `e5a627cf…` | tiny GAE+vanilla PPO、packed k3 蒸馏的梯度与三步 SGD；未使用 adapter |
| 本教程的完整 GRPO | `0.9.1` / `1876b06d…` | **未验收**：Ray、rollout、actor/ref、权重同步、checkpoint、reward 全链 |

[历史组件报告](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-verl-registered-component-oracles.md)不能替代本教程的训练证据。不能把 `0.10.0.dev0` 装进固定 `0.9.1` adapter 环境来复用其“通过”结论。

## 1. 只检查来源，不运行训练

检查程序只依赖 Python 标准库和 Git，不导入 Jittor/Torch，也不启动 JIT。

```bash
# 在此 examples/verl/grpo 目录运行。
python check.py --metadata-only

# 以下命令将从官方仓库获取源码；VERL_CHECKOUT 指向仓库之外的新目录。
git clone --no-checkout https://github.com/verl-project/verl.git "$VERL_CHECKOUT"
git -C "$VERL_CHECKOUT" checkout --detach 1876b06d0a3e4e71e06230be10af14492ca8a75b
python check.py --checkout "$VERL_CHECKOUT"
```

`--checkout` 要求精确 HEAD、官方 origin、干净工作树和全部列出的文件哈希相符。返回0只表示来源一致；缺失目录、错误来源或哈希变化返回1。默认 `python check.py` 或 `--require-training` 返回2，明确表示尚无完整 Jittor 训练验收。

## 2. 建立独立的官方 PyTorch 参考环境

下面是**上游 PyTorch 参考流程**，未在本次准备中执行。该提交的 `pyproject.toml` 声明 Python `>=3.10,<3.13`；其维护的 CUDA uv 路径使用 Linux/Python 3.12、cu130 组件，`vllm` + `fsdp` extras 固定 Torch 2.11.0、vLLM 0.24.0、Transformers 5.9.0。以提交内的 `uv.lock` 与安装文档为准；不要混用 `setup.py` 的兼容回退 extras。

必须使用独立环境和外部缓存/输出目录，避免改变候选 Jittor 的 Torch shim。先审核上游锁、CUDA基础环境与设备资源，再在参考环境中执行：

```bash
cd "$VERL_CHECKOUT"
# REFERENCE_ENV 是仓外专用路径；uv只配置这套PyTorch环境。
export UV_PROJECT_ENVIRONMENT="$REFERENCE_ENV"
uv run --frozen --all-packages --extra vllm --extra fsdp python3 -c \
  'import torch; assert hasattr(torch, "_C"); assert not hasattr(torch, "_torch_compat_install_context"); print(torch.__version__)'

# RAW_GSM8K 为预先获取、固定revision的本地datasets来源；输出位于仓外。
mkdir -p "$GSM8K_DIR"
uv run --frozen --all-packages --extra vllm --extra fsdp python3 \
  examples/data_preprocess/gsm8k.py \
  --local_dataset_path "$RAW_GSM8K" --local_save_dir "$GSM8K_DIR"

# 指定完整本地模型快照和显式分配的设备；不使用上游的在线模型默认值。
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
DEVICE=gpu INFER_BACKEND=vllm MODEL_PATH="$MODEL_SNAPSHOT" \
TRAIN_FILE="$GSM8K_DIR/train.parquet" TEST_FILE="$GSM8K_DIR/test.parquet" \
NGPUS_PER_NODE="$ALLOCATED_GPU_COUNT" PROJECT_NAME=verl_grpo_gsm8k \
EXPERIMENT_NAME=qwen3_4b_reference \
bash examples/grpo_trainer/run_qwen3_4b_fsdp.sh \
  trainer.logger='["console"]' trainer.default_local_dir="$REFERENCE_OUTPUT"
```

这些变量都须先按真实环境赋值。模型默认来源是 `Qwen/Qwen3-4B`，数据默认来源是 `openai/gsm8k` 的 `main` 配置；本单元尚未选择它们的不可变 revision，因此并没有完整可复现的数据/模型锁。先记录原始数据、Parquet、tokenizer、模型配置和全部权重的 revision/哈希，再声称对拍可复现。调整卡数、batch 或模型属于新的配置，不能继承官方默认的支持声明。

本目录 [requirements.in](requirements.in) 只固定 VERL 源输入，不是完整依赖锁。若在已准备好的环境安装它，只能使用 `pip install --no-deps -r requirements.in`；官方参考环境优先使用上述冻结的上游 uv 锁。它不能配置 Jittor 训练环境。

## 3. Jittor 候选环境必须单独完成

**不要在候选环境直接运行上述官方默认脚本。** 默认脚本会通过 `uv run` 配置真实 PyTorch，并让 Ray worker 使用该解释器；训练即使成功，也不能证明用了 Jittor。`VERL_USE_UV=0` 只是上游解释器选择开关，不会自动补齐兼容、传播 shim 或证明 worker 身份。

候选需要独立安装 Jittor、`jittor-torch` 和本 adapter，核对精确源码与发行物；然后为每个 Ray worker 验证解释器、Torch frontend owner、包来源及物理设备。不能把 `JITTOR_VERL_HF_ASYNC_ROLLOUT=1` 等实验适配开关当作完整 GRPO 配方。官方此配置选 vLLM；替换为 HF rollout 是另外一种执行配置，要独立验收。当前没有已验证的 vLLM 0.24.0/Jittor 组合锁。

缺口出现时按归属修复：缺原生能力回核心；Torch 名称/签名问题回 compat；VERL 私有控制流才放 adapter。不要在教程中复制训练算法或修改框架全局状态绕过断点。

## 4. 完整教程的完成条件

1. 固定双方 VERL、模型/数据、依赖、驱动与工具链，保存安装载荷和来源哈希；先补齐 CPU 组件对拍，再在同种真实设备用独立 PyTorch oracle 验证。
2. 跑真实 Ray driver/worker、分组 rollout（每组大于1）、GSM8K reward、reference log-prob、actor loss/backward/update；保留更新前后参数和全部请求梯度，确认多个训练步实际改变权重。
3. 核实 rollout 使用更新后的权重，记录端到端 reward/evaluation；保存 checkpoint 并从新进程恢复继续训练。仅loss下降不是这几项的替代证据。
4. 所有声明设备都有真实计算及零 CPU fallback 证据；记录总耗时/阶段延迟、峰值内存、容差、随机性边界和失败项。
5. 将成功命令、完整配置与验收结果放进本单元；将大模型、缓存、原始日志放仓外并保留哈希。更新检查器及针对错误来源/缺失证据的反例测试，不能仅把JSON状态改成“通过”。

目前这些条件未完成，因此本单元是**官方来源已固定的教程准备稿**，不是可发布的 Jittor GRPO 支持声明。

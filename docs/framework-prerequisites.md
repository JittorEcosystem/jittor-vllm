# 核心前置

[English](framework-prerequisites.en.md) · [安装](quickstart.md)

实际执行需要Jittor核心/前端代码包含以下修复，而不只是相同的`2.0.0`版本字符串：

| 提交 | 能力 |
|---|---|
| `7b40c8c86fd13f549d4ff87624154f057e578dd8` | cuFFT12错误枚举与CUB3最大值算子编译兼容 |
| `cde9a28304e8cc62f9556bec13329e6149393e17` | accelerator.get_memory_info |
| `f60f007d09b91a7191538024baa333367b1ba54e` | 非连续dtype view、真实共享存储及写穿 |
| `40d4414f45b89b7cb7f5efdc06ca622b674d772a` | Triton None专化、完整constexpr签名与缓存/ABI一致性 |

基线为`f995bd1f47b7bacd546950828da120e501f2a4db`。这些提交目前位于本地
`codex/vllm-runtime-enablement`，**尚未推送或合入Jittor主分支**。本次交付提供独立补丁包
和已构建wheel；其他环境需先取得该补丁/对应提交，再构建。核心源码不复制进adapter仓库。

```bash
# JITTOR_SOURCE 指向已经包含上述修复的核心checkout。
python -m build --wheel --outdir "$FRAMEWORK_WHEELS" "$JITTOR_SOURCE"
python -m build --wheel --outdir "$FRAMEWORK_WHEELS" "$JITTOR_SOURCE/compat"
```

安装候选环境后运行`jittor-vllm doctor --runtime --device cuda`，它会检查关键能力。
这个检查仍不代替完整模型/服务验收；缺能力时会明确失败。

未随本次修复扩大的边界：一般as_strided布局、split的Python写回归属和Storage façade
指针仍有独立限制；当前KV路径验证真实Tensor指针与所需布局，不声称所有别名API完善。

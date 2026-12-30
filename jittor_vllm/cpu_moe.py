"""Unquantized MoE on the source-verified vLLM CPU wheel."""

from .cpu_attention import _cpu

SCHEMAS = (
    ("prepack_moe_weight", "prepack_moe_weight(Tensor weight, Tensor! packed_weight, str isa) -> ()"),
    (
        "cpu_fused_moe",
        "cpu_fused_moe(Tensor! output, Tensor input, Tensor w13, Tensor w2, "
        "Tensor? w13_bias, Tensor? w2_bias, Tensor topk_weights, Tensor topk_id, "
        "bool skip_weighted, str act, str isa) -> ()",
    ),
)


def _prepack_moe_weight(weight, packed_weight, isa):
    _cpu(weight, packed_weight)
    # The paired Jittor implementation consumes the original expert layout.
    # Keep a distinct output like the native ISA-specific packer.
    if (len(weight.shape) != 3 or weight.shape != packed_weight.shape
            or weight.dtype != packed_weight.dtype or not weight.is_floating_point()):
        raise ValueError("Expected matching floating-point expert weights and output")
    packed_weight.copy_(weight)


def _apply_activation(projected, name):
    import torch
    import torch.nn.functional as F

    if name == "swigluoai":
        # GPT-OSS stores adjacent gate/up pairs, unlike the two packed halves.
        gate = projected[:, ::2].clamp(max=7.0)
        up = projected[:, 1::2].clamp(min=-7.0, max=7.0)
        return gate * torch.sigmoid(gate * 1.702) * (up + 1.0)
    width = projected.shape[1] // 2
    gate, up = projected[:, :width], projected[:, width:]
    if name == "silu":
        return F.silu(gate) * up
    if name == "gelu":
        return F.gelu(gate) * up
    if name == "gelu_tanh":
        return F.gelu(gate, approximate="tanh") * up
    raise NotImplementedError(f"Unsupported CPU MoE activation: {name}")


def _cpu_fused_moe(
    output,
    input,
    w13,
    w2,
    w13_bias,
    w2_bias,
    topk_weights,
    topk_id,
    skip_weighted,
    act,
    isa,
):
    import torch

    _cpu(output, input, w13, w2, w13_bias, w2_bias, topk_weights, topk_id)
    if (len(input.shape) != 2 or output.shape != input.shape or len(w13.shape) != 3
            or len(w2.shape) != 3 or not input.is_floating_point()
            or not input.dtype == output.dtype == w13.dtype == w2.dtype):
        raise ValueError("Incompatible CPU MoE input, weights or output")
    num_tokens, hidden_size = input.shape
    num_experts, _, intermediate_size = w2.shape
    if (min(num_experts, hidden_size, intermediate_size) < 1 or w2.shape[1] != hidden_size
            or tuple(w13.shape) != (num_experts, 2 * intermediate_size, hidden_size)):
        raise ValueError("Incompatible CPU MoE expert dimensions")
    for weight, bias in ((w13, w13_bias), (w2, w2_bias)):
        if bias is not None and (tuple(bias.shape) != tuple(weight.shape[:2])
                                 or not bias.is_floating_point()):
            raise ValueError("Incompatible CPU MoE expert bias")
    if (len(topk_id.shape) != 2 or topk_id.shape[0] != num_tokens
            or topk_weights.shape != topk_id.shape or not topk_weights.is_floating_point()
            or topk_id.dtype not in (torch.int32, torch.int64) or not topk_id.shape[1]):
        raise ValueError("Incompatible CPU MoE routing tensors")
    topk = topk_id.shape[1]
    if skip_weighted and topk != 1:
        raise ValueError("skip_weighted is only supported for topk=1 on CPU")
    if num_tokens == 0:
        return

    by_expert = {}
    for position, expert in enumerate(topk_id.reshape(-1).tolist()):
        if not 0 <= expert < num_experts:
            raise ValueError("Invalid CPU MoE expert index")
        by_expert.setdefault(expert, []).append(position)

    acc = torch.zeros_like(input, dtype=torch.float32)
    flat_weights = topk_weights.reshape(-1).float()
    inp_f32 = input.to(torch.float32)
    for eid in sorted(by_expert):
        positions = by_expert[eid]
        tok_indices = [p // topk for p in positions]
        t_idx = torch.tensor(tok_indices, dtype=torch.int64)

        x_e = inp_f32[t_idx]
        w13_e = w13[eid].to(torch.float32)
        h13 = torch.matmul(x_e, w13_e.t())
        if w13_bias is not None:
            h13 = h13 + w13_bias[eid].to(torch.float32)
        # vLLM stores the gated activation in the input dtype between
        # the two FP32 projections, including when the expert has a bias.
        hidden = _apply_activation(h13, act.lower()).to(input.dtype).float()

        w2_e = w2[eid].to(torch.float32)
        y_e = torch.matmul(hidden, w2_e.t())
        if w2_bias is not None:
            y_e = y_e + w2_bias[eid].to(torch.float32)
        if not skip_weighted:
            p_idx = torch.tensor(positions, dtype=torch.int64)
            y_e = y_e * flat_weights[p_idx].unsqueeze(-1)
        acc.index_add_(0, t_idx, y_e)

    output.copy_(acc.to(output.dtype))


IMPLEMENTATIONS = {
    "prepack_moe_weight": _prepack_moe_weight,
    "cpu_fused_moe": _cpu_fused_moe,
}

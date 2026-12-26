"""Shape-specialized Qwen3.5 inference with live scheduler-owned state."""
from collections import OrderedDict
from functools import partial

import jittor as jt
import torch
from jittor.kernels import cublas_linear

from .qwen35_attention import GatedAttention
from .qwen35_gdn import DeltaNet
from .qwen35_norm import fused_norm
from .qwen35 import _VECTOR_LANES, choose_projection_layout


class Decoder:
    """One owner per loaded text decoder, including its actual paged caches."""

    def __init__(self, model, capture, max_tokens, max_seqs):
        self.model = model
        self.capture = capture
        # Choose once for this model and keep the result stable through capture.
        self.layout, self.vector = choose_projection_layout(jt.kernels, torch.cuda, max_tokens, max_seqs)
        self.extra_bytes = 0
        self.head_projection = None
        self.blocks = []
        self.plans = OrderedDict()
        self.tiles = {}
        self.counts = {"prefill": 0, "decode": 0, "upstream": 0}
        if len(model.layers) != 32 or model.aux_hidden_state_layers:
            raise ValueError("Expected 32 local Qwen3.5 layers without auxiliary outputs")
        for index, layer in enumerate(model.layers):
            if layer.layer_scale or layer.use_attn_reduce_scatter_for_moe:
                raise ValueError("Unsupported layer scaling or sequence parallelism")
            if index % 4 == 3 and layer.layer_type == "full_attention":
                attention = GatedAttention(layer.self_attn, self.projection)
            elif index % 4 != 3 and layer.layer_type == "linear_attention":
                attention = DeltaNet(layer.linear_attn, self.projection)
            else:
                raise ValueError("Unexpected Qwen3.5 attention schedule")
            self.blocks.append((layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
                                attention, self.projection(layer.mlp.gate_up_proj.weight),
                                self.projection(layer.mlp.down_proj.weight)))
        self.epsilon = model.norm.variance_epsilon
        self.final_weight = model.norm.weight

    def projection(self, weight):
        lanes = _VECTOR_LANES.get(tuple(weight.shape))
        if self.layout == "dense" or (self.layout == "partial" and lanes is None):
            return partial(cublas_linear, weight=weight)
        if self.vector and lanes is not None:
            op = jt.kernels.prepare_bf16_linear(weight, vector_lanes=lanes)
        else:
            op = jt.kernels.prepare_bf16_linear(weight)
        self.extra_bytes += op.extra_bytes
        return op

    def logits(self, hidden, weight):
        if self.head_projection is None:
            self.head_projection = self.projection(weight)
        return self.head_projection(hidden.contiguous())

    def close(self):
        for plan in self.plans.values():
            plan.invalidate()
        self.plans.clear()
        self.tiles.clear()

    def statistics(self):
        return dict(self.counts, projection_layout=self.layout, vector_reduction=self.vector,
                    projection_bytes=self.extra_bytes,
                    captures=[dict(plan.stats) for plan in self.plans.values()])

    def _run(self, fresh, mapping, ids, positions, *metadata):
        hidden = self.model.embed_tokens(ids)
        residual = None
        for block, start in zip(self.blocks, mapping):
            norm1, norm2, attention, up, down = block
            if residual is None:
                residual = hidden
                hidden = fused_norm(hidden, norm1, self.epsilon)
            else:
                hidden, residual = fused_norm(hidden, norm1, self.epsilon, residual)
            if isinstance(attention, DeltaNet):
                if fresh:
                    hidden = attention.prefill(hidden, *metadata[start:start + 7])
                else:
                    hidden = attention.decode(hidden, metadata[start])
            else:
                hidden = attention.run(hidden, positions, *metadata[start:start + 4])
            hidden, residual = fused_norm(hidden, norm2, self.epsilon, residual)
            hidden = down(jt.nn.silu_and_mul(up(hidden)))
        return fused_norm(hidden, self.final_weight, self.epsilon, residual)[0]

    def _conv_tiles(self, tokens, batch):
        # For a fresh uniform prefill each request owns exactly the same
        # number of consecutive 8-token tiles. Only this layout is constant.
        key = (tokens, batch)
        if key not in self.tiles:
            tile = torch.arange(tokens // 8, device="cuda", dtype=torch.int32)
            per_request = tokens // (batch * 8)
            self.tiles[key] = (tile // per_request, tile % per_request)
            jt.sync(list(self.tiles[key]))
        return self.tiles[key]

    def _prefill_tiles(self, group, tokens, uniform):
        # The equal, aligned case needs only a static tile layout. For other
        # schedules use the exact per-request tiles built by vLLM. Never derive
        # them from a batch average or persist a previous request's mapping.
        if uniform and tokens % (group.num_prefills * 8) == 0:
            return self._conv_tiles(tokens, group.num_prefills)
        table = (group.nums_dict or {}).get(8)
        if not table or table["tot"] != table["mlist_len"]:
            return None
        if (table["mlist"].numel() != table["tot"]
                or table["offsetlist"].numel() != table["tot"]):
            return None
        return tuple(table[key].to(device="cuda", dtype=torch.int32).contiguous()
                     for key in ("mlist", "offsetlist"))

    def _inputs(self, metadata, tokens, fresh):
        mapping, inputs, seen = [], [], {}
        if fresh:
            full = next((metadata.get(op.name) for _, _, op, _, _ in self.blocks
                         if isinstance(op, GatedAttention)), None)
            if (full is None or full.max_query_len != full.max_seq_len
                    or not 0 < full.seq_lens.numel() <= 8 or tokens > 4096):
                return None
            uniform = full.max_query_len * full.seq_lens.numel() == tokens
        for _, _, attention, _, _ in self.blocks:
            group = metadata.get(attention.name)
            if group is None or group.num_actual_tokens != tokens:
                return None
            if id(group) in seen:
                mapping.append(seen[id(group)])
                continue
            seen[id(group)] = len(inputs)
            mapping.append(len(inputs))
            if isinstance(attention, DeltaNet):
                if group.num_spec_decodes or group.spec_sequence_masks is not None:
                    return None
                if fresh:
                    batch = group.num_prefills
                    if (batch != full.seq_lens.numel() or group.num_decodes
                            or group.chunk_indices is None or group.chunk_offsets is None
                            or group.prefill_has_initial_state is None):
                        return None
                    # With equal rows, max_query_len == max_seq_len proves
                    # that all requests are fresh. For a ragged batch it says
                    # nothing about a shorter row. Check the actual state
                    # outside capture before selecting a zero-state prefill.
                    if not uniform and group.prefill_has_initial_state.any().item():
                        return None
                    tiles = self._prefill_tiles(group, tokens, uniform)
                    if tiles is None:
                        return None
                    inputs.extend((group.prefill_state_indices, group.prefill_query_start_loc,
                                   group.chunk_indices, group.chunk_offsets,
                                   *tiles, group.prefill_has_initial_state))
                else:
                    if group.num_prefills or group.num_decodes != tokens:
                        return None
                    inputs.append(group.non_spec_state_indices_tensor)
            else:
                batch = group.seq_lens.numel()
                if (not group.causal or group.use_cascade or group.num_par_softmax_segments != 16
                        or group.mm_prefix_range_tensor is not None or group.rswa_window is not None):
                    return None
                if fresh:
                    if (batch != full.seq_lens.numel() or group.max_query_len != full.max_query_len
                            or group.max_query_len != group.max_seq_len):
                        return None
                elif group.max_query_len != 1 or batch != tokens or batch > 8:
                    return None
                inputs.extend((group.query_start_loc, group.seq_lens,
                               group.block_table.contiguous(), group.slot_mapping))
        return tuple(mapping), inputs

    def __call__(self, ids, positions, metadata):
        tokens = ids.numel()
        first = metadata.get(self.blocks[0][2].name)
        fresh = first is not None and first.num_prefills > 0
        valid = (tokens > 0 and ids.ndim == 1 and tuple(positions.shape) == (3, tokens)
                 and first is not None and (fresh or tokens <= 8))
        bound = self._inputs(metadata, tokens, fresh) if valid else None
        if bound is None:
            self.counts["upstream"] += 1
            return self.model(input_ids=ids, positions=positions)
        mapping, inputs = bound
        self.counts["prefill" if fresh else "decode"] += 1
        if not self.capture:
            return self._run(fresh, mapping, ids, positions.contiguous(), *inputs)
        key = (fresh, tokens, mapping, tuple(tuple(item.shape) for item in inputs))
        if key not in self.plans:
            if len(self.plans) >= 6:
                self.plans.popitem(last=False)[1].invalidate()
            self.plans[key] = jt.capture_step(partial(self._run, fresh, mapping))
        self.plans.move_to_end(key)
        return self.plans[key](ids, positions.contiguous(), *inputs)

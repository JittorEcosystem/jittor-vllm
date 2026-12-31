"""DSpark's FP32 candidate-bias update without adding a global Tensor API."""
from functools import wraps
import math

import jittor as jt
from jittor.compat.transaction import set_attr

from ._guards import native_cuda, require_source_contract

_SOURCE_SHA256 = '5b9a43df470988bd795c337e7d28a77baae931e93e24fd6e0dfbda73c5e9aeab'
_MARKER = '_jittor_dspark_markov_update'


def _native_cuda():
    return native_cuda(jt)


def patch_markov_head(module):
    cls = getattr(module, 'DSparkMarkovHead', None)
    if cls is None or getattr(cls, _MARKER, False):
        return False
    torch = module.torch
    var_type = getattr(jt, 'Var', None)
    jittor_tensor = (isinstance(var_type, type)
                     and isinstance(getattr(torch, 'Tensor', None), type)
                     and issubclass(torch.Tensor, var_type))
    if hasattr(torch.Tensor, 'baddbmm_') and not jittor_tensor:
        return False
    original = cls.apply_bias_gathered
    require_source_contract(
        original,
        ('self', 'markov_embed', 'logits', 'values', 'index', 'scale'),
        _SOURCE_SHA256,
        'vLLM DSpark Markov',
    )

    @wraps(original)
    def update(self, markov_embed, logits, values, index, scale=1.0):
        weight = self.markov_w2.weight
        tensors = (weight, markov_embed, logits, values, index)
        if not (_native_cuda()
                and all(isinstance(t, jt.Var) and t.is_cuda for t in tensors)
                and all(t.device == logits.device for t in tensors)
                and all(t.dtype == torch.float32 for t in tensors[:-1])
                and index.dtype == torch.int64
                and all(len(t.shape) == 2 for t in tensors)
                and values.shape == index.shape
                and markov_embed.shape[0] == logits.shape[0] == values.shape[0]
                and markov_embed.shape[1] == weight.shape[1]
                and logits.shape[1] == weight.shape[0]
                and type(scale) in (float, int) and math.isfinite(scale)):
            return original(self, markov_embed, logits, values, index, scale)
        # Jittor indexing accepts negative indices, unlike Native scatter_.
        # Validate the shared weight/logits vocabulary before either values
        # or logits can be modified, including the alpha=0 shortcut. The
        # device reduction reads current indices; no cached bounds or casts.
        if index.numel() and bool(((index < 0) | (index >= logits.shape[1])).any().item()):
            raise RuntimeError('DSpark candidate index out of bounds for vocabulary')

        def publish(corrected_values):
            # scatter_ can rebind this frontend's output on a no-op bias.
            # An explicit public copy preserves logits and its existing views.
            logits.copy_(logits.scatter(1, index, corrected_values))
            return logits

        if scale == 0:
            # BLAS may ignore nonfinite operands for alpha=0. Do not compute
            # NaN * 0. The training graph for this shortcut is not covered.
            if not jt.flags.no_grad:
                return original(self, markov_embed, logits, values, index, scale)
            return publish(values)
        selected_weight = weight[index]
        corrected = values.unsqueeze(-1)
        # A view copy keeps values' original backing and aliases. Rebinding
        # corrected alone would lose Native's observable update to values.
        corrected.copy_(corrected.baddbmm(
            selected_weight, markov_embed.unsqueeze(-1), beta=1.0, alpha=scale))
        return publish(corrected.squeeze(-1))

    set_attr(cls, 'apply_bias_gathered', update)
    set_attr(cls, _MARKER, True)
    return True


PATCHES = {'vllm.model_executor.models.qwen3_dspark': patch_markov_head}

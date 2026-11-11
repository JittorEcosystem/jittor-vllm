"""CPU bitmask storage for vLLM's XGrammar backend.

XGrammar writes masks through DLPack. Its vLLM scheduler later reads the
same CPU storage as NumPy. Jittor's Torch facade does not expose DLPack, so
keep this one vLLM-owned buffer in a writable NumPy allocation instead.
"""

import numpy as np

from jittor.compat.transaction import set_attr


class _CPUGrammarBitmask(np.ndarray):
    """NumPy storage with the two Torch methods used by vLLM's scheduler."""

    def fill_(self, value):
        scalar = value.item() if hasattr(value, "item") else value
        self.fill(int(scalar))
        return self

    def numpy(self):
        # Preserve the no-copy alias returned by Native Torch's .numpy().
        return np.asarray(self)


def patch_xgrammar_backend(module):
    cls = module.XgrammarBackend
    if getattr(cls, "_jittor_numpy_bitmask", False):
        return False

    def allocate_token_bitmask(self, max_num_seqs):
        import xgrammar as xgr

        shape = xgr.get_bitmask_shape(max_num_seqs, self.vocab_size)
        return np.full(shape, -1, dtype=np.int32).view(_CPUGrammarBitmask)

    set_attr(cls, "allocate_token_bitmask", allocate_token_bitmask)
    set_attr(cls, "_jittor_numpy_bitmask", True)
    return True


PATCHES = {
    "vllm.v1.structured_output.backend_xgrammar": patch_xgrammar_backend,
}

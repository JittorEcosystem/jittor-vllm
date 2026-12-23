"""Retain explicit errors for the unimplemented diffusion attention kernels.

Jittor owns standard ATen operators, including reshape and its default
overload. Registering them here would replace the framework's cached
operator identities and bypass tensor subclass dispatch.
"""

def _unsupported(name):
    """A registered operator that refuses instead of computing the wrong thing."""

    def implementation(*args, **kwargs):
        raise NotImplementedError(
            "torch.ops.aten.%s has no Jittor implementation on this backend; "
            "select a diffusion attention backend the compatibility layer can "
            "serve instead of one that binds this kernel" % name)

    return implementation


# (name, schema, implementation; None = refuse on call)
_OPERATORS = (
    ("_scaled_dot_product_flash_attention",
     "_scaled_dot_product_flash_attention(Tensor query, Tensor key, Tensor value, "
     "float dropout_p=0.0, bool is_causal=False, bool return_debug_mask=False) "
     "-> (Tensor, Tensor)",
     None),
    ("_scaled_dot_product_efficient_attention",
     "_scaled_dot_product_efficient_attention(Tensor query, Tensor key, Tensor value, "
     "Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.0, "
     "bool is_causal=False) -> (Tensor, Tensor)",
     None),
)


def register(torch_module):
    """Populate ``torch.ops.aten`` and return the operator names registered."""

    library = getattr(torch_module, "library", None)
    if library is None or not hasattr(library, "Library"):
        return ()
    fragment = library.Library("aten", "FRAGMENT")
    registered = []
    for name, schema, implementation in _OPERATORS:
        fragment.define(schema)
        fragment.impl(
            name, implementation if implementation is not None else _unsupported(name))
        registered.append(name)
    return tuple(registered)

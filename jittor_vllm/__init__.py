"""Optional vLLM integration; importing this package does not activate it."""
from .registration import register

__all__ = ["register"]


def register_acl_platform():
    """Select an explicitly admitted backend through the public platform plugin."""
    import os
    from .cpu_generation import selected
    if selected():
        return 'jittor_vllm.cpu_causal_platform.CPUCausalPlatform'
    if os.environ.get("JITTOR_VLLM_PLATFORM") != "acl":
        return None
    if os.environ.get("JT_BACKEND") != "acl":
        raise RuntimeError("Explicit ACL platform requires JT_BACKEND=acl")
    from .acl_platform import _require_acl
    _require_acl()
    return "jittor_vllm._acl_platform.AclPlatform"

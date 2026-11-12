"""Optional vLLM integration; importing this package does not activate it."""
from .registration import register

__all__ = ["register"]


def register_acl_platform():
    """Select the ACL platform only when both explicit backend flags agree."""
    import os
    if os.environ.get("JITTOR_VLLM_PLATFORM") != "acl":
        return None
    if os.environ.get("JT_BACKEND") != "acl":
        raise RuntimeError("Explicit ACL platform requires JT_BACKEND=acl")
    from .acl_platform import _require_acl
    _require_acl()
    return "jittor_vllm._acl_platform.AclPlatform"

"""Exact vLLM distribution/module pairs for the explicit ACL candidate.

Distribution admission remains separate from real ACL/source/placement checks.
No version normalization, wheel changes or source-hash exemptions are permitted.
"""
import os

BASE_VERSION = "0.29.0"
ACL_CPU_VERSION = "0.29.0+cpu"


def acl_variant_selected(environment=None):
    env = os.environ if environment is None else environment
    return (env.get("JITTOR_VLLM_PLATFORM") == "acl"
            and env.get("JT_BACKEND") == "acl")


def supported_distribution(version, *, acl_mode=False):
    return (version == BASE_VERSION
            or (acl_mode is True and version == ACL_CPU_VERSION))


def supported_version_pair(distribution, module, *, acl_mode=False):
    return (module == BASE_VERSION
            and supported_distribution(distribution, acl_mode=acl_mode))

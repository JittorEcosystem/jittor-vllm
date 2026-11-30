"""Exact vLLM distribution/module pairs for explicit owned ACL/CPU imports.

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


def supported_distribution(version, *, acl_mode=False, cpu_mode=False):
    return (version == BASE_VERSION
            or ((acl_mode is True or cpu_mode is True) and version == ACL_CPU_VERSION))


def supported_version_pair(distribution, module, *, acl_mode=False, cpu_mode=False):
    return (module == BASE_VERSION
            and supported_distribution(distribution, acl_mode=acl_mode, cpu_mode=cpu_mode))


def cpu_variant_selected(environment=None):
    """Explicit owned CPU import profile, not accelerator admission."""
    env = os.environ if environment is None else environment
    return (env.get("JITTOR_VLLM_PLATFORM") == "cpu"
            and env.get("JT_BACKEND") == "cpu")


def import_variant_selected(environment=None):
    return (acl_variant_selected(environment)
            or cpu_variant_selected(environment))


def import_backend_selected(jt):
    # The old ACL admission is preserved. CPU imports additionally require the
    # actually loaded native build to be CPU; an environment flag is insufficient.
    return (acl_variant_selected()
            or (cpu_variant_selected()
                and jt.compiler.build_config.backend == "cpu"))

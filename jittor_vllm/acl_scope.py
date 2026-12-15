"""Single-repository ACL scope; import and planning remain host-only."""

FRAMEWORK_COMMIT = "955e57ffac13514a4523bb3ee8df35029fc0f1ac"
MODEL_BLOCKERS = (
    "ACL_PRIVATE_GENERATOR_UNAVAILABLE: stock Core has no ACL private seed/offset stream; normal sampler warmup creates one",
    "ACL_WRITABLE_HOST_VIEW_NATIVE_UNVERIFIED: public native Var.data bridge is prepared; exact-source native Tensor validation remains required",
    "ACL_MODEL_MEMORY_SNAPSHOT_DEVICE_UNVERIFIED: source-guarded snapshot adapter is CPU-tested; real device validation remains required",
)


def reject_model_benchmark():
    raise RuntimeError("ACL_MODEL_BLOCKED_IN_STOCK_FRAMEWORK: " + "; ".join(MODEL_BLOCKERS))


def require_single_rank_environment(environment):
    mixed = [name for name in ("JT_HCCL_WORLD_SIZE", "JT_HCCL_RANK", "JT_NCCL_WORLD_SIZE", "JT_NCCL_RANK")
             if name in environment]
    if mixed:
        raise RuntimeError("ACL count/attention candidate requires no distributed WORLD: " + ",".join(mixed))


def meta_profile_selected():
    """Select only this immutable native Meta source profile, never an RNG mode."""
    from .version_contract import acl_variant_selected
    return (FRAMEWORK_COMMIT == "955e57ffac13514a4523bb3ee8df35029fc0f1ac"
            and acl_variant_selected())

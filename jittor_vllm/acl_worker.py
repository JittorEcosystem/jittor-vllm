"""Host-only explicit device allocation checks for the ACL platform.

These helpers acquire no resources and import no framework. The caller owns
allocation, physical-device admission and independent process evidence.
"""
import os


def admitted_devices():
    raw = os.environ.get("JITTOR_VLLM_ACL_PHYSICAL_DEVICES", "")
    fields = raw.split(",")
    if not raw or any(not value.isascii() or not value.isdecimal() for value in fields):
        raise RuntimeError("Set an explicit comma-separated ACL physical device list")
    ids = tuple(int(value) for value in fields)
    if len(set(ids)) != len(ids):
        raise RuntimeError("ACL physical device list contains duplicates")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible not in (None, "", raw):
        raise RuntimeError("ACL visibility must be unset or exactly match the admitted list")
    return ids


def worker_device(local_rank):
    ids = admitted_devices()
    if type(local_rank) is not int or not 0 <= local_rank < len(ids):
        raise ValueError("ACL local rank is outside the admitted device list")
    # With a runtime mask, user-visible ordinal differs from the physical ID.
    return local_rank if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") else ids[local_rank]


def validate_user_device(index):
    """Validate allocation before any scope, context switch or tensor creation."""
    ids = admitted_devices()
    allowed = tuple(range(len(ids))) if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") else ids
    if type(index) is not int or index not in allowed:
        raise ValueError("Requested ACL user device is outside the admitted allocation")
    return index

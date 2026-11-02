"""Locate the selected dependency without importing its native runtime."""
import os
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def compat_source():
    """Use an explicit source override or the installed distribution's files."""
    selected = os.environ.get("JITTOR_COMPAT_SOURCE")
    if selected:
        source = Path(selected).expanduser().resolve()
    else:
        try:
            dependency = metadata.distribution("jittor-compat")
        except metadata.PackageNotFoundError as error:
            raise RuntimeError(
                "Install jittor-compat or set JITTOR_COMPAT_SOURCE to its compat "
                "package directory; sibling source checkouts are not searched."
            ) from error
        source = Path(dependency.locate_file("jittor/compat")).resolve()
    for relative in ("module_patcher.py", "transaction.py"):
        if not (source / relative).is_file():
            raise RuntimeError("Selected compat source is missing %s: %s" % (relative, source))
    return source

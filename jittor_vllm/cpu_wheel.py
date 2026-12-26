"""Admission for one source-verified CPU wheel of the pinned vLLM release."""

from dataclasses import dataclass
from hashlib import sha256
from importlib import machinery, metadata
import json
import os
from pathlib import Path
import stat
import sys
from types import MappingProxyType
from typing import Mapping

CPU_VERSION = "0.29.0+cpu"
CPU_WHEEL_SHA256 = "4d22dac8259e7e24dbc615531c73cbd1a6d4b4214a3329ccddb7854f26c9dac8"
CPU_PYTHON_SHA256 = "87d9495a1ba892060f5ef9335cac8af3491e70a1e46d1bd69e0b9c7849be8b96"


def requested():
    return os.environ.get("JITTOR_VLLM_CPU_WHEEL") == "1" and os.environ.get("JT_BACKEND") == "cpu"


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _sources(package):
    """Walk without skipping unreadable or linked directories."""
    files = {}
    pending = [package]
    while pending:
        folder = pending.pop()
        for path in folder.iterdir():
            st = path.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError("Unexpected link in CPU vLLM sources")
            if stat.S_ISDIR(st.st_mode):
                pending.append(path)
            elif path.suffix == ".py":
                if not stat.S_ISREG(st.st_mode):
                    raise RuntimeError("Expected a regular Python source file")
                files[path] = _stamp(st)
    return files


def _read_source(path, stamp):
    with path.open("rb") as stream:
        before = _stamp(os.fstat(stream.fileno()))
        data = stream.read()
        after = _stamp(os.fstat(stream.fileno()))
    if before != stamp or after != before or _stamp(path.lstat()) != before:
        raise RuntimeError("CPU vLLM source changed during verification")
    return sha256(data).hexdigest()


def _snapshot(package):
    sources = _sources(package)
    hashes = {p: _read_source(p, sources[p]) for p in sorted(sources)}
    if sources != _sources(package):
        raise RuntimeError("CPU vLLM source tree changed during verification")
    rows = [(p.relative_to(package.parent).as_posix(), h) for p, h in hashes.items()]
    digest = sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return digest, MappingProxyType(hashes)


def _manifest(package):
    return _snapshot(package)[0]


def _package():
    if not requested():
        return None
    dist = metadata.distribution("vllm")
    if dist.version != CPU_VERSION:
        return None
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct.get("archive_info", {}).get("hashes", {}).get("sha256") != CPU_WHEEL_SHA256:
        return None
    package = Path(dist.locate_file("vllm")).absolute()
    if package.resolve(strict=True) != package:
        return None
    spec = machinery.PathFinder.find_spec("vllm", sys.path)
    if spec is None or spec.origin != str(package / "__init__.py"):
        return None
    active = sys.modules.get("vllm")
    if active is not None and getattr(active, "__file__", None) != spec.origin:
        return None
    return package


@dataclass(frozen=True)
class CPUWheel:
    package: Path
    sources: Mapping[Path, str]

    def check_import(self, fullname, path):
        """Validate a newly requested source without rehashing unrelated files."""
        if _package() != self.package:
            raise RuntimeError("The active vLLM CPU distribution changed")
        spec = machinery.PathFinder.find_spec(fullname, path)
        # vLLM probes optional modules that need not exist. A known Python
        # module, however, must still resolve to the same file in this wheel.
        stem = self.package.joinpath(*fullname.split(".")[1:])
        allowed = (stem.with_suffix(".py"), stem / "__init__.py")
        expected = next((p for p in allowed if p in self.sources), None)
        if expected is None:
            # A cached FileFinder may miss a newly created module on filesystems
            # whose directory timestamps lag the source write.
            if (any(source.exists() or source.is_symlink() for source in allowed)
                    or (spec is not None and spec.origin and spec.origin.endswith(".py"))):
                raise RuntimeError("Unexpected Python source in the vLLM CPU wheel")
            return
        if (spec is None or spec.origin != str(expected) or expected.resolve() != expected
                or _read_source(expected, _stamp(expected.lstat())) != self.sources[expected]):
            raise RuntimeError("The requested vLLM CPU source changed")


def cpu_wheel_identity(version):
    """Recheck all Python sources and the active distribution on each activation."""
    if version != CPU_VERSION:
        return None
    package = _package()
    if package is None:
        return None
    digest, sources = _snapshot(package)
    if digest != CPU_PYTHON_SHA256 or _package() != package:
        return None
    return CPUWheel(package, sources)


def verified_cpu_wheel(version):
    return cpu_wheel_identity(version) is not None

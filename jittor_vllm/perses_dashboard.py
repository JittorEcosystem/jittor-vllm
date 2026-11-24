"""Explicit deployment envelope for the pinned official Perses dashboard files.

This command only emits JSON. It never writes the input file or contacts a
server. The opt-in native envelope preserves the entire dashboard specification.
PyYAML is provided by the vLLM environment; no accelerator runtime is imported.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys


OFFICIAL_SHA256 = {
    "performance_statistics.yaml": "f373542151574ab43de92ffcbdc3c574c78dcb946c988bade9f68e17c98e4359",
    "query_statistics.yaml": "8005ef3156c393e1d9aab78bfd0d3eb3e0c39ecd9b9fe8df621406154753030a",
}


def _load_yaml(source):
    import yaml

    # JSON has no date scalar. Preserve timestamp spelling rather than letting
    # the YAML library create datetime objects or editing its global resolver.
    class Loader(yaml.SafeLoader):
        pass

    Loader.yaml_implicit_resolvers = {
        key: [(tag, pattern) for tag, pattern in resolvers
              if tag != "tag:yaml.org,2002:timestamp"]
        for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    return yaml.load(source, Loader=Loader)


def prepare_dashboard(path, *, envelope="original", project=None):
    """Read an exact official resource; optionally adapt only its envelope.

    This is an explicit deployment compatibility operation, not a claim that
    the original percli command accepts the PersesDashboard discriminator.
    """
    if envelope not in ("original", "native"):
        raise ValueError("envelope must be original or native")
    path = Path(path)
    source = path.read_bytes()
    if (path.name not in OFFICIAL_SHA256
            or hashlib.sha256(source).hexdigest() != OFFICIAL_SHA256[path.name]):
        raise RuntimeError("unsupported official Perses dashboard source")
    original = _load_yaml(source)
    if (not isinstance(original, dict)
            or original.get("kind") != "PersesDashboard"
            or not isinstance(original.get("metadata"), dict)
            or not isinstance(original.get("spec"), dict)):
        raise RuntimeError("unexpected pinned dashboard envelope")
    if envelope == "original":
        if project is not None:
            raise ValueError("project requires the explicit native envelope")
        return original
    if not isinstance(project, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", project):
        raise ValueError("native envelope requires an explicit project name")
    result = deepcopy(original)
    result["kind"] = "Dashboard"
    result["metadata"]["project"] = project
    # Prove the operation did not drop or alter unknown fields, including any
    # nested dashboard data. Restore the two allowed envelope changes to compare.
    check = deepcopy(result)
    check["kind"] = original["kind"]
    check["metadata"]["project"] = original["metadata"]["project"]
    if check != original:
        raise RuntimeError("dashboard content changed outside deployment envelope")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-yaml", required=True, type=Path)
    parser.add_argument("--deployment-envelope", choices=("original", "native"),
                        default="original")
    parser.add_argument("--project")
    args = parser.parse_args(argv)
    result = prepare_dashboard(args.official_yaml,
                               envelope=args.deployment_envelope,
                               project=args.project)
    # Serialize before emitting anything: an unsupported value cannot leave a
    # partial resource on stdout for a caller to mistake for successful output.
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    sys.stdout.write(payload + "\n")


if __name__ == "__main__":
    main()

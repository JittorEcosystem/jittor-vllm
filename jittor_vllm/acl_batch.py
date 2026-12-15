"""Original run-batch command admission, with unchanged Engine/JSONL execution.

This does not qualify new model architectures or replace any batch processing.
The existing guarded AsyncMP context authenticates the actual spawned Worker.
"""
import argparse
import hashlib
from pathlib import Path
from . import acl_tensorizer, runtime

SOURCES = {'vllm/entrypoints/cli/run_batch.py': 'b4e1d6167b2a1e3b6ca985d78e5be563bb3a1916d2528103fc91a065f44059bc', 'vllm/entrypoints/launchers/run_batch.py': '665781e63e1aa34a0cd22ae7824300fd3cffbec330eb650b87ee1ae16a2e2484'}


def verify_sources(root):
    root = Path(root).resolve(strict=True)
    for relative, expected in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise runtime.PrerequisiteError("Original run-batch source changed: " + relative)


def model_argument(argv):
    """Inspect only model admission; upstream parses and executes all options.

    Input/output, custom_id, per-request options, errors and remote storage
    semantics belong to the unmodified original batch runner.
    """
    if not argv or argv[0] != "run-batch":
        raise ValueError("Use the original vllm run-batch command")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model")
    parser.add_argument("--load-format", default="auto")
    known, _ = parser.parse_known_args(argv[1:])
    if not known.model:
        raise ValueError("Original run-batch requires --model")
    if known.load_format != "tensorizer":
        raise runtime.PrerequisiteError(
            "ACL run-batch requires the qualified OPT Tensorizer model profile; "
            "the original model/loader is not qualified by command admission")
    if not acl_tensorizer.selected():
        raise runtime.PrerequisiteError("Select the exact ACL Tensorizer profile for run-batch")
    return known.model

"""Source-bound launch admission for the untouched single-rank pause example.

AsyncLLM, EngineCore, Scheduler and their pause/resume implementations are the
original providers. This module neither constructs a model nor changes defaults.
"""
import os
from pathlib import Path

from . import acl_async, acl_tensorizer, runtime

EXAMPLE_SHA256 = "ffd9ecd21fb84cd9bbf57ad81948b32961d8c2bc420a30fc9f634e3b55ebfd83"
SOURCES = {
    "vllm/v1/engine/async_llm.py": "46b1df9cb7466552e9ebd52f896eecc7e9e81bbf966077171f320366b7fcbbad",
    "vllm/v1/engine/core.py": "f990e260cebf0826d08cfd30955c0c7a85b9af00504841b91759ca5bc7b036f6",
    "vllm/v1/core/sched/scheduler.py": "abca7134821e2fb5cc8572df5c4a0b570ecf702646254327bc786fc452074983",
    "vllm/engine/arg_utils.py": "950cb3b650c081d6d36d43d73e3ecd669b44eabd4fe8395b92e399c7a89b8011",
    "vllm/config/model.py": "de2309f4f710f04588ac0835e1cfd215e1310bcb136bf53142685c926256a27c",
}


def is_example(argv):
    return (len(argv) >= 2 and argv[0] == "example"
            and acl_tensorizer.digest(Path(argv[1]).resolve(strict=True)) == EXAMPLE_SHA256)


def example_arguments(argv):
    if not is_example(argv):
        raise runtime.PrerequisiteError("Original single-rank pause/resume source changed")
    args = list(argv[2:])
    if args and args[0] == "--":
        args.pop(0)
    if args:
        raise ValueError("The original pause/resume example has no command-line options")
    return Path(argv[1]).resolve(strict=True), args


def require_environment():
    # This is a normal cached OPT model, not a serialized Tensorizer archive.
    if (os.environ.get("JITTOR_VLLM_ACL_BASIC_ENGINE") != "1"
            or os.environ.get(acl_tensorizer.FLAG) == "1"
            or os.environ.get("JITTOR_VLLM_ACL_POOLING_ENGINE") == "1"):
        raise runtime.PrerequisiteError("Pause/resume requires the original OPT basic AsyncMP profile")
    acl_async.require_environment()


def verify_sources(root):
    root = Path(root).resolve(strict=True)
    for relative, expected in SOURCES.items():
        source = (root / relative).resolve(strict=True)
        if not source.is_relative_to(root) or acl_tensorizer.digest(source) != expected:
            raise runtime.PrerequisiteError("Pause/resume provider source changed: " + relative)


def model_info():
    # The original script keeps model='facebook/opt-125m'. This is a local-only
    # asset check, not a replacement of its model/dtype/length/sampling options.
    return runtime._model_info(acl_tensorizer.original_snapshot())

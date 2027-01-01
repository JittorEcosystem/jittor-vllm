"""Diagnose an installation, generate locally, or serve the official OpenAI API."""
import argparse
import json
from pathlib import Path
import sys

from .runtime import PrerequisiteError, doctor, generate
from .serve import serve


def token_ids(value):
    try:
        result = json.loads(value) if value.lstrip().startswith("[") else [int(item.strip()) for item in value.split(",")]
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("use a JSON integer list or comma-separated token IDs") from error
    if not isinstance(result, list) or not result or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in result):
        raise argparse.ArgumentTypeError("token IDs must be a nonempty list of nonnegative integers")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jittor-vllm", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    diagnose = commands.add_parser("doctor", help="inspect dependencies/model/toolchain without JIT")
    diagnose.add_argument("--runtime", action="store_true",
                          help="explicitly initialize Jittor/JIT and execute device contracts; not an engine test")
    diagnose.add_argument("--device-index", type=int, default=0)
    diagnose.add_argument("--model", type=Path)
    diagnose.add_argument("--device", choices=("cpu", "cuda", "ascend"), default="cuda")
    execute = commands.add_parser("generate", help="experimental real vLLM engine; requires a local model")
    execute.add_argument("--experimental", action="store_true", help="acknowledge that engine support is not yet generally validated")
    execute.add_argument("--model", type=Path, required=True)
    inputs = execute.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--prompt-token-ids", type=token_ids)
    execute.add_argument("--device", choices=("cpu", "cuda", "ascend"), default="cuda")
    execute.add_argument("--device-index", type=int, default=0)
    execute.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    execute.add_argument("--max-tokens", type=int, default=8)
    execute.add_argument("--max-model-len", type=int, default=128)
    execute.add_argument("--seed", type=int, default=0)
    execute.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    execute.add_argument("--kv-cache-memory-bytes", type=int)
    execute.add_argument("--attention-backend", default="TRITON_ATTN",
                         help="default TRITON_ATTN; other explicit backends remain experimental; FLASH_ATTN is refused")
    execute.add_argument("--ignore-eos", action="store_true")
    execute.add_argument("--logprobs", type=int, default=None,
                         help="per-token top-k logprobs (0 includes sampled token; -1 requests full vocabulary)")
    execute.add_argument("--output", type=Path, help="also save the evidence JSON to this file")
    service = commands.add_parser("serve", help="experimental CUDA/Ascend OpenAI HTTP server; spawned Jittor worker")
    service.add_argument("--experimental", action="store_true")
    service.add_argument("--model", type=Path, required=True)
    service.add_argument("--device", choices=("cuda", "ascend"), default="cuda")
    service.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    service.add_argument("--host", default="127.0.0.1")
    service.add_argument("--port", type=int, default=8000)
    service.add_argument("--max-model-len", type=int, default=128)
    service.add_argument("--kv-cache-memory-bytes", type=int)
    service.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    service.add_argument("--attention-backend", default="TRITON_ATTN")
    service.add_argument("--served-model-name")
    service.add_argument("--skip-tokenizer-init", action="store_true")
    service.add_argument("--seed", type=int, default=0)
    service.add_argument("--handshake-timeout", type=float, default=120)
    service.add_argument("--evidence-output", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    destination = args.pop("output", None)
    try:
        result = {"doctor": doctor, "generate": generate, "serve": serve}[command](**args)
    except (PrerequisiteError, ValueError) as error:
        print("jittor-vllm: %s" % error, file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf8")
    print(text, end="")
    return 0 if command != "doctor" or result["preflight_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

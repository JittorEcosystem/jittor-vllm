"""Activate the exact ACL frontend, then run untouched official entry points.

Host checks inspect real metadata/source/local assets without loading a Core.
They do not claim service, accelerator or inference acceptance.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from . import acl_async, acl_api_server, acl_pause_resume, acl_pooling_engine, acl_serve, acl_tensorizer, runtime

EXAMPLE_SHA256 = "cd55dc20deeda625602cfbc97cf0cac47dd116bd5117d1af0ffb1921164b3b3d"


def example_arguments(argv):
    from . import acl_jina
    if acl_jina.production_selected():
        source,args,_ = acl_jina.example_arguments(argv)
        return source,args
    if acl_api_server.is_example(argv):
        source, args, _ = acl_api_server.example_arguments(argv)
        return source, args
    if acl_pause_resume.is_example(argv):
        return acl_pause_resume.example_arguments(argv)
    if len(argv) < 3 or argv[0] != "example":
        raise ValueError("Use example <original tensorize_vllm_model.py> -- <original args>")
    source = Path(argv[1]).resolve(strict=True)
    if acl_tensorizer.digest(source) != EXAMPLE_SHA256:
        raise runtime.PrerequisiteError("Official Tensorizer example source changed")
    args = list(argv[2:])
    if args and args[0] == "--":
        args.pop(0)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model")
    known, _ = parser.parse_known_args(args)
    if known.model != "facebook/opt-125m" or not any(mode in args for mode in ("serialize","deserialize")):
        raise ValueError("Keep the original OPT normal serialize/deserialize workflow")
    return source, args


def preflight(argv):
    from .serve import _require_guard_installation
    from importlib.metadata import distribution
    pooling = acl_pooling_engine.selected()
    from . import acl_jina
    jina_example = acl_jina.production_selected() and argv and argv[0] == "example"
    if jina_example:
        from .acl_greedy import require_environment,verify_sources
        require_environment()
        source,args,root=acl_jina.example_arguments(argv)
        model=runtime._model_info(root)
        verify_sources(distribution("vllm").locate_file(""))
        acl_jina.verify_sources()
        original_argv=[str(source)]+args
    elif acl_pause_resume.is_example(argv):
        acl_pause_resume.require_environment()
        source, args = acl_pause_resume.example_arguments(argv)
        source_root = distribution("vllm").locate_file("")
        acl_async.verify_sources(source_root)
        acl_pause_resume.verify_sources(source_root)
        model = acl_pause_resume.model_info()
        original_argv = [str(source)] + args
    elif acl_api_server.is_example(argv):
        acl_async.require_environment()
        source, args, model = acl_api_server.example_arguments(argv)
        source_root = distribution("vllm").locate_file("")
        acl_async.verify_sources(source_root)
        acl_api_server.verify_sources(source_root)
        original_argv = [str(source)] + args
    elif argv and argv[0] == "run-batch":
        from . import acl_batch
        model_path = acl_batch.model_argument(argv)
        acl_async.require_environment()
        source_root = distribution("vllm").locate_file("")
        acl_async.verify_sources(source_root)
        acl_batch.verify_sources(source_root)
        model = acl_tensorizer.inspect_checkpoint(model_path)
        original_argv = ["vllm"] + list(argv)
    elif pooling:
        acl_async.require_environment()
        root = acl_pooling_engine.serve_arguments(argv)
        model = runtime._model_info(root)
        source_root = distribution("vllm").locate_file("")
        acl_async.verify_sources(source_root)
        acl_pooling_engine.verify_sources(source_root)
        original_argv = ["vllm"] + list(argv)
    elif not acl_tensorizer.selected():
        raise runtime.PrerequisiteError("Select the exact ACL Tensorizer Meta or pooling profile")
    elif argv and argv[0] == "example":
        from .acl_greedy import require_environment, verify_sources
        require_environment()
        verify_sources(distribution("vllm").locate_file(""))
        source, args = example_arguments(argv)
        model = runtime._model_info(acl_tensorizer.original_snapshot())
        original_argv = [str(source)] + args
    else:
        if len(argv) < 2 or argv[0] != "serve" or argv[1].startswith("-"):
            raise ValueError("Use the original vllm serve <local checkpoint> arguments")
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--load-format", default="auto")
        known, _ = parser.parse_known_args(argv[2:])
        if known.load_format != "tensorizer":
            raise ValueError("Keep the original --load-format tensorizer")
        acl_async.require_environment()
        acl_async.verify_sources(distribution("vllm").locate_file(""))
        model = acl_tensorizer.inspect_checkpoint(argv[1])
        original_argv = ["vllm"] + list(argv)
    _require_guard_installation()
    checks = runtime.doctor(device="npu")
    if not checks["preflight_ok"]:
        raise runtime.PrerequisiteError("; ".join(checks["issues"]))
    from .acl_installation import verify as verify_installation
    checks["source_identity"] = verify_installation()
    checks["model"] = model
    pause_example = acl_pause_resume.is_example(argv)
    if not pooling and not pause_example:
        checks["tensorizer_dependencies"] = acl_tensorizer.dependency_preflight()
    checks["model_profile"] = "basic_async_pause" if pause_example else ("pooling" if pooling else "tensorizer")
    return dict(phase="host_source_asset_preflight", preflight=checks,
                original_argv=original_argv, Core_loaded=False, NPU_probed=False,
                full_inference_accepted=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ["--help"]:
        print("Usage: jittor-vllm-acl [--host-check-only] serve <local model> [original vllm options]")
        print("   or: jittor-vllm-acl [--host-check-only] example <original tensorize_vllm_model.py> -- <original options>")
        print("   or: jittor-vllm-acl [--host-check-only] example <original api_server/server.py> -- --model <qualified OPT checkpoint> --load-format tensorizer --dtype bfloat16")
        print("   or: jittor-vllm-acl [--host-check-only] example <original features/pause_resume/pause_resume_offline.py> --")
        print("   or: jittor-vllm-acl [--host-check-only] run-batch -i INPUT -o OUTPUT --model <qualified OPT checkpoint> --load-format tensorizer [original options]")
        return 0 if args else 2
    check_only = bool(args and args[0] == "--host-check-only")
    if check_only:
        args.pop(0)
    is_example = bool(args and args[0] == "example")
    try:
        runtime._require_fresh_process()
        api_server_example = acl_api_server.is_example(args)
        pause_example = acl_pause_resume.is_example(args)
        original_serialize = False
        if is_example and not api_server_example:
            _, original_args = example_arguments(args)
            modes = [value for value in original_args if value in ("serialize", "deserialize")]
            original_serialize = modes == ["serialize"]
        values = acl_serve.launch_environment(original_serialize=original_serialize)
        from .serve import _environ, _child_pythonpath
        from .worker import GUARD_NAME
        offline_example = is_example and not (api_server_example or pause_example)
        values[acl_async.FLAG] = "0" if offline_example else "1"
        values.update(JITTOR_VLLM_SERVE="0" if offline_example else "1",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0" if offline_example else "1",
                      VLLM_PLUGINS=GUARD_NAME+",jittor_vllm_acl")
        values[acl_api_server.FLAG] = "1" if api_server_example else "0"
        values[acl_api_server.SOURCE] = str(Path(args[1]).resolve(strict=True)) if api_server_example else ""
        from .acl_tensorizer_metadata import metadata_requests
        with _environ(values), metadata_requests(original_serialize=original_serialize):
            report = preflight(args)
            if check_only:
                print(json.dumps(report, indent=2), flush=True)
                return 0
            if not offline_example:
                acl_async.prepare_identity()
            jt, torch = runtime._activate_frontend()
            from .acl_worker import worker_device
            with jt.runtime.scope(use_cuda=1, device_id=worker_device(0), backend_fallback="error"):
                contracts = runtime._runtime_contracts(jt, torch, "npu", worker_device(0))
                if not contracts["ok"]:
                    raise runtime.PrerequisiteError("ACL API parent contracts failed: %r" % contracts["checks"])
                with _environ({"PYTHONPATH": _child_pythonpath(jt)}):
                    previous = sys.argv
                    sys.argv = report["original_argv"]
                    try:
                        if is_example:
                            if pause_example:
                                # Re-read the exact entry immediately before
                                # runpy, after model/runtime initialization.
                                acl_pause_resume.example_arguments(
                                    ["example", sys.argv[0], "--", *sys.argv[1:]])
                            runpy.run_path(sys.argv[0], run_name="__main__")
                        else:
                            from vllm.entrypoints.cli.main import main as original_main
                            original_main()
                    finally:
                        sys.argv = previous
        return 0
    except (ValueError, OSError, runtime.PrerequisiteError) as error:
        print("jittor-vllm-acl: %s" % error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

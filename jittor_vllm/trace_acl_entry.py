"""Run the pinned official trace example through its actual ACL V2 Engine.

Only orchestration adds a real serialized trace round trip and explicit
shutdown. The original build, normal generation and replay functions run
unchanged, including their original assertions and eight-token request.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from . import trace_acl_engine as engine

EXAMPLE_SHA256 = '120556c2a4e35cfd08778d2b92b8ab5952b8ea7fcf2d1f2f18ec39ad3d63f5ca'


def example_arguments(path, argv):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXAMPLE_SHA256:
        raise RuntimeError('Original trace-replay example source changed')
    tree = ast.parse(raw)
    parser = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'parse_args')
    prompt = next(x.value.value for x in tree.body if isinstance(x, ast.Assign)
                  and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name)
                  and x.targets[0].id == 'DEFAULT_PROMPT')
    # Execute only the source-qualified original CLI parser, not a framework
    # import. Host preflight must never load an ACL Core or query a device.
    namespace = dict(argparse=argparse, DEFAULT_PROMPT=prompt)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[parser], type_ignores=[])),
                 str(path), 'exec', dont_inherit=True), namespace)
    previous = sys.argv
    try:
        sys.argv = [str(path)] + list(argv)
        args = namespace['parse_args']()
    finally:
        sys.argv = previous
    if (args.model != 'facebook/opt-125m' or args.trust_remote_code
            or args.tensor_parallel_size != 1 or not args.enforce_eager
            or args.max_model_len is None or args.max_model_len < 16
            or args.max_num_seqs != 1 or not 0 < args.gpu_memory_utilization < 1):
        raise ValueError('Use original OPT-125m, --enforce-eager, explicit context and max-num-seqs=1')
    return path, args


def preflight(path, argv):
    engine.require_environment()
    path, args = example_arguments(path, argv)
    from .acl_installation import verify
    from .acl_tensorizer import original_snapshot
    from . import runtime
    identity = verify()
    model = runtime._model_info(original_snapshot())
    report = dict(status='PASS_HOST_PREFLIGHT_ONLY', original_example=str(path),
                  example_sha256=EXAMPLE_SHA256, arguments=vars(args),
                  Framework=identity, model=model, NPU_probed=False, Core_loaded=False)
    return report


def serialized_replay(example, llm, prompt, trace_file):
    """Capture actual generated tokens, serialize, read, then replay that file."""
    from vllm import SamplingParams
    from vllm.v1.serial_utils import MsgpackEncoder, MsgpackDecoder
    records = {}
    previous = sys.getprofile()
    watched = {example.run_normal_generation.__code__: 'normal',
               example.run_trace_replay.__code__: 'replay'}
    def observe(frame, event, value):
        if previous is not None:
            previous(frame, event, value)
        if event == 'return' and frame.f_code in watched:
            result = frame.f_locals.get('result')
            if result is not None:
                ids = list(result.token_ids)
                records[watched[frame.f_code]] = dict(token_ids=ids, text=result.text,
                    logprobs=[dict(token_id=token, logprob=float(row[token].logprob),
                                   rank=int(row[token].rank))
                              for token, row in zip(ids, result.logprobs or [])])
    sys.setprofile(observe)
    try:
        tokens = example.run_normal_generation(llm, prompt, max_tokens=8)
    finally:
        sys.setprofile(previous)
    if not tokens:
        raise RuntimeError('Original normal generation produced no trace tokens')
    chunks = MsgpackEncoder().encode(SamplingParams(trace_decode_token_ids=tokens, logprobs=5))
    if len(chunks) != 1:
        raise RuntimeError('Trace parameters unexpectedly require out-of-band buffers')
    path = Path(trace_file)
    # Preserve historical traces and prevent an old artifact masquerading as
    # this run. The normal output must be written by this process before replay.
    with path.open('xb') as stream:
        stream.write(bytes(chunks[0]))
    decoded = MsgpackDecoder(SamplingParams).decode(path.read_bytes())
    if decoded.trace_decode_token_ids != tokens:
        raise RuntimeError('Serialized trace does not match actual normal generation')
    sys.setprofile(observe)
    try:
        example.run_trace_replay(llm, prompt, decoded.trace_decode_token_ids)
    finally:
        sys.setprofile(previous)
    return dict(token_ids=tokens, trace_file=str(path.resolve()), records=records,
                trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host-check-only', action='store_true')
    parser.add_argument('--trace-file', type=Path)
    parser.add_argument('example', type=Path)
    parser.add_argument('original_args', nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    args = options.original_args
    if args[:1] == ['--']:
        args = args[1:]
    report = preflight(options.example, args)
    if options.host_check_only:
        print(json.dumps(report, indent=2), flush=True)
        return 0
    if (options.trace_file is None or options.trace_file.exists()
            or not options.trace_file.parent.is_dir()
            or not os.access(options.trace_file.parent, os.W_OK)):
        raise ValueError('Supply a fresh --trace-file in an existing writable directory before loading an ACL Core')
    from . import runtime
    runtime._require_fresh_process()
    jt, torch = runtime._activate_frontend()
    from .acl_worker import worker_device
    ordinal = worker_device(0)
    with jt.runtime.scope(use_cuda=1, device_id=ordinal, backend_fallback='error'):
        contracts = runtime._runtime_contracts(jt, torch, 'npu', ordinal)
        if not contracts['ok']:
            raise RuntimeError('Actual ACL API contracts failed: ' + repr(contracts['checks']))
        path, original_args = example_arguments(options.example, args)
        spec = importlib.util.spec_from_file_location('jittor_original_trace_example', path)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        llm = None
        try:
            # The original LLM builder selects the real ACL Worker via the
            # public platform-default hook, rather than a V1 replacement.
            llm = example.build_llm(original_args)
            config = llm.llm_engine.vllm_config
            engine.require_config(config)
            if not config.use_v2_model_runner:
                raise RuntimeError('Original Engine did not select its V2 runner')
            report['outputs'] = serialized_replay(example, llm, original_args.prompt, options.trace_file)
            jt.sync_all(True)
            if jt.core.backend_fallback_count() != 0:
                raise RuntimeError('ACL V2 workflow observed backend fallback')
            report['status'] = 'PASS_EXECUTION_PENDING_INDEPENDENT_ACCEPTANCE'
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()
                report['shutdown'] = 'original_EngineCore_returned'
        print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

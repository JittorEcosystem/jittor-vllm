"""Opt-in request-state rollback for the pinned ACL old Runner.

The Framework owns random streams. This adapter only restores a real snapshot
when vLLM discards a request's sampled token; raw32 offsets are never translated.
"""
import ast
import copy
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
import threading

FLAG = "JITTOR_VLLM_ACL_PRIVATE_GENERATOR"
RUNNER_SHA256 = "3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2"
_PENDING = "_jittor_acl_private_rng_pending"
_INSTALLED = "_jittor_acl_private_rng_installed"
_lifecycle_lock = threading.Lock()


def selected():
    return (os.environ.get(FLAG) == "1"
            and os.environ.get("JT_BACKEND") == "acl"
            and os.environ.get("JITTOR_VLLM_PLATFORM") == "acl")


def _require_mode(runner, spec_decode_metadata=None):
    if (runner.use_async_scheduling is not False
            or runner.speculative_config is not None
            or spec_decode_metadata is not None
            or runner.model_config.use_fp64_gumbel is not False
            or runner.sampler.use_fp64_gumbel is not False):
        raise RuntimeError("ACL private Generator requires synchronous non-spec float32 sampling")


def _require_generator_owners(runner, ids, generators):
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("ACL private Generator requires the Jittor Torch namespace owner")
    if any(not isinstance(gen, torch.Generator)
           or gen.device.type != "npu" or gen.device.index != runner.device.index
           or ids[i] not in runner.requests
           or runner.requests[ids[i]].generator is not gen
           for i, gen in generators.items()):
        raise RuntimeError("ACL private Generator requires the request's real ACL Generator owner")


def _batch_identity(runner):
    batch = runner.input_batch
    ids = tuple(batch.req_ids)
    if len(ids) != batch.num_reqs or len(set(ids)) != len(ids):
        raise RuntimeError("ACL private Generator request identity changed")
    generators = dict(batch.generators)
    if (any(type(i) is not int or i < 0 or i >= len(ids) for i in generators)
            or len({id(g) for g in generators.values()}) != len(generators)
            or batch.sampling_metadata.generators != generators):
        raise RuntimeError("ACL private Generator owner mapping changed")
    _require_generator_owners(runner, ids, generators)
    discarded = tuple(bool(x) for x in runner.discard_request_mask.np[:len(ids)])
    if len(discarded) != len(ids):
        raise RuntimeError("ACL private Generator discard mask changed")
    return batch, ids, generators, discarded


def _begin(runner, spec_decode_metadata):
    # Reserve ownership before get_state can release the GIL for a lazy drain.
    # A concurrent/reentrant caller must fail instead of replacing a snapshot.
    pending = dict(owner=runner, thread=threading.get_ident(), ready=False, sampled=False)
    with _lifecycle_lock:
        if getattr(runner, _PENDING, None) is not None:
            raise RuntimeError("ACL private Generator has a pending sampling transaction")
        setattr(runner, _PENDING, pending)
    try:
        _require_mode(runner, spec_decode_metadata)
        batch, ids, generators, discarded = _batch_identity(runner)
        # Real independent CPU ByteTensor snapshots, never a synthesized -V.
        snapshots = {ids[i]: (gen, gen.get_state()) for i, gen in generators.items()}
        pending.update(batch=batch, ids=ids, generators=generators,
                       discarded=discarded, snapshots=snapshots,
                       restored=set(), ready=True)
        return pending
    except BaseException:
        with _lifecycle_lock:
            if getattr(runner, _PENDING, None) is pending:
                delattr(runner, _PENDING)
        raise


def _validate(runner):
    pending = getattr(runner, _PENDING, None)
    if (pending is None or pending["owner"] is not runner
            or pending["thread"] != threading.get_ident()
            or not pending["ready"] or not pending["sampled"]):
        raise RuntimeError("ACL private Generator sampling transaction owner changed")
    _require_mode(runner)
    batch, ids, generators, discarded = _batch_identity(runner)
    if (batch is not pending["batch"] or ids != pending["ids"]
            or discarded != pending["discarded"]
            or generators.keys() != pending["generators"].keys()
            or any(gen is not pending["generators"][i] for i, gen in generators.items())):
        raise RuntimeError("ACL private Generator request/generator owner changed")
    return pending


def _restore(runner, index, generator):
    pending = _validate(runner)
    req_id = pending["ids"][index]
    owner, state = pending["snapshots"][req_id]
    if (owner is not generator or not pending["discarded"][index]
            or req_id in pending["restored"]):
        raise RuntimeError("ACL private Generator discard owner or lifecycle changed")
    generator.set_state(state)
    pending["restored"].add(req_id)


def transformed_bookkeeping(source):
    """Change exactly the pinned discard loop's offset operation."""
    if hashlib.sha256(source).hexdigest() != RUNNER_SHA256:
        raise RuntimeError("ACL private Generator Runner source changed")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner")
    fn = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                            and n.name == "_bookkeeping_sync"))
    expected = ast.parse("""for i in discard_sampled_tokens_req_indices:
    gen = self.input_batch.generators.get(int(i))
    if gen is not None:
        gen.set_offset(gen.get_offset() - 4)
""").body[0]
    matches = [n for n in ast.walk(fn) if isinstance(n, ast.For)
               and ast.dump(n) == ast.dump(expected)]
    if len(matches) != 1:
        raise RuntimeError("ACL private Generator discard AST changed")
    branch = matches[0].body[1]
    replacement = ast.parse("_jittor_acl_private_restore(self, int(i), gen)").body[0]
    branch.body = [ast.copy_location(replacement, branch.body[0])]
    return ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))


def patch_runner(module):
    if not selected():
        return False
    cls = module.GPUModelRunner
    if getattr(cls, _INSTALLED, False):
        return False
    if getattr(cls, "_jittor_basic_warmup", False):
        raise RuntimeError("ACL private Generator requires the original private warmup")
    path = Path(module.__file__).resolve(strict=True)
    source = path.read_bytes()
    transformed = transformed_bookkeeping(source)
    whole = compile(source, str(path), "exec", dont_inherit=True)
    class_code = next(c for c in whole.co_consts if inspect.iscode(c) and c.co_name == "GPUModelRunner")
    originals = {}
    for name in ("_sample", "_bookkeeping_sync", "_dummy_sampler_run"):
        original = getattr(cls, name)
        inner = inspect.unwrap(original)
        if (module.__name__ != "vllm.v1.worker.gpu_model_runner"
                or Path(inspect.getfile(inner)).resolve() != path
                or inner.__globals__ is not vars(module)
                or (name != "_dummy_sampler_run" and original is not inner)):
            raise RuntimeError("ACL private Generator Runner callable/source changed")
        expected = next(c for c in class_code.co_consts if inspect.iscode(c) and c.co_name == name)
        if inner.__code__ != expected:
            raise RuntimeError("ACL private Generator loaded Runner code changed")
        originals[name] = original
    namespace = dict(vars(module), _jittor_acl_private_restore=_restore)
    exec(compile(transformed, str(path), "exec", dont_inherit=True), namespace)
    replacement = namespace["_bookkeeping_sync"]
    original_sample = originals["_sample"]
    original_bookkeeping = originals["_bookkeeping_sync"]

    @wraps(original_sample)
    def sample(self, logits, spec_decode_metadata):
        if not selected():
            if getattr(self, _PENDING, None) is not None:
                raise RuntimeError("ACL private Generator selection changed during sampling")
            return original_sample(self, logits, spec_decode_metadata)
        pending = _begin(self, spec_decode_metadata)
        try:
            result = original_sample(self, logits, spec_decode_metadata)
            pending["sampled"] = True
            return result
        except BaseException:
            # No successful output is published; do not retain stale ownership.
            if getattr(self, _PENDING, None) is pending:
                delattr(self, _PENDING)
            raise

    @wraps(original_bookkeeping)
    def bookkeeping(self, *args, **kwargs):
        active = getattr(self, _PENDING, None)
        if active is not None and (active["thread"] != threading.get_ident()
                                   or not active["sampled"]):
            raise RuntimeError("ACL private Generator sampling thread or phase changed")
        if not selected() and getattr(self, _PENDING, None) is None:
            return original_bookkeeping(self, *args, **kwargs)
        try:
            if not selected():
                raise RuntimeError("ACL private Generator selection changed during sampling")
            pending = _validate(self)
            result = replacement(self, *args, **kwargs)
            expected = {pending["ids"][i] for i in pending["generators"]
                        if pending["discarded"][i]}
            if pending["restored"] != expected:
                raise RuntimeError("ACL private Generator discard restoration was incomplete")
            return result
        finally:
            if hasattr(self, _PENDING):
                delattr(self, _PENDING)

    from jittor.compat.transaction import set_attr
    set_attr(cls, "_sample", sample)
    set_attr(cls, "_bookkeeping_sync", bookkeeping)
    set_attr(cls, _INSTALLED, True)
    return True

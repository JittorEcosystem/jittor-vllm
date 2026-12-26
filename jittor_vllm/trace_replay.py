"""Real V2 trace-token replay primitives, not V2 Engine admission.

The trace is a decode-token sequence. Model/logit execution remains necessary.
Explicitly published host metadata uses real, distinct device snapshots; it
does not claim UVA/zero-copy support. All tensor math uses the active backend.
"""
import hashlib
from importlib import metadata
import inspect
import os
from pathlib import Path
import sys
import threading
from types import CodeType

from .version_contract import acl_variant_selected, cpu_variant_selected

FLAG = "JITTOR_VLLM_TRACE_REPLAY_COMPONENT"
METRIC_MODULE = "vllm.v1.worker.gpu.metrics.logits"
METRIC_SOURCE_SHA256 = "ea058d7510a077a55f8ac7e4c3d596508346244e908cb372865d7159f62edc89"
SOURCES = {
    "vllm.config.vllm": "788430b9211a5b0ccda0be565ad2a0f27e9069370f35d2b1f6a333a6ca135186",
    "vllm.v1.worker.gpu.model_runner": "d7bae5b05a2a9f02c1ba29f0b4b32434cee43c3b369d3985505d3f8ed89b461b",
    "vllm.v1.worker.gpu.async_utils": "36bd876f1c2cf648ed9436c66205db39df7bd4f9b0da90f507fed8b3159840c5",
    "vllm.v1.worker.gpu.sample.prompt_logprob": "4cf22d390e7bf59e44c458cff7180268db63e95d06af2f1e14d720a2d77c9663",
    "vllm.v1.worker.gpu.sample.min_p": "4cb5e2f45e1ced6f9685283a7a5c8cfd7204d9a249822e866cfff756c7f04f62",
    "vllm.v1.worker.gpu.structured_outputs": "8d00e766d8d38d87ef16cccd0661d71833e523e1dc8fee5aeab251536b57180c",
    "vllm.v1.attention.backends.cpu_attn": "76fb02a6bd725125565d84bf04f627cf16da5f7ff8f31f87c01ed6a1439398c7",
    "vllm.model_executor.layers.utils": "bc4f5701aad407bdd5a7f02872dfb1e14b75d247199619e218482555451502fe",
    "vllm.v1.worker.gpu.input_batch": "3929c92e42ae90e4410bb4537dcbdcd171a662e44afc1189a9a3e19037a84410",
    "vllm.v1.worker.gpu.sample.gumbel": "3ec1df510bdad13e8b0a457b5b67c98affdf6e57369e56cb471246cc8f40dd34",
    "vllm.v1.worker.gpu.states": "99418f5df43ca612ded72609fee011620b065b2cab2f249ccb387096bf4ae71a",
    "vllm.v1.worker.gpu.block_table": "61c004315d5af7e7eae4e2a9e6be92ea82c520327690a7f55a73bb9ce95f520a",
    "vllm.v1.worker.gpu.sample.trace_replay": "d2a7d3b3b55379efabe4740a4b7f14030126dc11be36f6ea974164ce42316a50",
    "vllm.v1.worker.gpu.sample.logprob": "f47479a818192acb6b297c79fa67a3b2f9820e3492a394d5adda777e9b7c832e",
}
BACKING_SPECS = {'vllm.v1.worker.gpu.sample.bad_words': {'BadWordsState': (1, 2, 1)},
 'vllm.v1.worker.gpu.sample.logit_bias': {'LogitBiasState': (5, 4, 5)},
 'vllm.v1.worker.gpu.sample.logprob': {'LogprobTokenIdsState': (1, 1, 1)},
 'vllm.v1.worker.gpu.sample.penalties': {'PenaltiesState': (3, 0, 4)},
 'vllm.v1.worker.gpu.sample.states': {'SamplingStates': (5, 0, 7)},
 'vllm.v1.worker.gpu.sample.thinking_budget': {'ThinkingBudgetState': (1,
                                                                       0,
                                                                       2)}}
BACKING_SOURCES = {'vllm.v1.worker.gpu.sample.bad_words': '8d3cbd5613398260314d94739d8ee0e1ac0c22abf2f960f541d3c0d4e39d360b',
 'vllm.v1.worker.gpu.sample.logit_bias': '9e80a3fe6f3c7474723408cfff52183f4585fdeedd9c2312843ee98d0b12724c',
 'vllm.v1.worker.gpu.sample.logprob': 'f47479a818192acb6b297c79fa67a3b2f9820e3492a394d5adda777e9b7c832e',
 'vllm.v1.worker.gpu.sample.penalties': '46c29434caf5f415129ef4a9bb2b8d4f62d2765596e3e07f73ad2b198c7def1b',
 'vllm.v1.worker.gpu.sample.states': '4e3671f93695ba5a48fad7d2d13beb231ac8741034904ed5a15d9f7b9b86662e',
 'vllm.v1.worker.gpu.sample.thinking_budget': '020513e1d3406f367de6ad995a95055008fd0c28f2873647e8283c9870e22404'}
_MARKER = "_jittor_real_trace_component"


def selected():
    return os.environ.get(FLAG) == "1" and (
        cpu_variant_selected() or acl_variant_selected())


def buffer_patches(patches):
    if not selected():
        return patches
    # These reviewed optimizations require actual UVA pools, and the old ACL
    # sampler rejects logprobs. Do not graft fake pool/copy_to_uva attributes
    # onto the explicit-copy profile. Retain the original V2 Sampler protocol.
    owned = {"vllm.v1.worker.gpu.sample.states", "vllm.v1.worker.gpu.sample.sampler",
             "vllm.v1.worker.gpu.input_batch", "vllm.v1.worker.gpu.block_table"}
    return {name: callback for name, callback in patches.items() if name not in owned}


def _frontend():
    if not selected():
        raise RuntimeError("Trace component requires explicit CPU or ACL selection")
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    from .version_contract import supported_version_pair
    vllm = sys.modules.get("vllm")
    if (namespace_owner(torch) is not jt or vllm is None
            or not supported_version_pair(metadata.version("vllm"), vllm.__version__,
                acl_mode=acl_variant_selected(), cpu_mode=cpu_variant_selected())
            or metadata.version("jittor") != "2.0.2"
            or metadata.version("jittor-compat") != "2.0.2"
            or not jt.compiler.core_build_is_current()):
        raise RuntimeError("Trace component frontend/version/current-Core owner changed")
    expected = "cpu" if cpu_variant_selected() else "acl"
    if jt.compiler.build_config.backend != expected:
        raise RuntimeError("Trace component actual Core backend changed")
    if expected == "acl":
        from .acl_platform import _require_acl
        _require_acl()
    return jt, torch


def _tensors(*values):
    jt, torch = _frontend()
    if any(type(value) is not torch.Tensor or not isinstance(value, jt.Var)
           for value in values):
        raise TypeError("Trace operands must be genuine active frontend Tensors")
    if len({str(value.device) for value in values}) > 1:
        details = [{"device": str(value.device),
                    "backend": int(value.placement_backend),
                    "ordinal": int(value.device_id),
                    "location": value.location(),
                    "shape": tuple(value.shape), "dtype": str(value.dtype)}
                   for value in values]
        raise ValueError("Trace operands must occupy the same logical device: " + repr(details))
    if acl_variant_selected():
        from .acl_platform import tensor_identity
        for value in values:
            tensor_identity(value)
    elif any(str(value.device) != "cpu" for value in values):
        raise RuntimeError("CPU trace component refuses non-CPU Tensor storage")
    return jt, torch


def _guard_module(module):
    if sys.modules.get(module.__name__) is not module or module.__name__ not in (SOURCES | BACKING_SOURCES):
        raise RuntimeError("V2 trace module owner changed")
    relative = module.__name__.replace(".", "/") + ".py"
    path = Path(metadata.distribution("vllm").locate_file(relative)).resolve(strict=True)
    if Path(inspect.getfile(module)).resolve(strict=True) != path:
        raise RuntimeError("V2 trace module source owner changed")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != (SOURCES | BACKING_SOURCES)[module.__name__]:
        raise RuntimeError("V2 trace module source SHA changed")
    return source, path


class PublishedMetadata:
    """Actual writable CPU allocation plus an explicitly copied snapshot.

    No CPU/device alias or UVA availability is advertised. Publishing is
    synchronous so a subsequent host write cannot change the previous snapshot.
    """
    def __init__(self, shape, dtype, device):
        jt, torch = _frontend()
        import numpy as np
        self.cpu = torch.zeros(shape, dtype=dtype, device="cpu")
        self.device = device
        self.closed = False
        descriptor = inspect.getattr_static(jt.Var, "data")
        self.cpu.sync()
        self.np = descriptor.__get__(self.cpu, jt.Var)
        if (type(self.np) is not np.ndarray or not self.np.flags.writeable
                or self.np.flags.owndata or self.np.base is None
                or self.np.__array_interface__["data"][0] != self.cpu.data_ptr()):
            raise RuntimeError("Trace host metadata is not a real shared DataView")
        self.publish()

    def publish(self):
        if self.closed:
            raise RuntimeError("Trace metadata is closed")
        self.gpu = self.cpu.clone().to(self.device)
        self.gpu.sync()
        return self.gpu

    def close(self):
        self.closed = True
        self.gpu = self.cpu = self.np = None


def apply_trace_tokens(sampled, idx_mapping, trace_token_ids, trace_len,
                       total_len, prompt_len):
    """Exact pinned step/mask semantics with actual backend Tensor operations."""
    _, torch = _tensors(sampled, idx_mapping, trace_token_ids, trace_len,
                         total_len, prompt_len)
    if (sampled.ndim != 1 or sampled.dtype != torch.int64
            or idx_mapping.ndim != 1 or idx_mapping.shape != sampled.shape
            or idx_mapping.dtype not in (torch.int32, torch.int64)
            or trace_token_ids.ndim != 2 or trace_token_ids.dtype != torch.int32
            or any(x.ndim != 1 or x.dtype != torch.int32
                   for x in (trace_len, total_len, prompt_len))):
        raise ValueError("Trace operand shape/dtype contract changed")
    rows, width = trace_token_ids.shape
    if width <= 0 or any(x.shape[0] != rows for x in (trace_len, total_len, prompt_len)):
        raise ValueError("Trace table/state dimensions disagree")
    if sampled.numel() == 0:
        return
    # Explicit bounded-validation synchronization: this component is not the
    # original lock-free UVA/async V2 Engine. It must not silently clamp bad IDs.
    if rows == 0 or bool((idx_mapping >= rows).any()):
        raise IndexError("Trace request mapping exceeds the real state table")
    if bool(((trace_len < 0) | (trace_len > width)).any()):
        raise ValueError("Trace length exceeds its allocated table")
    indices = idx_mapping.to(torch.int64).clamp(min=0)
    length = trace_len.gather(0, indices)
    step = (total_len.gather(0, indices) - prompt_len.gather(0, indices)).to(torch.int64)
    active = (idx_mapping >= 0) & (length > 0) & (step >= 0) & (step < length)
    column = step.clamp(min=0, max=width - 1)
    tokens = trace_token_ids.reshape(-1).gather(0, indices * width + column).to(torch.int64)
    sampled.copy_(torch.where(active, tokens, sampled))


def _state_type(original):
    class PublishedTraceReplayState(original):
        """Pinned upstream trace state with explicit publication, not fake UVA."""
        def __init__(self, req_states):
            _, torch = _frontend()
            self.max_num_reqs = req_states.max_num_reqs
            self.device = req_states.device
            self.req_states = req_states
            self._closed = False
            self._lock = threading.RLock()
            self.trace_token_ids = PublishedMetadata(
                (self.max_num_reqs, req_states.max_model_len), torch.int32, self.device)
            self.trace_len = PublishedMetadata(
                self.max_num_reqs, torch.int32, self.device)
            self._pending = []

        def add_request(self, req_idx, sampling_params):
            with self._lock:
                self._alive()
                if type(req_idx) is not int or not 0 <= req_idx < self.max_num_reqs:
                    raise IndexError("Trace request slot is invalid")
                trace = sampling_params.trace_decode_token_ids
                if trace is not None:
                    if (len(trace) > self.req_states.max_model_len
                            or any(type(x) is not int or x < 0 for x in trace)):
                        raise ValueError("Trace tokens do not fit the real table")
                    trace = tuple(trace)
                self._pending.append((req_idx, trace))

        def apply_staged_writes(self):
            with self._lock:
                self._alive()
                for index, trace in self._pending:
                    self.trace_len.np[index] = 0 if trace is None else len(trace)
                    if trace is not None:
                        self.trace_token_ids.np[index, :len(trace)] = trace
                self.trace_token_ids.publish()
                self.trace_len.publish()
                self._pending.clear()

        def _alive(self):
            if self._closed:
                raise RuntimeError("Trace request state is closed")

        def apply_trace(self, sampled, idx_mapping):
            with self._lock:
                self._alive()
                # Execute the original public method; its globals resolve the
                # real backend replay implementation registered below.
                return super().apply_trace(sampled, idx_mapping)

        def close(self):
            with self._lock:
                if not self._closed:
                    self._closed = True
                    self._pending.clear()
                    self.trace_token_ids.close()
                    self.trace_len.close()
    return PublishedTraceReplayState


def compute_token_logprobs(logits, token_ids):
    """Real selected log-softmax, without importing Triton metadata helpers."""
    _, torch = _tensors(logits, token_ids)
    if (logits.ndim != 2 or token_ids.ndim != 2
            or logits.shape[0] != token_ids.shape[0]
            or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or token_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("V2 selected-logprob shape/dtype changed")
    ids = token_ids.to(torch.int64)
    if bool(((ids < 0) | (ids >= logits.shape[1])).any()):
        raise IndexError("V2 logprob token index is outside vocabulary")
    values = logits.to(torch.float32)
    return values.gather(1, ids) - torch.logsumexp(values, dim=-1, keepdim=True)


class _RankSubmission:
    """Real backend rank computation behind the pinned launch interface."""
    def __getitem__(self, grid):
        def launch(output, logits, stride, token_ids, vocab, **kwargs):
            _, torch = _tensors(output, logits, token_ids)
            if (logits.ndim != 2 or tuple(grid) != (logits.shape[0],)
                    or stride != logits.stride(0) or vocab != logits.shape[1]
                    or kwargs != {"BLOCK_SIZE": 8192}
                    or token_ids.ndim != 1 or output.shape != token_ids.shape
                    or output.dtype != torch.int64
                    or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or token_ids.dtype not in (torch.int32, torch.int64)):
                raise ValueError("V2 rank launch layout/dtype changed")
            ids = token_ids.to(torch.int64)
            if bool(((ids < 0) | (ids >= vocab)).any()):
                raise IndexError("V2 logprob token index is outside vocabulary")
            result = (logits >= logits.gather(1, ids[:, None])).sum(dim=-1).to(torch.int64)
            output.copy_(result)
        return launch


class PublishedStagedTensor:
    """Apply only staged writes; preserve rows already updated on device."""
    def __init__(self, size, dtype, device):
        _, torch = _frontend()
        self.shape = (size,) if isinstance(size, int) else tuple(size)
        if len(self.shape) not in (1, 2) or any(x < 0 for x in self.shape):
            raise ValueError("Published request storage requires a vector or matrix")
        if dtype not in (torch.int32, torch.int64, torch.float32):
            raise ValueError("Published staged dtype is not supported by upstream")
        self.dtype, self.device = dtype, device
        self.gpu = torch.zeros(self.shape, dtype=dtype, device=device)
        self.pending = []
        self.closed = False

    def stage_write(self, index, start, values):
        if self.closed:
            raise RuntimeError("Published request storage is closed")
        import numbers
        values = tuple(values)
        width = self.shape[1] if len(self.shape) == 2 else 1
        if (not isinstance(index, numbers.Integral) or not 0 <= index < self.shape[0]
                or not isinstance(start, numbers.Integral) or start < 0
                or start + len(values) > width):
            raise IndexError("Staged request write exceeds its real allocation")
        if values:
            self.pending.append((int(index), int(start), values))

    def stage_write_elem(self, index, value):
        self.stage_write(index, 0, (value,))

    def apply_write(self):
        _, torch = _frontend()
        if self.closed:
            raise RuntimeError("Published request storage is closed")
        for row, start, values in self.pending:
            value = torch.tensor(values, dtype=self.dtype, device=self.device)
            if len(self.shape) == 1:
                self.gpu[row:row + 1] = value
            else:
                self.gpu[row, start:start + len(values)] = value
        self.gpu.sync()
        self.clear_staged_writes()

    def clear_staged_writes(self):
        self.pending.clear()

    def close(self):
        self.closed = True
        self.pending.clear()
        self.gpu = None


def request_state_source(source, filename):
    """Change only allocation providers and the two explicit publications."""
    import ast
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "RequestState")
    constructor = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "__init__")
    vector_count = staged_count = 0
    for node in ast.walk(constructor):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "UvaBackedTensor":
            node.func.id = "_jittor_published_vector"
            node.keywords.append(ast.keyword(arg="device", value=ast.Name(id="device", ctx=ast.Load())))
            vector_count += 1
        elif node.func.id == "StagedWriteTensor":
            node.func.id = "_jittor_published_staged"
            for keyword in node.keywords:
                if keyword.arg == "uva_instead_of_gpu" and not (
                        isinstance(keyword.value, ast.Constant) and keyword.value.value is True):
                    raise RuntimeError("V2 request-state storage policy changed")
            node.keywords = [x for x in node.keywords if x.arg != "uva_instead_of_gpu"]
            staged_count += 1
    publish = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "apply_staged_writes")
    publications = []
    for node in ast.walk(publish):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "copy_to_uva":
            field = node.func.value
            if (not isinstance(field, ast.Attribute) or not isinstance(field.value, ast.Name)
                    or field.value.id != "self" or field.attr not in ("prompt_len", "prefill_len")
                    or node.args or node.keywords):
                raise RuntimeError("V2 request-state publication changed")
            publications.append(field.attr)
            node.func.attr = "publish"
    if (vector_count, staged_count, sorted(publications)) != (2, 3, ["prefill_len", "prompt_len"]):
        raise RuntimeError("V2 request-state allocation/publication AST changed")
    return compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                   filename, "exec", dont_inherit=True)


def patch_request_state(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    _frontend()
    source, path = _guard_module(module)
    from jittor.compat.transaction import set_attr
    original = module.RequestState
    compiled = compile(source, str(path), "exec", dont_inherit=True)
    class_code = next(x for x in compiled.co_consts
                      if isinstance(x, CodeType) and x.co_name == "RequestState")
    for name, value in vars(original).items():
        fn = value.fget if isinstance(value, property) else value
        if not inspect.isfunction(fn):
            continue
        code = next((x for x in class_code.co_consts
                     if isinstance(x, CodeType) and x.co_name == fn.__name__), None)
        if fn.__code__ != code or fn.__globals__ is not vars(module):
            raise RuntimeError("V2 request-state loaded method changed: " + name)
    namespace = dict(vars(module), _jittor_published_vector=PublishedMetadata,
                     _jittor_published_staged=PublishedStagedTensor)
    exec(request_state_source(source, str(path)), namespace)
    set_attr(module, "RequestState", namespace["RequestState"])
    set_attr(module, _MARKER, True)
    return True


def _current_device():
    _, torch = _frontend()
    return torch.device("cpu") if cpu_variant_selected() else torch.device("cuda", torch.cuda.current_device())


def backing_class_source(source, filename, name, expected):
    import ast
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == name)
    constructor = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "__init__")
    arguments = {x.arg for x in constructor.args.args}
    if "device" in arguments:
        device = ast.Name(id="device", ctx=ast.Load())
    elif "req_states" in arguments:
        device = ast.Attribute(value=ast.Name(id="req_states", ctx=ast.Load()), attr="device", ctx=ast.Load())
    else:
        device = ast.Call(func=ast.Name(id="_jittor_current_device", ctx=ast.Load()), args=[], keywords=[])
    vector_count = staged_count = publish_count = 0
    for node in ast.walk(cls):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "UvaBackedTensor":
            import copy
            node.func.id = "_jittor_published_vector"
            node.keywords.append(ast.keyword(arg="device", value=copy.deepcopy(device)))
            vector_count += 1
        elif isinstance(node.func, ast.Name) and node.func.id == "StagedWriteTensor":
            node.func.id = "_jittor_published_staged"
            removed = [x for x in node.keywords if x.arg == "uva_instead_of_gpu"]
            if any(not isinstance(x.value, ast.Constant) or x.value.value is not True for x in removed):
                raise RuntimeError("V2 sampling staged storage policy changed")
            node.keywords = [x for x in node.keywords if x.arg != "uva_instead_of_gpu"]
            staged_count += 1
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "copy_to_uva":
            if node.args or node.keywords:
                raise RuntimeError("V2 sampling publication arguments changed")
            node.func.attr = "publish"
            publish_count += 1
    if (vector_count, staged_count, publish_count) != tuple(expected):
        raise RuntimeError("V2 sampling metadata allocation/publication AST changed")
    return compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                   filename, "exec", dont_inherit=True)


def patch_sampling_backings(module):
    if not selected() or getattr(module, "_jittor_published_sampling_backings", False):
        return False
    _frontend()
    source, path = _guard_module(module)
    from jittor.compat.transaction import set_attr
    compiled = compile(source, str(path), "exec", dont_inherit=True)
    for name, expected in BACKING_SPECS[module.__name__].items():
        original = vars(module)[name]
        class_code = next(x for x in compiled.co_consts if isinstance(x, CodeType) and x.co_name == name)
        for method_name, value in vars(original).items():
            fn = value.fget if isinstance(value, property) else value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
            if not inspect.isfunction(fn):
                continue
            code = next((x for x in class_code.co_consts if isinstance(x, CodeType) and x.co_name == fn.__name__), None)
            if fn.__code__ != code or fn.__globals__ is not vars(module):
                raise RuntimeError("V2 sampling metadata method changed: " + name + "." + method_name)
        namespace = dict(vars(module), _jittor_published_vector=PublishedMetadata,
                         _jittor_published_staged=PublishedStagedTensor, _jittor_current_device=_current_device)
        exec(backing_class_source(source, str(path), name, expected), namespace)
        set_attr(module, name, namespace[name])
    set_attr(module, "_jittor_published_sampling_backings", True)
    return True


def sampled_counts(num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
    """Pinned V2 chunked-prefill counts, computed on the actual backend."""
    _, torch = _tensors(num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len)
    rows = idx_mapping.numel()
    if (any(value.ndim != 1 for value in (num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len))
            or any(value.dtype not in (torch.int32, torch.int64)
                   for value in (num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len))
            or num_sampled.numel() != rows or seq_lens.numel() != rows
            or cu_num_logits.numel() != rows + 1):
        raise ValueError("V2 sampled-count shape/dtype contract changed")
    if rows == 0:
        return num_sampled, torch.empty_like(num_sampled)
    if bool(((idx_mapping < 0) | (idx_mapping >= prefill_len.numel())).any()):
        raise IndexError("V2 sampled-count mapping exceeds request state")
    per_request = cu_num_logits[1:] - cu_num_logits[:-1]
    if bool(((per_request < 0) | (num_sampled < 0) | (num_sampled > per_request)).any()):
        raise ValueError("V2 sampled-count cumulative logits/sample counts are invalid")
    chunked = seq_lens < prefill_len.gather(0, idx_mapping.to(torch.int64))
    num_sampled.copy_(torch.where(chunked, 0, num_sampled))
    return num_sampled, torch.where(chunked, 0, per_request - num_sampled).to(num_sampled.dtype)


def patch_sampled_counts(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    _frontend()
    source, path = _guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    _verify_function(module, "get_num_sampled_and_rejected", source, path)
    set_attr(module, "get_num_sampled_and_rejected", sampled_counts)
    set_attr(module, _MARKER, True)
    return True


def patch_greedy_gumbel(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    _frontend()
    source, path = _guard_module(module)
    from functools import wraps
    from jittor.compat.transaction import set_attr
    from .acl_single_rank import _verify_function
    original = module.gumbel_sample
    _verify_function(module, "gumbel_sample", source, path, fn=original)

    @wraps(original)
    def greedy(logits, expanded_idx_mapping, temperature, seed, pos,
               apply_temperature, is_drafting, logits_cache=None,
               logits_cache_col=None, use_fp64=False):
        from .trace_philox import sample
        return sample(logits, expanded_idx_mapping, temperature, seed, pos,
                      apply_temperature, is_drafting, logits_cache,
                      logits_cache_col, use_fp64)

    set_attr(module, "gumbel_sample", greedy)
    set_attr(module, _MARKER, True)
    return True


def patch_trace(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    _frontend()
    source, path = _guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    _verify_function(module, "apply_trace_tokens", source, path)
    original = module.TraceReplayState
    compiled = compile(source, str(path), "exec", dont_inherit=True)
    class_code = next(x for x in compiled.co_consts
                      if isinstance(x, CodeType) and x.co_name == "TraceReplayState")
    for name in ("__init__", "add_request", "apply_staged_writes", "apply_trace"):
        fn = vars(original)[name]
        code = next(x for x in class_code.co_consts
                    if isinstance(x, CodeType) and x.co_name == name)
        if fn.__code__ != code or fn.__globals__ is not vars(module):
            raise RuntimeError("V2 trace state loaded callable changed: " + name)
    set_attr(module, "apply_trace_tokens", apply_trace_tokens)
    set_attr(module, "TraceReplayState", _state_type(original))
    set_attr(module, _MARKER, True)
    return True


def patch_logprobs(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    _frontend()
    source, path = _guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    patch_sampling_backings(module)
    for name in ("compute_token_logprobs", "compute_topk_scores"):
        _verify_function(module, name, source, path)
    set_attr(module, "compute_token_logprobs", compute_token_logprobs)
    set_attr(module, "_ranks_kernel", _RankSubmission())
    set_attr(module, _MARKER, True)
    return True


def count_nans(logits):
    """The exact public metric, using real backend Tensor computation."""
    _, torch = _tensors(logits)
    if logits.ndim != 2 or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("V2 NaN metric requires a floating logit matrix")
    return torch.isnan(logits).sum(dim=-1, dtype=torch.int32)


def metric_source(source, filename):
    import ast
    if hashlib.sha256(source).hexdigest() != METRIC_SOURCE_SHA256:
        raise RuntimeError("V2 NaN metric source SHA changed")
    tree = ast.parse(source)
    imports = [x for x in tree.body if isinstance(x, ast.ImportFrom)
               and x.module == "torch._inductor.runtime.triton_helpers"]
    functions = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "get_num_nans"]
    if (len(imports) != 1 or len(imports[0].names) != 1
            or imports[0].names[0].name != "libdevice"
            or imports[0].names[0].asname is not None or len(functions) != 1):
        raise RuntimeError("V2 metric import/function AST changed")
    function = functions[0]
    if ([x.arg for x in function.args.args] != ["logits"] or function.args.defaults
            or function.decorator_list
            or ast.unparse(function.returns) != "torch.Tensor"):
        raise RuntimeError("V2 metric public signature changed")
    tree.body.remove(imports[0])
    function.body = ast.parse("return _jittor_count_nans(logits)").body
    return compile(ast.fix_missing_locations(tree), filename, "exec", dont_inherit=True)


def find_spec(fullname, path=None, target=None):
    if fullname != METRIC_MODULE or not selected():
        return None
    import importlib.abc
    import importlib.machinery
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if (spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or spec.submodule_search_locations is not None):
        raise RuntimeError("V2 metric requires the original Python source loader")
    expected = Path(metadata.distribution("vllm").locate_file(
        "vllm/v1/worker/gpu/metrics/logits.py")).resolve(strict=True)
    if Path(spec.origin).resolve(strict=True) != expected:
        raise RuntimeError("V2 metric source owner changed")
    class MetricLoader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, module_spec):
            return self.original.create_module(module_spec)

        def exec_module(self, module):
            _frontend()
            code = metric_source(self.original.get_data(str(expected)), str(expected))
            module.__dict__["_jittor_count_nans"] = count_nans
            exec(code, vars(module))

        def get_source(self, name):
            return self.original.get_source(name)

        def get_filename(self, name):
            return self.original.get_filename(name)
    spec.loader = MetricLoader(spec.loader)
    return spec


def patch_inputs(module):
    from .trace_input import patch
    return patch(module)


PATCHES = {module: patch_sampling_backings for module in BACKING_SPECS}
PATCHES.update({
    "vllm.v1.worker.gpu.input_batch": patch_inputs,
    "vllm.v1.worker.gpu.sample.gumbel": patch_greedy_gumbel,
    "vllm.v1.worker.gpu.states": patch_request_state,
    "vllm.v1.worker.gpu.sample.trace_replay": patch_trace,
    "vllm.v1.worker.gpu.sample.logprob": patch_logprobs,
})


def patch_block_table(module):
    from .trace_block_table import patch
    return patch(module)

PATCHES["vllm.v1.worker.gpu.block_table"] = patch_block_table


def patch_cpu_linear(module):
    from .trace_runner import patch_cpu_linear as patch
    return patch(module)

PATCHES["vllm.model_executor.layers.utils"] = patch_cpu_linear


def patch_penalties(module):
    from .trace_warmup import patch_penalties as patch
    return patch(module)

PATCHES['vllm.v1.worker.gpu.sample.penalties'] = patch_penalties


def patch_grammar(module):
    from .trace_grammar import patch
    return patch(module)

PATCHES['vllm.v1.worker.gpu.structured_outputs'] = patch_grammar


def patch_bias(module):
    from .trace_filters import patch
    return patch(module,('apply_logit_bias',),backing=True)


def patch_bad_words(module):
    from .trace_filters import patch
    return patch(module,('apply_bad_words',),backing=True)


def patch_temperature(module):
    from .trace_filters import patch
    patch(module,('apply_temperature',))
    return patch_greedy_gumbel(module)


def patch_min_p(module):
    from .trace_filters import patch
    return patch(module,('apply_min_p',))

PATCHES.update({
    'vllm.v1.worker.gpu.sample.logit_bias':patch_bias,
    'vllm.v1.worker.gpu.sample.bad_words':patch_bad_words,
    'vllm.v1.worker.gpu.sample.gumbel':patch_temperature,
    'vllm.v1.worker.gpu.sample.min_p':patch_min_p,
})


def patch_prompt_logprobs(module):
    from .trace_input import patch_prompt_logprobs as patch
    return patch(module)

PATCHES['vllm.v1.worker.gpu.sample.prompt_logprob'] = patch_prompt_logprobs


def patch_cpu_outputs(module):
    from .trace_acl_engine import selected as acl_engine_selected
    if acl_engine_selected():
        from .trace_acl_output import patch
    else:
        from .trace_cpu_output import patch
    return patch(module)

PATCHES['vllm.v1.worker.gpu.model_runner'] = patch_cpu_outputs


def patch_cpu_engine_config(module):
    from .trace_acl_engine import selected as acl_engine_selected
    if acl_engine_selected():
        from .trace_acl_engine import patch_config
    else:
        from .trace_cpu_engine import patch_config
    return patch_config(module)

PATCHES['vllm.config.vllm'] = patch_cpu_engine_config

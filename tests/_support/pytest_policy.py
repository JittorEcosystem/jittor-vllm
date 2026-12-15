"""Explicit standalone host/runtime test selection.

The host suite exercises real compat transactions with opaque test doubles.
It is not numerical or device support evidence. Every test file is classified;
new or missing files fail rather than silently narrowing the host denominator.
"""
import os
import importlib
from pathlib import Path
import sys
import types

import pytest

from .paths import ROOT, compat_source

HOST_FILES = frozenset((
    'tests/test_acl_pause_resume_entry.py',
    'tests/test_acl_batch_entry.py',
    'tests/test_acl_api_server.py',
    'tests/test_async_shutdown.py',
    'tests/test_acl_vocab_load.py',
    'tests/test_acl_jina_contract.py',
    'tests/test_cpu_linear_contract.py',
    'tests/test_cpu_causal_contract.py',
    'tests/test_msgpack_tensor_contract.py',
    'tests/test_acl_tensorizer_metadata.py',
    'tests/test_acl_pooling_meta.py',
    'tests/test_upstream_inventory.py',
    'tests/test_benchmark_http.py',
    'tests/test_serve.py',
    'tests/test_acl_async.py',
    'tests/test_acl_registry_role.py',
    'tests/test_acl_pooling_engine.py',
    'tests/test_pooling_serialization.py',
    'tests/test_pooling_fp8_wire.py',
    'tests/test_acl_tensorizer.py',
    'tests/test_optional_imports.py',
    'tests/test_transformers_imports.py',
    'tests/test_transformers_strided_imports.py',
    'tests/test_transformers_distributed_imports.py',
    'tests/test_transformers_stream_annotations.py',
    'tests/test_cli.py',
    'tests/test_standalone_support.py',
    'tests/test_accelerator_capability.py',
    'tests/test_acl_metadata.py',
    'tests/test_acl_slot_warmup.py',
    'tests/test_acl_kv_cache.py',
    'tests/test_acl_pooling_retirement.py',
    'tests/test_acl_platform.py',
    'tests/test_acl_doctor.py',
    'tests/test_acl_metadata_parse_cache.py',
    'tests/test_acl_model_memory.py',
    'tests/test_acl_host_storage.py',
    'tests/test_acl_fused_storage.py',
    'tests/test_acl_v1_grammar_registration.py',
    'tests/test_acl_attention_merge.py',
    'tests/test_acl_greedy.py',
    'tests/test_acl_basic.py',
    'tests/test_acl_private_generator.py',
    'tests/test_acl_single_rank.py',
    'tests/test_version_contract.py',
    'tests/test_meta_profile_sources.py',
    'tests/test_module_registration_profile.py',
    'tests/test_arming_ownership.py',
    'tests/test_async_fetch_output.py',
    'tests/test_aux_sampling_snapshots.py',
    'tests/test_backend.py',
    'tests/test_fused_block_metadata.py',
    'tests/test_graph_teardown.py',
    'tests/test_model_loader.py',
    'tests/test_plugin_lifecycle.py',
    'tests/test_qwen2_v2_policy.py',
    'tests/test_runtime_ownership.py',
    'tests/test_sampling_snapshots.py',
    'tests/test_structure.py',
    'tests/test_targeted_output_sync.py',
    'tests/test_weak_graph_alias.py',
))

RUNTIME_FILES = frozenset((
    'tests/test_acl_v1_grammar_native_cpu.py',
    'tests/test_acl_v1_grammar_staging_runtime.py',
    'tests/test_acl_vocab_load_runtime.py',
    'tests/test_acl_sampler_runtime.py',
    'tests/test_acl_doctor_parameter_cpu.py',
    'tests/test_acl_vllm_parameter_native_cpu.py',
    'tests/test_generation_integration.py',
    'tests/test_server_integration.py',
    'tests/test_flash_attn.py',
    'tests/test_greedy_sampling.py',
    'tests/test_gumbel_sampling.py',
    'tests/test_layers.py',
    'tests/test_logprob_boundary.py',
    'tests/test_multigpu_metadata.py',
    'tests/test_acl_pooling_meta_runtime.py',
    'tests/test_acl_jina_runtime.py',
    'tests/test_cpu_linear_runtime.py',
    'tests/test_cpu_pooling_metadata_runtime.py',
    'tests/test_cpu_host_storage_runtime.py',
    'tests/test_cpu_pooling_worker_runtime.py',
    'tests/test_cpu_causal_worker_runtime.py',
    'tests/test_msgpack_tensor_runtime.py',
    'tests/test_repetition_penalties.py',
    'tests/test_rms_norm_precision.py',
    'tests/test_runner_host_metadata.py',
    'tests/test_acl_host_storage_runtime.py',
    'tests/test_sampling_snapshots_cuda.py',
    'tests/test_stochastic_sampling.py',
    'tests/test_top_p_boundary.py',
    'tests/test_triton_decode_attention.py',
    'tests/test_uva_updates.py',
))


def inventory():
    files = {
path.relative_to(ROOT).as_posix()
             for base in (ROOT / "tests", ROOT / "jittor_vllm")
             for path in base.rglob("test_*.py")}
    known = HOST_FILES | RUNTIME_FILES
    if files != known:
        raise pytest.UsageError(
            "Update the explicit test suite inventory: unclassified=%s missing=%s"
            % (sorted(files - known), sorted(known - files)))


def pytest_addoption(parser):
    parser.addoption("--adapter-suite", choices=("host", "runtime", "all"),
                     default="all", help="Select offline contracts or real dependency/device tests")


def pytest_configure(config):
    for name, description in (("runtime", "requires actual tensor runtime/dependencies"),
):
        config.addinivalue_line("markers", name + ": " + description)
    inventory()
    suite = config.getoption("--adapter-suite")
    if suite == "host":
        try:
            source = compat_source()
        except RuntimeError as error:
            raise pytest.UsageError(str(error)) from error
        if "jittor" in sys.modules:
            raise pytest.UsageError("Host contracts must start before any native Jittor import")
        native = types.ModuleType("jittor")
        native.__path__ = []
        native.__adapter_host_contract__ = True
        compat = types.ModuleType("jittor.compat")
        compat.__path__ = [str(source)]
        native.compat = compat
        # Deliberately metadata-only: no numerical methods can accidentally
        # make a real tensor test pass in this suite.
        native.Var = type("OpaqueVar", (), {})
        def no_tensor_execution(*args, **kwargs):
            raise AssertionError("Numerical Jittor execution is outside the host contract suite")
        # One control-flow test patches this public factory and asserts its
        # arguments. Calling it without that local mock must fail.
        native.empty = no_tensor_execution
        native.capability = types.SimpleNamespace(accelerator=lambda name:
            types.SimpleNamespace(enabled=False, evidence={}))
        frontend = types.ModuleType("torch")
        frontend.Tensor = type("OpaqueTensor", (native.Var,), {})
        sys.modules["torch"] = frontend
        torch_domain = types.ModuleType("jittor.compat.torch")
        torch_domain.__path__ = [str(source / "torch")]
        sys.modules["jittor.compat.torch"] = torch_domain
        sys.modules["jittor"] = native
        sys.modules["jittor.compat"] = compat
        # Load the real pure-Python owner/rollback support before tests replace
        # import finders. Only the package bootstrap is bypassed; the mechanism
        # under test is never replaced with a no-op transaction implementation.
        importlib.import_module("jittor.compat.torch.tensor_state")
        config._adapter_host_native = native
        os.environ["JITTOR_VLLM_HOST_ONLY"] = "1"


def pytest_ignore_collect(collection_path, config):
    suite = config.getoption("--adapter-suite")
    path = Path(str(collection_path))
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError:
        return None
    if suite in ("host",) and relative in RUNTIME_FILES:
        return True
    return None


def pytest_collection_modifyitems(config, items):
    suite = config.getoption("--adapter-suite")
    if suite == "all":
        return
    selected, excluded = [], []
    excluded_counts = {"host": 0, "runtime": 0}
    for item in items:
        relative = Path(str(item.path)).relative_to(ROOT).as_posix()
        kind = ("runtime" if relative in RUNTIME_FILES or
                item.get_closest_marker("runtime") is not None else "host")
        (selected if kind == suite else excluded).append(item)
        if kind != suite:
            excluded_counts[kind] += 1
    config.hook.pytest_deselected(items=excluded)
    items[:] = selected
    config._adapter_excluded_nodes = len(excluded)
    config._adapter_excluded_counts = excluded_counts


def pytest_report_header(config):
    suite = config.getoption("--adapter-suite")
    return "Adapter suite: %s (host contracts are not device/numerical evidence)" % suite


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    suite = config.getoption("--adapter-suite")
    if suite == "host":
        terminalreporter.write_line(
            "Scope: %s; %d runtime files excluded before import; %d collected cases deselected."
            % (suite, len(RUNTIME_FILES), getattr(config, "_adapter_excluded_nodes", 0)))
        terminalreporter.write_line("Excluded collected cases by scope: %s" %
                                  getattr(config, "_adapter_excluded_counts", {}))


def pytest_sessionfinish(session, exitstatus):
    if session.config.getoption("--adapter-suite") == "host":
        if "jittor_core" in sys.modules or getattr(sys.modules.get("jittor"), "__file__", None):
            pytest.exit("Host contracts imported a native Jittor runtime", returncode=1)

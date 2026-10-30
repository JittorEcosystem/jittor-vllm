"""Explicit standalone host/runtime/oracle test selection.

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

from .paths import ROOT, compat_source, oracle_bootstrap

HOST_FILES = frozenset((
    'jittor_adapters/deepspeed/tests/test_contract.py',
    'jittor_adapters/tensordict/tests/test_consolidated_transport.py',
    'jittor_adapters/tensordict/tests/test_four_axis_transport.py',
    'jittor_adapters/tensordict/tests/test_jagged_rebuild.py',
    'jittor_adapters/tensordict/tests/test_tensordict_adapter.py',
    'jittor_adapters/transformers_loading/tests/test_transformers_loading_adapter.py',
    'jittor_adapters/verl/tests/test_device_probe.py',
    'jittor_adapters/verl/tests/test_fsdp2_resident_reference.py',
    'jittor_adapters/verl/tests/test_hf_async_completion.py',
    'jittor_adapters/verl/tests/test_hf_async_rollout.py',
    'jittor_adapters/verl/tests/test_jagged_positions.py',
    'jittor_adapters/verl/tests/test_native_npu.py',
    'jittor_adapters/verl/tests/test_valuehead_attention.py',
    'jittor_adapters/verl/tests/test_verl_adapter.py',
    'jittor_adapters/verl/tests/test_worker_npu_context.py',
    'tests/test_adapters.py',
    'tests/test_shared_jagged_contract.py',
    'tests/test_standalone_support.py',
    'tests/test_verl_optimizer_offload.py',
    'tests/vllm/test_accelerator_capability.py',
    'tests/vllm/test_acl_metadata.py',
    'tests/vllm/test_arming_ownership.py',
    'tests/vllm/test_async_fetch_output.py',
    'tests/vllm/test_aux_sampling_snapshots.py',
    'tests/vllm/test_backend.py',
    'tests/vllm/test_fused_block_metadata.py',
    'tests/vllm/test_graph_teardown.py',
    'tests/vllm/test_model_loader.py',
    'tests/vllm/test_plugin_lifecycle.py',
    'tests/vllm/test_qwen2_v2_policy.py',
    'tests/vllm/test_runtime_ownership.py',
    'tests/vllm/test_sampling_snapshots.py',
    'tests/vllm/test_structure.py',
    'tests/vllm/test_targeted_output_sync.py',
    'tests/vllm/test_weak_graph_alias.py',
))

RUNTIME_FILES = frozenset((
    'jittor_adapters/tensordict/tests/test_jagged_rebuild_cuda.py',
    'tests/vllm/test_flash_attn.py',
    'tests/vllm/test_greedy_sampling.py',
    'tests/vllm/test_gumbel_sampling.py',
    'tests/vllm/test_layers.py',
    'tests/vllm/test_logprob_boundary.py',
    'tests/vllm/test_multigpu_metadata.py',
    'tests/vllm/test_repetition_penalties.py',
    'tests/vllm/test_rms_norm_precision.py',
    'tests/vllm/test_runner_host_metadata.py',
    'tests/vllm/test_sampling_snapshots_cuda.py',
    'tests/vllm/test_stochastic_sampling.py',
    'tests/vllm/test_top_p_boundary.py',
    'tests/vllm/test_uva_updates.py',
))


def inventory():
    files = {path.relative_to(ROOT).as_posix()
             for base in (ROOT / "tests", ROOT / "jittor_adapters")
             for path in base.rglob("test_*.py")}
    known = HOST_FILES | RUNTIME_FILES
    if files != known:
        raise pytest.UsageError(
            "Update the explicit test suite inventory: unclassified=%s missing=%s"
            % (sorted(files - known), sorted(known - files)))


def pytest_addoption(parser):
    parser.addoption("--adapter-suite", choices=("host", "runtime", "oracle", "all"),
                     default="all", help="Select offline contracts or real dependency/device tests")


def pytest_configure(config):
    for name, description in (("runtime", "requires actual tensor runtime/dependencies"),
                              ("oracle", "requires the external maintained VERL oracle bootstrap")):
        config.addinivalue_line("markers", name + ": " + description)
    inventory()
    suite = config.getoption("--adapter-suite")
    if suite in ("host", "oracle"):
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
    if suite == "oracle":
        try:
            oracle_bootstrap()
        except RuntimeError as error:
            raise pytest.UsageError(str(error)) from error


def pytest_ignore_collect(collection_path, config):
    suite = config.getoption("--adapter-suite")
    path = Path(str(collection_path))
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError:
        return None
    if suite in ("host", "oracle") and relative in RUNTIME_FILES:
        return True
    return None


def pytest_collection_modifyitems(config, items):
    suite = config.getoption("--adapter-suite")
    if suite == "all":
        return
    selected, excluded = [], []
    excluded_counts = {"host": 0, "runtime": 0, "oracle": 0}
    for item in items:
        relative = Path(str(item.path)).relative_to(ROOT).as_posix()
        kind = ("oracle" if item.get_closest_marker("oracle") is not None else
                "runtime" if relative in RUNTIME_FILES or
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
    if suite in ("host", "oracle"):
        terminalreporter.write_line(
            "Scope: %s; %d runtime files excluded before import; %d collected cases deselected."
            % (suite, len(RUNTIME_FILES), getattr(config, "_adapter_excluded_nodes", 0)))
        terminalreporter.write_line("Excluded collected cases by scope: %s" %
                                  getattr(config, "_adapter_excluded_counts", {}))
        terminalreporter.write_line(
            "VERL oracle integration was not extracted; select --adapter-suite oracle "
            "with JITTOR_VERL_ORACLE_BOOTSTRAP to verify it.")


def pytest_sessionfinish(session, exitstatus):
    if session.config.getoption("--adapter-suite") in ("host", "oracle"):
        if "jittor_core" in sys.modules or getattr(sys.modules.get("jittor"), "__file__", None):
            pytest.exit("Host contracts imported a native Jittor runtime", returncode=1)

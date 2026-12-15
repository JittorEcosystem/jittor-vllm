"""Real Native CPU reference and Host source contracts; no device qualification."""
import hashlib
import importlib.util
from importlib import metadata
import sys
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from jittor_vllm import acl_v1_grammar as api


@pytest.fixture(scope="module")
def roots():
    root = os.environ.get("JITTOR_VLLM_TEST_GRAMMAR_SITE")
    if not root:
        pytest.skip("Requires the authentic installed pinned vLLM/xgrammar sources")
    root = Path(root).resolve(strict=True)
    api.verify_sources(root, root)
    return root


@pytest.fixture(scope="module")
def reference(roots):
    path = roots / "xgrammar/kernels/apply_token_bitmask_inplace_torch.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == api.XGRAMMAR_SOURCES[str(path.relative_to(roots))]
    spec = importlib.util.spec_from_file_location("original_xgrammar_torch_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # This executes the actual original source against independent Native Torch.
    assert module.torch is torch
    assert Path(torch.__file__).resolve() == Path(metadata.distribution("torch").locate_file("torch/__init__.py")).resolve()
    assert torch.Tensor.__module__ == "torch" and torch.version.cuda is None
    assert "jittor" not in sys.modules and "jittor_core" not in sys.modules
    return module.apply_token_bitmask_inplace_torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width,indices", [(1, None), (31, None), (32, None),
    (33, None), (64, None), (70, None), (64, [2, 0]), (33, [-1]),
    (31, []), (64, [1, 1]), (64, "int32"), (64, "int64")])
def test_exact_native_kernel_bit31_alias_tail_and_return(reference, dtype, width, indices):
    logits = torch.arange(3 * 76, dtype=torch.float32).reshape(3, 76).to(dtype)
    before = logits.clone()
    words = torch.tensor([[-2147483648, -1, 1], [2147483647, 0, -2147483647],
                          [-1, -2147483648, -1431655766]], dtype=torch.int32)
    mask_before = words.clone()
    expected = before.clone()
    if isinstance(indices, str):
        indices = torch.tensor([2, 0], dtype=getattr(torch, indices))
    alias, address = logits[:, :], logits.data_ptr()
    ref_return = reference(expected, words, width, indices)
    result = api.mask_logits(torch, logits, words, width, indices)
    assert result is ref_return is None
    assert logits.data_ptr() == address and alias.data_ptr() == address
    assert torch.equal(logits, expected) and torch.equal(alias, expected)
    assert torch.equal(words, mask_before)
    assert torch.equal(logits[:, width:], before[:, width:])


def test_default_vocabulary_keeps_uncovered_tail(reference):
    words = torch.tensor([[-2147483648]], dtype=torch.int32)
    a = torch.arange(40, dtype=torch.float32).reshape(1, 40)
    b = a.clone()
    assert reference(a, words) is None
    assert api.mask_logits(torch, b, words) is None
    assert torch.equal(a, b) and torch.equal(b[0, 32:], torch.arange(32, 40).float())
    assert torch.isfinite(b[0, 31]) and torch.isneginf(b[0, :31]).all()


@pytest.mark.parametrize("change", ["logits_rank", "mask_rank", "float_words", "int64_words",
    "int_logits", "rows", "negative_vocab", "oversize_vocab", "bool_vocab", "float_indices",
    "matrix_indices", "bad_list", "out_of_bounds"])
def test_invalid_input_fails_without_mutation(change):
    logits = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    words = torch.full((2, 1), -1, dtype=torch.int32)
    vocab, indices = None, None
    if change == "logits_rank": logits = logits.reshape(-1)
    if change == "mask_rank": words = words.reshape(-1)
    if change == "float_words": words = words.float()
    if change == "int64_words": words = words.long()
    if change == "int_logits": logits = logits.int()
    if change == "rows": words = torch.full((1, 1), -1, dtype=torch.int32)
    if change == "negative_vocab": vocab = -1
    if change == "oversize_vocab": vocab = 33
    if change == "bool_vocab": vocab = True
    if change == "float_indices": indices = torch.tensor([0.0])
    if change == "matrix_indices": indices = torch.tensor([[0]])
    if change == "bad_list": indices = [True]
    if change == "out_of_bounds": indices = [3]
    before = logits.clone()
    with pytest.raises((TypeError, ValueError, IndexError, RuntimeError)):
        api.mask_logits(torch, logits, words, vocab, indices)
    assert torch.equal(logits, before)


def test_empty_batch_and_zero_vocab(reference):
    for a, b, vocab in [(torch.empty(0, 32), torch.empty((0, 1), dtype=torch.int32), 32),
                        (torch.empty(1, 0), torch.empty((1, 0), dtype=torch.int32), 0)]:
        expected = a.clone()
        assert reference(expected, b, vocab) is None
        assert api.mask_logits(torch, a, b, vocab) is None
        assert torch.equal(expected, a)


def test_v1_compact_sort_speculative_offsets_and_missing_request():
    # Native source order: b(two rows), missing(one), a(three rows).
    packed = np.array([[1], [2], [4], [8], [16], [-2147483648]], dtype=np.int32)
    original = packed.copy()
    aligned, indices = api.align_mask(torch, packed, ["b", "missing", "a"],
        ["plain", "a", "b"], {"a": [11, 12], "b": [7]}, 6, False)
    assert aligned.tolist() == [[-1], [8], [16], [-2147483648], [1], [2]]
    assert indices == [4, 5, 1, 2, 3]
    assert np.array_equal(packed, original)
    logits = torch.arange(6 * 32, dtype=torch.float32).reshape(6, 32)
    before = logits.clone()
    api.mask_logits(torch, logits, aligned, indices=torch.tensor(indices, dtype=torch.int32))
    assert torch.equal(logits[0], before[0])
    assert logits[3, 31] == before[3, 31] and torch.isneginf(logits[3, :31]).all()


@pytest.mark.parametrize("change", [None, "cpu", "v2", "private_rng", "missing_basic"])
def test_profile_is_acl_basic_v1_only(change):
    env = {"JT_BACKEND": "acl", "JITTOR_VLLM_PLATFORM": "acl",
           "JITTOR_VLLM_ACL_BASIC_ENGINE": "1", "VLLM_USE_V2_MODEL_RUNNER": "0"}
    if change == "cpu": env.update(JT_BACKEND="cpu", JITTOR_VLLM_PLATFORM="cpu")
    if change == "v2": env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if change == "private_rng": env["JITTOR_VLLM_ACL_PRIVATE_GENERATOR"] = "1"
    if change == "missing_basic": env.pop("JITTOR_VLLM_ACL_BASIC_ENGINE")
    assert api.selected(env) is (change is None)


def test_disabled_patch_cannot_import_or_change_runtime(monkeypatch):
    monkeypatch.delenv("JITTOR_VLLM_ACL_BASIC_ENGINE", raising=False)
    assert api.patch(None) is False


@pytest.mark.parametrize("relative", list(api.SOURCES) + list(api.XGRAMMAR_SOURCES))
def test_source_mutation_refused(roots, tmp_path, relative):
    for path in list(api.SOURCES) + list(api.XGRAMMAR_SOURCES):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((roots / path).read_bytes())
    target = tmp_path / relative
    target.write_bytes(target.read_bytes() + b"\n# foreign source\n")
    with pytest.raises(RuntimeError, match="source changed"):
        api.verify_sources(tmp_path, tmp_path)


def test_symlink_escape_refused(roots, tmp_path):
    for relative in list(api.SOURCES) + list(api.XGRAMMAR_SOURCES):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(roots / relative)
    with pytest.raises(RuntimeError, match="source changed"):
        api.verify_sources(tmp_path, tmp_path)


@pytest.fixture(scope="module")
def original_v1():
    import importlib.abc
    class RejectCoreImport(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "jittor_core" or fullname == "jittor" or fullname.startswith("jittor."):
                raise RuntimeError("Native Host verification refuses Jittor/Core: " + fullname)
    finder = RejectCoreImport()
    sys.meta_path.insert(0, finder)
    try:
        from vllm.v1.structured_output import utils
        path = Path(utils.__file__).resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == api.SOURCES["vllm/v1/structured_output/utils.py"]
        assert "jittor" not in sys.modules and "jittor_core" not in sys.modules
        yield utils
    finally:
        sys.meta_path.remove(finder)


def test_actual_original_v1_callable_and_globals_are_source_bound(original_v1):
    assert api.verify_original(original_v1, original_v1.__file__) is original_v1.apply_grammar_bitmask


@pytest.mark.parametrize("change", ["module_owner", "function_module", "defaults", "bytecode"])
def test_actual_v1_rebinding_or_live_code_mutation_rejected(original_v1, monkeypatch, change):
    original = original_v1.apply_grammar_bitmask
    if change == "module_owner": monkeypatch.delitem(sys.modules, api.TARGET)
    if change == "function_module": monkeypatch.setattr(original, "__module__", "foreign")
    if change == "defaults": monkeypatch.setattr(original, "__defaults__", (None,))
    if change == "bytecode":
        monkeypatch.setattr(original, "__code__", original.__code__.replace(co_consts=(*original.__code__.co_consts, "foreign")))
    with pytest.raises(RuntimeError, match="ownership changed|bytecode changed"):
        api.verify_original(original_v1, original_v1.__file__)

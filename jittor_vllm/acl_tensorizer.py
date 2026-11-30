"""Source-bound Tensorizer checkpoint identity for the explicit ACL profile.

The original vLLM TensorizerLoader remains the consumer. This module validates
its local model/config assets; it neither creates tensors nor replaces loading.
"""
import hashlib
import os
from pathlib import Path

FLAG = "JITTOR_VLLM_ACL_TENSORIZER"
ASSET_FILES = ("config.json", "tokenizer_config.json", "special_tokens_map.json",
               "vocab.json", "merges.txt", "generation_config.json")


def selected():
    from .acl_scope import meta_profile_selected
    return os.environ.get(FLAG) == "1" and meta_profile_selected()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def dependency_preflight():
    """Load the actual non-Torch crypto dependency before any Core allocation."""
    from importlib.metadata import version
    from .runtime import PrerequisiteError
    if version("tensorizer") != "2.10.1":
        raise PrerequisiteError("This source-qualified profile requires tensorizer==2.10.1")
    import libnacl
    return {"tensorizer": version("tensorizer"), "libnacl": version("libnacl"),
            "libnacl_source": libnacl.__file__, "libsodium": str(libnacl.nacl._name)}


def original_snapshot():
    from huggingface_hub import constants, snapshot_download
    from .acl_basic import MODEL_ID, MODEL_REVISION
    from .runtime import PrerequisiteError
    if not constants.HF_HUB_OFFLINE:
        raise PrerequisiteError("Original OPT snapshot requires offline cache resolution")
    root = Path(snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
        local_files_only=True, ignore_patterns="*")).resolve(strict=True)
    if root.name != MODEL_REVISION:
        raise PrerequisiteError("Pinned OPT cache resolved a different revision")
    return root


def inspect_checkpoint(model):
    """Authenticate the config/tokenizer against the actual pinned HF cache.

    An arbitrary directory's model name is not provenance. The archive bytes
    are recorded here; Tensorizer's original parser/hash verifier validates
    their format and tensor payload during the real load.
    """
    from huggingface_hub import constants, snapshot_download
    from .acl_basic import MODEL_ID, MODEL_REVISION
    from .runtime import PrerequisiteError
    if not selected():
        raise PrerequisiteError("Tensorizer checkpoint requires the exact ACL Meta profile")
    if not constants.HF_HUB_OFFLINE:
        raise PrerequisiteError("Tensorizer checkpoint admission requires real offline HF cache resolution")
    root = Path(model).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise PrerequisiteError("Tensorizer model must be a local serialized checkpoint directory")
    original = original_snapshot()
    if original.name != MODEL_REVISION:
        raise PrerequisiteError("Pinned OPT cache resolved a different revision")
    compared = []
    for name in ASSET_FILES:
        source, copied = original / name, root / name
        if name == "generation_config.json" and not source.is_file() and not copied.is_file():
            continue
        if not source.is_file() or not copied.is_file() or digest(source) != digest(copied):
            raise PrerequisiteError("Serialized OPT config/tokenizer identity differs: " + name)
        compared.append({"name": name, "sha256": digest(copied)})
    archive = root / "model.tensors"
    if not archive.is_file() or archive.stat().st_size <= 0:
        raise PrerequisiteError("Serialized checkpoint is missing model.tensors")
    return {"path": str(root), "model_type": "opt", "architectures": ["OPTForCausalLM"],
            "config_sha256": digest(root / "config.json"), "source_model": MODEL_ID,
            "source_revision": MODEL_REVISION, "asset_comparison": compared,
            "weights": [{"name": archive.name, "bytes": archive.stat().st_size,
                         "sha256": digest(archive)}],
            "weight_content_hashes_verified": False,
            "archive_note": "File hash recorded; original Tensorizer validates tensor payload at loading"}


def model_identity(config):
    """Allow the original serialized-directory form only for its real loader."""
    if not selected() or config.load_config.load_format != "tensorizer":
        return False
    from .acl_basic import MODEL_REVISION
    from .runtime import PrerequisiteError
    model = config.model_config
    if (model.revision not in (None, "main", MODEL_REVISION)
            or model.model_weights not in ("", model.model)
            or model.hf_config_path not in (None, model.model) or model.hf_overrides):
        return False
    try:
        info = inspect_checkpoint(model.model)
        extra = config.load_config.model_loader_extra_config
        if hasattr(extra, "to_serializable"):
            extra = extra.to_serializable()
        if not isinstance(extra, dict):
            return False
        options = extra.get("tensorizer_config", extra)
        if not isinstance(options, dict):
            return False
        root = Path(info["path"])
        uri = options.get("tensorizer_uri")
        directory = options.get("tensorizer_dir")
        if uri is not None and Path(uri).resolve(strict=True) != root / "model.tensors":
            return False
        if directory is not None and Path(directory).resolve(strict=True) != root:
            return False
        return True
    except (OSError, ValueError, PrerequisiteError):
        return False

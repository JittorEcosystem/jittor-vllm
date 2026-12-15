"""Explicit metadata-only network policy for original Tensorizer serialize.

Use the SDK's public HTTP client event hooks; preserve the caller's factory,
proxy, auth and transport. All model-body URLs are refused. Model/config
authentication still resolves the immutable local snapshot with local_files_only.
"""
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys

FLAG = "JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY"
CPU_FLAG = "JITTOR_VLLM_CPU_TENSORIZER_METADATA_ONLY"
HUB_VERSION = "2.4.0"
SNAPSHOT_SOURCE_SHA256 = "33aea763186df2d6600e2008e91ebb862cfc12907638caeab97e9865cf052d97"


def selected():
    from .acl_tensorizer import selected as tensorizer_selected
    from .cpu_generation import selected as cpu_selected
    acl = os.environ.get(FLAG) == "1" and tensorizer_selected()
    cpu = os.environ.get(CPU_FLAG) == "1" and cpu_selected()
    return acl or cpu


def launch_environment(*, original_serialize=False):
    from . import runtime
    if not any(os.environ.get(flag) == "1" for flag in (FLAG, CPU_FLAG)):
        return None
    if not original_serialize or not selected():
        raise runtime.PrerequisiteError("Metadata-only HF policy requires the exact original Tensorizer serialize workflow")
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and constants.HF_HUB_OFFLINE:
        raise runtime.PrerequisiteError("Metadata-only serialize needs HF_HUB_OFFLINE=0 before importing huggingface_hub; cached constants are never changed")
    return {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"}


def require_local_lookup_policy(constants):
    from .runtime import PrerequisiteError
    if constants.HF_HUB_OFFLINE:
        return
    if not selected():
        raise PrerequisiteError("Original OPT snapshot requires offline cache resolution or explicit metadata-only serialize")
    # Even when metadata is admitted, every source lookup passes the immutable
    # revision AND local_files_only=True. Do not infer this from global flags.
    verify_sdk()


def verify_sdk():
    from .runtime import PrerequisiteError
    from huggingface_hub import constants
    if metadata.version("huggingface-hub") != HUB_VERSION or constants.ENDPOINT != "https://huggingface.co":
        raise PrerequisiteError("Metadata-only serialize requires the reviewed HF SDK/endpoint")
    path = Path(metadata.distribution("huggingface-hub").locate_file(
        "huggingface_hub/_snapshot_download.py")).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SNAPSHOT_SOURCE_SHA256:
        raise PrerequisiteError("Metadata-only snapshot SDK source changed")


class MetadataPolicy:
    """Fail-closed public HTTP hooks, not a fake HfApi or response."""
    def __init__(self):
        self.requests = []
        self.responses = []
        self._head_redirects = set()

    def request(self, request):
        from .acl_basic import MODEL_ID, MODEL_REVISION
        from .runtime import PrerequisiteError
        requested_path = request.url.path
        tree_main = "/api/models/" + MODEL_ID + "/tree/main"
        # The product model is immutable. The original SDK's default/main
        # directory lookup must use that same revision, not a moving alias.
        # Preserve query, client, authentication and transport; never reroute
        # an artifact-body, foreign-host, non-HTTPS or non-GET request.
        if (request.method == "GET" and request.url.scheme == "https"
                and request.url.host == "huggingface.co"
                and requested_path in (tree_main, tree_main + "/additional_chat_templates")):
            request.url = request.url.copy_with(
                path="/api/models/" + MODEL_ID + "/tree/" + MODEL_REVISION
                + requested_path[len(tree_main):])
        path = request.url.path
        revisions = {"/api/models/" + MODEL_ID + "/revision/" + revision
                     for revision in ("main", MODEL_REVISION)}
        tree = "/api/models/" + MODEL_ID + "/tree/" + MODEL_REVISION
        resolve = ("/" + MODEL_ID + "/resolve/" + MODEL_REVISION + "/",
                   "/" + MODEL_ID + "/resolve/main/")
        metadata_get = (request.method == "GET" and request.url.host == "huggingface.co"
                        and (path in revisions or path in (tree, tree + "/additional_chat_templates")))
        metadata_head = (request.method == "HEAD" and
                         ((request.url.host == "huggingface.co" and path.startswith(resolve))
                          or str(request.url) in self._head_redirects))
        allowed = request.url.scheme == "https" and (metadata_get or metadata_head)
        self.requests.append({"method":request.method,"host":request.url.host,
                              "path":path,"requested_path":requested_path,"allowed":allowed})
        if not allowed:
            raise PrerequisiteError("HF metadata-only profile refused a body/foreign request: %s %s%s" %
                                    (request.method, request.url.host, path))

    def response(self, response):
        from .acl_basic import MODEL_REVISION
        from .runtime import PrerequisiteError
        # No credentials, proxy values or arbitrary response text are logged.
        if response.request.method == "HEAD":
            commit = response.headers.get("X-Repo-Commit")
            if commit is not None and commit != MODEL_REVISION:
                raise PrerequisiteError("HF HEAD metadata resolved a different frozen revision")
            location = response.headers.get("Location")
            if response.is_redirect and location:
                from urllib.parse import urljoin, urlsplit
                destination = urljoin(str(response.request.url), location)
                if urlsplit(destination).scheme != "https":
                    raise PrerequisiteError("HF metadata redirect must retain HTTPS")
                self._head_redirects.add(destination)
            elif not response.is_redirect:
                # These files are optional for the pinned original GPT2Tokenizer.
                # Preserve the genuine SDK's EntryNotFound conversion and its
                # caller's missing-entry policy; an event-hook HTTPStatusError
                # bypasses both. Required files and other failures stay strict.
                from .acl_basic import MODEL_ID
                optional_paths = {
                    "/" + MODEL_ID + "/resolve/" + revision + "/" + name
                    for revision in ("main", MODEL_REVISION)
                    for name in ("added_tokens.json", "tokenizer.json", "chat_template.jinja")
                }
                optional_missing = (
                    response.status_code == 404
                    and response.request.url.scheme == "https"
                    and response.request.url.host == "huggingface.co"
                    and response.request.url.path in optional_paths
                    and commit == MODEL_REVISION
                    and response.headers.get("X-Error-Code") == "EntryNotFound"
                )
                if not optional_missing:
                    response.raise_for_status()
            self.responses.append({"path":response.request.url.path,"method":"HEAD",
                                   "status":response.status_code,"bytes":0})
            return
        # Optional tokenizer-directory discovery owns its real SDK 404 handling.
        # Do not turn its HTTPStatusError into an early event-hook exception,
        # synthesize an empty listing, or allow artifact-body GET requests.
        from .acl_basic import MODEL_ID
        optional_tree = "/api/models/" + MODEL_ID + "/tree/" + MODEL_REVISION + "/additional_chat_templates"
        if response.status_code == 404 and response.request.url.path == optional_tree:
            body = response.read()
            if len(body) > 4 * 1024 * 1024:
                raise PrerequisiteError("HF metadata response exceeds the reviewed bound")
            self.responses.append({"path":optional_tree,"status":404,"bytes":len(body),
                                   "sha256":hashlib.sha256(body).hexdigest()})
            return  # The original SDK raises its real RemoteEntryNotFoundError.
        response.raise_for_status()
        body = response.read()
        if len(body) > 4 * 1024 * 1024:
            raise PrerequisiteError("HF metadata response exceeds the reviewed bound")
        payload = json.loads(body)
        if "/revision/" in response.request.url.path:
            if not isinstance(payload, dict) or payload.get("sha") != MODEL_REVISION:
                raise PrerequisiteError("HF metadata resolved a different frozen model revision")
        elif not isinstance(payload, list):
            raise PrerequisiteError("HF tree metadata shape changed")
        self.responses.append({"path":response.request.url.path,"bytes":len(body),
                               "sha256":hashlib.sha256(body).hexdigest()})


@contextmanager
def metadata_requests(*, original_serialize=False):
    if not selected():
        yield None
        return
    from .runtime import PrerequisiteError
    if not original_serialize:
        raise PrerequisiteError("Metadata-only policy is restricted to original serialize")
    verify_sdk()
    from huggingface_hub import constants
    from huggingface_hub.utils import get_session
    if constants.HF_HUB_OFFLINE:
        raise PrerequisiteError("Metadata-only SDK policy was imported offline")
    client = get_session()
    policy = MetadataPolicy()
    # Public client hooks preserve existing owner-provided factory/transport.
    request_hook, response_hook = policy.request, policy.response
    client.event_hooks["request"].insert(0, request_hook)
    client.event_hooks["response"].insert(0, response_hook)
    try:
        yield policy
    finally:
        for kind, hook in (("request", request_hook), ("response", response_hook)):
            hooks = client.event_hooks[kind]
            if not any(value is hook for value in hooks):
                raise PrerequisiteError("Metadata-only public hook was removed externally")
            hooks[:] = [value for value in hooks if value is not hook]

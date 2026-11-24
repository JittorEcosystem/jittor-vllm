"""Explicit client configuration for the pinned official LangChain RAG example.

This module does not activate Jittor, patch LangChain, or reinterpret token IDs.
Both Native and Jittor servers can use the same client entry point.
"""

import argparse
from functools import partial
import hashlib
import inspect
from pathlib import Path
import sys
from types import ModuleType


OFFICIAL_SHA256 = "f1815bd791731cee06e1d89b93a086ec00278961559c312c48ac23bd560f36bb"
OFFICIAL_FILENAME = "retrieval_augmented_generation_with_langchain.py"


def run_langchain(script, argv, *, embedding_input_mode="original"):
    """Call the unchanged official main with explicit embedding configuration.

    ``text`` disables only the client-side context-length tokenizer, using
    LangChain's public constructor option. The endpoint's model tokenizer then
    receives the original text. ``original`` retains the official defaults.
    This is a command-line entry point; it temporarily owns ``sys.argv``.
    """
    if embedding_input_mode not in ("original", "text"):
        raise ValueError("embedding_input_mode must be original or text")
    script = Path(script)
    source = script.read_bytes()
    if (script.name != OFFICIAL_FILENAME
            or hashlib.sha256(source).hexdigest() != OFFICIAL_SHA256):
        raise RuntimeError("unsupported official LangChain RAG source")
    module = ModuleType("_jittor_vllm_official_langchain_rag")
    module.__file__ = str(script)
    # Not __main__: importing the original only defines its original functions.
    exec(compile(source, str(script), "exec"), module.__dict__)
    original_embeddings = module.OpenAIEmbeddings
    original_argv = sys.argv
    if embedding_input_mode == "text":
        fields = getattr(original_embeddings, "model_fields", {})
        parameters = inspect.signature(original_embeddings).parameters
        if ("check_embedding_ctx_length" not in fields
                and "check_embedding_ctx_length" not in parameters):
            raise RuntimeError("LangChain lacks public check_embedding_ctx_length configuration")
        # A local name in this newly loaded example, not the dependency's class.
        # Explicit constructor keywords, if added upstream, take precedence;
        # that upstream change also requires a new reviewed source hash.
        module.OpenAIEmbeddings = partial(
            original_embeddings, check_embedding_ctx_length=False)
    try:
        sys.argv = [str(script), *argv]
        return module.main()
    finally:
        module.OpenAIEmbeddings = original_embeddings
        sys.argv = original_argv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-script", required=True, type=Path)
    parser.add_argument("--embedding-input-mode", choices=("original", "text"),
                        default="original")
    parser.add_argument("official_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    forwarded = args.official_args
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    return run_langchain(args.official_script, forwarded,
                         embedding_input_mode=args.embedding_input_mode)


if __name__ == "__main__":
    main()

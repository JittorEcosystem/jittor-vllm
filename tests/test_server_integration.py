"""Real HTTP scenarios against an explicitly supplied running vLLM server.

The selected model must include a tokenizer and chat template. These checks do
not start/reload a model, establish a numerical oracle, or independently attest
the server's backend; the serving CLI's worker handshake supplies that evidence.
Select this file with --adapter-suite runtime. Missing URL/model is a failure.
"""
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def server():
    base = os.environ.get("JITTOR_VLLM_TEST_BASE_URL", "").rstrip("/")
    model = os.environ.get("JITTOR_VLLM_TEST_SERVED_MODEL") or os.environ.get("SERVED_MODEL")
    assert base, "Set JITTOR_VLLM_TEST_BASE_URL to the explicitly started test server"
    assert model, "Set SERVED_MODEL (or JITTOR_VLLM_TEST_SERVED_MODEL) to its served model name"
    parsed = urlsplit(base)
    assert parsed.scheme in ("http", "https") and parsed.hostname and not parsed.query and not parsed.fragment
    root = base[:-3] if base.endswith("/v1") else base
    timeout = float(os.environ.get("JITTOR_VLLM_TEST_HTTP_TIMEOUT", "60"))
    assert timeout > 0, "HTTP timeout must be positive"
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    return {"root": root, "model": model, "headers": headers, "timeout": timeout}


def _open(server, path, payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf8")
    request = Request(server["root"] + path, data=body, headers=server["headers"])
    return urlopen(request, timeout=server["timeout"])


def _json(server, path, payload=None):
    with _open(server, path, payload) as response:
        assert response.status == 200
        return json.load(response)


def test_health_and_explicit_served_model(server):
    with _open(server, "/health") as response:
        assert response.status == 200
    models = _json(server, "/v1/models")
    assert server["model"] in {model["id"] for model in models["data"]}


def test_two_greedy_completion_requests_to_the_same_server(server):
    for prompt in ("Hello", "Hi"):
        reply = _json(server, "/v1/completions", {
            "model": server["model"], "prompt": prompt,
            "max_tokens": 3, "temperature": 0, "ignore_eos": True})
        assert reply["model"] == server["model"]
        assert len(reply["choices"]) == 1
        assert isinstance(reply["choices"][0]["text"], str) and reply["choices"][0]["text"]
        assert reply["usage"]["completion_tokens"] == 3


def test_chinese_chat_completion(server):
    reply = _json(server, "/v1/chat/completions", {
        "model": server["model"], "messages": [{"role": "user", "content": "你好"}],
        "max_tokens": 3, "temperature": 0, "ignore_eos": True})
    message = reply["choices"][0]["message"]
    assert message["role"] == "assistant" and isinstance(message["content"], str) and message["content"]
    assert reply["usage"]["completion_tokens"] == 3


def test_chat_sse_contains_content_and_done(server):
    payload = {"model": server["model"], "messages": [{"role": "user", "content": "你好"}],
               "max_tokens": 3, "temperature": 0, "ignore_eos": True, "stream": True}
    content, done, finished = [], False, False
    with _open(server, "/v1/chat/completions", payload) as response:
        assert response.status == 200
        assert "text/event-stream" in response.headers.get("Content-Type", "")
        for raw in response:
            line = raw.decode("utf8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            assert "error" not in chunk, chunk
            for choice in chunk.get("choices", []):
                value = choice.get("delta", {}).get("content")
                if value:
                    content.append(value)
                finished = finished or choice.get("finish_reason") is not None
    assert done and finished and "".join(content)


def test_batch_of_two_prompts(server):
    reply = _json(server, "/v1/completions", {
        "model": server["model"], "prompt": ["Hello", "Hi"],
        "max_tokens": 2, "temperature": 0, "ignore_eos": True})
    assert sorted(choice["index"] for choice in reply["choices"]) == [0, 1]
    assert all(isinstance(choice["text"], str) and choice["text"] for choice in reply["choices"])
    assert reply["usage"]["completion_tokens"] == 4


def test_unknown_model_is_not_silently_substituted(server):
    with pytest.raises(HTTPError) as caught:
        _json(server, "/v1/completions", {"model": "missing-model-for-integration-test",
                                          "prompt": "Hello", "max_tokens": 1})
    try:
        assert caught.value.code == 404
    finally:
        caught.value.close()


def test_completion_logprobs_are_present_and_finite(server):
    import math
    reply = _json(server, "/v1/completions", {
        "model": server["model"], "prompt": "Hello", "max_tokens": 3,
        "temperature": 0, "ignore_eos": True, "logprobs": 2})
    probabilities = reply["choices"][0]["logprobs"]
    assert len(probabilities["token_logprobs"]) == 3
    assert all(type(value) in (int, float) and math.isfinite(value)
               for value in probabilities["token_logprobs"])
    assert len(probabilities["top_logprobs"]) == 3
    assert all(isinstance(row, dict) and len(row) >= 2
               and all(type(value) in (int, float) and math.isfinite(value) for value in row.values())
               for row in probabilities["top_logprobs"])

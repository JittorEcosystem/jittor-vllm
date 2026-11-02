"""HTTP benchmark protocol/arithmetic contracts; no server or GPU is started."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest


spec = importlib.util.spec_from_file_location(
    "benchmark_http", Path(__file__).resolve().parents[1] / "tools/benchmark_http.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def events(*chunks):
    for chunk in chunks:
        value = chunk if isinstance(chunk, str) else json.dumps(chunk)
        yield ("data: " + value + "\r\n").encode()
        yield b"\r\n"


def clock_at(*values):
    values = iter(values)
    return lambda: next(values)


def test_ttft_ignores_role_empty_and_usage_chunks_and_uses_server_tokens():
    stream = events(
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"text": ""}]},
        {"choices": [{"text": "Paris is"}]},
        {"choices": [{"delta": {"content": " beautiful"}}]},
        {"choices": [], "usage": {"completion_tokens": 7}},
        "[DONE]",
    )
    result = benchmark.parse_stream(stream, 100., clock_at(101., 102., 103., 104., 106., 108.))
    assert result == {"ttft_seconds": 3., "total_latency_seconds": 8.,
                      "completion_tokens": 7, "output_characters": len("Paris is beautiful")}


def test_sse_comments_multiline_data_and_final_line_without_blank_separator():
    lines = [b": keepalive\n", b"event: completion\n", b'data: {"choices": [],\n',
             b'data: "usage": {"completion_tokens": 0}}\n', b"\n", b"data: [DONE]\n"]
    result = benchmark.parse_stream(lines, 0., clock_at(1., 2.))
    assert result["completion_tokens"] == 0
    assert result["ttft_seconds"] is None
    assert result["total_latency_seconds"] == 2.


@pytest.mark.parametrize("chunks,code", [
    ([{"choices": [{"text": "hello"}]}, {"usage": {"completion_tokens": 1}}], "missing_done"),
    ([{"choices": [{"text": "hello"}]}, "[DONE]"], "missing_completion_usage"),
    ([{"usage": {"completion_tokens": -1}}, "[DONE]"], "invalid_completion_usage"),
    ([{"usage": {"completion_tokens": True}}, "[DONE]"], "invalid_completion_usage"),
    ([{"usage": {"completion_tokens": 1}}, {"usage": {"completion_tokens": 2}}, "[DONE]"],
     "conflicting_completion_usage"),
    ([{"error": {"message": "not logged"}}, "[DONE]"], "server_stream_error"),
    (["{broken JSON", "[DONE]"], "invalid_sse_json"),
])
def test_incomplete_or_invalid_streams_fail(chunks, code):
    with pytest.raises(benchmark.StreamProtocolError) as error:
        benchmark.parse_stream(events(*chunks), 0., clock_at(1., 2., 3., 4.))
    assert error.value.code == code


def test_missing_done_retains_partial_observations():
    with pytest.raises(benchmark.StreamProtocolError) as error:
        benchmark.parse_stream(events({"choices": [{"text": "hi"}],
                                       "usage": {"completion_tokens": 2}}), 10., clock_at(12.))
    assert error.value.observed == {"ttft_seconds": 2., "completion_tokens": 2, "output_characters": 2}


def row(index, phase="measured", tokens=10, ttft=1., latency=4.):
    return {"index": index, "phase": phase, "status": "ok", "completion_tokens": tokens,
            "ttft_seconds": ttft, "total_latency_seconds": latency, "output_characters": 12}


def test_aggregate_uses_measured_wall_time_not_sum_of_request_latencies():
    result = benchmark.aggregate([row(0, tokens=10, ttft=1., latency=4.),
                                  row(1, tokens=20, ttft=3., latency=7.)], 10.)
    assert result["total_output_tokens"] == 30
    assert result["output_tokens_per_second"] == 3.
    assert result["ttft_seconds"]["p50"] == 2.
    assert result["ttft_seconds"]["p95"] == pytest.approx(2.9)
    assert result["total_latency_seconds"]["p50"] == 5.5
    assert result["total_latency_seconds"]["p95"] == pytest.approx(6.85)


def test_no_visible_text_has_explicit_undefined_ttft_denominator():
    result = benchmark.aggregate([row(0, tokens=0, ttft=None)], 2.)
    assert result["ttft_seconds"] == {"p50": None, "p95": None,
                                      "observed_requests": 0, "undefined_requests": 1}
    assert result["output_tokens_per_second"] == 0.


def args(**changes):
    values = dict(base_url="http://127.0.0.1:8000", model="local-model", prompt="hello",
                  warmup=2, requests=3, concurrency=2, max_tokens=32, timeout=30.)
    values.update(changes)
    return SimpleNamespace(**values)


def test_warmup_excluded_and_all_concurrent_requests_counted():
    def request(**kw):
        if kw["phase"] == "warmup":
            return row(kw["index"], "warmup", tokens=10000, ttft=50., latency=90.)
        return row(kw["index"], tokens=10 + kw["index"], ttft=1. + kw["index"])

    report = benchmark.run_benchmark(args(), request, clock_at(100., 110.))
    assert report["status"] == "ok"
    assert len(report["warmup"]) == 2
    assert [item["index"] for item in report["requests"]] == [0, 1, 2]
    assert report["summary"]["total_output_tokens"] == 33
    assert report["summary"]["output_tokens_per_second"] == 3.3
    assert report["summary"]["ttft_seconds"]["p50"] == 2.


def test_failed_request_retained_and_headline_metrics_invalidated(monkeypatch):
    secret = "test-auth-secret-never-persist"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    def request(**kw):
        assert kw["api_key"] == secret
        if kw["index"] == 1:
            raise RuntimeError(secret)
        return row(kw["index"])

    report = benchmark.run_benchmark(args(warmup=0), request, clock_at(1., 3.))
    assert report["status"] == "failed_requests"
    assert len(report["requests"]) == 3
    assert report["requests"][1]["error"]["type"] == "RuntimeError"
    assert report["summary"]["failed_requests"] == 1
    assert report["summary"]["successful_requests"] == 2
    for metric in ("total_output_tokens", "output_tokens_per_second", "ttft_seconds", "total_latency_seconds"):
        assert report["summary"][metric] is None
    assert secret not in json.dumps(report)


def test_warmup_failure_aborts_measured_phase():
    called = []

    def request(**kw):
        called.append(kw["phase"])
        return dict(row(kw["index"], kw["phase"]), status="failed")

    report = benchmark.run_benchmark(args(), request, clock=lambda: pytest.fail("measurement never started"))
    assert called == ["warmup"]
    assert report["status"] == "failed_warmup"
    assert report["requests"] == []
    assert report["summary"]["metrics_valid"] is False


def test_request_uses_authorization_header_and_include_usage_without_logging_secret(monkeypatch):
    secret = "header-only-secret"

    class Response(io.BytesIO):
        headers = {"Content-Type": "text/event-stream; charset=utf-8"}

    def open_request(request, timeout):
        assert request.get_header("Authorization") == "Bearer " + secret
        payload = json.loads(request.data)
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["stream"] is True and payload["n"] == 1
        return Response(b"".join(events({"choices": [{"text": "ok"}]},
                                        {"usage": {"completion_tokens": 1}}, "[DONE]")))

    monkeypatch.setattr(benchmark, "urlopen", open_request)
    result = benchmark.perform_request(0, "measured", "http://localhost/v1/completions",
                                       "model", "prompt", 8, secret)
    assert result["status"] == "ok"
    assert result["completion_tokens"] == 1
    assert secret not in json.dumps(result)


def test_http_error_records_status_without_echoing_error_body(monkeypatch):
    def open_request(request, timeout):
        raise HTTPError(request.full_url, 401, "secret-credential", {}, io.BytesIO(b"secret-credential"))

    monkeypatch.setattr(benchmark, "urlopen", open_request)
    result = benchmark.perform_request(0, "measured", "http://localhost/v1/completions",
                                       "model", "prompt", 8, "secret-credential")
    assert result["status"] == "failed"
    assert result["error"]["http_status"] == 401
    assert "secret-credential" not in json.dumps(result)


def test_cli_persists_failure_and_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "perform_request", lambda **kw: {
        "index": kw["index"], "phase": kw["phase"], "status": "failed",
        "error": {"type": "StreamProtocolError", "code": "missing_done"}})
    output = tmp_path / "failure.json"
    code = benchmark.main(["--model", "m", "--prompt", "hello", "--warmup", "0",
                           "--requests", "2", "--output", str(output)])
    report = json.loads(output.read_text())
    assert code == 1
    assert len(report["requests"]) == 2
    assert report["summary"]["failed_requests"] == 2


def test_endpoint_accepts_root_and_v1_and_rejects_url_credentials():
    assert benchmark.completion_endpoint("http://localhost:8000") == "http://localhost:8000/v1/completions"
    assert benchmark.completion_endpoint("http://localhost:8000/v1/") == "http://localhost:8000/v1/completions"
    with pytest.raises(ValueError):
        benchmark.completion_endpoint("http://user:secret@localhost:8000")


@pytest.mark.parametrize('name', ['short-answer', 'summarization', 'concurrent'])
def test_named_scenario_has_bounded_workload_and_keeps_overrides(name):
    args = SimpleNamespace(scenario=name, prompt=None, requests=None,
                           concurrency=2, max_tokens=None)
    benchmark.apply_scenario(args)
    assert args.prompt and args.requests > 0 and args.max_tokens > 0
    assert args.concurrency == 2

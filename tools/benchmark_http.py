#!/usr/bin/env python3
"""Measure one OpenAI-compatible streaming-completion scenario; no speed gate."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


class StreamProtocolError(ValueError):
    def __init__(self, code, observed=None):
        super().__init__(code)
        self.code = code
        self.observed = dict(observed or {})


def completion_endpoint(base_url):
    url = urlsplit(base_url)
    if (url.scheme not in ("http", "https") or not url.hostname
            or url.username is not None or url.password is not None
            or url.query or url.fragment):
        raise ValueError("base URL must be HTTP(S), without credentials, query, or fragment")
    _ = url.port  # Validate the port before sending any requests.
    path = url.path.rstrip("/")
    path += "/completions" if path.endswith("/v1") else "/v1/completions"
    return urlunsplit((url.scheme, url.netloc, path, "", ""))


def _sse_events(lines, clock):
    data = []
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data), clock()
                data = []
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if field == "data":
            data.append(value[1:] if separator and value.startswith(" ") else value)
    if data:
        yield "\n".join(data), clock()


def parse_stream(lines, started_at, clock=time.perf_counter):
    """Use server usage for token counts and the first nonempty text for TTFT."""
    observed = {"ttft_seconds": None, "completion_tokens": None, "output_characters": 0}
    done = False
    for payload, received_at in _sse_events(lines, clock):
        if payload.strip() == "[DONE]":
            done = True
            elapsed = received_at - started_at
            break
        try:
            chunk = json.loads(payload)
        except (ValueError, TypeError) as error:
            raise StreamProtocolError("invalid_sse_json", observed) from error
        if not isinstance(chunk, dict):
            raise StreamProtocolError("invalid_sse_object", observed)
        if chunk.get("error") is not None:
            # Error bodies may echo credentials/prompts: record a fixed code.
            raise StreamProtocolError("server_stream_error", observed)
        choices = chunk.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise StreamProtocolError("expected_one_completion", observed)
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                raise StreamProtocolError("invalid_completion_choice", observed)
            text = choice.get("text")
            if text is None:
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise StreamProtocolError("invalid_completion_delta", observed)
                text = delta.get("content")
            if text is not None and not isinstance(text, str):
                raise StreamProtocolError("invalid_completion_text", observed)
            if text:
                if observed["ttft_seconds"] is None:
                    observed["ttft_seconds"] = received_at - started_at
                observed["output_characters"] += len(text)
        usage = chunk.get("usage")
        if usage is not None:
            tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if type(tokens) is not int or tokens < 0:
                raise StreamProtocolError("invalid_completion_usage", observed)
            previous = observed["completion_tokens"]
            if previous is not None and previous != tokens:
                raise StreamProtocolError("conflicting_completion_usage", observed)
            observed["completion_tokens"] = tokens
    if not done:
        raise StreamProtocolError("missing_done", observed)
    if observed["completion_tokens"] is None:
        raise StreamProtocolError("missing_completion_usage", observed)
    return dict(observed, total_latency_seconds=elapsed)


def perform_request(index, phase, endpoint, model, prompt, max_tokens,
                    api_key=None, timeout=120.0):
    started = time.perf_counter()
    record = {"index": index, "phase": phase}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": 0, "n": 1, "stream": True,
               "stream_options": {"include_usage": True}}
    request = Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                      headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "text/event-stream":
                raise StreamProtocolError("expected_event_stream")
            measured = parse_stream(response, started)
        record.update(measured, status="ok")
    except (StreamProtocolError, HTTPError, URLError, OSError, UnicodeError) as error:
        observed = error.observed if isinstance(error, StreamProtocolError) else {}
        record.update(status="failed", ttft_seconds=observed.get("ttft_seconds"),
                      total_latency_seconds=time.perf_counter() - started,
                      completion_tokens=None,
                      observed_completion_tokens=observed.get("completion_tokens"),
                      output_characters=observed.get("output_characters", 0),
                      error={"type": type(error).__name__,
                             "code": error.code if isinstance(error, StreamProtocolError) else "http_request_failed"})
        if isinstance(error, HTTPError):
            record["error"]["http_status"] = error.code
        # Do not include exception strings, response bodies, or request headers.
    return record


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def aggregate(records, wall_seconds):
    failed = sum(row["status"] != "ok" for row in records)
    result = {"requests": len(records), "successful_requests": len(records) - failed,
              "failed_requests": failed, "measurement_wall_seconds": wall_seconds,
              "metrics_valid": bool(records) and not failed,
              "total_output_tokens": None, "output_tokens_per_second": None,
              "ttft_seconds": None, "total_latency_seconds": None}
    if not result["metrics_valid"]:
        # Never hide failures behind attractive success-only percentiles/rates.
        return result
    if not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise ValueError("measurement wall time must be finite and positive")
    tokens = [row["completion_tokens"] for row in records]
    if any(type(value) is not int or value < 0 for value in tokens):
        raise ValueError("successful requests must have server completion token counts")
    result["total_output_tokens"] = sum(tokens)
    result["output_tokens_per_second"] = sum(tokens) / wall_seconds
    for field in ("ttft_seconds", "total_latency_seconds"):
        values = [row[field] for row in records if row[field] is not None]
        result[field] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95),
                         "observed_requests": len(values), "undefined_requests": len(records) - len(values)}
    return result


def run_benchmark(args, request_fn=None, clock=time.perf_counter):
    request_fn = perform_request if request_fn is None else request_fn
    endpoint = completion_endpoint(args.base_url)
    api_key = os.environ.get("OPENAI_API_KEY")

    def request(index, phase):
        try:
            return request_fn(index=index, phase=phase, endpoint=endpoint,
                              model=args.model, prompt=args.prompt, max_tokens=args.max_tokens,
                              api_key=api_key, timeout=args.timeout)
        except Exception as error:
            # A failed worker is still a failed measurement; retain it rather
            # than losing the entire report or dropping it from the denominator.
            return {"index": index, "phase": phase, "status": "failed",
                    "completion_tokens": None, "ttft_seconds": None,
                    "total_latency_seconds": None,
                    "error": {"type": type(error).__name__, "code": "unexpected_client_exception"}}

    report = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Single server and prompt scenario; measurement only, not a performance acceptance gate.",
              "methodology": {"ttft": "request start to first nonempty generated text event",
                              "request_latency": "request start through the DONE event",
                              "token_count": "server usage.completion_tokens; never SSE chunk count",
                              "throughput": "all measured output tokens / measured batch wall time, including client overhead",
                              "percentiles": "linear interpolation at (sample_count - 1) * quantile",
                              "warmup": "recorded separately and excluded from all measured metrics",
                              "failure_policy": "any measured failure invalidates all headline metrics"},
              "configuration": {"endpoint": endpoint, "model": args.model,
                                "scenario": getattr(args, "scenario", None),
                                "prompt_characters": len(args.prompt),
                                "prompt_sha256": hashlib.sha256(args.prompt.encode("utf-8")).hexdigest(),
                                "warmup": args.warmup, "requests": args.requests,
                                "concurrency": args.concurrency, "max_tokens": args.max_tokens,
                                "timeout_seconds": args.timeout, "temperature": 0},
              "warmup": [], "requests": []}
    for index in range(args.warmup):
        row = request(index, "warmup")
        report["warmup"].append(row)
        if row["status"] != "ok":
            report.update(status="failed_warmup", summary=aggregate([], 0.0))
            return report
    started = clock()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(request, index, "measured") for index in range(args.requests)]
        for future in as_completed(futures):
            report["requests"].append(future.result())
    elapsed = clock() - started
    report["requests"].sort(key=lambda row: row["index"])
    summary = aggregate(report["requests"], elapsed)
    report.update(status="ok" if summary["metrics_valid"] else "failed_requests", summary=summary)
    return report


SCENARIOS = {
    'short-answer': dict(prompt='Explain what a CPU does in three sentences.',
                         requests=10, concurrency=1, max_tokens=64),
    'summarization': dict(prompt='Summarize the following notes in five bullet points:\n' +
                         ('The service receives requests, batches inputs, computes model outputs, '
                          'streams responses, and releases request resources. Metrics track latency, '
                          'throughput and failures. Cache reuse can reduce repeated work.\n' * 32),
                         requests=10, concurrency=1, max_tokens=256),
    'concurrent': dict(prompt='Explain what a CPU does in three sentences.',
                       requests=32, concurrency=8, max_tokens=128),
}


def apply_scenario(args):
    defaults = SCENARIOS[args.scenario] if args.scenario else dict(
        prompt=None, requests=10, concurrency=1, max_tokens=64)
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--prompt")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path, required=True)
    args = apply_scenario(parser.parse_args(argv))
    if args.prompt is None:
        parser.error("provide --scenario or --prompt")
    if (args.warmup < 0 or min(args.requests, args.concurrency, args.max_tokens) <= 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("warmup must be nonnegative; requests/concurrency/max-tokens/timeout must be positive")
    if args.output.exists():
        parser.error("output already exists; use a new report path")
    try:
        completion_endpoint(args.base_url)
    except ValueError as error:
        parser.error(str(error))
    report = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "summary": report["summary"]}, allow_nan=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

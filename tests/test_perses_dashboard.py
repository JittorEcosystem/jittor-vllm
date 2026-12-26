"""Envelope contracts; live YAML parsing/import are separate device-free tests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from jittor_vllm import perses_dashboard as dashboard

SOURCES = (Path(__file__).resolve().parents[1] / "upstream/vllm/examples/"
           "observability/dashboards/perses")


@pytest.fixture
def parsed(monkeypatch):
    value = {"kind": "PersesDashboard", "metadata": {
        "name": "example", "project": "", "createdAt": "0001-01-01T00:00:00Z",
        "unknown": [1, "keep"]}, "spec": {"variables": [{"defaultValue": ["all"]}],
        "panels": {"first": {"queries": ["original query"]}},
        "unknown": {"ordered": [3, 1, 2]}}}
    monkeypatch.setattr(dashboard, "_load_yaml", lambda _: value)
    return value


@pytest.mark.parametrize("name", dashboard.OFFICIAL_SHA256)
def test_original_mode_retains_content_and_source(parsed, name):
    path = SOURCES / name
    before = path.read_bytes()
    assert hashlib.sha256(before).hexdigest() == dashboard.OFFICIAL_SHA256[name]
    assert dashboard.prepare_dashboard(path) == parsed
    assert path.read_bytes() == before


@pytest.mark.parametrize("name", dashboard.OFFICIAL_SHA256)
def test_native_changes_only_two_envelope_fields(parsed, name):
    before = deepcopy(parsed)
    path = SOURCES / name
    source = path.read_bytes()
    result = dashboard.prepare_dashboard(path, envelope="native", project="acceptance")
    assert result["kind"] == "Dashboard"
    assert result["metadata"]["project"] == "acceptance"
    assert result["spec"] == before["spec"]
    result["kind"] = before["kind"]
    result["metadata"]["project"] = before["metadata"]["project"]
    assert result == before
    assert parsed == before
    result["spec"]["unknown"]["ordered"].append(4)
    assert parsed == before
    assert path.read_bytes() == source


@pytest.mark.parametrize("project", [None, "", "a/b", "..", "has space", 123])
def test_project_must_be_explicit_and_safe(parsed, project):
    with pytest.raises(ValueError):
        dashboard.prepare_dashboard(SOURCES / "query_statistics.yaml",
                                    envelope="native", project=project)


def test_original_mode_cannot_silently_set_project(parsed):
    with pytest.raises(ValueError):
        dashboard.prepare_dashboard(SOURCES / "query_statistics.yaml", project="p")


@pytest.mark.parametrize("changed", [False, True])
def test_unknown_or_modified_source_rejected_before_parser(monkeypatch, tmp_path, changed):
    path = tmp_path / ("query_statistics.yaml" if changed else "unknown.yaml")
    path.write_text("kind: PersesDashboard\n")
    def forbidden(_):
        raise AssertionError("parser must not run")
    monkeypatch.setattr(dashboard, "_load_yaml", forbidden)
    with pytest.raises(RuntimeError, match="unsupported official"):
        dashboard.prepare_dashboard(path, envelope="native", project="p")


def test_unknown_envelope_rejected_before_read(tmp_path):
    with pytest.raises(ValueError):
        dashboard.prepare_dashboard(tmp_path / "missing", envelope="guess")


def test_cli_serializes_before_stdout(parsed, capsys):
    dashboard.main(["--official-yaml", str(SOURCES / "query_statistics.yaml"),
                    "--deployment-envelope", "native", "--project", "p"])
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["spec"] == parsed["spec"]
    assert emitted["metadata"]["project"] == "p"
    parsed["spec"]["nonfinite"] = float("nan")
    with pytest.raises(ValueError):
        dashboard.main(["--official-yaml", str(SOURCES / "query_statistics.yaml")])
    assert capsys.readouterr().out == ""

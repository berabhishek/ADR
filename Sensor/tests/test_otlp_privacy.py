"""Exercise policy parsing, projection, and the Sensor's OTLP/HTTP boundary."""

import gzip
import json
from collections import deque
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest, ExportLogsServiceResponse
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, use_span

from adr_sensor.cli import main
from adr_sensor.exporters.config import OpenTelemetryConfigError, load_opentelemetry_config
from adr_sensor.exporters.delivery_checkpoint import DeliveryCheckpoint
from adr_sensor.exporters.opentelemetry import OpenTelemetryExportError, OpenTelemetryLogExporter
from adr_sensor.exporters.privacy import FieldProjector, FieldRules, parse_privacy_policy
from adr_sensor.schemas.system_config_schema import (
    DockerInfo,
    HomebrewInfo,
    MCPConfig,
    MCPConfigs,
    NpmInfo,
    OpenCursorWorkspaces,
    PackageManagers,
    PipInfo,
    PythonEnvironments,
    SystemConfiguration,
    SystemInfo,
)
from tests.test_delivery_checkpoint import _prepare_cli
from tests.test_opentelemetry_exporter import _event


def test_nested_allow_and_exclude_are_literal_and_do_not_modify_input():
    payload = {
        "tool.name": "literal",
        "tool": {"name": "different"},
        "turns": [[{"tool": {"name": "read", "args": {"token": "secret"}, "out": [1, None, 2]}}], "opaque", {}],
        "metadata": {"owner": "fake@example.org", "keep": b"ok"},
    }
    before = deepcopy(payload)
    policy = parse_privacy_policy(
        {
            "body": {
                "allow": [["tool.name"], ["turns", "tool"], ["metadata"]],
                "exclude": [["turns", "tool", "args", "token"], ["turns", "tool", "args"], ["metadata", "owner"]],
            }
        }
    )
    projected = FieldProjector(policy.body).project(payload)
    assert projected == {
        "tool.name": "literal",
        "turns": [[{"tool": {"name": "read", "out": [1, None, 2]}}]],
        "metadata": {"keep": b"ok"},
    }
    projected["turns"][0][0]["tool"]["out"].append(3)
    assert payload == before


def test_exclusion_only_and_shape_drift():
    policy = parse_privacy_policy({"body": {"exclude": [["turns", "value", "secret"], ["fields", "token"]]}})
    original = {
        "turns": [{"value": {"secret": "hidden", "ok": True}}, {"value": "opaque"}, {"value": None}],
        "fields": {},
        "new": ["future fields pass in exclusion-only mode"],
    }
    assert FieldProjector(policy.body).project(original) == {
        "turns": [{"value": {"ok": True}}, {}, {}],
        "fields": {},
        "new": ["future fields pass in exclusion-only mode"],
    }
    assert FieldProjector(FieldRules()).project(original) == {}


@pytest.mark.parametrize(
    "payload",
    [None, [], {"a": object()}, {"a": 1 << 63}, {"a": "\udcff"}, {42: "secret"}, {"": True}],
)
def test_refuses_invalid_retained_payload(payload):
    with pytest.raises(ValueError):
        FieldProjector(FieldRules(allow=None)).project(payload)


def test_refuses_recursive_payload():
    payload = {"a": []}
    payload["a"].append(payload)
    with pytest.raises(ValueError, match="nesting"):
        FieldProjector(FieldRules(allow=None)).project(payload)


@pytest.mark.parametrize(
    "policy",
    [
        None,
        True,
        {"unrecognized": {}},
        {"body": None},
        {"body": {}},
        {"body": {"exclude": []}},
        {"body": {"allow": [[], ["source"]]}},
        {"body": {"allow": "source"}},
        {"body": {"allow": [[""]]}},
        {"body": {"allow": [["records", 0]]}},
        {"body": {"allow": [["key"] * 33]}},
        {"body": {"allow": [["\udcff"]]}},
        {"body": {"allow": [["source"]], "private_canary": "private_canary"}},
    ],
)
def test_rejects_invalid_policy_without_echoing_values(tmp_path, policy):
    path = tmp_path / "otel.json"
    path.write_text(json.dumps({"endpoint": "http://localhost:4318/v1/logs", "privacy": policy}))
    with pytest.raises(OpenTelemetryConfigError, match="privacy") as failure:
        load_opentelemetry_config(path)
    assert "private_canary" not in str(failure.value)


def test_rejects_duplicate_policy_keys(tmp_path):
    path = tmp_path / "otel.json"
    path.write_text('{"endpoint":"http://localhost:4318/v1/logs","privacy":{"body":{"allow":[],"allow":[["source"]]}}}')
    with pytest.raises(OpenTelemetryConfigError, match="duplicate"):
        load_opentelemetry_config(path)


def test_rejects_excessively_nested_configuration(tmp_path):
    path = tmp_path / "otel.json"
    path.write_text('{"endpoint":"http://localhost:4318/v1/logs","privacy":' + "[" * 100000 + "0" + "]" * 100000 + "}")
    with pytest.raises(OpenTelemetryConfigError, match="nesting"):
        load_opentelemetry_config(path)


@pytest.fixture
def receiver():
    """Expose actual received protobuf bytes and script collector responses."""
    requests = []
    responses = deque()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            requests.append(raw)
            code, body = responses.popleft() if responses else (200, b"")
            self.send_response(code, "synthetic-private-reason")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/logs", requests, responses
        finally:
            server.shutdown()
            worker.join()


def _write_config(tmp_path, endpoint):
    example = Path(__file__).resolve().parents[1] / "examples/opentelemetry-privacy-config.json"
    config = json.loads(example.read_text())
    config.update(endpoint=endpoint, gen_ai_attributes=True)
    path = tmp_path / "otel.json"
    path.write_text(json.dumps(config))
    return path


def _system_config(event):
    return SystemConfiguration(
        timestamp=event.timestamp,
        hostname="private-system-host",
        username="private-system-user",
        system_info=SystemInfo("test", "Darwin", "test", "test", "arm64", "test", "3.12", "CPython"),
        mcp_configs=MCPConfigs(
            [MCPConfig("/private/config.json", 10, "test", {"token": "fake-MCP-credential"}, "json")]
        ),
        package_managers=PackageManagers(PipInfo(), NpmInfo(), HomebrewInfo()),
        docker=DockerInfo(),
        python_environments=PythonEnvironments(),
        open_cursor_workspaces=OpenCursorWorkspaces(),
    )


def test_wire_payload_retry_and_checkpoints(tmp_path, receiver, monkeypatch, caplog):
    endpoint, requests, responses = receiver
    path = _write_config(tmp_path, endpoint)
    config = load_opentelemetry_config(path)
    event = _event()
    # Include fake personal data, credentials and content on separate surfaces.
    event = replace(
        event,
        user_id="private@example.org",
        session_context={"internal": "private-project-note"},
    )
    before = deepcopy(event)
    configuration = _system_config(event)
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "host.name=private-env-host,extra=private-env-value")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_COMPRESSION", "gzip")
    monkeypatch.setattr("adr_sensor.exporters.opentelemetry.host_identity.hostname", lambda: "private-resource-host")
    caplog.set_level("WARNING")
    responses.append((503, b"synthetic-private-error-body"))
    responses.append(
        (
            200,
            ExportLogsServiceResponse(
                partial_success={"rejected_log_records": 1, "error_message": "synthetic-private-partial"}
            ).SerializeToString(),
        )
    )
    with patch("adr_sensor.cli.AgentObserver") as observer_cls:
        observer = observer_cls.return_value
        local = _prepare_cli(observer, event, tmp_path, monkeypatch)
        observer.ingest_all.return_value = ([event], [configuration])
        monkeypatch.setattr(
            "sys.argv", ["adr-sensor", "--save-sessions", "--output-dir", str(tmp_path), "--otel-config", str(path)]
        )
        context = SpanContext(trace_id=0x22, span_id=0x33, is_remote=True, trace_flags=TraceFlags(1))
        with use_span(NonRecordingSpan(context)):
            with pytest.raises(SystemExit) as failed:
                main()
            assert failed.value.code == 1
            assert local.exists()
            assert not DeliveryCheckpoint(tmp_path, config).path.exists()
            main()
            main()

    assert event == before
    assert DeliveryCheckpoint(tmp_path, config).pending_entries([event]) == []
    changed = replace(config, privacy=parse_privacy_policy({}))
    assert DeliveryCheckpoint(tmp_path, changed).pending_entries([event]) == [event]
    assert len(requests) == 4
    assert requests[0] == requests[1]
    for raw in requests:
        for canary in (
            b"session-1",
            b"test-host",
            b"developer",
            b"/workspace/private-project",
            b"full prompt",
            b"full response",
            b"SECRET_TOKEN",
            b"sensitive-result",
            b"private@example.org",
            b"private-project-note",
            b"private-system",
            b"fake-MCP-credential",
            b"/private/config.json",
            b"private-env",
            b"private-resource-host",
            event.uuid.encode(),
            configuration.uuid.encode(),
        ):
            assert canary not in raw
    for canary in ("synthetic-private-reason", "synthetic-private-error-body", "synthetic-private-partial"):
        assert canary not in caplog.text
    decoded = [ExportLogsServiceRequest.FromString(data).resource_logs[0] for data in requests]
    assert [{a.key for a in resource.resource.attributes} for resource in decoded] == [
        {"service.name", "service.version"}
    ] * 4
    assert all(resource.schema_url == "" for resource in decoded)
    scopes = [resource.scope_logs[0] for resource in decoded]
    assert all(
        scope.scope.name == "adr_sensor" and not scope.scope.attributes and not scope.schema_url for scope in scopes
    )
    names = [[record.event_name for record in scope.log_records] for scope in scopes]
    assert names == [["adr.agent.session", "adr.system.configuration", "adr.sensor.health"]] * 3 + [
        ["adr.system.configuration", "adr.sensor.health"]
    ]
    assert all(not log.trace_id and not log.span_id and not log.flags for scope in scopes for log in scope.log_records)
    session, system, health = scopes[0].log_records
    assert {attr.key for attr in session.attributes} == {"adr.event.type", "adr.schema.version"}
    history = next(kv for kv in session.body.kvlist_value.values if kv.key == "chat_history")
    tools = history.value.array_value.values[0].kvlist_value.values[0].value.array_value
    assert {kv.key: kv.value.string_value for kv in tools.values[0].kvlist_value.values} == {
        "tool_name": "shell",
        "status": "success",
    }
    assert [kv.key for kv in system.body.kvlist_value.values] == ["system_info"]
    assert {kv.key for kv in health.body.kvlist_value.values} == {"source", "status", "counts"}


def test_projection_failure_is_latched_and_submits_no_raw_record(tmp_path, receiver, caplog):
    endpoint, requests, _ = receiver
    config = load_opentelemetry_config(_write_config(tmp_path, endpoint))
    exporter = OpenTelemetryLogExporter(config, "test")
    event = replace(_event(), session_context={"raw": "synthetic-private"})
    with patch.object(FieldProjector, "project", side_effect=ValueError("synthetic-private")):
        with pytest.raises(OpenTelemetryExportError, match="privacy projection failed") as failed:
            exporter.export([event], [])
    assert failed.value.__suppress_context__
    with pytest.raises(OpenTelemetryExportError, match="privacy projection failed"):
        exporter.export([event], [])
    with pytest.raises(OpenTelemetryExportError, match="privacy projection failed"):
        exporter.shutdown()
    assert not requests
    assert "synthetic-private" not in caplog.text


def test_resource_failure_is_bounded(tmp_path, receiver):
    endpoint, requests, _ = receiver
    config = load_opentelemetry_config(_write_config(tmp_path, endpoint))
    with patch.object(FieldProjector, "project", side_effect=ValueError("synthetic-private")):
        with pytest.raises(OpenTelemetryExportError, match="privacy resource preparation failed") as failed:
            OpenTelemetryLogExporter(config, "test")
    assert failed.value.__suppress_context__
    assert not requests


def test_cli_preparation_failure_never_advances_checkpoint(tmp_path, receiver, monkeypatch, capsys):
    endpoint, requests, _ = receiver
    path = _write_config(tmp_path, endpoint)
    event = _event()
    with patch("adr_sensor.cli.AgentObserver") as observer_cls:
        _prepare_cli(observer_cls.return_value, event, tmp_path, monkeypatch)
        monkeypatch.setattr(
            "sys.argv", ["adr-sensor", "--save-sessions", "--output-dir", str(tmp_path), "--otel-config", str(path)]
        )
        with patch.object(OpenTelemetryLogExporter, "export", side_effect=ValueError("synthetic-private")):
            with pytest.raises(SystemExit) as failed:
                main()
    assert failed.value.code == 1
    assert not DeliveryCheckpoint(tmp_path, load_opentelemetry_config(path)).path.exists()
    assert not requests
    stderr = capsys.readouterr().err
    assert "privacy record preparation failed" in stderr
    assert "synthetic-private" not in stderr


@pytest.mark.parametrize("mode", ["unfiltered", "exclude", "empty"])
def test_wire_modes(tmp_path, receiver, mode):
    endpoint, requests, _ = receiver
    path = tmp_path / "otel.json"
    document = {"endpoint": endpoint, "gen_ai_attributes": True}
    if mode == "exclude":
        document["privacy"] = {
            "body": {"exclude": [["chat_history", "tools", "result"], ["session_id"]]},
            "attributes": {"exclude": [["adr.session.id"], ["gen_ai.conversation.id"]]},
            "resource": {"exclude": [["host.name"]]},
        }
    elif mode == "empty":
        document["privacy"] = {}
    path.write_text(json.dumps(document))
    exporter = OpenTelemetryLogExporter(load_opentelemetry_config(path), "test")
    exporter.export([_event()], [])
    exporter.shutdown()
    (raw,) = requests
    (resource,) = ExportLogsServiceRequest.FromString(raw).resource_logs
    (scope,) = resource.scope_logs
    (record,) = scope.log_records
    assert record.event_name == "adr.agent.session"

    if mode == "unfiltered":
        assert all(canary in raw for canary in (b"sensitive-result", b"session-1", b"full prompt", b"host.name"))
    elif mode == "exclude":
        assert b"full prompt" in raw
        assert all(canary not in raw for canary in (b"sensitive-result", b"session-1", b"host.name"))
    else:
        assert not record.body.kvlist_value.values
        assert not record.attributes
        assert not resource.resource.attributes


def test_exporter_exception_details_are_suppressed(tmp_path, receiver, caplog):
    endpoint, requests, _ = receiver
    config = load_opentelemetry_config(_write_config(tmp_path, endpoint))
    exporter = OpenTelemetryLogExporter(config, "test")
    with patch("requests.adapters.HTTPAdapter.send", side_effect=ValueError("synthetic-private")):
        exporter.export([_event()], [])
        with pytest.raises(OpenTelemetryExportError, match="did not accept one or more log batches"):
            exporter.shutdown()
    assert not requests
    assert "synthetic-private" not in caplog.text


@pytest.mark.parametrize(
    "key",
    ["OTEL_EXPERIMENTAL_RESOURCE_DETECTORS", "OTEL_RESOURCE_ATTRIBUTES"],
)
def test_privacy_rejects_unsafe_sdk_resource_settings_before_import(tmp_path, receiver, monkeypatch, key):
    endpoint, requests, _ = receiver
    config = load_opentelemetry_config(_write_config(tmp_path, endpoint))
    monkeypatch.setenv(key, "synthetic-private-canary")
    with patch("adr_sensor.exporters.opentelemetry._load_opentelemetry_components") as load_sdk:
        with pytest.raises(OpenTelemetryExportError, match="privacy") as failure:
            OpenTelemetryLogExporter(config, "test")
    load_sdk.assert_not_called()
    assert "synthetic-private-canary" not in str(failure.value)
    assert not requests


@pytest.mark.parametrize("method", ["force_flush", "shutdown"])
def test_provider_failures_suppress_underlying_exception(tmp_path, receiver, method):
    endpoint, requests, _ = receiver
    config = load_opentelemetry_config(_write_config(tmp_path, endpoint))
    exporter = OpenTelemetryLogExporter(config, "test")
    shutdown = exporter._provider.shutdown
    try:
        with patch.object(exporter._provider, method, side_effect=ValueError("synthetic-private")):
            with pytest.raises(OpenTelemetryExportError) as failure:
                exporter.shutdown()
    finally:
        if method == "shutdown":
            shutdown()
    assert failure.value.__suppress_context__
    assert failure.value.__cause__ is None
    assert "synthetic-private" not in str(failure.value)
    assert not requests

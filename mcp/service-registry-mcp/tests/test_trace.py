"""Trace contract checks with deterministic clocks and no network calls."""

import re
from datetime import datetime, timedelta, timezone

import pytest

import ga4gh_registry as reg
from helpers import ENVELOPE_FIELDS, call, fetch_fail, fetch_ok, http_status_error

REGISTRY = "https://registry.example.org/v1"
SERVICE = {
    "id": "example-service",
    "type": {"group": "org.ga4gh", "artifact": "trs", "version": "2.0.0"},
}
REGISTRY_INFO = {
    "id": "example-registry",
    "type": {"group": "org.ga4gh", "artifact": "service-registry", "version": "1.1.0"},
}
TOOL_CASES = [
    (reg.list_services, {}, "/services", [SERVICE], {"services": [SERVICE], "count": 1}),
    (reg.get_service, {"service_id": SERVICE["id"]}, "/services/example-service", SERVICE, SERVICE),
    (
        reg.list_service_types, {}, "/services/types", [SERVICE["type"]],
        {"types": [SERVICE["type"]], "count": 1},
    ),
    (reg.get_registry_info, {}, "/service-info", REGISTRY_INFO, REGISTRY_INFO),
]


@pytest.mark.parametrize("tool,kwargs,path,payload,expected_data", TOOL_CASES)
@pytest.mark.parametrize("failed", [False, True], ids=["success", "http-error"])
@pytest.mark.parametrize("wall_shift", [timedelta(seconds=10), timedelta(seconds=-10)],
                         ids=["clock-forward", "clock-backward"])
async def test_trace_uses_monotonic_elapsed_time(
    monkeypatch, tool, kwargs, path, payload, expected_data, failed, wall_shift
):
    start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    end = start + wall_shift
    response_time = end + timedelta(milliseconds=1)
    wall_times = iter([start, end, response_time])
    ticks = iter([1_000_000_000, 1_125_000_000])
    monkeypatch.setattr(reg, "_now", lambda: next(wall_times))
    monkeypatch.setattr(reg, "monotonic_ns", lambda: next(ticks), raising=False)

    endpoint = REGISTRY + path
    error = http_status_error(503, endpoint)

    async def fake_fetch(url):
        if url == endpoint:
            return fetch_fail(error) if failed else fetch_ok(payload)
        assert url == REGISTRY + "/service-info"
        return fetch_ok(REGISTRY_INFO)

    monkeypatch.setattr(reg, "_fetch", fake_fetch)
    envelope = await call(tool, registry_url=REGISTRY, **kwargs)

    assert set(envelope) == ENVELOPE_FIELDS
    trace = envelope["trace"]
    assert set(trace) == {"request_id", "timing"}
    assert re.fullmatch(r"req-[0-9a-f]{12}", trace["request_id"])
    expected_start = start.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    expected_end = end.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    assert trace["timing"] == {
        "start": expected_start, "end": expected_end, "duration_ms": 125,
    }
    assert type(trace["timing"]["duration_ms"]) is int
    assert envelope["source"] == {
        "endpoint": endpoint,
        "version": None if failed and path == "/service-info" else "1.1.0",
    }
    assert envelope["data"] == (None if failed else expected_data)
    assert envelope["policy"]["decision"] == "allow"
    assert envelope["policy"]["reason"]["code"] == ("HTTP_503" if failed else "POLICY_OK")
    assert envelope["benchmark"] is None
    if failed:
        assert envelope["errors"][0]["code"] == "HTTP_503"
        assert envelope["errors"][0]["retryable"] is True
    else:
        assert envelope["errors"] == []
    provenance = envelope["provenance"]
    assert provenance["query_provenance"]["registry_url"] == REGISTRY
    assert provenance["response_provenance"] == {
        "source_endpoint": endpoint, "retrieved_at": expected_end,
    }
    assert provenance["timestamp"] == response_time.isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


async def test_request_ids_are_unique_across_tools_and_outcomes(monkeypatch):
    request_ids = []
    for failed in (False, True):
        for tool, kwargs, path, payload, _ in TOOL_CASES:
            endpoint = REGISTRY + path

            async def fake_fetch(url):
                if url == endpoint:
                    if failed:
                        return fetch_fail(http_status_error(503, endpoint))
                    return fetch_ok(payload)
                assert url == REGISTRY + "/service-info"
                return fetch_ok(REGISTRY_INFO)

            monkeypatch.setattr(reg, "_fetch", fake_fetch)
            for _ in range(2):
                envelope = await call(tool, registry_url=REGISTRY, **kwargs)
                trace = envelope["trace"]
                assert re.fullmatch(r"req-[0-9a-f]{12}", trace["request_id"])
                assert trace["timing"]["duration_ms"] >= 0
                request_ids.append(trace["request_id"])

    assert len(request_ids) == len(set(request_ids)) == 16

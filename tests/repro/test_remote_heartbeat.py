"""A remote worker keeps its work while its lease can still be good."""

import time

import httpx
import pytest

from paper2bench.repro.models import Predictions
from paper2bench.repro.remote_client import _RemoteHTTPError, _temporary
from paper2bench.repro.runtime import ExecutionCancelled, ExecutionResult

from .test_remote_client import SECRET, Coordinator, assignment, client


class Unreliable(Coordinator):
    """Answer each heartbeat with the next listed failure, then normally."""

    def __init__(self, work, failures):
        super().__init__(work)
        self.failures = list(failures)
        self.heartbeats = 0

    def handle(self, request):
        if request.url.path == "/worker/heartbeat":
            self.heartbeats += 1
            if self.failures:
                failure = self.failures.pop(0)
                if isinstance(failure, int):
                    return httpx.Response(failure, text="sensitive-" + SECRET)
                raise failure("sensitive-" + SECRET, request=request)
        return super().handle(request)


def run_until(monkeypatch, done, limit=30.0):
    """Stand in for the container: work until ``done`` or until told to stop."""

    def run_input(self, code, input_payload, spec, *, cancelled):
        deadline = time.monotonic() + limit
        while not done() and time.monotonic() < deadline:
            if cancelled():
                raise ExecutionCancelled("lease lost")
            time.sleep(0.005)
        return ExecutionResult(Predictions(ids=("test-1",), labels=("pos",)), {})

    monkeypatch.setattr("paper2bench.repro.remote_client.DockerRunner.run_input", run_input)


@pytest.mark.parametrize("failure", [httpx.ConnectError, 502])
def test_one_failed_heartbeat_does_not_throw_away_the_work(tmp_path, monkeypatch, failure):
    coordinator = Unreliable(assignment(lease_seconds=3.0), [failure])
    run_until(monkeypatch, lambda: coordinator.heartbeats >= 2)
    worker, _ = client(tmp_path, monkeypatch, coordinator)
    assert worker.run_once()["run_state"] == "completed"
    assert coordinator.heartbeats >= 2
    assert coordinator.completions[0]["completion"]["state"] == "completed"


@pytest.mark.parametrize(
    "code,status,temporary",
    [
        ("remote_outcome_unknown", None, True),
        ("remote_request_rejected", 429, True),
        ("remote_request_rejected", 500, True),
        ("remote_request_rejected", 503, True),
        ("remote_request_rejected", 401, False),
        ("remote_request_rejected", 403, False),
        ("remote_request_rejected", 404, False),
        ("remote_request_rejected", 409, False),
        ("remote_response_invalid", None, False),
    ],
)
def test_only_failures_that_say_nothing_about_the_lease_are_temporary(code, status, temporary):
    assert _temporary(_RemoteHTTPError(code, status)) is temporary
    assert _temporary(RuntimeError(code)) is False


def test_work_stops_when_no_heartbeat_succeeds_within_the_lease(tmp_path, monkeypatch):
    coordinator = Unreliable(assignment(lease_seconds=0.3), [httpx.ConnectError] * 10000)
    run_until(monkeypatch, lambda: False)
    worker, _ = client(tmp_path, monkeypatch, coordinator)
    started = time.monotonic()
    assert worker.run_once()["run_state"] == "cancelled"
    assert time.monotonic() - started >= 0.3
    assert coordinator.completions[0]["completion"]["error"] == "lease_lost_or_cancelled"


def test_a_refused_heartbeat_stops_the_work_at_once(tmp_path, monkeypatch):
    coordinator = Unreliable(assignment(lease_seconds=3.0), [401] * 10000)
    run_until(monkeypatch, lambda: False)
    worker, _ = client(tmp_path, monkeypatch, coordinator)
    assert worker.run_once()["run_state"] == "cancelled"
    assert coordinator.heartbeats == 1

"""A stopped Docker daemon must not use up the runs that wait in a queue."""

import json

import pytest

from paper2bench.repro.cli import main
from paper2bench.repro.demo import create_demo
from paper2bench.repro.engine import Engine
from paper2bench.repro.models import Predictions
from paper2bench.repro.runtime import DockerRunner, ExecutionResult, RuntimeUnavailable

from .test_remote import submit
from .test_remote_client import IMAGE, RUN_ID, client, fake_runtime


@pytest.fixture
def docker(monkeypatch):
    """Containers that start only while ``docker["up"]`` is true."""
    state = {"up": False, "asked": 0, "ran": 0}

    def control(self, args, **_):
        state["asked"] += args[0] == "version"
        if not state["up"]:
            raise RuntimeUnavailable("managed local Docker daemon is unavailable")
        return IMAGE.encode()

    def run(self, code, dataset, spec, *, cancelled):
        control(self, ["create"])
        state["ran"] += 1
        return ExecutionResult(
            Predictions(
                ids=tuple(item.id for item in dataset.test),
                labels=tuple(item.y for item in dataset.test),
            ),
            {},
        )

    monkeypatch.setattr(DockerRunner, "_control", control)
    monkeypatch.setattr(DockerRunner, "run", run)
    return state


def test_python_runs_wait_for_docker_and_other_runs_do_not(tmp_path, docker, capsys):
    engine = Engine(tmp_path / "state")
    waiting = [submit(engine, f"python-{i}", placement="local")["run_id"] for i in range(3)]
    builtin = engine.submit(create_demo(engine), "builtin")["run_id"]
    command = ["--state", str(engine.root), "worker", "--once"]

    assert main(command) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["run_id"] == builtin
    assert json.loads(captured.err)["error"] == "service_unavailable"
    assert "Docker" in captured.err
    assert docker["asked"] == 1
    assert {engine.runs.get_run(run)["state"] for run in waiting} == {"queued"}

    docker["up"] = True
    assert main(command) == 0
    assert {engine.runs.get_run(run)["state"] for run in waiting} == {"completed"}
    assert docker["ran"] == 3


def test_waiting_worker_reports_an_outage_once(tmp_path, docker, monkeypatch, capsys):
    engine = Engine(tmp_path / "state")
    run = submit(engine, placement="local")
    looks = []

    def sleep(_):
        looks.append(1)
        docker["up"] = len(looks) == 4
        if len(looks) == 6:
            raise KeyboardInterrupt

    monkeypatch.setattr("paper2bench.repro._cli.time.sleep", sleep)
    assert main(["--state", str(engine.root), "worker"]) == 130
    captured = capsys.readouterr()
    assert len(captured.err.strip().splitlines()) == 1
    assert json.loads(captured.out)["state"] == "completed"
    assert engine.runs.get_run(run["run_id"])["attempt"] == 1


def test_run_command_still_records_that_docker_was_unavailable(tmp_path, docker, capsys):
    engine = Engine(tmp_path / "state")
    run = submit(engine, placement="local")
    assert main(["--state", str(engine.root), "resume", run["run_id"]]) == 2
    assert engine.runs.get_run(run["run_id"])["state"] == "unsupported"


def test_remote_worker_claims_nothing_more_until_containers_can_start(tmp_path, monkeypatch):
    calls = fake_runtime(monkeypatch)
    worker, coordinator = client(tmp_path, monkeypatch)
    stopped = {"state": "error", "error": "runtime_unavailable"}
    assert worker.run_once(ready=lambda: False) == stopped
    assert worker.run_once(ready=lambda: False) == stopped
    assert coordinator.claims == 1
    assert coordinator.completions == [] and calls == []
    assert not (worker.spool / "pending.json").exists()

    coordinator.claims = 0  # The server hands out the same assignment again.
    assert worker.run_once(ready=lambda: True)["run_state"] == "completed"
    assert len(calls) == 1


def test_remote_worker_delivers_a_finished_result_while_docker_is_stopped(tmp_path, monkeypatch):
    fake_runtime(monkeypatch)
    worker, coordinator = client(tmp_path, monkeypatch)
    coordinator.completion_failure = "timeout"
    assert worker.run_once()["state"] == "pending_submission"
    assert worker.run_once(ready=lambda: False) == {
        "state": "completed",
        "run_id": RUN_ID,
        "run_state": "completed",
    }


def test_remote_worker_command_checks_docker(tmp_path, docker, monkeypatch, capsys):
    seen = []

    def run_once(self, *, ready):
        docker["up"] = False
        seen.append(ready())
        return {"state": "error", "error": "runtime_unavailable"}

    docker["up"] = True
    monkeypatch.setenv("P2B_WORKER_TOKEN", "worker-secret")
    monkeypatch.setattr("paper2bench.repro.remote_client.WorkerClient.run_once", run_once)
    arguments = ["remote-worker", "--url", "http://127.0.0.1:1", "--worker-id", "worker-a"]
    arguments += ["--token-env", "P2B_WORKER_TOKEN", "--spool", str(tmp_path / "spool")]
    assert main([*arguments, "--image", "python:3.12-slim", "--once"]) == 2
    assert seen == [False]

"""Runs that are interrupted, inspected, cancelled or retried at an awkward moment."""
import json
import threading
import time
from pathlib import Path

import pytest

from paper2bench import journal as journal_module
from paper2bench import workflow
from paper2bench.bundles import atomic_json, digest
from paper2bench.executors import ExecutionResult
from paper2bench.journal import JournalError, RunJournal

NAME = "p2b-" + "a" * 32


class Worker:
    """Test double for an isolated worker that records its job before creating it."""
    lifecycle_callback = None

    def __init__(self, status="succeeded", cleanup=True, during=None):
        self.status, self.cleanup, self.during = status, cleanup, during
        self.calls = 0

    def preflight(self):
        return {"image_id": "sha256:" + "a" * 64}

    def cancel(self):
        return True

    def execute(self, request):
        self.calls += 1
        self.lifecycle_callback("job_intent", {"container_name": NAME})
        if self.during:
            self.during(request.workspace.parents[2].name)
        return ExecutionResult(self.status, 0 if self.status == "succeeded" else 1, "", "", 0.01,
                               evidence={"cleanup_confirmed": self.cleanup})


class Backend:
    """Test double for a backend that no longer knows the recorded job."""
    def reconcile(self, name, terminate=False):
        assert name == NAME
        return {"container_name": name, "found": False, "running": False, "cleanup_confirmed": True}


@pytest.fixture
def task(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "main.py").write_text("print('synthetic')\n")
    atomic_json(bundle / "inputs.json", {"test": [1, 2]})
    atomic_json(bundle / "task_manifest.json", {
        "schema_version": 1, "task_id": "recovery", "revision": 1, "task_mode": "from_scratch", "readiness": "ready",
        "entrypoint": "main.py", "inputs": "inputs.json", "predictions": "predictions.json",
        "files": {name: digest((bundle / name).read_bytes()) for name in ("main.py", "inputs.json")}})
    return bundle / "task_manifest.json"


def only_run(runs):
    journal = RunJournal(runs, read_only=True)
    return journal.get(journal.summaries()[0]["id"])


def reports(runs, run_id):
    return [json.loads(path.read_text()) for path in Path(runs, run_id).rglob("evaluation_report.json")]


def test_resume_returns_the_last_attempt_after_the_clock_was_set_back(tmp_path, task, monkeypatch):
    runs = tmp_path / "runs"
    first = workflow.execute(task, executor=Worker("failed"), runs_dir=runs)
    now = time.time
    monkeypatch.setattr(journal_module.time, "time", lambda: now() - 3600)
    second = workflow.resume(first["run_id"], executor=Worker(), runs_dir=runs)
    assert second["pass"] is True
    again = workflow.resume(first["run_id"], executor=Worker(), runs_dir=runs)
    assert again == second


def test_runs_and_children_keep_their_order_after_the_clock_was_set_back(tmp_path, monkeypatch):
    journal = RunJournal(tmp_path)
    parent = journal.create({"kind": "scientific"})
    first = journal.create({"kind": "execution"}, parent_run=parent)
    now = time.time
    monkeypatch.setattr(journal_module.time, "time", lambda: now() - 3600)
    second = journal.create({"kind": "execution"}, parent_run=parent)
    assert [row["id"] for row in journal.summaries()] == [parent, first, second]
    assert [row["id"] for row in journal.children(parent)] == [first, second]

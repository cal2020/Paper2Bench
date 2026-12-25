"""Runs that are interrupted, inspected, cancelled or retried at an awkward moment."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from paper2bench import journal as journal_module
from paper2bench import workflow
from paper2bench.bundles import atomic_json, digest
from paper2bench.executors import DockerExecutor, ExecutionResult, ExecutionUnavailable
from paper2bench.journal import JournalError, RunJournal
from paper2bench.runtime_config import runtime_scope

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


@pytest.mark.parametrize("terminate, state", [(False, "succeeded"), (True, "cancelled")])
def test_a_live_run_is_ended_by_its_controller_not_by_an_inspection(tmp_path, task, terminate, state):
    """Before the container exists, and after it is removed, the backend truthfully reports no such job."""
    runs, seen = tmp_path / "runs", []
    worker = Worker(during=lambda run_id: seen.append(
        workflow.reconcile(run_id, runs_dir=runs, executor=Backend(), terminate=terminate)))
    report = workflow.execute(task, executor=worker, runs_dir=runs)
    assert seen[0]["controller_active"] is True and seen[0]["termination_confirmed"] is False
    assert report["run_state"] == state and report["pass"] is (state == "succeeded")
    assert only_run(runs)["state"] == state
    assert reports(runs, report["run_id"]) == [report, report]


def test_a_killed_controller_is_recognised_and_its_run_can_be_settled(tmp_path, task):
    runs = tmp_path / "runs"
    code = ("import sys, time\n"
            "sys.path[:0] = sys.argv[1:3]\n"
            "import test_run_recovery as t\n"
            "worker = t.Worker(during=lambda run_id: (print(run_id, flush=True), time.sleep(60)))\n"
            "t.workflow.execute(sys.argv[3], executor=worker, runs_dir=sys.argv[4])\n")
    here = Path(__file__).resolve()
    process = subprocess.Popen([sys.executable, "-c", code, str(here.parents[1]), str(here.parent), str(task), str(runs)],
                               stdout=subprocess.PIPE, text=True)
    try:
        run_id = process.stdout.readline().strip()
        assert workflow.reconcile(run_id, runs_dir=runs, executor=Backend())["state"] == "running"
    finally:
        process.kill()
        process.communicate()
    settled = workflow.reconcile(run_id, runs_dir=runs, executor=Backend())
    assert settled["controller_active"] is False and settled["termination_confirmed"] is True
    assert settled["state"] == "cancelled"
    assert settled["budget"]["reserved"]["wall_seconds"] == 300  # What it used is unknown.


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), TypeError("scorer"), KeyboardInterrupt()])
@pytest.mark.parametrize("cleanup, state", [(True, "failed"), (False, "reconciling")])
def test_an_error_after_the_job_ended_does_not_leave_the_run_active(tmp_path, task, monkeypatch, error, cleanup, state):
    runs, write = tmp_path / "runs", workflow.atomic_json

    def broken(path, data):
        if Path(path).name == "execution_result.json":
            raise error
        write(path, data)

    monkeypatch.setattr(workflow, "atomic_json", broken)
    with pytest.raises(type(error)):
        workflow.execute(task, executor=Worker(cleanup=cleanup), runs_dir=runs)
    monkeypatch.undo()
    run = only_run(runs)
    assert run["state"] == run["attempts"][0]["state"] == state
    assert run["attempts"][0]["result"] == {"reason": "controller_error", "error_type": type(error).__name__}
    assert bool(run["budget"]["reserved"]) is not cleanup
    if cleanup:
        assert workflow.resume(run["id"], executor=Worker(), runs_dir=runs)["pass"] is True


def test_no_report_is_written_for_an_attempt_that_ended_another_way(tmp_path, task):
    runs = tmp_path / "runs"
    worker = Worker(during=lambda run_id: RunJournal(runs).confirm_orphan_termination(
        run_id, only_run(runs)["attempts"][-1]["id"], {"note": "ended by hand"}))
    with pytest.raises(JournalError, match="already finalized"):
        workflow.execute(task, executor=worker, runs_dir=runs)
    run = only_run(runs)
    assert run["state"] == "cancelled" and run["attempts"][0]["result"] == {"note": "ended by hand"}
    assert reports(runs, run["id"]) == []


def test_a_failed_cancel_is_tried_again(tmp_path, task):
    runs, stopped = tmp_path / "runs", threading.Event()

    class Unsteady(Worker):
        cancels = 0

        def cancel(self):
            self.cancels += 1
            if self.cancels == 1:
                raise RuntimeError("The backend did not answer")
            stopped.set()
            return True

    def during(run_id):
        RunJournal(runs).request_cancel(run_id)
        assert stopped.wait(5), "The job was never told to stop"

    report = workflow.execute(task, executor=Unsteady("cancelled", during=during), runs_dir=runs)
    assert report["run_state"] == "cancelled"


def test_a_cancel_between_two_steps_is_recorded_as_a_cancel(tmp_path, task, monkeypatch):
    reserve, worker = RunJournal.reserve, Worker()

    def cancelled_first(self, run_id, *args):
        self.request_cancel(run_id)
        return reserve(self, run_id, *args)

    monkeypatch.setattr(RunJournal, "reserve", cancelled_first)
    with pytest.raises(JournalError, match="no longer accepts"):
        workflow.execute(task, executor=worker, runs_dir=tmp_path / "runs")
    run = only_run(tmp_path / "runs")
    assert worker.calls == 0 and run["state"] == "cancelled"
    assert run["attempts"][0]["result"] == {"reason": "cancelled"}


def test_two_controllers_cannot_pass_the_attempt_limit_together(tmp_path, task, monkeypatch):
    runs = tmp_path / "runs"
    first = workflow.execute(task, executor=Worker("failed"), runs_dir=runs)
    workflow.resume(first["run_id"], executor=Worker("failed"), runs_dir=runs)
    begin, others = RunJournal.begin_attempt, [Worker("failed")]

    def overtaken(self, run_id):
        if others:  # Another controller uses the third and last attempt first.
            workflow.resume(run_id, executor=others.pop(), runs_dir=runs)
        return begin(self, run_id)

    monkeypatch.setattr(RunJournal, "begin_attempt", overtaken)
    late = Worker()
    with pytest.raises(JournalError, match="attempt budget exhausted"):
        workflow.resume(first["run_id"], executor=late, runs_dir=runs)
    assert late.calls == 0 and len(only_run(runs)["attempts"]) == 3


def test_the_configured_total_of_attempts_limits_a_run(tmp_path, task):
    profile = {"models": {"local": {"provider": "ollama", "model": "synthetic"}}, "roles": {"agent": "local"},
               "retry": {"max_attempts_per_step": 3, "max_total_attempts": 1}}
    with runtime_scope(profile):
        first = workflow.execute(task, executor=Worker("failed"), runs_dir=tmp_path / "runs")
        with pytest.raises(JournalError, match="attempt budget exhausted"):
            workflow.resume(first["run_id"], executor=Worker(), runs_dir=tmp_path / "runs")


def interrupted_before_first_attempt(monkeypatch, start, only=lambda run: True):
    """Stop the controller after a run is recorded and before its first attempt."""
    begin = RunJournal.begin_attempt

    def interrupt(self, run_id):
        if only(self.get(run_id)):
            raise KeyboardInterrupt
        return begin(self, run_id)

    with monkeypatch.context() as patch:
        patch.setattr(RunJournal, "begin_attempt", interrupt)
        with pytest.raises(KeyboardInterrupt):
            start()


def test_a_run_that_never_started_can_be_resumed_once(tmp_path, task, monkeypatch):
    runs = tmp_path / "runs"
    interrupted_before_first_attempt(monkeypatch, lambda: workflow.execute(task, executor=Worker(), runs_dir=runs))
    run = only_run(runs)
    assert run["state"] == "pending" and run["attempts"] == []
    worker = Worker()
    assert workflow.resume(run["id"], executor=worker, runs_dir=runs)["pass"] is True
    assert workflow.resume(run["id"], executor=worker, runs_dir=runs)["pass"] is True
    assert worker.calls == 1


def test_a_cancelled_run_is_not_resumed_and_the_message_says_why(tmp_path, task, monkeypatch):
    runs = tmp_path / "runs"
    interrupted_before_first_attempt(monkeypatch, lambda: workflow.execute(task, executor=Worker(), runs_dir=runs))
    run_id = only_run(runs)["id"]
    assert RunJournal(runs).request_cancel(run_id) == "cancelled"
    with pytest.raises(JournalError, match="was cancelled"):
        workflow.resume(run_id, executor=Worker(), runs_dir=runs)


def test_an_unknown_parent_is_refused_before_anything_is_recorded(tmp_path, task):
    worker = Worker()
    with pytest.raises(JournalError, match="Unknown run ID"):
        workflow.execute(task, executor=worker, runs_dir=tmp_path / "runs", parent_run="a" * 32)
    assert RunJournal(tmp_path / "runs").summaries() == [] and worker.calls == 0


def test_inspecting_a_scientific_run_skips_a_seed_that_never_started(tmp_path, monkeypatch):
    from test_scientific_runs import Worker as SeedWorker, make_task
    from paper2bench.scientific_runs import execute_scientific
    runs = tmp_path / "runs"
    submission, curator = make_task(tmp_path)
    interrupted_before_first_attempt(
        monkeypatch, lambda: execute_scientific(submission, evaluation_bundle=curator, executor=SeedWorker(), runs_dir=runs),
        only=lambda run: run["spec"]["kind"] == "execution")
    parent = next(row["id"] for row in RunJournal(runs, read_only=True).summaries() if row["kind"] == "scientific")
    result = workflow.reconcile(parent, runs_dir=runs, executor=Backend())
    assert result["children"] == [] and result["state"] == "reconciling"


def test_an_earlier_attempt_cannot_end_a_run_that_succeeded_since(tmp_path):
    journal = RunJournal(tmp_path)
    run = journal.create({"kind": "authoring"})
    lost = journal.begin_attempt(run)
    journal.finish(run, lost, "reconciling", {})
    journal.recover_authoring(run)
    journal.finish(run, journal.begin_attempt(run), "succeeded", {})
    with pytest.raises(JournalError, match="not awaiting"):
        journal.confirm_orphan_termination(run, lost, {})
    assert journal.get(run)["state"] == "succeeded"


@pytest.mark.parametrize("read_only", [False, True])
def test_a_mistyped_run_id_is_an_error_and_not_an_empty_answer(tmp_path, read_only):
    RunJournal(tmp_path).create({"kind": "execution"})
    journal = RunJournal(tmp_path, read_only=read_only)
    for call in (journal.get, journal.events, journal.children):
        with pytest.raises(JournalError, match="Unknown run ID"):
            call("a" * 32)
    if not read_only:
        with pytest.raises(JournalError, match="Unknown run ID"):
            journal.event("a" * 32, "note", {})


class DockerDouble(DockerExecutor):
    """The Docker executor class without a daemon: the job is synthetic and always succeeds."""
    failure = None

    def preflight(self, **options):
        return {"image_id": "sha256:" + "a" * 64}

    def execute(self, request):
        if self.failure:
            raise self.failure
        self._notify("job_intent", {"container_name": NAME})
        return ExecutionResult("succeeded", 0, "", "", 0.01, evidence={"cleanup_confirmed": True})


@pytest.mark.parametrize("moment", ["staging", "dispatch"])
@pytest.mark.parametrize("terminate, state", [(False, "blocked"), (True, "cancelled")])
def test_a_controller_killed_before_its_job_was_recorded_can_be_settled(tmp_path, task, moment, terminate, state):
    """Docker and SSH workers record a job before they create it, so without a record nothing was started."""
    runs = tmp_path / "runs"
    code = ("import os, sys\n"
            "sys.path[:0] = sys.argv[1:3]\n"
            "import test_run_recovery as t\n"
            "from paper2bench import executors\n"
            "def die(*args, **options): os.kill(os.getpid(), 9)\n"
            "if sys.argv[5] == 'staging': executors.ExecutionRequest = die\n"
            "else: t.DockerDouble.execute = die\n"
            "t.workflow.execute(sys.argv[3], executor=t.DockerDouble(), runs_dir=sys.argv[4])\n")
    here = Path(__file__).resolve()
    killed = subprocess.run([sys.executable, "-c", code, str(here.parents[1]), str(here.parent), str(task), str(runs), moment])
    run = only_run(runs)
    assert killed.returncode == -9 and run["state"] == "running" and bool(run["budget"]["reserved"]) is (moment == "dispatch")
    settled = workflow.reconcile(run["id"], runs_dir=runs, executor=Backend(), terminate=terminate)
    assert settled["state"] == state and settled["termination_confirmed"] is True
    assert settled["backend_jobs"] == [] and settled["budget"]["reserved"] == {}
    if not terminate:
        assert workflow.resume(run["id"], executor=DockerDouble(), runs_dir=runs)["pass"] is True


def test_a_backend_that_fails_before_recording_a_job_does_not_block_the_run(tmp_path, task):
    runs, stopped = tmp_path / "runs", DockerDouble()
    stopped.failure = ExecutionUnavailable("A reachable Linux Docker engine is required")
    with pytest.raises(ExecutionUnavailable):
        workflow.execute(task, executor=stopped, runs_dir=runs)
    run = only_run(runs)
    assert run["state"] == "blocked" and run["budget"]["reserved"] == {}
    assert workflow.resume(run["id"], executor=DockerDouble(), runs_dir=runs)["pass"] is True


def test_an_executor_that_may_not_record_its_jobs_is_never_assumed_idle(tmp_path, task):
    class Unknown(Worker):
        def execute(self, request):
            raise ConnectionError("The answer was lost")

    runs = tmp_path / "runs"
    with pytest.raises(ConnectionError):
        workflow.execute(task, executor=Unknown(), runs_dir=runs)
    run = only_run(runs)
    assert run["state"] == "reconciling" and run["budget"]["reserved"]
    with pytest.raises(JournalError, match="unsafe"):
        workflow.reconcile(run["id"], runs_dir=runs, executor=Backend())


@pytest.mark.parametrize("resumed_elsewhere", [False, True])
def test_reconcile_in_the_moment_before_a_controller_takes_its_lock_starts_no_job(tmp_path, monkeypatch, resumed_elsewhere):
    from test_scientific_recovery import LosesOneSeed
    from test_workflow_adversarial import make_bundle
    worker, runs, begin = LosesOneSeed(None), tmp_path / "runs", RunJournal.begin_attempt

    def begin_and_reconcile(self, run_id):
        attempt = begin(self, run_id)
        assert workflow.reconcile(run_id, runs_dir=runs, executor=worker)["state"] == "blocked"
        if resumed_elsewhere:
            begin(self, run_id)
        return attempt

    monkeypatch.setattr(RunJournal, "begin_attempt", begin_and_reconcile)
    with pytest.raises(JournalError, match="closed"):
        workflow.execute(make_bundle(tmp_path), executor=worker, runs_dir=runs, seed=0)
    assert worker.ran == []  # Otherwise a job runs whose run is blocked and may be started again.


def test_a_controller_waits_while_its_run_is_being_closed(tmp_path):
    with workflow._no_controller(tmp_path / "run") as idle:
        assert idle and workflow._controller_active(tmp_path / "run")
    with workflow._controller_lock(tmp_path / "run"), workflow._no_controller(tmp_path / "run") as idle:
        assert not idle

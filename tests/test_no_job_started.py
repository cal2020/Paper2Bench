"""A worker that never started a job leaves a run that can be resumed. The workers here are synthetic."""
import sys
import pytest
from paper2bench import workflow
from paper2bench.bundles import atomic_json, digest
from paper2bench.executors import DockerExecutor, ExecutionPolicyError, ExecutionUnavailable
from paper2bench.journal import RunJournal
from test_advanced_executor import LocalTransport, ssh_config
from test_docker_command_line import client  # noqa: F401


def bundle(tmp_path, limits=None, **files):
    folder = tmp_path / "bundle"
    folder.mkdir()
    contents = {"main.py": "print('fixture')", "inputs.json": "{}", "input.json": '{"value":41}', **files}
    for name, text in contents.items():
        (folder / name).write_text(text)
    manifest = {"schema_version": 1, "task_id": "fixture", "revision": 1, "task_mode": "from_scratch",
                "readiness": "ready", "entrypoint": "main.py", "inputs": "inputs.json", "predictions": "predictions.json",
                "files": {name: digest((folder / name).read_bytes()) for name in contents}}
    if limits:
        manifest["limits"] = limits
    atomic_json(folder / "task_manifest.json", manifest)
    return folder


class Dropped(LocalTransport):
    fail_at, seen = "execute", 0

    def _rpc(self, operation, **options):
        self.operation = operation
        self.seen += operation == "preflight"
        return super()._rpc(operation, **options)

    def _command(self):
        if self.operation == self.fail_at and (self.fail_at == "execute" or self.seen == 2):
            return [sys.executable, "-c", "raise SystemExit(255)"]
        return super()._command()


@pytest.mark.parametrize("fail_at", ["execute", "preflight"])
def test_dropped_connection_before_a_job_leaves_a_run_that_can_be_resumed(tmp_path, fail_at):
    runs, task = tmp_path / "runs", bundle(tmp_path)
    executor = Dropped(**ssh_config(tmp_path))
    executor.fail_at = fail_at
    with pytest.raises(ExecutionUnavailable):
        workflow.execute(task, executor=executor, runs_dir=runs)
    run = RunJournal(runs).get(RunJournal(runs).summaries()[0]["id"])
    assert run["state"] == "blocked" and not any(run["budget"]["reserved"].values())
    executor.fail_at = None
    assert workflow.resume(run["id"], executor=executor, runs_dir=runs)["run_state"] == "succeeded"


def test_refused_task_files_leave_a_blocked_run(tmp_path, client):  # noqa: F811
    runs = tmp_path / "runs"
    task = bundle(tmp_path, {"workspace_bytes": 1024}, **{"data.csv": "x" * 5000})
    with pytest.raises(ExecutionPolicyError, match="byte limit"):
        workflow.execute(task, executor=DockerExecutor(binary=str(client)), runs_dir=runs)
    run = RunJournal(runs).get(RunJournal(runs).summaries()[0]["id"])
    assert run["state"] == "blocked" and not any(run["budget"]["reserved"].values())


def test_lost_connection_after_the_intent_still_needs_reconciliation(tmp_path):
    def fail(event, payload):
        if event == "job_created":
            raise OSError("fixture")
    runs = tmp_path / "runs"
    report = workflow.execute(bundle(tmp_path), executor=LocalTransport(**ssh_config(tmp_path), lifecycle_callback=fail), runs_dir=runs)
    assert report["run_state"] == "reconciling"

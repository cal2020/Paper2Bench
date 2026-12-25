"""Listing runs: the exact document, nothing private in it, and nothing changed in the runs folder.

Every run here is synthetic. Workers and model calls are stand-ins, so nothing is executed.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import pytest

import paper2bench.page as page_module
from paper2bench import cli, cli_runtime, runs_page, workflow
from paper2bench.executors import DockerExecutor, ExecutionResult
from paper2bench.journal import JournalError, RunJournal
from paper2bench.model_runs import durable_runtime_scope
from paper2bench.runs_page import add_runs_parser, build_runs

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/tasks/linear-fit"
FIXTURES = Path(__file__).parent / "fixtures"
SOON = "2026-12-25T05:20:00Z"       # Before the runs of the fixture, so nothing in it looks abandoned.


def document(folder, *, at=None, name="runs"):
    at = at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return build_runs(Path(folder) / "runs.sqlite3", generated_at=at, name=name)


def later(hours=5):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + hours * 3600))


def snapshot(folder):
    """Names, sizes, times and bytes of a folder and everything in it."""
    return {str(path.relative_to(folder.parent)): (path.stat().st_mtime_ns, path.stat().st_size, path.read_bytes() if path.is_file() else None)
            for path in [folder, *folder.rglob("*")]}


def sql(folder, statement, *values):
    with sqlite3.connect(Path(folder) / "runs.sqlite3") as db:
        db.execute(statement, values)
    db.close()


@pytest.fixture
def example_record(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    db = sqlite3.connect(folder / "runs.sqlite3")
    db.executescript((FIXTURES / "runs-page.sql").read_text(encoding="utf-8"))
    db.execute("PRAGMA journal_mode=WAL")
    db.close()
    return folder


# The document -------------------------------------------------------------------------------------

def test_document_is_exactly_the_agreed_one(example_record, tmp_path):
    assert document(example_record, at=SOON) == json.loads((FIXTURES / "runs-page.json").read_text(encoding="utf-8"))
    empty = build_runs(RunJournal(tmp_path / "empty"), generated_at=SOON, name="runs")
    assert empty == {"schema_version": 1, "kind": "paper2bench-runs/v1", "generated_at": SOON, "journal": "runs",
                     "totals": {"runs": 0, "active": 0, "attention": 0, "by_state": {}}, "runs": []}


def test_five_thousand_runs_are_read_through_one_connection(tmp_path, monkeypatch):
    journal = RunJournal(tmp_path / "runs")
    spec = json.dumps({"kind": "execution", "task": "/home/person/tasks/fit/task_manifest.json", "seed": 1, "max_attempts": 3, "parent_run": None})
    result = json.dumps({"report_data": {"execution": "pass", "pass": True, "metric": {"value": 0.5}}})
    ids = [f"{number:032x}" for number in range(5000)]
    with sqlite3.connect(journal.path) as db:
        db.executemany("INSERT INTO runs VALUES (?,'succeeded',?,?,?)", [(ident, number, number + 1, spec) for number, ident in enumerate(ids)])
        db.executemany("INSERT INTO attempts VALUES (?,?,'succeeded',1,2,?,?)", [("a" + ident, ident, "a" + ident, result) for ident in ids])
        db.executemany("INSERT INTO events(run_id,at,kind,payload) VALUES (?,1,'job_intent',?)", [(ident, json.dumps({"attempt_id": "a" + ident})) for ident in ids * 6])
        db.executemany("INSERT INTO budgets VALUES (?,?,?)", [(ident, '{"wall_seconds":60}', '{"wall_seconds":4.5}') for ident in ids])
    db.close()
    opened, connect = [], sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **more: opened.append(args) or connect(*args, **more))
    found = document(journal.root)
    assert len(opened) == 1
    assert found["totals"] == {"runs": 5000, "active": 0, "attention": 0, "by_state": {"succeeded": 5000}}
    assert found["runs"][0]["id"] == ids[-1] and len(found["runs"][0]["events"]) == 6


ODD_RESULTS = ["null", None, "[]", "7", '"text"', "{not json", '{"report_data": []}', '{"report_data": null}', '{"report_data": {"metric": [1], "seeds": {"a": 1}, "criteria": 4}}',
               '{"report_data": {"metric": {"a": NaN, "b": Infinity, "c": "1", "d": true, "e": null, "f": 2}, "seeds": [3, null, {"seed": NaN, "status": 5}], "pass": 1}}',
               '{"reason": ["x"], "error_type": {"a": 1}}', "[" * 100000, '{"report_data": {"metric": {"a": ' + "9" * 5000 + "}}}"]


def write_rows(journal, rows):
    """Write whole runs in one transaction: state, spec, result and event payload are stored exactly as given."""
    with sqlite3.connect(journal.path) as db:
        for number, (state, spec, result, payload) in enumerate(rows):
            ident = f"{number:032x}"
            when = "yesterday" if number % 3 == 0 else float(number)
            db.execute("INSERT INTO runs VALUES (?,?,?,?,?)", (ident, state, when, 9e999 if number % 3 == 0 else number, spec))
            db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?)", ("a" + ident, ident, state, when, 9e999, "a" + ident, result))
            db.executemany("INSERT INTO events(run_id,at,kind,payload) VALUES (?,?,?,?)", [(ident, 9e999, "note", payload), (ident, 4, "note", "[1]")])
            db.execute("INSERT INTO budgets VALUES (?,?,?)", (ident, '{"requests": 3, "wall_seconds": NaN, "x": null}', '{"requests": "many"}'))
            db.execute("INSERT INTO reservations VALUES (?,?,?,?,?)", ("r" + ident, ident, '{"requests": [2]}', "reserved", None))
    db.close()


def test_misshapen_records_still_give_a_document(tmp_path):
    journal = RunJournal(tmp_path / "runs")
    states = ["succeeded", "failed", "blocked", "reconciling", "running", "a state from the future", ""]
    specs = [json.dumps({"kind": kind, "generation": [], "limits": 3, "executor_config": "x", "seed_schedule": {}, "parent_run": 4})
             for kind in ("execution", "scientific", "authoring", None, 5)] + ["[]", "null", "{"]
    rows = [(state, spec, result, '{"a": NaN}') for state in states for spec in specs for result in ODD_RESULTS]
    write_rows(journal, rows)
    found = document(journal.root)
    assert found["totals"]["runs"] == len(rows)
    json.dumps(found, allow_nan=False)          # What a page needs: no NaN and no infinity.
    assert all(isinstance(run[name], (int, float)) for run in found["runs"] for name in ("created", "updated"))
    assert all(run["budget"] == [{"name": "requests", "label": "Model requests", "limit": 3, "used": 0, "reserved": 0}] for run in found["runs"])
    metrics = [run["evaluation"]["metrics"] for run in found["runs"] if run["evaluation"] and run["evaluation"]["metrics"]]
    assert metrics and all(item == [{"name": "f", "value": 2}] for item in metrics)
    assert all(run["attention"] for run in found["runs"] if run["state"] != "succeeded")
    assert {run["state"] for run in found["runs"]} == {"succeeded", "failed", "blocked", "reconciling", "running", "[not shown]", "unknown"}


def test_an_older_record_without_some_tables_and_columns(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    db = sqlite3.connect(folder / "runs.sqlite3")
    db.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, state TEXT, created REAL, spec TEXT)")
    db.execute("INSERT INTO runs VALUES ('a1','failed',5,'{\"kind\":\"execution\",\"task\":\"tasks/fit/task_manifest.json\"}')")
    db.commit()
    db.close()
    run, = document(folder)["runs"]
    assert (run["updated"], run["attempts"], run["events"], run["budget"]) == (5, [], [], [])
    assert run["facts"] == [{"label": "Task", "value": "fit/task_manifest.json"}]


@pytest.mark.parametrize("content, message", [(b"", "no table of runs"), (b"not a database at all" * 50, "damaged or is not a run record")])
def test_a_file_that_is_no_record_is_named(tmp_path, content, message):
    (tmp_path / "runs.sqlite3").write_bytes(content)
    with pytest.raises(JournalError, match=message):
        document(tmp_path)


# Nothing private ----------------------------------------------------------------------------------

SECRETS = ["sk-" + "ant-api03-" + "Zq9" * 9, "ghp_" + "Zq9" * 12, "hf_" + "Zq9" * 11, "AKIA" + "ZQ9X" * 4, "Bearer Zq9.Zq9-Zq9",
           "password=Zq9Zq9", "api_key: Zq9Zq9", "AccountName=x;AccountKey=" + "Zq9" * 12 + "==", "tgp_v1_" + "Zq9" * 10, "Zq9@mail.example", "https://person:Zq9Zq9@host.example/x", "eyJhbGciOi." + "eyJzdWIiZq9.Zq9"]
PRIVATE = ["/home/zoe/work/client/plan.txt", "/Users/zoe/plan.txt", "C:\\Users\\Zoe Zoe\\work\\plan.txt", "/home/zoe", "file:///home/zoe/a/b/c",
           "see /home/zoe/work/client/deep/plan.txt now", "/data/clients/acme/zoe plan/x.txt"]


def test_secrets_and_home_folders_stay_out_wherever_they_are(tmp_path):
    journal = RunJournal(tmp_path / "runs")
    planted = [*SECRETS, *PRIVATE, "The model wrote this sentence about zoe."]
    for text in planted:
        everywhere = {name: text for name in ("task", "source_task", "image", "evaluation_profile", "profile", "seed", "kind")}
        plan = {"task_id": text, "pdf": text, "paper_type": text, "model": text, "research_question": text,
                "runtime": {"roles": {"author": "m"}, "models": {"m": {"model": text, "api_key": text}}}}
        ident = journal.create({**everywhere, "generation": plan, "limits": {"timeout_seconds": text}, "executor_config": {"backend": text, "ssh": {"user": text}},
                                "seed_schedule": [text], "api_key": text, "nested": {"token": text}}, limits={"requests": 3, text: 4})
        attempt = journal.begin_attempt(ident)
        sql(journal.root, "UPDATE runs SET spec=json_set(spec, '$.max_attempts', ?) WHERE id=?", text, ident)   # An attempt cannot begin with it.
        journal.event(ident, text, {"note": text, text: "ok", "OPENAI_API_KEY": "zoe", "workerUser": "zoe", "worker_host": "zoe", "client-secret": 424242424242,
                                    "stdout": "zoe", "hf_token": "zoe", "deep": {"password": text}})
        journal.finish(ident, attempt, "failed", {"reason": text, "error_type": text, "report_data": {
            "evaluation_protocol": text, "execution": text, "method_output": text, "scientific_reproduction": text, "evaluation_status": text, "transfer_verdict": text,
            "evaluation_error": text, "stdout": text, "metric": {text: 1.5, "note": text}, "criteria": [{"metric_id": text, "summary": {"mean": 1, "n_runs": text}}],
            "seeds": [{"seed": text, "status": text, "child_run_id": text}]}})
        sql(journal.root, "UPDATE runs SET state=? WHERE rowid % 2 = 0 AND id=?", text, ident)
        sql(journal.root, "UPDATE attempts SET state=? WHERE id=?", text, attempt)
    shown = json.dumps(document(journal.root), ensure_ascii=False)
    assert "Zq9" not in shown and "ZQ9X" not in shown and "424242424242" not in shown
    assert "zoe" not in shown.lower().replace("zoe plan/x.txt", "")      # Only the last two parts of a path.
    assert "acme" not in shown and "work/client" not in shown and "client/deep" not in shown and "wrote this" not in shown
    assert "[redacted]" in shown and "[not shown]" in shown


@pytest.mark.parametrize("kept", ["sk-learn-digits", "task-12345678", "sha256:07d4824036af", "method_output/v1", "meta-llama/Llama-3.1-8B", "python:3.11-slim",
                                  "0d5e4a8d578349508a8c1dff180e63e9:execution", "input_tokens", "naïve-模型",
                                  "team/worker@sha256:07d4824036af", "authoring.keys=3"])
def test_ordinary_names_are_left_alone(kept):
    assert runs_page._label(kept) == kept


def test_text_cannot_steer_a_terminal():
    assert runs_page._text("a\x1b[31mred\x07\u202egnp.exe\u2066 b\nc\ud800") == "a [31mred gnp.exe b c?"
    assert runs_page._text("fit\u061c\u00ad\u034f\u180e\u3164\uffa0\U000e0041\U000e0100") == "fit"       # Nothing that is there but not seen.


# The runs folder is only read ----------------------------------------------------------------------

def crashed_writer(folder):
    """Leave a run in SQLite's pending log, as a process does that is killed before it can merge the log."""
    code = ("import os, sqlite3, sys\ndb = sqlite3.connect(sys.argv[1], isolation_level=None)\ndb.execute('PRAGMA journal_mode=WAL')\n"
            "db.execute(\"INSERT INTO runs VALUES ('0123456789abcdef','pending',9e9,9e9,'{}')\")\nos.kill(os.getpid(), 9)")
    subprocess.run([sys.executable, "-c", code, str(folder / "runs.sqlite3")], check=False)
    assert (folder / "runs.sqlite3-wal").stat().st_size > 0


@pytest.mark.parametrize("crashed", [False, True])
def test_reading_changes_nothing_in_the_folder(example_record, crashed, capsys):
    if crashed:
        crashed_writer(example_record)
    before = snapshot(example_record)
    time.sleep(0.02)
    found = document(example_record)
    assert found["totals"]["runs"] == 12 + crashed          # The pending log counts too.
    for more in ([], ["--json"], ["--state", "failed"]):
        assert command("runs", "--runs-dir", str(example_record), *more) == 0
    assert snapshot(example_record) == before
    capsys.readouterr()


def test_a_folder_that_cannot_be_written(example_record):
    outside = Path(tempfile.mkdtemp())      # The folders that pytest makes are closed to other users.
    outside.chmod(0o755)
    folder = Path(shutil.copytree(example_record, outside / "runs"))
    crashed_writer(folder)
    for path in folder.iterdir():
        path.chmod(0o444)
    folder.chmod(0o555)
    try:
        code = ("import sys; from paper2bench.runs_page import build_runs; "
                "print(build_runs(sys.argv[1], generated_at='', name='runs')['totals']['runs'])")
        # Permissions do not hold back the superuser, so give up that right first.
        user = {"user": 65534, "group": 65534, "extra_groups": []} if os.geteuid() == 0 else {}
        done = subprocess.run([sys.executable, "-B", "-c", code, str(folder / "runs.sqlite3")], capture_output=True, text=True, cwd="/",
                              env={"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT)}, **user)
        assert done.stdout == "13\n", done.stderr
    finally:
        folder.chmod(0o755)
        shutil.rmtree(outside)


def test_a_missing_folder_is_not_created(tmp_path, capsys):
    assert command("runs", "--runs-dir", str(tmp_path / "none")) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and "no run record" in err
    assert list(tmp_path.iterdir()) == []


WRITER = """
import sys
from paper2bench.journal import RunJournal
journal = RunJournal(sys.argv[1])
print("ready", flush=True)
while True:
    ident = journal.create({"kind": "execution"}, limits={"wall_seconds": 9})
    attempt = journal.begin_attempt(ident)
    journal.reserve(ident, attempt, {"wall_seconds": 5})
    journal.settle(ident, attempt, {"wall_seconds": 4})
    journal.finish(ident, attempt, "succeeded", {"report_data": {"pass": True}})
"""


def test_a_record_in_use_by_another_process_gives_consistent_views(example_record):
    writer = subprocess.Popen([sys.executable, "-c", WRITER, str(example_record)], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    try:
        assert writer.stdout.readline() == "ready\n"
        counts, order = [], ["created", "submission_intent", "budget_reserved", "budget_settled", "succeeded"]
        while len(set(counts)) < 5:
            found = document(example_record, at=SOON)
            counts.append(found["totals"]["runs"])
            for run in found["runs"][:-12]:         # Each step commits its row and its event together.
                steps = [event["kind"] for event in run["events"]]
                assert steps == order[:len(steps)]
                assert run["state"] == ("pending" if len(steps) == 1 else "succeeded" if len(steps) == 5 else "running")
                assert (run["budget"][0]["used"], run["budget"][0]["reserved"]) == ((0, 0), (0, 0), (0, 5), (4, 0), (4, 0))[len(steps) - 1]
        assert counts == sorted(counts)
    finally:
        writer.kill()
        writer.wait()
        writer.stdout.close()


def test_a_writer_in_the_middle_of_a_change_is_not_waited_for(example_record):
    db = sqlite3.connect(example_record / "runs.sqlite3", isolation_level=None)
    db.execute("BEGIN IMMEDIATE")
    db.execute("DELETE FROM runs")
    started = time.monotonic()
    assert document(example_record)["totals"]["runs"] == 12
    assert time.monotonic() - started < 5
    db.execute("ROLLBACK")
    db.close()


def test_a_record_that_never_rests_is_reported(example_record, monkeypatch):
    monkeypatch.setattr(runs_page, "_copy", lambda *args, count=iter(range(10 ** 9)): next(count))
    with pytest.raises(JournalError, match="keeps changing"):
        with runs_page.open_record(example_record / "runs.sqlite3", patience=0.05):
            pass


# The command --------------------------------------------------------------------------------------

def command(*words):
    parser = argparse.ArgumentParser(prog="paper2bench")
    add_runs_parser(parser.add_subparsers())
    args = parser.parse_args(words)
    return args.func(args)


# What happened, and commands that the state accepts -------------------------------------------------

class Worker(DockerExecutor):
    """A stand-in for Docker that records jobs as the real one does, and fails where a test says so."""

    def __init__(self, status="succeeded", *, cleanup=True, breaks=None, predictions=(9, 11, 21), seeds=None):
        super().__init__()
        self.status, self.cleanup, self.breaks, self.predictions, self.seeds = status, cleanup, breaks, list(predictions), seeds
        self.checks = 0

    def preflight(self, **_):
        self.checks += 1
        if self.breaks == f"check {self.checks}":
            raise RuntimeError("synthetic: the worker is not available")
        return {"image_id": "sha256:" + "1" * 64}

    def cancel(self):
        return True

    def execute(self, request):
        chosen = self.seeds is None or request.seed in self.seeds
        if self.breaks == "before the job" and chosen:
            raise RuntimeError("synthetic: stopped before a job was recorded")
        self._notify("job_intent", {"container_name": "p2b-" + "0" * 32, "image_id": "sha256:" + "1" * 64})
        if self.breaks in {"during the job", KeyboardInterrupt} and chosen:
            raise KeyboardInterrupt if self.breaks is KeyboardInterrupt else RuntimeError("synthetic: contact lost")
        (request.workspace / "predictions.json").write_text(json.dumps({"predictions": self.predictions}))
        status = self.status if chosen else "succeeded"
        return ExecutionResult(status, 0 if status == "succeeded" else 1, "", "", 0.1, evidence={"cleanup_confirmed": self.cleanup or not chosen})

    def reconcile(self, container_name, terminate=False):
        return {"container_name": container_name, "cleanup_confirmed": True}


def execute(folder, worker, task=EXAMPLE, profile="method_output/v1"):
    try:
        return workflow.execute(Path(task) / "task_manifest.json", evaluation_bundle=Path(task) / "curator_manifest.json", runs_dir=folder,
                                executor=worker, evaluation_profile=profile)["run_id"]
    except (Exception, KeyboardInterrupt):
        return next(run["id"] for run in document(folder)["runs"] if run["parent"] is None)


def find(folder, ident, **more):
    return next(run for run in document(folder, name=str(folder), **more)["runs"] if run["id"] == ident)


def check_commands(run, folder, monkeypatch, capsys, worker=None):
    """Give every offered command to the real command line, each on a copy of the folder. A refusal exits with 2."""
    monkeypatch.setattr("paper2bench.executor_factory.build_executor", lambda **_: worker or Worker())
    for number, item in enumerate(run["commands"]):
        copy = folder.parent / f"copy-{number}-{time.monotonic_ns()}"
        shutil.copytree(folder, copy)
        words = shlex.split(item["command"].replace(str(folder), str(copy)))
        assert words[0] == "paper2bench"
        capsys.readouterr()
        try:
            cli.main(words[1:])
        except SystemExit as stopped:
            assert stopped.code != 2, (item, capsys.readouterr().err)
    return [item["label"] for item in run["commands"]]


def refused(action, run, folder, monkeypatch, capsys):
    """Whether the real command line refuses this action, so that leaving it out is right."""
    monkeypatch.setattr("paper2bench.executor_factory.build_executor", lambda **_: Worker())
    copy = folder.parent / f"copy-{time.monotonic_ns()}"
    shutil.copytree(folder, copy)
    with pytest.raises(SystemExit) as stopped:
        cli.main([action, "--run", run["id"], "--runs-dir", str(copy)])
    capsys.readouterr()
    return stopped.value.code == 2


def test_a_failed_run_can_be_tried_again_until_its_attempts_are_used(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    ident = execute(folder, Worker("failed"))
    run = find(folder, ident)
    assert run["attention"] == "The run failed. What it printed is in execution_result.json, in the folder of its last attempt."
    assert (folder / ident / "attempts" / run["attempts"][-1]["id"] / "execution_result.json").is_file()
    assert "stderr" not in (folder / ident / "evaluation_report.json").read_text()      # The report itself holds no output.
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]
    for _ in range(2):
        workflow.resume(ident, runs_dir=folder, executor=Worker("failed"))
    run = find(folder, ident)
    assert run["attention"].endswith("It has no attempts left, so start a new run.")
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Start a new run"]
    assert refused("resume", run, folder, monkeypatch, capsys)


@pytest.mark.parametrize("break_it, says, labels", [
    ("staging", "The run could not be prepared, so nothing was executed. Try again.", ["Show this run", "Try again"]),
    ("budget", "The run used up its budget, so nothing more was executed. Start a new run.", ["Show this run", "Start a new run"])])
def test_blocked_runs(tmp_path, monkeypatch, capsys, break_it, says, labels):
    folder = tmp_path / "runs"
    with monkeypatch.context() as patch:
        if break_it == "staging":
            patch.setattr(workflow, "read_json", lambda path, original=workflow.read_json: original(path) if "workspace" not in str(path) else [].pop())
        else:
            patch.setattr(RunJournal, "reserve", lambda *_: (_ for _ in ()).throw(JournalError("synthetic")))
        ident = execute(folder, Worker())
    run = find(folder, ident)
    assert (run["state"], run["attention"]) == ("blocked", says)
    assert check_commands(run, folder, monkeypatch, capsys) == labels


def test_unknown_outcomes(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    for worker in (Worker(breaks="during the job"), Worker(cleanup=False)):
        run = find(folder, execute(folder, worker))
        assert (run["state"], run["attention"]) == ("reconciling", "The outcome is unknown. Check the worker, then reconcile this run.")
        assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Check the worker"]
    sql(folder, "DELETE FROM events WHERE kind='job_intent' AND run_id=?", run["id"])     # As an earlier version could leave it.
    run = find(folder, run["id"])
    assert run["state"] == "reconciling" and "no job was recorded" in run["attention"]
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Start a new run"]
    assert refused("reconcile", run, folder, monkeypatch, capsys) and refused("resume", run, folder, monkeypatch, capsys)


def test_a_worker_that_fails_before_the_job_leaves_a_run_to_try_again(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    run = find(folder, execute(folder, Worker(breaks="before the job")))
    assert (run["state"], run["attempts"][0]["reason"]) == ("blocked", "backend_failed_before_job")
    assert run["attention"] == "The worker failed before it started a job, so nothing was executed. Check that the worker is available, then try again."
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]


@pytest.mark.parametrize("reason, says", [
    ("no_job_started", "No job was started on the worker, so nothing was executed. Try again."),
    ("interrupted_before_job", "The run was interrupted before it started a job, so nothing was executed. Try again.")])
def test_a_run_that_never_started_a_job_says_so(tmp_path, monkeypatch, capsys, reason, says):
    folder = tmp_path / "runs"
    ident = execute(folder, Worker(breaks="before the job"))
    sql(folder, "UPDATE attempts SET result=?", json.dumps({"reason": reason}))
    run = find(folder, ident)
    assert run["attention"] == says and runs_page._word(run) == "could not start"
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]


def test_an_error_after_the_job_is_not_blamed_on_the_submission(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    with monkeypatch.context() as patch:
        patch.setattr(workflow, "score", lambda *_: [].pop())
        ident = execute(folder, Worker())
    run = find(folder, ident)
    assert (run["state"], run["attempts"][0]["reason"]) == ("failed", "controller_error")
    assert run["attention"] == "The code ran, but an error in Paper2Bench stopped the run before its result was recorded. Try again."
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]


def test_stopping_a_run_that_nobody_is_watching(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    ident = execute(folder, Worker(breaks="during the job"))
    assert command("runs", "--runs-dir", str(folder)) == 0
    cli.main(["cancel", "--run", ident, "--runs-dir", str(folder)])
    run = find(folder, ident)
    assert (run["state"], run["attention"]) == ("cancellation_requested", "Stopping it was asked for, but the program that ran it has already ended. Check the worker.")
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Check the worker"]


def test_output_that_could_not_be_scored_is_pointed_out(tmp_path):
    folder = tmp_path / "runs"
    run = find(folder, execute(folder, Worker(predictions=["text"])))
    assert run["state"] == "succeeded" and run["evaluation"]["evaluation_status"] == "error"
    assert run["attention"].startswith("The code ran, but its output could not be scored.")


@pytest.mark.parametrize("state, job, says, labels", [
    ("pending", False, "The run was recorded but never started, and nothing will start it by itself. Start it, or stop it.", ["Show this run", "Start it", "Stop it"]),
    ("running", True, "Nothing was recorded for 5 hours, so the program that ran it has probably ended. Check the worker.", ["Show this run", "Check the worker"]),
    ("running", False, "It recorded no job. Check the worker to close it, then it can be tried again.", ["Show this run", "Check the worker"]),
    ("cancellation_requested", True, "Stopping it was asked for 5 hours ago and is not confirmed", ["Show this run", "Check the worker"]),
    ("cancellation_requested", False, "It recorded no job. Check the worker to close it.", ["Show this run", "Check the worker"])])
def test_a_run_whose_program_has_ended(tmp_path, monkeypatch, capsys, state, job, says, labels):
    folder = tmp_path / "runs"
    ident = execute(folder, Worker())
    sql(folder, "UPDATE runs SET state=?", state)
    if state == "pending":
        sql(folder, "DELETE FROM attempts")
    sql(folder, "UPDATE attempts SET state='submission_intent', result=NULL")
    if not job:
        sql(folder, "DELETE FROM events WHERE kind='job_intent'")
    fresh = find(folder, ident)
    assert fresh["active"] and fresh["attention"] is None       # It may still be at work: say nothing yet.
    assert check_commands(fresh, folder, monkeypatch, capsys) == ["Show this run", *(["Stop it"] if state != "cancellation_requested" else [])]
    run = find(folder, ident, at=later(5))
    assert says in run["attention"]
    assert check_commands(run, folder, monkeypatch, capsys) == labels


def test_a_state_of_a_later_version(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    ident = execute(folder, Worker())
    sql(folder, "UPDATE runs SET state='archived'")
    run = find(folder, ident)
    assert (run["state"], run["active"]) == ("archived", False) and "does not know the state" in run["attention"]
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run"]


def test_a_worker_supplied_by_a_program_is_not_offered_to_the_command_line(tmp_path):
    from test_workflow import FakeExecutor
    folder = tmp_path / "runs"
    run = find(folder, execute(folder, FakeExecutor(status="failed")))
    assert "in the Python program that started it" in run["attention"]
    assert [item["label"] for item in run["commands"]] == ["Show this run"]


# Protocol runs --------------------------------------------------------------------------------------

def protocol_run(tmp_path, worker, **task):
    from test_scientific_runs import make_task
    if not (tmp_path / "task").exists():
        make_task(tmp_path, **task)
    ident = execute(tmp_path / "runs", worker, tmp_path / "task", "reproduction/v1")
    return tmp_path / "runs", ident


def test_a_protocol_run_with_its_seeds(tmp_path, monkeypatch, capsys):
    folder, ident = protocol_run(tmp_path, Worker("failed", seeds={1}))
    found = document(folder, name=str(folder))
    parent = next(run for run in found["runs"] if run["id"] == ident)
    children = [run for run in found["runs"] if run["parent"] == ident]
    assert parent["children"] == [run["id"] for run in reversed(children)] and len(children) == 3
    assert (parent["state"], parent["attention"], parent["evaluation"]["scientific_reproduction"]) == ("succeeded", None, "fail")
    assert [(item["seed"], item["status"]) for item in parent["evaluation"]["seeds"]] == [(0, "succeeded"), (1, "failed"), (2, "succeeded")]
    assert {"label": "Seeds", "value": "0, 1, 2"} in parent["facts"]
    # Children run a frozen copy inside the runs folder. They are named after the task, not after the copy.
    assert {run["facts"][0]["value"] for run in found["runs"]} == {"task/task_manifest.json"}
    child = next(run for run in children if run["state"] == "failed")
    assert child["attention"] == "The run failed. A protocol run never repeats a seed. What it printed is in execution_result.json, in the folder of its last attempt."
    assert check_commands(child, folder, monkeypatch, capsys) == ["Show this run", "Show its protocol run"]
    assert ident in child["commands"][1]["command"]
    assert refused("resume", child, folder, monkeypatch, capsys)


def test_the_score_comes_first_under_its_own_name(tmp_path):
    """The list shows the first metric as the score. It must not be the number of samples, which is the same for a pass and a miss."""
    folder = tmp_path / "runs"
    passed, missed = (find(folder, execute(folder, Worker(predictions=values)))["evaluation"] for values in ((9, 11, 21), (0, 0, 0)))
    assert (passed["pass"], missed["pass"]) == (True, False)
    assert passed["metrics"][0] == {"name": "mean_squared_error", "value": 0} and missed["metrics"][0]["name"] == "mean_squared_error" and missed["metrics"][0]["value"] > 100
    assert [item["name"] for item in passed["metrics"]].count("mean_squared_error") == 1 and "value" not in [item["name"] for item in passed["metrics"]]


def test_a_seed_that_never_ran_leads_to_its_protocol_run(tmp_path, monkeypatch, capsys):
    folder, ident = protocol_run(tmp_path, Worker(breaks="before the job", seeds={1}))
    seed = next(run for run in document(folder, name=str(folder))["runs"] if run["parent"] == ident and run["state"] == "blocked")
    if find(folder, ident)["state"] == "succeeded":         # The protocol run went on without this seed and is complete.
        assert seed["attention"] == ("The worker failed before it started a job, so nothing was executed. "
                                     "Its protocol run is over, so correct the cause, then start a new protocol run.")
        sql(folder, "UPDATE runs SET state='blocked' WHERE id=?", ident)
        sql(folder, "UPDATE attempts SET state='blocked', result=? WHERE run_id=?", json.dumps({"report_data": {"orchestration_reason": "child_preflight_failed_before_submission"}}), ident)
        seed = find(folder, seed["id"])
    assert seed["attention"] == "The worker failed before it started a job, so nothing was executed. Try its protocol run again."
    assert check_commands(seed, folder, monkeypatch, capsys) == ["Show this run", "Try its protocol run again"]
    assert ident in seed["commands"][1]["command"]
    sql(folder, "UPDATE runs SET state='running' WHERE id=?", ident)        # The other seeds may still be at work.
    seed = find(folder, seed["id"])
    assert seed["attention"] == "The worker failed before it started a job, so nothing was executed. Open its protocol run."
    assert check_commands(seed, folder, monkeypatch, capsys) == ["Show this run", "Show its protocol run"]


def test_a_worker_that_failed_is_not_a_failed_submission(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    ident = execute(folder, Worker("failed"))
    sql(folder, "UPDATE attempts SET result=json_set(result, '$.report_data.execution', 'inconclusive')")
    run = find(folder, ident)
    assert run["attention"] == ("The worker failed, so the code never ran. The error is in execution_result.json, in the folder of its last attempt. "
                                "Check that the worker is available, then try again.")
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]


def test_a_measured_mean_is_listed_with_the_metrics(tmp_path):
    folder, ident = protocol_run(tmp_path, Worker())
    assert find(folder, ident)["evaluation"]["metrics"] == [{"name": "mean_squared_error (mean of 3 runs)", "value": 0}]


def test_a_seed_with_an_unknown_outcome_stops_its_protocol_run_for_good(tmp_path, monkeypatch, capsys):
    folder, ident = protocol_run(tmp_path, Worker(cleanup=False, seeds={1}))
    parent = find(folder, ident)
    assert parent["state"] == "reconciling" and parent["attempts"][0]["reason"] == "child_outcome_requires_reconciliation"
    assert parent["attention"] == "A child run has an unknown outcome. Check the worker, then start a new run."
    assert check_commands(parent, folder, monkeypatch, capsys) == ["Show this run", "Check the worker", "Start a new run"]
    assert refused("resume", parent, folder, monkeypatch, capsys)
    workflow.reconcile(ident, runs_dir=folder, executor=Worker())
    parent = find(folder, ident)
    assert parent["attention"] == "A child run ended without a record of the time it used, so this protocol run cannot continue. Start a new run."
    assert check_commands(parent, folder, monkeypatch, capsys) == ["Show this run", "Start a new run"]
    again = workflow.resume(ident, runs_dir=folder, executor=Worker())      # Allowed, but it stops at the same seed.
    assert again["orchestration_reason"] == "child_resource_usage_requires_reconciliation" and find(folder, ident)["attention"] == parent["attention"]


def test_a_protocol_run_that_can_go_on(tmp_path, monkeypatch, capsys):
    folder, ident = protocol_run(tmp_path, Worker(breaks="check 3"))     # The check before the second seed.
    run = find(folder, ident)
    assert run["attempts"][0]["reason"] == "child_preflight_failed_before_submission"
    assert run["attention"] == "The worker was not ready, so a seed could not start. Check that the worker is available, then try again."
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]
    assert workflow.resume(ident, runs_dir=folder, executor=Worker())["pass"]
    assert find(folder, ident)["attention"] is None


def test_a_protocol_run_after_a_copy_was_made_from_it(tmp_path, monkeypatch, capsys):
    folder, ident = protocol_run(tmp_path, Worker(breaks="check 3"))
    workflow.reproduce(ident, runs_dir=folder, executor=Worker())
    run = find(folder, ident)
    assert run["attention"] == "The worker was not ready, so a seed could not start. Check that the worker is available, then try again."
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]
    assert document(folder)["runs"][3]["facts"][0]["value"] == "task/task_manifest.json"


def test_an_interrupted_protocol_run(tmp_path, monkeypatch, capsys):
    from paper2bench import scientific_runs
    with monkeypatch.context() as patch:
        patch.setattr(scientific_runs, "_settle_parent", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        folder, ident = protocol_run(tmp_path, Worker())
    run = find(folder, ident)
    assert (run["state"], run["attempts"][0]["reason"]) == ("reconciling", "scientific_orchestration_interrupted")
    assert run["attention"] == "The protocol run was interrupted. Try again to run the seeds that are left."
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run", "Try again"]


def test_a_protocol_run_that_was_not_prepared(tmp_path, monkeypatch, capsys):
    from paper2bench import scientific_runs
    with monkeypatch.context() as patch:
        patch.setattr(scientific_runs, "_snapshot", lambda *_: (_ for _ in ()).throw(OSError("synthetic")))
        folder, ident = protocol_run(tmp_path, Worker())
    run = find(folder, ident)
    assert run["attention"] == ("The protocol run could not be prepared, so nothing was executed. "
                                "Check the task and its evaluation file, then run paper2bench execute again.")
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run"]
    assert refused("resume", run, folder, monkeypatch, capsys) and refused("reproduce", run, folder, monkeypatch, capsys)


@pytest.mark.parametrize("reason, says, labels", [
    ("aggregate_resource_budget_exhausted", "Allow more time in the runtime configuration, then start a new run.", ["Show this run", "Start a new run"]),
    ("scientific_measurements_violate_protocol", "Review the protocol", ["Show this run"])])
def test_other_reasons_a_protocol_run_stops(tmp_path, monkeypatch, capsys, reason, says, labels):
    folder, ident = protocol_run(tmp_path, Worker())
    sql(folder, "UPDATE runs SET state='blocked' WHERE id=?", ident)
    sql(folder, "UPDATE attempts SET state='blocked', result=? WHERE run_id=?", json.dumps({"report_data": {"orchestration_reason": reason}}), ident)
    run = find(folder, ident)
    assert says in run["attention"] and run["attempts"][0]["reason"] == reason
    assert check_commands(run, folder, monkeypatch, capsys) == labels


@pytest.mark.parametrize("state, says, labels", [
    ("pending", "never started", ["Show this run", "Stop it"]),
    ("running", "has probably ended. Try again to run the seeds that are left.", ["Show this run", "Try again"]),
    ("cancellation_requested", "nothing is left to stop", ["Show this run"])])
def test_a_protocol_run_whose_program_has_ended(tmp_path, monkeypatch, capsys, state, says, labels):
    folder, ident = protocol_run(tmp_path, Worker())
    sql(folder, "UPDATE runs SET state=? WHERE id=?", state, ident)
    sql(folder, "UPDATE attempts SET state='submission_intent', result=NULL WHERE run_id=?", ident)
    assert find(folder, ident)["attention"] is None
    run = find(folder, ident, at=later())
    assert says in run["attention"]
    assert check_commands(run, folder, monkeypatch, capsys) == labels


# Model runs ------------------------------------------------------------------------------------------

def test_a_model_run_written_by_the_command_line_scope(tmp_path, monkeypatch, capsys):
    from test_generation import profile
    folder = tmp_path / "runs"
    with durable_runtime_scope(profile(), runs_dir=folder) as context:
        context.ledger.settle(context.ledger.reserve("author", 10, 5), 4, 2)
        working, = document(folder)["runs"]
    done, = document(folder)["runs"]
    assert (working["state"], working["attention"], [item["label"] for item in working["commands"]]) == ("running", None, ["Show this run", "Stop it"])
    assert (done["kind"], done["state"], done["attention"], done["evaluation"]) == ("authoring", "succeeded", None, None)
    assert done["facts"] == [{"label": "Runtime profile", "value": "generation-fixture"}]
    assert [(item["name"], item["label"], item["limit"], item["used"], item["reserved"]) for item in done["budget"]][:3] == [
        ("authoring.input_tokens", "Authoring: input tokens", 10000, 4, 0), ("authoring.output_tokens", "Authoring: output tokens", 10000, 2, 0),
        ("authoring.requests", "Authoring: model requests", 30, 1, 0)]
    assert command("runs", "--runs-dir", str(folder)) == 0
    assert f"{done['id']}   now  not scored  authoring, generation-" in capsys.readouterr().out


@pytest.mark.parametrize("error, held, says", [
    (ValueError("x"), False, "The run stopped before it finished. It cannot continue, so start the command again."),
    ("budget", False, "The model budget ran out before the work was finished. Allow more in the runtime configuration, then start the command again."),
    (RuntimeError("x"), True, "A model call ended without a known result, so what it used is not known and this run cannot continue. "
                              "Check the usage page of your provider, then start the command again.")])
def test_model_runs_that_stopped(tmp_path, monkeypatch, capsys, error, held, says):
    from test_generation import profile
    folder = tmp_path / "runs"
    with pytest.raises((ValueError, RuntimeError)):
        with durable_runtime_scope(profile(), runs_dir=folder) as context:
            if error == "budget":
                context.ledger.reserve("author", 10 ** 6, 5)
            if held:
                context.ledger.reserve("author", 10, 5)
            raise error
    run, = document(folder, name=str(folder))["runs"]
    assert (run["state"], run["attention"]) == ("reconciling" if held else "failed", says)
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run"]
    assert all(refused(action, run, folder, monkeypatch, capsys) for action in ("resume", "reproduce"))


def test_a_drafting_run_keeps_its_finished_steps(tmp_path, monkeypatch, capsys):
    from test_generation import failed_run, stranded_attempt
    _, record = failed_run(tmp_path, monkeypatch)
    folder = tmp_path / "runs"
    run = find(folder, record["id"])
    assert (run["state"], run["attention"]) == ("failed", "The run stopped before it finished. Try again: finished steps are kept.")
    facts = {item["label"]: item["value"] for item in run["facts"]}
    assert facts["Task"] == "study" and facts["Model"] == "fixture-model" and facts["Runtime profile"] == "generation-fixture"
    assert [item["label"] for item in run["commands"]] == ["Show this run", "Try again"]
    with monkeypatch.context() as patch:
        patch.setattr("paper2bench.generation.pipeline_identity", lambda: "b" * 64)
        changed = find(folder, record["id"])
        assert changed["attention"] == "The run stopped before it finished. Paper2Bench has changed since then, so it cannot continue. Start the command again."
        assert [item["label"] for item in changed["commands"]] == ["Show this run"] and refused("resume", run, folder, monkeypatch, capsys)
    stranded_attempt(tmp_path, record["id"])
    run = find(folder, record["id"], at=later())
    assert run["attention"].endswith("has probably ended. Try again: finished steps are kept.")
    cli.main(shlex.split(run["commands"][1]["command"])[1:])
    assert find(folder, record["id"])["state"] == "succeeded"
    capsys.readouterr()


# The command, in a terminal and through a pipe --------------------------------------------------------

def test_the_table_fits_80_columns_with_long_and_wide_names(tmp_path, capsys):
    journal = RunJournal(tmp_path / "runs")
    names = ["a-very-long-name-for-a-task-that-goes-on-and-on-and-on", "短い名前ではないとても長い課題の名前です" * 3, "fit", "e\u0301" * 60]
    ids = [journal.create({"kind": "execution", "task": f"/home/person/{name}/task_manifest.json", "seed": 12345}) for name in names]
    journal.create({"kind": "execution"}, parent_run="gone")
    sql(journal.root, "UPDATE runs SET state='cancellation_requested' WHERE id=?", ids[0])
    sql(journal.root, "UPDATE runs SET state='failed' WHERE id=?", ids[1])
    assert command("runs", "--runs-dir", str(journal.root)) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    table = out.split("Needs attention")[0].splitlines()
    assert max(map(runs_page._width, table)) <= 80
    rows = {line[:32]: line for line in table[3:] if line}
    assert all(ident in rows for ident in ids)          # Whole IDs: every other command needs them.
    assert rows[ids[0]].endswith("..., seed 12345") and rows[ids[2]].endswith("  fit, seed 12345")
    waiting = out.split("Needs attention")[1]
    assert (f"{ids[1]} failed The run failed. What it printed is in execution_result.json, in the folder of its last attempt. "
            f"Try again: paper2bench resume --run {ids[1]} --runs-dir ") in " ".join(waiting.split())
    assert max(len(line) for line in waiting.splitlines() if "paper2bench" not in line) <= 80


def test_the_table_uses_the_words_of_the_page(example_record, capsys):
    """A run that finished without a pass must not read as a success in either place."""
    page = (ROOT / "paper2bench/templates/runs.html").read_text(encoding="utf-8")
    words = set(re.findall(r'"(?:good|warn|bad|busy|calm)", "\w+", "([^"]*)"', page.split("const SIGNALS = {")[1].split("};")[0]))
    not_started = set(re.findall(r'"(\w+)"', page.split("const NOT_STARTED = new Set([")[1].split("]")[0]))
    reasons = page.split("const REASONS = {")[1].split("};")[0]
    assert not_started == runs_page._NOT_STARTED
    assert all(re.search(rf"\b{reason}: \"", reasons) for reason in not_started | {"controller_error", "child_resource_usage_requires_reconciliation"})
    missed = execute(example_record, Worker(predictions=(0, 0, 0)))
    assert find(example_record, missed)["state"] == "succeeded"
    assert {runs_page._word(run) for run in document(example_record)["runs"]} <= words | {"not started yet", "stopping"}
    assert command("runs", "--runs-dir", str(example_record)) == 0
    out = capsys.readouterr().out
    assert "succeeded" not in out and f"{missed}   now  did not pass     linear-fit" in out
    for chosen, count in (("did not pass", 1), ("passed", 5), ("succeeded", 6)):       # Either name selects.
        assert command("runs", "--runs-dir", str(example_record), "--state", chosen, "--json") == 0
        assert len(json.loads(capsys.readouterr().out)["runs"]) == count, chosen


def test_only_a_terminal_gets_colour(example_record, capsys, monkeypatch):
    for variable in ("NO_COLOR", "COLUMNS"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    command("runs", "--runs-dir", str(example_record))
    out = capsys.readouterr().out
    assert "\x1b[31mfailed" in out and set(re.findall(r"\x1b\[32m([a-z ]*\w)", out)) == {"passed"}        # Green is for a pass only.
    monkeypatch.setenv("NO_COLOR", "1")
    command("runs", "--runs-dir", str(example_record))
    assert "\x1b" not in capsys.readouterr().out


def test_limit_and_state_say_what_was_left_out(example_record, capsys, monkeypatch):
    class Then(datetime):          # The example's own time. A day later more of its runs have gone quiet.
        @classmethod
        def now(cls, zone=None):
            return datetime.fromisoformat(SOON.replace("Z", "+00:00"))
    monkeypatch.setattr(runs_page, "datetime", Then)
    assert command("runs", "--runs-dir", str(example_record), "--limit", "2") == 0
    out = capsys.readouterr().out
    assert out.startswith("12 runs in runs: 2 active, 4 need attention\n") and "The newest 2 of 12. Use --limit 10 to see more.\n" in out
    assert "2 more need attention." in out
    assert command("runs", "--runs-dir", str(example_record), "--state", "failed", "--json", "--limit", "1") == 0
    found = json.loads(capsys.readouterr().out)
    assert [run["state"] for run in found["runs"]] == ["failed"] and found["totals"]["runs"] == 12
    assert command("runs", "--runs-dir", str(example_record), "--state", "lost") == 0
    assert "No run is in the state lost. States here: blocked, cancelled," in capsys.readouterr().out
    with pytest.raises(SystemExit):
        command("runs", "--limit", "0")


def test_an_empty_record_says_how_to_start(tmp_path, capsys):
    RunJournal(tmp_path / "runs")
    assert command("runs", "--runs-dir", str(tmp_path / "runs")) == 0
    assert capsys.readouterr().out == "0 runs in runs: 0 active, 0 need attention\nStart one with: paper2bench execute --task FOLDER\n"


def test_the_page_holds_the_document_and_goes_outside_the_runs_folder(example_record, tmp_path, monkeypatch, capsys):
    templates = tmp_path / "templates"
    templates.mkdir()
    monkeypatch.setattr(page_module, "TEMPLATES", templates)
    (templates / "page.css").write_text("body{color:red}")
    target = tmp_path / "pages" / "runs.html"
    assert command("runs", "--runs-dir", str(example_record), "--html", str(target)) == 2      # No template: one line, no traceback.
    assert capsys.readouterr().err.count("\n") == 1
    (templates / "runs.html").write_text('<meta content="{{PAGE_POLICY}}"><title>{{PAGE_TITLE}}</title><style>/*PAGE_CSS*/</style>'
                                         '<script type="application/json" id="data">{{PAGE_DATA}}</script><script>show()</script>')
    before = snapshot(example_record)
    assert command("runs", "--runs-dir", str(example_record), "--html", str(target), "--json") == 0
    out, err = capsys.readouterr()
    page = target.read_text(encoding="utf-8")
    assert json.loads(page.split('id="data">')[1].split("</script>")[0]) == json.loads(out)
    assert "<title>Runs in runs</title>" in page and err == f"Wrote {target} with all 12 runs. It is a snapshot: run this again for a new one.\n"
    (tmp_path / "link").symlink_to(example_record)
    for place in (example_record / "runs.sqlite3", example_record / "page.html", example_record / "new" / "page.html", tmp_path / "link" / "page.html", example_record):
        assert command("runs", "--runs-dir", str(example_record), "--html", str(place)) == 2
        assert capsys.readouterr().err.count("\n") == 1
    assert snapshot(example_record) == before
    monkeypatch.setattr(page_module, "MAX_PAGE_BYTES", 5000)
    assert command("runs", "--runs-dir", str(example_record), "--html", str(target)) == 2
    assert "Use --limit to leave out older runs" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == page       # The earlier page is still whole.


@pytest.mark.parametrize("typed, shared", [("./runs", "runs"), ("runs", "runs"), ("work/runs", "work/runs"), ("../runs", "../runs"), ("a/b/c/runs", "runs"), (".", "."),
                                           ("~/runs", "~/runs"), ("~/work/my runs", "~/work/my runs"), ("~/a/b/runs", "runs"), ("/data/runs", "/data/runs"),
                                           ("/data/team/project/runs", "runs"), ("/home/somebody/runs", "runs"), ("/Users/somebody/runs", "runs")])
def test_a_shared_document_does_not_show_where_the_folder_is(typed, shared, monkeypatch):
    monkeypatch.setenv("HOME", "/srv/person")
    assert runs_page._shared_folder(typed) == shared
    assert runs_page._shared_folder(typed.replace("~", "/srv/person")) == shared


def test_folders_with_spaces_can_be_pasted(example_record, tmp_path):
    run = document(example_record, name="~/work/my runs; rm x")["runs"][0]
    assert run["commands"][0]["command"].endswith(" --runs-dir ~/'work/my runs; rm x'")
    assert document(example_record, name="~/work/my runs")["journal"] == "my runs"


def test_every_offered_command_is_known_to_the_real_parser(example_record, monkeypatch):
    parsed = []
    monkeypatch.chdir(example_record.parent)
    for name in ("status", "resume", "reconcile", "cancel", "reproduce"):       # Parse and find the run as always, then do nothing.
        monkeypatch.setattr(cli_runtime, name, lambda args: cli_runtime._journal(args) and parsed.append(args))
    commands = [item["command"] for at in (SOON, "2027-12-25T05:20:00Z") for run in document(example_record, at=at)["runs"] for item in run["commands"]]
    sql(example_record, "UPDATE runs SET spec=json_set(spec, '$.max_attempts', 1)")       # Nothing left to try: these need a new run.
    commands += [item["command"] for run in document(example_record, at=SOON)["runs"] for item in run["commands"]]
    for text in commands:
        cli.main(shlex.split(text)[1:])
    assert {args.command for args in parsed} >= {"status", "resume", "reconcile", "cancel", "reproduce"}
    assert all(args.runs_dir == "runs" and len(args.run) == 32 for args in parsed)


SCRIPT = "import argparse, sys; from paper2bench.runs_page import add_runs_parser as add; p = argparse.ArgumentParser(); add(p.add_subparsers()); a = p.parse_args(); sys.exit(a.func(a))"


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_a_pipe_that_closes_early_and_a_narrow_character_set(tmp_path, encoding):
    journal = RunJournal(tmp_path / "runs")
    write_rows(journal, [("failed", json.dumps({"kind": "execution", "task": "/x/課題/task_manifest.json"}), None, "{}")] * 2000)
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": encoding}
    words = [sys.executable, "-c", SCRIPT, "runs", "--runs-dir", str(journal.root)]
    reader = subprocess.Popen([*words, "--json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment)
    assert reader.stdout.readline() == b"{\n"
    reader.stdout.close()
    assert (reader.wait(60), reader.stderr.read()) == (0, b"")
    reader.stderr.close()
    done = subprocess.run([*words, "--json"], capture_output=True, env=environment, check=True)
    assert json.loads(done.stdout)["runs"][0]["facts"][0]["value"] == "課題/task_manifest.json"
    table = subprocess.run(words, capture_output=True, env=environment, check=True)
    assert table.stderr == b"" and b"\x1b" not in table.stdout


@pytest.mark.parametrize("protocol", [False, True])
def test_a_changed_scorer_needs_a_fresh_start(tmp_path, monkeypatch, capsys, protocol):
    from paper2bench.methods import SCORER_PROTOCOLS
    folder, ident = protocol_run(tmp_path, Worker(breaks="check 3")) if protocol else (tmp_path / "runs", execute(tmp_path / "runs", Worker("failed")))
    assert "scorer" not in find(folder, ident)["attention"]
    monkeypatch.setitem(SCORER_PROTOCOLS, "linear_predictions/v1", "a later protocol")
    run = find(folder, ident)
    assert run["attention"].endswith("The scorer has changed since this run, so use paper2bench execute to run it again.")
    assert check_commands(run, folder, monkeypatch, capsys) == ["Show this run"]
    assert refused("resume", run, folder, monkeypatch, capsys) and refused("reproduce", run, folder, monkeypatch, capsys)

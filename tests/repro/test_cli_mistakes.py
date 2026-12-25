"""Ordinary mistakes on the command line get a message that says what to change."""

from __future__ import annotations

import json

import pytest

from paper2bench.repro.cli import main
from paper2bench.repro.demo import PAPER, create_demo
from paper2bench.repro.engine import Engine

from .test_remote import submit as submit_remote


def last_error(capsys):
    return json.loads(capsys.readouterr().err.strip().splitlines()[-1])


# A mistyped --state must not turn into a new, empty and plausible state.


@pytest.mark.parametrize(
    "command",
    [
        ["runs"],
        ["worker", "--once"],
        ["report", "a" * 32],
        ["inspect", "a" * 32],
        ["cancel", "a" * 32],
        ["resume", "a" * 32],
        ["budget", "shared"],
        ["run", "a" * 64, "--key", "k"],
        ["submit", "a" * 64, "--key", "k"],
        ["benchmark", "a" * 64, "--key", "k"],
        ["study", "a" * 64, "--key", "k"],
        ["export", "a" * 32, "out.zip"],
    ],
    ids=lambda command: command[0],
)
def test_mistyped_state_folder_is_reported_and_not_created(tmp_path, capsys, command):
    state = tmp_path / "mistyped"
    assert main(["--state", str(state), *command]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--state" in captured.err and str(state) in captured.err
    assert not state.exists()


def test_folder_that_holds_no_state_is_not_filled_with_one(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("my own folder")
    assert main(["--state", str(tmp_path), "runs"]) == 2
    assert "--state" in last_error(capsys)["detail"]
    assert [item.name for item in tmp_path.iterdir()] == ["notes.txt"]


def test_first_commands_still_create_the_state(tmp_path, capsys):
    source = tmp_path / "paper.md"
    source.write_text(PAPER)
    state = tmp_path / "new" / "state"
    assert main(["--state", str(state), "ingest", str(source)]) == 0
    assert main(["--state", str(state), "runs"]) == 0
    assert capsys.readouterr().out.endswith("[]\n")


# Workers run for days. They print what they did, not every look at the queue.


def printed(text):
    decoder, values, text = json.JSONDecoder(), [], text.strip()
    while text:
        value, end = decoder.raw_decode(text)
        values.append(value)
        text = text[end:].lstrip()
    return values


def stop_after(monkeypatch, polls):
    waits = []

    def sleep(_):
        waits.append(1)
        if len(waits) == polls:
            raise KeyboardInterrupt

    monkeypatch.setattr("paper2bench.repro._cli.time.sleep", sleep)


def test_worker_does_not_print_runs_that_belong_to_other_workers(tmp_path, monkeypatch, capsys):
    engine = Engine(tmp_path / "state")
    remote = submit_remote(engine, "remote")
    elsewhere = engine.submit(create_demo(engine), "running-elsewhere")
    engine.runs.claim(elsewhere["run_id"], "another-worker", 3600)
    mine = engine.submit(create_demo(engine), "mine")
    stop_after(monkeypatch, 5)
    assert main(["--state", str(engine.root), "worker"]) == 130
    values = printed(capsys.readouterr().out)
    assert [(value["run_id"], value["state"]) for value in values] == [
        (mine["run_id"], "completed")
    ]
    assert engine.runs.get_run(remote["run_id"])["state"] == "queued"


def test_idle_remote_worker_prints_only_when_something_changes(tmp_path, monkeypatch, capsys):
    outcomes = [
        {"state": "idle"},
        {"state": "idle"},
        {"state": "error", "error": "remote_outcome_unknown"},
        {"state": "error", "error": "remote_outcome_unknown"},
        {"state": "completed", "run_id": "1" * 32, "run_state": "completed"},
        {"state": "completed", "run_id": "2" * 32, "run_state": "completed"},
        {"state": "idle"},
        {"state": "idle"},
    ]
    pending = iter(outcomes)
    monkeypatch.setenv("P2B_WORKER_TOKEN", "worker-secret")
    monkeypatch.setattr(
        "paper2bench.repro._cli.DockerRunner.resolve_image", lambda self, reference: reference
    )
    monkeypatch.setattr(
        "paper2bench.repro.remote_client.WorkerClient.run_once", lambda self, **_: next(pending)
    )
    stop_after(monkeypatch, len(outcomes))
    arguments = ["remote-worker", "--url", "http://127.0.0.1:1", "--worker-id", "worker-a"]
    arguments += ["--token-env", "P2B_WORKER_TOKEN", "--spool", str(tmp_path / "spool")]
    arguments += ["--image", "sha256:" + "a" * 64]
    assert main(arguments) == 130
    assert printed(capsys.readouterr().out) == [outcomes[i] for i in (0, 2, 4, 5, 6)]


# The server's settings come from the environment, so its messages must name them.


@pytest.mark.parametrize(
    "token,workers,expected",
    [
        (None, None, "PAPER2BENCH_SERVER_TOKEN"),
        ("two words", None, "PAPER2BENCH_SERVER_TOKEN"),
        ("admin-secret", "{not json", "PAPER2BENCH_WORKERS"),
        ("admin-secret", '["worker-a"]', "PAPER2BENCH_WORKERS"),
        ("admin-secret", '{"worker-a": "P2B_UNSET_WORKER_TOKEN"}', "worker-a"),
        ("admin-secret", '{"worker-a": "PAPER2BENCH_SERVER_TOKEN"}', "distinct"),
    ],
)
def test_serve_names_the_setting_that_is_wrong_and_no_secret(
    tmp_path, monkeypatch, capsys, token, workers, expected
):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.setattr(uvicorn, "run", lambda *_, **__: pytest.fail("server started"))
    for name, value in (
        ("PAPER2BENCH_SERVER_TOKEN", token),
        ("PAPER2BENCH_WORKERS", workers),
        ("P2B_UNSET_WORKER_TOKEN", None),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert main(["--state", str(tmp_path / "state"), "serve"]) == 2
    captured = capsys.readouterr()
    assert expected in captured.err
    assert "admin-secret" not in captured.err and "two words" not in captured.err


def test_serve_without_the_api_packages_says_what_to_install(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert main(["--state", str(tmp_path / "state"), "serve"]) == 2
    assert "repro-api" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command,expected",
    [
        (["budget", "unknown"], "budget not found"),
        (["budget-create", "shared", "--calls", "9", "--output-tokens", "9"], "different limits"),
        (["dataset", "DIRECTORY"], "directory"),
    ],
    ids=["unknown-budget", "changed-budget", "folder-as-file"],
)
def test_refused_budgets_and_files_say_why(tmp_path, capsys, command, expected):
    engine = Engine(tmp_path / "state")
    engine.budgets.create("shared", 1, 1)
    command = [str(tmp_path) if item == "DIRECTORY" else item for item in command]
    assert main(["--state", str(engine.root), *command]) == 2
    assert expected in capsys.readouterr().err


def test_damaged_state_database_is_named_as_the_problem(tmp_path, capsys):
    engine = Engine(tmp_path / "state")
    (engine.root / "runs.sqlite3").write_bytes(b"not a database" * 1000)
    assert main(["--state", str(engine.root), "runs"]) == 2
    assert "not a database" in last_error(capsys)["detail"]

"""Ordinary mistakes on the command line get a message that says what to change."""

from __future__ import annotations

import json

import pytest

from paper2bench.repro.cli import main
from paper2bench.repro.demo import PAPER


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

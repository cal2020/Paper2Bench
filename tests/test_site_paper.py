"""The commands and the pinned folder on the public case study must work with this checkout."""
import argparse
import json
from pathlib import Path
import re
import shlex

import pytest

from paper2bench import cli
from paper2bench.executor_factory import build_executor

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/site-paper.jsx").read_text(encoding="utf-8")
RECEIPT = json.loads((ROOT / "docs/results/adam-counterexample.json").read_text(encoding="utf-8"))
COMMANDS = re.findall(r"'(paper2bench [^']+)'", PAGE)
STAGED_IMAGE = re.search(r"PAPER_STAGED_IMAGE = '([^']+)'", PAGE).group(1)


class _Parsed(BaseException):
    """Leaves the program as soon as the arguments are read. Not an Exception, so no handler can swallow it."""


def _parse(command):
    """Send a command through the real parser. It must never reach the command itself, which may start a container."""
    read = argparse.ArgumentParser.parse_args

    def stop(parser, *args, **kwargs):
        raise _Parsed(read(parser, *args, **kwargs))

    program, *arguments = shlex.split(command)
    assert program == "paper2bench"
    with pytest.MonkeyPatch.context() as patch, pytest.raises(_Parsed) as parsed:
        patch.setattr(argparse.ArgumentParser, "parse_args", stop)
        cli.main(arguments)
    return parsed.value.args[0]


def _run(capsys, monkeypatch, command):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("PAPER2BENCH_RUNTIME_CONFIG", raising=False)
    cli.main(shlex.split(command)[1:])
    return json.loads(capsys.readouterr().out)


def test_page_lists_both_checks_and_the_status_command():
    assert [command.split()[1] for command in COMMANDS] == ["validate", "validate-protocol", "status"]


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_on_the_page_is_accepted_by_the_parser(command):
    assert _parse(command).command == command.split()[1]


@pytest.mark.parametrize("image", [STAGED_IMAGE, RECEIPT["execution"]["image_id"]])
def test_run_command_names_the_chosen_image_and_the_recorded_task(image):
    # The page adds the image to the command in the receipt, which names none.
    recorded = RECEIPT["reproduction"]["command"]
    assert "--execution-image" not in recorded
    args = _parse(recorded + " --execution-image " + image)
    assert args.execution_image == image
    assert args.evaluation_profile == "reproduction/v1"
    for path in (args.task, args.evaluation_bundle):
        assert (ROOT / path).is_file()
    status = _parse(COMMANDS[2])
    assert status.runs_dir == args.runs_dir


def test_an_option_the_program_does_not_have_is_noticed(capsys):
    with pytest.raises(SystemExit):
        _parse(RECEIPT["reproduction"]["command"] + " --image " + STAGED_IMAGE)
    assert "--image" in capsys.readouterr().err


def test_both_checks_run_without_docker_and_print_what_the_page_says(capsys, monkeypatch):
    task = _run(capsys, monkeypatch, COMMANDS[0])
    assert task["schema_valid"] is True and task["readiness"] == "ready"
    protocol = _run(capsys, monkeypatch, COMMANDS[1])
    assert protocol["protocol_sha256"] == RECEIPT["execution"]["protocol_sha256"]


def test_unnamed_image_falls_back_to_the_tag_the_page_names():
    assert build_executor().image == STAGED_IMAGE

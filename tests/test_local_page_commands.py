"""The commands that write the two local pages."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from paper2bench.bundles import BundleError, validate_task
from paper2bench.cli import main
from paper2bench.cli_runtime import output_file

FIXTURES = Path(__file__).parent / "fixtures"


def page_data(path):
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', path.read_text(encoding="utf-8"), re.S)[1])


@pytest.fixture
def task(tmp_path):
    return Path(shutil.copytree(FIXTURES / "review/task", tmp_path / "task"))


def test_check_draft_writes_the_same_findings_to_the_report_and_the_page(task, tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["check-draft", "--task", str(task), "--html", str(tmp_path / "check.html"), "-o", str(tmp_path / "check.json")])
    assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out)["page"] == str(tmp_path / "check.html")
    report, shown = json.loads((tmp_path / "check.json").read_text()), page_data(tmp_path / "check.html")
    assert [item["message"] for item in shown["findings"]] == [item["message"] for item in report["findings"]] != []


@pytest.mark.parametrize("name", ["task_config.yaml", "instruction.txt", "instruction_gt.txt"])
def test_the_page_never_replaces_the_draft_it_describes(task, tmp_path, name, capsys):
    before = (task / name).read_bytes()
    with pytest.raises(SystemExit) as stopped:
        main(["check-draft", "--task", str(task), "--html", str(task / name), "-o", str(tmp_path / "check.json")])
    assert stopped.value.code == 2 and (task / name).read_bytes() == before


@pytest.mark.parametrize("other", ["-o", "--markdown"])
def test_the_page_never_replaces_another_output_of_the_same_call(task, tmp_path, other, capsys):
    (tmp_path / "link").symlink_to(tmp_path)
    same = tmp_path / "check.out"
    words = ["-o", str(same)] if other == "-o" else ["-o", str(tmp_path / "check.json"), "--markdown", str(same)]
    for page in (same, tmp_path / "link" / "check.out"):       # Neither exists yet, so there is no file to compare with.
        with pytest.raises(SystemExit) as stopped:
            main(["check-draft", "--task", str(task), "--html", str(page), *words])
        assert stopped.value.code == 2 and not same.exists()
        assert f"--html {page} is also the file for {'--output' if other == '-o' else other}; choose another name" in capsys.readouterr().err


@pytest.fixture
def words_for(task, tmp_path):
    """The words of both commands that write a page, for a given place."""
    from paper2bench.journal import RunJournal
    RunJournal(tmp_path / "runs")
    return {"check-draft": lambda place: ["check-draft", "--task", str(task), "-o", str(tmp_path / "check.json"), "--html", str(place)],
            "runs": lambda place: ["runs", "--runs-dir", str(tmp_path / "runs"), "--html", str(place)]}


@pytest.mark.parametrize("name", ["check-draft", "runs"])
def test_a_page_never_replaces_a_device_or_a_pipe(words_for, tmp_path, name, capsys):
    """With the rights of the superuser, as in many containers, --html /dev/null would remove that device for everyone."""
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(SystemExit) as stopped:
        main(words_for[name](tmp_path / "pipe"))
    assert stopped.value.code == 2 and (tmp_path / "pipe").is_fifo()
    assert "is not a regular file" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["-o", "--markdown"])
def test_a_report_never_replaces_a_device_or_a_pipe(task, tmp_path, option, capsys):
    os.mkfifo(tmp_path / "pipe")
    words = ["-o", str(tmp_path / "pipe")] if option == "-o" else ["-o", str(tmp_path / "check.json"), "--markdown", str(tmp_path / "pipe")]
    with pytest.raises(SystemExit) as stopped:
        main(["check-draft", "--task", str(task), *words])
    assert stopped.value.code == 2 and (tmp_path / "pipe").is_fifo() and not (tmp_path / "check.json").exists()
    assert "is not a regular file" in capsys.readouterr().err


def test_a_file_that_may_be_written_needs_no_right_to_its_folder(tmp_path, monkeypatch):
    """/dev/stdout is such a file for everybody but root: it can be written, and no file can be made beside it."""
    written = tmp_path / "written.txt"
    written.touch()
    allowed = os.access
    monkeypatch.setattr(os, "access", lambda path, mode, **more: Path(path) != tmp_path and allowed(path, mode, **more))
    assert output_file("--output", written, in_place=True) == written
    with pytest.raises(ValueError, match="no permission to write in"):
        output_file("--output", written)                                      # Another file takes its place, beside it first.
    with pytest.raises(ValueError, match="no permission to write in"):
        output_file("--output", tmp_path / "new.txt", in_place=True)


def test_a_step_that_writes_into_its_file_can_still_print_it(task):
    done = subprocess.run([sys.executable, "-m", "paper2bench", "render", "--config", str(task / "task_config.yaml"), "-o", "/dev/stdout"],
                          cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.startswith("You are a research agent"), done.stderr


@pytest.mark.parametrize("name", ["check-draft", "runs"])
def test_a_page_takes_the_place_of_a_link_and_leaves_its_target_alone(words_for, tmp_path, name):
    (tmp_path / "notes.txt").write_text("mine")
    (tmp_path / "page.html").symlink_to(tmp_path / "notes.txt")
    try:
        main(words_for[name](tmp_path / "page.html"))
    except SystemExit as stopped:
        assert stopped.code in (0, 1)       # 1: the draft has findings.
    assert (tmp_path / "notes.txt").read_text() == "mine"
    assert not (tmp_path / "page.html").is_symlink() and page_data(tmp_path / "page.html")


@pytest.mark.parametrize("name", ["check-draft", "runs"])
def test_an_empty_name_for_the_page_is_not_ignored(words_for, name, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(words_for[name](""))
    assert stopped.value.code == 2 and "--html is empty" in capsys.readouterr().err


def test_a_task_that_lists_the_review_page_is_refused(tmp_path):
    source = Path(__file__).parents[1] / "examples/tasks/linear-fit"
    shutil.copytree(source, tmp_path / "fit")
    (tmp_path / "fit/grounding").mkdir()
    (tmp_path / "fit/grounding/review.html").write_text("the paper's results", encoding="utf-8")
    manifest_path = tmp_path / "fit/task_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    import hashlib
    manifest["files"]["grounding/review.html"] = hashlib.sha256(b"the paper's results").hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError):
        validate_task(manifest_path)


def test_runs_page_is_written_outside_the_record(tmp_path, capsys):
    from paper2bench.journal import RunJournal
    RunJournal(tmp_path / "runs").create({"kind": "execution", "task": "/home/someone/tasks/fit/task_manifest.json"}, limits={"wall_seconds": 5})
    main(["runs", "--runs-dir", str(tmp_path / "runs"), "--html", str(tmp_path / "runs.html")])
    page = (tmp_path / "runs.html").read_text(encoding="utf-8")
    assert page_data(tmp_path / "runs.html")["totals"]["runs"] == 1 and "/home/someone" not in page

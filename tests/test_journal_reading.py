"""Opening a run journal to read it: nothing is created, written or left behind."""
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from paper2bench import mcp_server, workflow
from paper2bench.journal import JournalError, RunJournal

ROOT = Path(__file__).resolve().parents[1]


def contents(folder):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in Path(folder).iterdir()}


def example(folder):
    journal = RunJournal(folder)
    parent = journal.create({"kind": "scientific"}, limits={"wall_seconds": 5})
    child = journal.create({"kind": "execution"}, parent_run=parent)
    return journal, parent, child


def test_reading_returns_the_same_as_the_writer_and_leaves_the_folder_alone(tmp_path):
    journal, parent, child = example(tmp_path)
    before = contents(tmp_path)
    reader = RunJournal(tmp_path, read_only=True)
    assert reader.summaries() == journal.summaries()
    assert reader.get(parent) == journal.get(parent)
    assert reader.events(parent) == journal.events(parent)
    assert [item["id"] for item in reader.children(parent)] == [child]
    assert contents(tmp_path) == before


@pytest.mark.parametrize("operation", [
    lambda path: RunJournal(path, read_only=True),
    lambda path: workflow.resume("a" * 32, runs_dir=path),
    lambda path: workflow.reproduce("a" * 32, runs_dir=path),
    lambda path: workflow.reconcile("a" * 32, runs_dir=path),
])
def test_a_mistyped_folder_is_an_error_and_is_not_created(tmp_path, operation):
    with pytest.raises(JournalError, match="No run journal"):
        operation(tmp_path / "typo")
    assert list(tmp_path.iterdir()) == []


def test_every_change_is_refused(tmp_path):
    _, parent, _ = example(tmp_path)
    before = contents(tmp_path)
    reader = RunJournal(tmp_path, read_only=True)
    for change in (lambda: reader.create({}), lambda: reader.request_cancel(parent),
                   lambda: reader.begin_attempt(parent), lambda: reader.event(parent, "note", {}),
                   lambda: reader.reserve(parent, "key", {"wall_seconds": 1})):
        with pytest.raises(JournalError, match="reading only"):
            change()
    assert contents(tmp_path) == before


def test_commits_of_an_active_or_killed_writer_are_visible_and_stay_in_place(tmp_path):
    example(tmp_path / "runs")
    code = ("import os, sqlite3, sys\n"
            "db = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
            "db.execute('PRAGMA journal_mode=WAL')\n"
            "db.execute(\"INSERT INTO runs VALUES ('late', 'pending', 1, 1, '{}')\")\n"
            "os.kill(os.getpid(), 9)\n")
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "runs/runs.sqlite3")])
    before = contents(tmp_path / "runs")
    assert "runs.sqlite3-wal" in before
    assert "late" in {row["id"] for row in RunJournal(tmp_path / "runs", read_only=True).summaries()}
    after = contents(tmp_path / "runs")
    assert {name: after[name] for name in ("runs.sqlite3", "runs.sqlite3-wal")} == {
        name: before[name] for name in ("runs.sqlite3", "runs.sqlite3-wal")}


def test_files_that_are_not_a_journal_are_reported_plainly(tmp_path):
    (tmp_path / "runs.sqlite3").write_bytes(b"this is not a database, only text" * 40)
    with pytest.raises(JournalError, match="cannot be read"):
        RunJournal(tmp_path, read_only=True).summaries()
    (tmp_path / "runs.sqlite3").write_bytes(b"")
    with pytest.raises(JournalError, match="cannot be read"):
        RunJournal(tmp_path, read_only=True).summaries()


@pytest.fixture
def unwritable():
    """A journal in a folder that the reading process cannot write."""
    folder = Path(tempfile.mkdtemp(prefix="p2b-reading-"))
    _, parent, _ = example(folder)
    (folder / "runs.sqlite3").chmod(0o444)
    folder.chmod(0o555)
    yield folder, parent
    folder.chmod(0o700)
    shutil.rmtree(folder)


def read_as_other_user(folder, code):
    """Folder permissions do not stop root, so root reads as an ordinary user here."""
    options = {"user": 65534, "group": 65534} if os.geteuid() == 0 else {}
    try:
        subprocess.run([sys.executable, "-c", ""], cwd="/", check=True, **options)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("Only root can run this interpreter")
    source = tempfile.mkdtemp(prefix="p2b-source-")
    try:
        os.chmod(source, 0o755)
        shutil.copytree(ROOT / "paper2bench", Path(source, "paper2bench"), ignore=shutil.ignore_patterns("__pycache__"))
        for path in Path(source).rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        return subprocess.run([sys.executable, "-B", "-c", code, str(folder)], cwd=source, text=True, capture_output=True,
                              env=dict(os.environ, PAPER2BENCH_JOURNAL=str(folder), HOME=source), **options)
    finally:
        shutil.rmtree(source)


def test_an_unwritable_folder_can_be_read_and_served(unwritable):
    folder, parent = unwritable
    before = contents(folder)
    done = read_as_other_user(folder, "import json, sys\n"
                              "from paper2bench import mcp_server\n"
                              "from paper2bench.journal import RunJournal\n"
                              "reader = RunJournal(sys.argv[1], read_only=True)\n"
                              "rows = reader.summaries()\n"
                              "assert mcp_server.list_payload() == rows\n"
                              "print(json.dumps([rows, reader.children(rows[0]['id'])]))\n")
    assert done.returncode == 0, done.stderr
    rows, children = json.loads(done.stdout)
    assert rows[0]["id"] == parent and children[0]["spec"]["parent_run"] == parent
    assert contents(folder) == before


def test_a_change_during_an_unlocked_read_is_reported(tmp_path, monkeypatch):
    journal, parent, _ = example(tmp_path)
    connect = RunJournal._connect_reader

    def unwritable_folder(self, options):
        if options != "immutable=1":
            raise sqlite3.OperationalError("attempt to write a readonly database")
        return connect(self, options)

    monkeypatch.setattr(RunJournal, "_connect_reader", unwritable_folder)
    reader = RunJournal(tmp_path, read_only=True)
    assert len(reader.summaries()) == 2
    with pytest.raises(JournalError, match="changed while it was read"):
        with reader._reading():
            journal.request_cancel(parent)


def test_mcp_reads_do_not_open_the_journal_for_writing(tmp_path, monkeypatch):
    _, parent, _ = example(tmp_path)
    monkeypatch.setenv("PAPER2BENCH_JOURNAL", str(tmp_path))
    assert mcp_server.open_journal().read_only
    with pytest.raises(JournalError, match="reading only"):
        mcp_server.open_journal().request_cancel(parent)


def test_a_new_journal_waits_for_another_process_that_is_creating_it(tmp_path):
    """SQLite refuses at once, without waiting, to switch a file to its log while another process writes it."""
    writing = threading.Event()

    def other_process():
        db = sqlite3.connect(tmp_path / "runs.sqlite3", isolation_level=None)
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE other (x)")
        writing.set()
        time.sleep(0.3)
        db.commit()
        db.close()

    creator = threading.Thread(target=other_process)
    creator.start()
    writing.wait(5)
    run_id = RunJournal(tmp_path).create({"kind": "execution"})
    creator.join()
    assert RunJournal(tmp_path, read_only=True).get(run_id)["state"] == "pending"

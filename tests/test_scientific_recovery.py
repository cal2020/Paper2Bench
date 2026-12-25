"""Interrupted scientific runs stay resumable; synthetic contracts, no published result."""
import pytest

from paper2bench import workflow
from paper2bench.journal import JournalError, RunJournal
from paper2bench.scientific_runs import execute_scientific, resume_scientific
from test_scientific_runs import Worker, make_task, parent_records


def interrupted_run(tmp_path, monkeypatch, worker):
    """A run whose controller stopped after the first of three seeds."""
    task, curator = make_task(tmp_path)
    original = workflow.execute

    def stop_after_first(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "execute", stop_after_first)
        with pytest.raises(KeyboardInterrupt):
            execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=tmp_path / "runs")
    return parent_records(RunJournal(tmp_path / "runs"))[0]["id"]


def test_an_interrupted_run_can_be_resumed_after_it_was_reproduced(tmp_path, monkeypatch):
    worker, runs = Worker(), tmp_path / "runs"
    run = interrupted_run(tmp_path, monkeypatch, worker)
    linked = workflow.reproduce(run, runs_dir=runs, executor=worker)
    assert linked["pass"] and worker.calls == [0, 0, 1, 2]
    resumed = resume_scientific(run, runs_dir=runs, executor=worker)
    # The linked run is separate evidence: it neither blocks this one nor supplies its seeds.
    assert resumed["pass"] and worker.calls == [0, 0, 1, 2, 1, 2]
    assert not set(resumed["child_run_ids"]) & {linked["run_id"], *linked["child_run_ids"]}
    assert [seed["seed"] for seed in resumed["seeds"]] == [0, 1, 2]


def test_an_unknown_child_still_stops_the_run(tmp_path, monkeypatch):
    worker, runs = Worker(), tmp_path / "runs"
    run = interrupted_run(tmp_path, monkeypatch, worker)
    journal = RunJournal(runs)
    journal.create({"kind": "authoring"}, parent_run=run)
    with pytest.raises(JournalError, match="unrecognized child"):
        resume_scientific(run, runs_dir=runs, executor=worker)

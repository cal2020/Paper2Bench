"""Interrupted scientific runs stay resumable; synthetic contracts, no published result."""
from types import SimpleNamespace

import pytest

from paper2bench import workflow
from paper2bench.bundles import BundleError, atomic_json, read_json
from paper2bench.executors import DockerExecutor, ExecutionResult, ExecutionUnavailable
from paper2bench.journal import JournalError, RunJournal
from paper2bench.runtime_config import runtime_scope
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


def test_every_seed_runs_when_each_uses_its_whole_time_limit(tmp_path, monkeypatch):
    task, curator = make_task(tmp_path)
    limit = read_json(task)["limits"]["timeout_seconds"]
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    monkeypatch.setattr(workflow, "time", clock)

    class FullTime(Worker):
        def execute(self, request):
            clock.now += limit + 1.5  # The whole limit, plus starting and removing the worker.
            return super().execute(request)

    worker = FullTime()
    report = execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=tmp_path / "runs")
    assert worker.calls == [0, 1, 2] and report["pass"], report.get("orchestration_reason")
    assert report["resource_budget"]["used"]["wall_seconds"] == 3 * (limit + 1.5)


def declared_task(tmp_path, formula, reference):
    """The synthetic task again, scored by a declared total of the submitted numbers."""
    task, curator_path = make_task(tmp_path, reference=reference, tolerance=0)
    curator = read_json(curator_path)
    curator.update(scorer="declared_metrics/v1", reference={
        "schema_version": 1, "outputs": {"found": {"min_length": 0, "max_length": 9}}, "formulas": {"total": formula},
        "pass_when": ["total > 0"], "metric": {"name": "total", "units": "items", "samples": "found"}})
    curator["protocol"]["criteria"][-1].update(metric_id="total", units="items")
    atomic_json(curator_path, curator)
    return task, curator_path


class Answers(Worker):
    def __init__(self, answers):
        super().__init__()
        self.answers = answers

    def execute(self, request):
        self.calls.append(request.seed)
        atomic_json(request.workspace / "predictions.json", {"found": self.answers[request.seed]})
        return ExecutionResult("succeeded", 0, "", "", 0.01, evidence={"cleanup_confirmed": True})


def test_an_empty_answer_is_a_failed_seed_and_not_a_stranded_run(tmp_path):
    task, curator = declared_task(tmp_path, "sum(found)", 5)
    worker, runs = Answers([[5], [], [5]]), tmp_path / "runs"
    report = execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=runs)
    assert not report["pass"] and report["scientific_reproduction"] == "inconclusive"
    assert [seed["metric"]["status"] for seed in report["seeds"]] == ["succeeded", "failed", "succeeded"]
    assert report["seeds"][1]["metric"]["failure_reason"] == "no_samples_measured"
    assert RunJournal(runs).get(report["run_id"])["state"] == "succeeded"


@pytest.mark.parametrize(("answer", "passes"), [([2**53, 1], True), ([2**53], False), ([2**53, 2], False)])
def test_large_whole_results_are_compared_digit_by_digit(tmp_path, answer, passes):
    assert float(2**53 + 1) == 2**53
    task, curator = declared_task(tmp_path, "sum(found)", 2**53 + 1)
    report = execute_scientific(task, evaluation_bundle=curator, executor=Answers([answer] * 3), runs_dir=tmp_path / "runs")
    assert report["pass"] is passes and report["seeds"][0]["metric"]["value"] == sum(answer)


def test_a_run_cut_short_after_a_failed_seed_gives_one_verdict(tmp_path):
    task, curator = make_task(tmp_path)
    config = {"models": {"local": {"provider": "ollama", "model": "unused", "hosting": "local_server"}}, "roles": {"author": "local"},
              "budgets": {"experiments": {"wall_seconds": 10, "cpu_seconds": 10}}}
    worker = Worker(fail_seed=0)
    with runtime_scope(config):
        report = execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=tmp_path / "runs")
    assert worker.calls == [0] and report["run_state"] == "blocked"
    assert report["verdict"] == report["scientific_reproduction"] == "inconclusive" and not report["pass"]
    assert report["seeds"][0]["execution"] == "fail"  # What did happen stays visible.


def edited(curator_path, change):
    curator = read_json(curator_path)
    change(curator)
    atomic_json(curator_path, curator)
    return curator_path


def test_other_units_than_the_scorer_reports_are_refused_before_any_seed(tmp_path):
    # Otherwise every seed runs and a typing mistake is reported as a contradicted paper.
    task, curator = make_task(tmp_path)
    edited(curator, lambda data: data["protocol"]["criteria"][-1].update(units="target units squared"))
    worker = Worker()
    with pytest.raises(BundleError, match="metric is in 'target units squared', but its scorer reports 'target_units_squared'"):
        execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=tmp_path / "runs")
    assert worker.calls == []


def test_a_sample_count_that_can_never_be_met_is_refused_before_any_seed(tmp_path):
    task, curator = declared_task(tmp_path, "sum(found)", 5)
    edited(curator, lambda data: data["protocol"]["criteria"][-1].update(min_samples_per_run=3))
    worker = Answers([[1, 2, 2]] * 3)
    assert execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=tmp_path / "runs")["pass"]
    edited(curator, lambda data: data["reference"]["metric"].pop("samples"))
    worker = Answers([[1, 2, 2]] * 3)
    with pytest.raises(BundleError, match="metric needs 3 samples per run, but its scorer counts every run as one sample"):
        execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=tmp_path / "runs")
    assert worker.calls == []


class LosesOneSeed(DockerExecutor):
    """Names its jobs like the Docker worker. The engine stops just before the job of one seed."""
    def __init__(self, lost, *, after_the_name=False):
        super().__init__()
        self.lost, self.after_the_name, self.ran = lost, after_the_name, []

    def preflight(self, **_):
        return {"image_id": "sha256:" + "1" * 64}

    def execute(self, request):
        job = {"container_name": f"p2b-{request.seed:032x}"}
        if request.seed == self.lost and not self.after_the_name:
            raise ExecutionUnavailable("synthetic: the engine stopped")
        self._notify("job_intent", job)
        if request.seed == self.lost:
            raise ExecutionUnavailable("synthetic: the engine stopped")
        self.ran.append(request.seed)
        atomic_json(request.workspace / "predictions.json", {"predictions": [9, 11, 21]})
        return ExecutionResult("succeeded", 0, "", "", 0.01, evidence={"cleanup_confirmed": True, **job})


@pytest.mark.parametrize("lost", [0, 1, 2])
def test_a_seed_that_never_had_a_job_is_run_when_the_run_is_resumed(tmp_path, lost):
    task, curator = make_task(tmp_path)
    worker, runs = LosesOneSeed(lost), tmp_path / "runs"
    report = execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=runs)
    # Going on would spend the other seeds on a run that can only end without a verdict.
    assert report["run_state"] == "blocked" and worker.ran == list(range(lost))
    assert report["orchestration_reason"] == "child_preflight_failed_before_submission"
    worker.lost = None
    assert workflow.reproduce(report["run_id"], runs_dir=runs, executor=worker)["pass"]
    worker.ran.clear()
    resumed = workflow.resume(report["run_id"], runs_dir=runs, executor=worker)
    assert resumed["pass"] and resumed["run_state"] == "succeeded" and worker.ran == list(range(lost, 3))
    assert len(resumed["child_run_ids"]) == 3 and not any(resumed["resource_budget"]["reserved"].values())


def test_a_seed_whose_job_was_named_is_never_run_twice(tmp_path):
    task, curator = make_task(tmp_path)
    worker, runs = LosesOneSeed(1, after_the_name=True), tmp_path / "runs"
    report = execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=runs)
    assert report["run_state"] == "reconciling" and worker.ran == [0]
    worker.lost = None
    with pytest.raises(JournalError, match="reconciled"):
        workflow.resume(report["run_id"], runs_dir=runs, executor=worker)
    assert worker.ran == [0]


def test_a_blocked_seed_is_only_run_again_when_it_had_no_job(tmp_path):
    class Refused(LosesOneSeed):
        def execute(self, request):
            result = super().execute(request)
            if request.seed == 1:  # It had a job, whatever the worker says about it.
                return ExecutionResult("blocked", None, "", "", 0.01, evidence=result.evidence)
            return result

    task, curator = make_task(tmp_path)
    worker, runs = Refused(None), tmp_path / "runs"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workflow, "never_started", lambda journal, run: False)
        report = execute_scientific(task, evaluation_bundle=curator, executor=worker, runs_dir=runs)
    journal = RunJournal(runs)
    child = next(run for run in journal.children(report["run_id"]) if run["spec"]["seed"] == 1)
    assert child["state"] == "blocked" and not workflow.never_started(journal, child)

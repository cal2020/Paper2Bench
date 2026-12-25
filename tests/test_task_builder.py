"""Building a scored task from one file, and running it through both evaluation paths."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from paper2bench import cli
from paper2bench.bundles import BundleError, atomic_json, canonical_json, digest, export_bundle, read_json, validate_task
from paper2bench.declared_metrics import OPERATIONS, SCORER, score_declared
from paper2bench.evidence import index_text
from paper2bench.executors import ExecutionResult
from paper2bench.scientific_runs import execute_scientific, resume_scientific
from paper2bench.task_builder import build_task, load_description
from paper2bench.workflow import execute, resume

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/tasks/cache-admission"


@pytest.fixture
def source(tmp_path):
    return shutil.copytree(EXAMPLE, tmp_path / "source")


@pytest.fixture
def paper():
    return index_text((EXAMPLE / "paper.txt").read_text())


def change(source, edit):
    description = yaml.safe_load((source / "task.yaml").read_text())
    edit(description)
    (source / "task.yaml").write_text(yaml.safe_dump(description, sort_keys=False))
    return source / "task.yaml"


class Worker:
    """Stands in for the sandbox: writes given answers instead of running code."""

    def __init__(self, answers):
        self.answers, self.calls = answers, 0

    def preflight(self):
        return {"image_id": "sha256:" + "1" * 64}

    def cancel(self):
        return True

    def execute(self, request):
        assert {path.name for path in request.workspace.iterdir()} == {"solution.py", "input.json"}
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        atomic_json(request.workspace / "predictions.json", answer)
        return ExecutionResult("succeeded", 0, "", "", 0.1, evidence={"cleanup_confirmed": True})


def test_example_builds_and_its_solution_passes(tmp_path, paper):
    result = build_task(EXAMPLE / "task.yaml", tmp_path / "task", index=paper)
    assert result["calibration"]["known_good"]["value"] == pytest.approx(53 / 240)
    assert {item["outcome"] for item in result["calibration"]["known_bad"] + result["calibration"]["ignoring_the_question"]} == {"fail"}
    assert result["calibration"]["outputs_that_never_change_the_verdict"] == []
    task = validate_task(tmp_path / "task", require_executable=True)
    assert task["required_outputs"]["doorkeeper_hits"]["length"] == 240
    # Our own example code, run directly here; a real run happens in the sandbox.
    subprocess.run([sys.executable, "solution.py"], cwd=tmp_path / "task", check=True, timeout=30)
    written = read_json(tmp_path / "task/predictions.json")
    for answer, verdict in ((written, "pass"), (read_json(EXAMPLE / "bad-admits-ties.json"), "fail"), ({"baseline_hits": []}, "inconclusive")):
        report = execute(tmp_path / "task", evaluation_bundle=tmp_path / "task/curator_manifest.json", runs_dir=tmp_path / "runs",
                         executor=Worker([answer]), evaluation_profile="method_output/v1")
        assert report["method_output"] == verdict and report["pass"] is (verdict == "pass")
        assert report["scorer_protocol"] == SCORER and report["scientific_reproduction"] == "not_assessed"
        if verdict == "pass":
            assert resume(report["run_id"], runs_dir=tmp_path / "runs", executor=Worker([{}])) == report


def test_nothing_hidden_reaches_the_tested_agent(tmp_path, paper):
    build_task(EXAMPLE / "task.yaml", tmp_path / "task", index=paper)
    export_bundle(tmp_path / "task", tmp_path / "candidate", audience="candidate")
    files = {path.name for path in (tmp_path / "candidate").rglob("*") if path.is_file()}
    assert files == {"solution.py", "input.json", "task_manifest.json"}
    public = (tmp_path / "candidate/task_manifest.json").read_text()
    for hidden in ("true_baseline", "pass_when", "strictly greater", "gain", "good.json"):
        assert hidden not in public
    assert "doorkeeper_hits" in public
    curator = read_json(export_bundle(tmp_path / "task", tmp_path / "curator", audience="curator"))
    assert curator["scorer"] == SCORER and curator["reference"]["pass_when"]


def test_scientific_run_uses_the_declared_metric_for_every_seed(tmp_path, paper):
    build_task(EXAMPLE / "task.yaml", tmp_path / "task", index=paper)
    task = read_json(tmp_path / "task/task_manifest.json")
    curator = read_json(tmp_path / "task/curator_manifest.json")
    code = task["files"]["solution.py"]
    curator["protocol"] = {
        "schema_version": 1, "profile": "reproduction/v1", "protocol_id": "synthetic-cache-admission",
        "task_manifest_sha256": digest(canonical_json(task)), "submission_sha256": code,
        "source": {"paper_sha256": task["source"]["paper_sha256"], "citations": [
            {"id": "rule", "locator": "synthetic paper section 1", "claim": curator["evidence"][0]["claim"]}]},
        "datasets": {"input.json": task["files"]["input.json"]},
        "plan": {"seed_schedule": [0, 1, 2], "stopping_rule": "fixed_schedule", "variability_source": "deterministic", "independence_assumption": False},
        "criteria": [
            {"id": "execution", "kind": "execution", "dimension": "execution", "critical": True, "depends_on": []},
            {"id": "fidelity", "kind": "review", "dimension": "implementation_fidelity", "critical": True, "depends_on": ["execution"], "review_id": "review"},
            {"id": "gain", "kind": "metric", "dimension": "empirical_agreement", "critical": True, "depends_on": ["execution", "fidelity"],
             "metric_id": "hit_rate_gain", "units": "fraction_of_requests", "rule": "absolute_tolerance", "reference": 53 / 240, "tolerance": 1e-12,
             "min_samples_per_run": 240}],
        "reviews": [{"id": "review", "reviewer": "test-only curator", "status": "pass", "submission_sha256": code,
                     "paper_sha256": task["source"]["paper_sha256"], "source_citations": ["rule"], "evidence_refs": ["test"]}]}
    atomic_json(tmp_path / "task/curator_manifest.json", curator)
    good = read_json(EXAMPLE / "good.json")
    wrong_baseline = dict(good, baseline_hits=good["doorkeeper_hits"])

    def run(answers, name):
        return execute_scientific(tmp_path / "task", evaluation_bundle=tmp_path / "task/curator_manifest.json", runs_dir=tmp_path / name,
                                  executor=Worker(answers))

    report = run([good], "good")
    assert report["pass"] and report["criteria"][-1]["summary"]["values"] == [53 / 240] * 3
    assert resume_scientific(report["run_id"], runs_dir=tmp_path / "good", executor=Worker([{}])) == report
    assert not run([good, read_json(EXAMPLE / "bad-admits-ties.json"), good], "one-wrong")["pass"]
    # An invalid measurement is missing evidence, not a second opinion on the value.
    invalid = run([good, wrong_baseline, good], "invalid")
    assert not invalid["pass"] and [item["metric"]["status"] for item in invalid["seeds"]] == ["succeeded", "failed", "succeeded"]
    assert invalid["seeds"][1]["metric"]["failure_reason"] == "invalid_observation"
    # The protocol may only ask for the metric the scoring file declares.
    curator["protocol"]["criteria"][-1]["metric_id"] = "something_else"
    atomic_json(tmp_path / "task/curator_manifest.json", curator)
    with pytest.raises(BundleError, match="metrics computed by its installed scorer"):
        run([good], "other")


def test_broken_scoring_file_is_refused_before_anything_runs(tmp_path, paper):
    build_task(EXAMPLE / "task.yaml", tmp_path / "task", index=paper)
    curator = read_json(tmp_path / "task/curator_manifest.json")
    curator["reference"]["pass_when"] = ["gain > undefined"]
    atomic_json(tmp_path / "task/curator_manifest.json", curator)
    worker = Worker([{}])
    with pytest.raises(BundleError, match="undeclared name"):
        execute(tmp_path / "task", evaluation_bundle=tmp_path / "task/curator_manifest.json", runs_dir=tmp_path / "runs", executor=worker,
                evaluation_profile="method_output/v1")
    assert worker.calls == 0


def lenient(description):
    description["scoring"].update(valid_when=[], pass_when=["gain > -2", "sum(baseline_hits) >= 0"])


def untested_output(description):
    description["scoring"]["valid_when"] = ["max(baseline_hits) <= 1"]
    description["scoring"]["pass_when"] = ["sum(doorkeeper_hits != true_doorkeeper) == 0", "gain > -1"]


def unscorable_constant(description):
    description["scoring"]["formulas"]["ratio"] = "doorkeeper_rate / baseline_rate"
    description["scoring"]["valid_when"] = []
    description["scoring"]["pass_when"] += ["ratio > 1"]


@pytest.mark.parametrize(("edit", "message"), [
    (lambda d: d["examples"].update(good="bad-admits-ties.json"), "known-good answer does not pass: pass_when 1"),
    (lambda d: d["examples"].update(bad=["good.json"]), "known-bad answer good.json passes"),
    (lambda d: d["examples"].update(bad=["short.json"]), "right format"),
    (lambda d: d["examples"].update(bad=[]), "known-bad ones"),
    (lambda d: d["scoring"].update(valid_when=[], pass_when=["gain > 0.21", "sum(baseline_hits) >= 0"]), None),
    (lenient, "known-bad answer bad-admits-ties.json passes"),
    (unscorable_constant, "cannot be scored: Division by zero"),
    (lambda d: d["scoring"]["data"].update(copy_of_input=read_json(EXAMPLE / "input.json")["requests"]), "copy_of_input is also in the public inputs"),
    (lambda d: d.update(files=["good.json"]), "also a public file"),
    (lambda d: d["evidence"].append({"claim": "Invented", "quote": "admits an object whose count is at least equal"}), "evidence 3 is not in this paper"),
    (lambda d: d["task"]["source"].update(paper_sha256="0" * 64), "paper_sha256 of the supplied paper"),
    (lambda d: d["task"].update(pass_rule="gain > 0"), "task may only contain"),
    (lambda d: d.update(scorer="custom.py"), "only these fields"),
    (lambda d: d.update(submission="../source/solution.py"), "path"),
    (lambda d: d["task"].update(task_id="bad id"), "Invalid task ID"),
    (lambda d: d["scoring"]["data"].update(limit="1e-10"), "write it with a decimal point"),
])
def test_a_task_that_cannot_tell_right_from_wrong_is_not_written(tmp_path, source, paper, edit, message):
    atomic_json(source / "short.json", {"baseline_hits": [0], "doorkeeper_hits": [0]})
    description = change(source, edit)
    if message is None:  # A loose but discriminating threshold is the curator's call.
        assert build_task(description, tmp_path / "task", index=paper)["readiness"] == "ready"
        return
    with pytest.raises(BundleError, match=message):
        build_task(description, tmp_path / "task", index=paper)
    assert {path.name for path in tmp_path.iterdir()} == {"source"}  # Nothing half-built is left behind.


def test_answers_that_ignore_the_question_are_tried(tmp_path, source, paper):
    def edit(description):
        description["scoring"].update(valid_when=[], pass_when=["doorkeeper_rate >= 0.42", "gain > -1"])
    with pytest.raises(BundleError, match="ignores the question passes: every value is the one"):
        build_task(change(source, edit), tmp_path / "task", index=paper)


def test_an_output_nobody_checks_is_reported(tmp_path, source, paper):
    result = build_task(change(source, untested_output), tmp_path / "task", index=paper)
    assert result["calibration"]["outputs_that_never_change_the_verdict"] == ["baseline_hits"]


def test_only_the_curator_can_mark_a_task_ready(tmp_path, source, paper):
    description = change(source, lambda d: d["task"].pop("readiness"))
    assert build_task(description, tmp_path / "task", index=paper)["readiness"] == "needs_review"
    with pytest.raises(BundleError, match="not ready"):
        validate_task(tmp_path / "task", require_executable=True)
    with pytest.raises(BundleError, match="already exist"):
        build_task(description, tmp_path / "task", index=paper)


def test_evidence_needs_the_paper(tmp_path):
    with pytest.raises(BundleError, match="checked against the paper"):
        build_task(EXAMPLE / "task.yaml", tmp_path / "task")


@pytest.mark.parametrize("text", ["", "[]", "schema_version: 1", "a: &a [*a]", "x: 2020-01-01", "\x00", "schema_version: 1\ntask: {task_id: a, extra: 1}"])
def test_unreadable_descriptions_are_refused(tmp_path, text):
    (tmp_path / "task.yaml").write_text(text)
    with pytest.raises(BundleError):
        load_description(tmp_path / "task.yaml")


def test_command_line(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["paper2bench", "build-task", str(EXAMPLE / "task.yaml"), "--paper", str(EXAMPLE / "paper.txt"), "-o", str(tmp_path / "task")])
    assert not cli.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["readiness"] == "ready" and printed["scientific_validity"] == "requires_curator_assessment"
    assert copy.deepcopy(printed["calibration"]) == read_json(tmp_path / "task/curator_manifest.json")["calibration"]


def test_the_readme_scoring_example_works():
    readme = (EXAMPLE.parents[2] / "README.md").read_text(encoding="utf-8")
    blocks = [block for block in readme.split("```yaml\n")[1:] if block.startswith("scoring:")]
    scoring = yaml.safe_load(blocks[0].split("```")[0])["scoring"]
    assert len(blocks) == 1 and score_declared({}, {"predicted": ["cat", "dog", "dog", "dog"]}, scoring)["verdict"] == "pass"
    assert score_declared({}, {"predicted": ["dog"] * 4}, scoring)["verdict"] == "fail"
    listed = readme.split("comparisons, `[ ]` to select items, and `", 1)[1].split("`", 1)[0].split()
    assert sorted(listed) == sorted(OPERATIONS)

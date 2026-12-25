"""Protocols that cannot support their own claim are refused before any seed runs."""
import pytest

from paper2bench.bundles import atomic_json, read_json
from paper2bench.evaluation.science import freeze_protocol
from paper2bench.evaluation.validation import EvaluationError
from paper2bench.scientific_runs import execute_scientific
from test_science_protocol import CODE, canonical_sha, envelope, evaluate, fixture
from test_scientific_runs import Worker, make_task

def test_an_unchanged_task_is_not_a_transfer(tmp_path):
    task, protocol = fixture("transfer/v1")
    assert freeze_protocol(protocol, task_manifest=task, submission_sha256=CODE)
    protocol["transformation"]["parent_task_sha256"] = protocol["task_manifest_sha256"]
    with pytest.raises(EvaluationError, match="identical to its parent"):
        freeze_protocol(protocol, task_manifest=task, submission_sha256=CODE)


def equivalence():
    task, protocol = fixture()
    protocol["criteria"][-1].update(rule="equivalence_interval", tolerance=0.9)
    return task, protocol


def test_interval_equivalence_is_decided_when_its_assumptions_are_declared():
    task, protocol = equivalence()
    assert evaluate(task, protocol, envelope(task, protocol))["pass"]


@pytest.mark.parametrize("missing", ["bounds", "independence"])
def test_interval_equivalence_that_can_never_be_decided_is_refused_early(tmp_path, missing):
    task, protocol = equivalence()
    if missing == "bounds":
        del protocol["criteria"][-1]["bounds"]
    else:
        protocol["plan"]["independence_assumption"] = False
    with pytest.raises(EvaluationError, match="needs bounds and an independence assumption"):
        freeze_protocol(protocol, task_manifest=task, submission_sha256=CODE)
    # The runner asks before it starts a worker.
    path, curator_path = make_task(tmp_path)
    curator = read_json(curator_path)
    curator["protocol"]["criteria"][-1]["rule"] = "equivalence_interval"
    atomic_json(curator_path, curator)
    worker = Worker()
    with pytest.raises(EvaluationError, match="needs bounds"):
        execute_scientific(path, evaluation_bundle=curator_path, executor=worker, runs_dir=tmp_path / "runs")
    assert worker.calls == []


def test_the_report_names_code_that_the_review_did_not_cover():
    task, protocol = fixture()
    assurance = evaluate(task, protocol, envelope(task, protocol))["assurance"]
    assert assurance["method_fidelity"] == "curator_attested_for_exact_submission" and assurance["files_outside_review"] == []
    # A review names the entrypoint only. A helper it imports can change without the review noticing.
    task["files"].update({"helper.py": "1" * 64, "extra.json": "2" * 64})
    protocol["datasets"]["extra.json"] = "2" * 64
    protocol["task_manifest_sha256"] = canonical_sha(task)
    assurance = evaluate(task, protocol, envelope(task, protocol))["assurance"]
    assert assurance["method_fidelity"] == "curator_attested_for_entrypoint_only" and assurance["files_outside_review"] == ["helper.py"]

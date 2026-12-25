"""An interval end equal to the minimum effect is a tie, whatever the last float digit says.

Every expected verdict below was worked out with whole numbers on the same bootstrap draws.
"""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import pytest

from paper2bench.repro import evaluation
from paper2bench.repro.comparisons import ComparisonSpec, freeze_comparison, run_comparison
from paper2bench.repro.demo import OPTIMIZATION_PAPER
from paper2bench.repro.engine import Engine
from paper2bench.repro.models import (
    ClaimSpec,
    Dataset,
    EvidenceAnchor,
    Example,
    ExperimentSpec,
    OptimizationClaim,
    OptimizationPredictions,
    WorkloadSpec,
)
from paper2bench.repro.runtime import BuiltinKnapsackRunner, ExecutionResult
from paper2bench.repro.studies import StudySpec, _assessment

BEST = 10


def compare(tmp_path, monkeypatch, candidate, baseline, minimum_effect):
    """Run a real paired comparison in which each system reaches the given objectives."""
    engine = Engine(tmp_path / "state")
    dataset = engine.register_dataset(
        {
            "task": "knapsack",
            "instances": [
                {
                    "id": f"case-{index}",
                    "weights": [1] * BEST,
                    "values": list(range(1, BEST + 1)),
                    "capacity": 1,
                }
                for index in range(len(candidate))
            ],
        }
    )
    hashes = {}
    for title in ("candidate", "baseline"):
        hashes[title] = engine.freeze(
            ExperimentSpec(
                title=title,
                source_sha256=engine.artifacts.put(OPTIMIZATION_PAPER.encode()),
                dataset_sha256=dataset,
                evidence=(
                    EvidenceAnchor(start=0, end=len(OPTIMIZATION_PAPER), quote=OPTIMIZATION_PAPER),
                ),
                claim=OptimizationClaim(target=1.0),
                workload=WorkloadSpec(kind="builtin_knapsack"),
            )
        )

    def reach(_self, data, spec, **_kwargs):
        objectives = candidate if spec.title == "candidate" else baseline
        return ExecutionResult(
            OptimizationPredictions(
                ids=tuple(row.id for row in data.instances),
                selections=tuple((objective - 1,) for objective in objectives),
            ),
            {},
        )

    monkeypatch.setattr(BuiltinKnapsackRunner, "run", reach)
    plan = ComparisonSpec(
        candidate_spec_hash=hashes["candidate"],
        baseline_spec_hash=hashes["baseline"],
        minimum_effect=minimum_effect,
    )
    return run_comparison(engine, freeze_comparison(engine, plan), "tie")["assessment"]


def test_lower_end_equal_to_the_minimum_effect_is_not_support(tmp_path, monkeypatch):
    # The exact lower end is 1/50. Summing float ratios gave 0.02000000000000001: "supported".
    result = compare(
        tmp_path,
        monkeypatch,
        [8, 8, 7, 7, 7, 6, 7, 9, 8, 9, 10, 7, 9, 6, 10, 8, 10, 7, 5, 9],
        [6, 7, 7, 7, 8, 7, 6, 7, 8, 8, 9, 8, 7, 5, 8, 9, 7, 7, 5, 6],
        0.02,
    )
    assert result["verdict"] == "inconclusive"
    assert result["confidence_interval"]["lower"] == 0.02


@pytest.mark.parametrize(
    "candidate,baseline,minimum_effect",
    [
        (
            [10, 7, 5, 6, 9, 7, 9, 6, 8, 9, 4, 8, 6, 4, 5, 8, 7, 6, 6, 8],
            [9, 8, 7, 7, 9, 6, 8, 6, 7, 8, 5, 7, 6, 6, 5, 7, 9, 8, 7, 9],
            0.02,
        ),
        (
            [6, 5, 9, 5, 5, 5, 4, 6, 6, 7, 9, 5, 7, 10, 7, 5, 9, 8, 6, 6],
            [8, 6, 8, 7, 6, 6, 5, 8, 8, 9, 8, 6, 7, 8, 8, 6, 8, 6, 6, 7],
            0.0,
        ),
    ],
)
def test_upper_end_equal_to_the_minimum_effect_is_not_supported(
    tmp_path, monkeypatch, candidate, baseline, minimum_effect
):
    result = compare(tmp_path, monkeypatch, candidate, baseline, minimum_effect)
    assert result["verdict"] == "not_supported"
    assert result["confidence_interval"]["upper"] == minimum_effect


def test_study_end_between_two_equal_values_is_that_value():
    # Both neighbours of the 2.5% point are 13/250. Blending them gave 0.052000000000000005.
    cases, seeds, correct = 50, range(5), [27, 27, 28, 26, 27]
    dataset = Dataset(
        train=(Example(id="a", x=(0.0,), y="yes"), Example(id="b", x=(1.0,), y="no")),
        test=tuple(Example(id=f"case-{index}", x=(0.0,), y="yes") for index in range(cases)),
    )

    def record(role, seed, count):
        labels = ["yes" if index < count else "no" for index in range(cases)]
        predictions = {"ids": [row.id for row in dataset.test], "labels": labels}
        return SimpleNamespace(role=role, seed=seed), {"result": {"predictions": predictions}}

    records = [record("candidate", seed, correct[seed]) for seed in seeds]
    records += [record("baseline", seed, 20) for seed in seeds]
    study = StudySpec(
        candidate_spec_hash="a" * 64,
        baseline_spec_hash="b" * 64,
        seeds=tuple(seeds),
        minimum_effect=0.052,
    )
    spec = SimpleNamespace(claim=ClaimSpec(target=1.0))
    result = _assessment(
        dataset,
        SimpleNamespace(study=study, bootstrap_seed=1),
        {"candidate": spec, "baseline": spec},
        records,
    )
    assert result["verdict"] == "inconclusive"
    assert result["confidence_interval"]["lower"] == 0.052


def test_upper_end_of_a_study_equal_to_the_minimum_effect_is_not_supported():
    # The exact upper end is 147/200. Blending two draws gave 0.7350000000000004: "inconclusive".
    correct = {
        "candidate": ["1111011101", "1111111111", "0011110111"],
        "baseline": ["1010100101", "1000100101", "0000001000"],
    }
    dataset = Dataset(
        train=(Example(id="a", x=(0.0,), y="yes"), Example(id="b", x=(1.0,), y="no")),
        test=tuple(Example(id=f"case-{index}", x=(0.0,), y="yes") for index in range(10)),
    )
    records = []
    for role, rows in correct.items():
        for seed, row in enumerate(rows):
            labels = ["yes" if mark == "1" else "no" for mark in row]
            predictions = {"ids": [item.id for item in dataset.test], "labels": labels}
            trial = SimpleNamespace(role=role, seed=seed)
            records.append((trial, {"result": {"predictions": predictions}}))
    study = StudySpec(
        candidate_spec_hash="a" * 64,
        baseline_spec_hash="b" * 64,
        seeds=(0, 1, 2),
        minimum_effect=0.735,
        confidence=0.9,
        bootstrap_samples=300,
        min_test_examples=10,
    )
    spec = SimpleNamespace(claim=ClaimSpec(target=1.0))
    plan = SimpleNamespace(study=study, bootstrap_seed=1064685006)
    result = _assessment(dataset, plan, {"candidate": spec, "baseline": spec}, records)
    assert result["verdict"] == "not_supported"
    assert result["confidence_interval"]["upper"] == 0.735


def test_only_rounding_error_above_the_threshold_is_settled():
    assert evaluation.settle_tie(0.02000000000000001, 0.02) == 0.02
    assert evaluation.settle_tie(5.551115123125783e-18, 0.0) == 0.0
    # The smallest step a study may take is one case in 20 million draws.
    step = float(Fraction(1, 20_000_000))
    for value in (0.02 + step, 0.02, 0.02 - 1e-17, 0.02 - step, -1.0, 1.0):
        assert evaluation.settle_tie(value, 0.02) == value

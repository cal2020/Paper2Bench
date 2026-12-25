"""Scientific verdicts at the exact edge of a rule, checked against decimal arithmetic."""
from fractions import Fraction
import math
import random

import pytest

from paper2bench.evaluation.science import SCIENTIFIC_EVALUATOR_PROTOCOL
from paper2bench.evaluation.statistics import compare_summary, paired_difference, summarize
from test_science_protocol import envelope, evaluate, fixture


def verdict(values, rule, reference, tolerance=None):
    return compare_summary(summarize(values), rule=rule, reference=reference, tolerance=tolerance)["verdict"]


@pytest.mark.parametrize("value", [0.78, 0.82])
def test_a_result_exactly_at_the_tolerance_agrees_on_both_sides(value):
    # As binary fractions 0.8 - 0.78 is more than 0.02, and 0.82 - 0.8 is less.
    assert Fraction(0.8) - Fraction(0.78) > Fraction(0.02) > Fraction(0.82) - Fraction(0.8)
    task, protocol = fixture()
    report = evaluate(task, protocol, envelope(task, protocol, [value] * 3))
    assert report["scientific_reproduction"] == "pass" and not report["contradictory_faithful_result"]


def test_every_edge_of_a_two_decimal_tolerance_agrees_and_the_next_step_does_not():
    for reference in range(50, 100):
        for tolerance in range(1, 11):
            for side in (-1, 1):
                edge = reference + side * tolerance
                assert verdict([edge / 100], "absolute_tolerance", reference / 100, tolerance / 100) == "pass", (edge, reference, tolerance)
                assert verdict([edge / 100 + side * 1e-15], "absolute_tolerance", reference / 100, tolerance / 100) == "fail"


def test_a_mean_exactly_at_a_threshold_meets_it():
    for rule in ("at_least", "at_most"):
        assert verdict([0.7, 0.8, 0.9], rule, 0.8) == "pass"
        assert verdict([0.1, 0.2, 0.3], rule, 0.2) == "pass"
    assert verdict([0.7, 0.8, 0.8999999999999999], "at_least", 0.8) == "fail"
    assert verdict([0.7, 0.8, 0.9000000000000001], "at_most", 0.8) == "fail"
    assert verdict([0.72], "relative_tolerance", 0.8, 0.1) == verdict([0.88], "relative_tolerance", 0.8, 0.1) == "pass"


def test_random_decimal_results_match_an_independent_decision():
    rng = random.Random(5)
    seen = {"pass": 0, "fail": 0}
    for _ in range(1500):
        places = rng.randrange(1, 5)
        unit = 10 ** places
        values = [rng.randrange(0, 2 * unit) for _ in range(rng.randrange(1, 6))]
        reference, tolerance = rng.randrange(1, 2 * unit), rng.randrange(0, unit)
        # Whole numbers only: the mean is total / count, everything in units of 10 ** -places.
        total, count = sum(values), len(values)
        distance = abs(total - reference * count)
        expected = {"absolute_tolerance": distance <= tolerance * count, "at_least": total >= reference * count,
                    "at_most": total <= reference * count, "relative_tolerance": distance * unit <= reference * tolerance * count}
        for rule, holds in expected.items():
            tolerance_given = tolerance / unit if rule.endswith("tolerance") else None
            result = verdict([value / unit for value in values], rule, reference / unit, tolerance_given)
            assert result == ("pass" if holds else "fail"), (values, rule, reference, tolerance, unit)
            seen[result] += 1
    assert min(seen.values()) > 500


def test_interval_equals_the_published_formula_and_keeps_an_exact_margin():
    values = [0.2, 0.9, 0.4, 0.4]
    summary = summarize(values, bounds=[0, 2], confidence=0.9, independence_assumption=True)
    # Two-sided Hoeffding: 2 exp(-2 n t^2 / range^2) = 1 - confidence.
    radius = (summary["confidence_interval"][1] - summary["confidence_interval"][0]) / 2 if summary["confidence_interval"][0] > 0 else (
        summary["confidence_interval"][1] - summary["mean"])
    assert 2 * math.exp(-2 * len(values) * radius ** 2 / 4) == pytest.approx(0.1)
    # Every value sits on a bound: the clipped interval still contains its mean.
    for bound in (0.1, 0.3, 0.7):
        low = summarize([bound] * 50, bounds=[bound, 0.9], independence_assumption=True)
        assert compare_summary(low, rule="equivalence_interval", reference=bound, tolerance=0.8)["verdict"] == "pass"
        high = summarize([bound] * 50, bounds=[-0.5, bound], independence_assumption=True)
        assert compare_summary(high, rule="equivalence_interval", reference=bound, tolerance=1.2)["verdict"] == "pass"
    clipped = summarize([0.9] * 3, bounds=[0.1, 0.9], independence_assumption=True)
    assert clipped["confidence_interval"][1] == 0.9 and clipped["confidence_interval"][0] == pytest.approx(0.9 - 0.8 * math.sqrt(math.log(40) / 6))


@pytest.mark.parametrize(("value", "baseline", "difference"), [(0.9, 0.05, 0.85), (0.91, 0.07, 0.84), (0.8, 0.1, 0.7), (0.75, 0.6, 0.15), (3, 0.5, 2.5)])
def test_paired_differences_of_ordinary_numbers_are_exact(value, baseline, difference):
    assert paired_difference(value, baseline) == difference
    assert paired_difference(baseline, value) == -difference


def test_paired_effect_exactly_at_its_threshold_is_accepted():
    task, protocol = fixture()
    protocol["criteria"][-1].update(baseline_id="baseline", rule="at_least", reference=0.7)
    del protocol["criteria"][-1]["tolerance"], protocol["criteria"][-1]["bounds"]
    evidence = envelope(task, protocol, [0.8, 0.9, 0.75])
    evidence["metrics"] += [dict(record, id="baseline", value=value) for record, value in zip(list(evidence["metrics"]), [0.1, 0.2, 0.05])]
    report = evaluate(task, protocol, evidence)
    assert report["pass"] and report["criteria"][-1]["summary"]["values"] == [0.7, 0.7, 0.7]


def test_corrected_verdicts_have_their_own_protocol_identity():
    # Runs judged by the earlier comparison must not be resumed as if nothing changed.
    assert SCIENTIFIC_EVALUATOR_PROTOCOL == "scientific_criteria/v3"

"""Scoring from a data file: exact numbers, a closed set of operations and hostile input."""
import itertools
import json
import math
import random
import statistics
import time
from pathlib import Path

import pytest

from paper2bench import adam_benchmark as adam, declared_metrics
from paper2bench.bundles import BundleError
from paper2bench.declared_metrics import OPERATIONS, SCORER, ContractError, output_contract, parse, read_declaration, score_declared
from paper2bench.methods import SCORER_PROTOCOLS, score

ROOT = Path(__file__).resolve().parents[1]


def declare(formulas=None, pass_when=("m >= 0",), outputs=None, **extra):
    return {"schema_version": 1, "outputs": outputs or {"x": {"max_length": 100000}}, "formulas": formulas or {"m": "sum(x)"},
            "pass_when": list(pass_when), "metric": {"name": "m", "units": "units"}, **extra}


def measure(formula, predictions, *, outputs=None, **extra):
    """The value of one formula, whatever its sign."""
    outputs = outputs or {name: ({"type": "text"} if type(value if not isinstance(value, list) else value[0]) is str else {})
                          | ({"max_length": 100000} if isinstance(value, list) else {}) for name, value in predictions.items()}
    unused = " + ".join(f"count({name})" for name in outputs)
    return score_declared({}, predictions, declare({"m": formula}, [f"m == m + 0 * ({unused})"], outputs, **extra))["value"]


# -- numbers and metrics ---------------------------------------------------------------

def test_numbers_mean_what_is_written():
    # Nine right answers out of ten meet a threshold of 0.9; as binary floats they would not.
    assert not 9 / 10 > 0.9 and (0.9).as_integer_ratio() != (9, 10)
    right = declare({"m": "mean(x == y)"}, ["m >= 0.9"], data={"y": [1] * 10})
    assert score_declared({}, {"x": [1] * 9 + [0]}, right)["verdict"] == "pass"
    assert score_declared({}, {"x": [1] * 8 + [0, 0]}, right)["verdict"] == "fail"
    assert sum([0.1] * 3) != 0.3
    assert score_declared({}, {"x": [0.1] * 3}, declare(pass_when=["m == 0.3"]))["verdict"] == "pass"
    # A difference far below float precision is still a difference.
    assert score_declared({}, {"x": [1e16, 1, -1e16]}, declare(pass_when=["m == 1"]))["verdict"] == "pass"
    # Squaring this residual gives zero in floating point, which would pass.
    assert 1e-200 ** 2 == 0
    squared = declare({"m": "mean(x**2)", "root": "sqrt(m)"}, ["m <= 0", "root <= 1"], metric={"name": "root", "units": "u"})
    assert score_declared({}, {"x": [1e-200, 0]}, squared)["verdict"] == "fail"
    assert score_declared({}, {"x": [0, 0]}, squared)["verdict"] == "pass"
    with pytest.raises(BundleError, match="underflow"):  # The value itself has no JSON number.
        score_declared({}, {"x": [1e-200, 0]}, declare({"m": "mean(x**2)"}, ["m <= 0"]))


def test_common_metrics_match_direct_calculation():
    rng = random.Random(3)
    for _ in range(25):
        size = rng.randrange(4, 30)
        truth, guess = ([round(rng.uniform(-2, 2), 3) for _ in range(size)] for _ in range(2))
        label = [1, 0] + [rng.randrange(2) for _ in range(size - 2)]
        data = {"y": truth, "label": label}
        close = lambda formula, expected: math.isclose(measure(formula, {"x": guess}, data=data), expected, rel_tol=1e-12, abs_tol=1e-12)  # noqa: E731
        assert close("sqrt(mean((x - y)**2))", math.sqrt(statistics.fmean((a - b) ** 2 for a, b in zip(guess, truth))))
        assert close("mean(abs(x - y))", statistics.fmean(abs(a - b) for a, b in zip(guess, truth)))
        assert close("median(abs(x - y))", statistics.median(abs(a - b) for a, b in zip(guess, truth)))
        assert close("mean((x - mean(x)) * (y - mean(y))) / sqrt(mean((x - mean(x))**2) * mean((y - mean(y))**2))",
                     statistics.correlation(guess, truth))
        spread = statistics.pvariance(truth)
        assert close("1 - mean((x - y)**2) / mean((y - mean(y))**2)",
                     1 - statistics.fmean((a - b) ** 2 for a, b in zip(guess, truth)) / spread)
        # Area under the ROC curve: the share of positive and negative pairs in the right order.
        pairs = [(a > b) + (a == b) / 2 for a, i in zip(guess, label) for b, j in zip(guess, label) if i and not j]
        assert close("(sum(rank(x)[label == 1]) - sum(label) * (sum(label) + 1) / 2) / (sum(label) * sum(1 - label))", statistics.fmean(pairs))
        hits = sum(a > 0 and i for a, i in zip(guess, label))
        assert close("2 * sum((x > 0) * (label == 1)) / (sum(x > 0) + sum(label))", 2 * hits / (sum(a > 0 for a in guess) + sum(label)))
        chance = [1 / (1 + math.exp(-a)) for a in guess]
        assert close("-mean(label * log(1 / (1 + exp(-x))) + (1 - label) * log(1 - 1 / (1 + exp(-x))))",
                     -statistics.fmean(math.log(p) if i else math.log(1 - p) for p, i in zip(chance, label)))


def test_text_answers_and_selection():
    data = {"truth": ["cat", "dog", "cat", "owl"]}
    guess = {"x": ["cat", "cat", "cat", "owl"]}
    assert measure("mean(x == truth)", guess, data=data) == 0.75
    assert measure('sum((x == "cat") * (truth == "cat")) / sum(x == "cat")', guess, data=data) == pytest.approx(2 / 3)
    assert measure('mean((x == truth)[truth == "dog"])', guess, data=data) == 0
    with pytest.raises(BundleError, match="Text can only be compared"):
        measure("sum(x + 1)", guess, data=data)


def test_every_operation_is_documented_by_a_result():
    values = {"x": [3, 1, 2, 2]}
    expected = {"abs": ("max(abs(0 - x))", 3), "count": ("count(x)", 4), "cycle": ("sum(cycle(x, 6))", 12), "exp": ("exp(0)", 1),
                "larger": ("sum(larger(x, 2))", 9), "log": ("log(1)", 0), "max": ("max(x)", 3), "mean": ("mean(x)", 2),
                "median": ("median(x)", 2), "min": ("min(x)", 1), "rank": ("max(rank(x)[2:])", 2.5),
                "running_sum": ("running_sum(x)[-2]", 6), "smaller": ("sum(smaller(x, 2))", 7), "sqrt": ("sqrt(max(x) + 1)", 2),
                "sum": ("sum(x)", 8)}
    assert set(expected) == set(OPERATIONS)
    for formula, value in expected.values():
        assert measure(formula, values) == value, formula


# -- agreement with the installed scorers ----------------------------------------------

def outcome(scorer, inputs, predictions, reference):
    try:
        result = score(scorer, inputs, predictions, reference)
        return result["verdict"], result["value"]
    except BundleError:
        return "refused", None


def test_same_verdicts_as_the_installed_linear_scorer():
    rng, seen = random.Random(1), set()
    for _ in range(400):
        labels = [rng.choice([rng.randrange(-9, 9), rng.uniform(-9, 9)]) for _ in range(rng.randrange(1, 9))]
        noise = rng.choice([0, 0, 1e-5, 1e-4, 1])
        predictions = {"predictions": [label + rng.uniform(-noise, noise) if noise else label for label in labels]}
        if rng.random() < .15:
            predictions = rng.choice([{}, {"predictions": predictions["predictions"][:-1]}, {"predictions": [None] * len(labels)}])
        limit = rng.choice([1e-9, 0, 1e-4])
        installed = outcome("linear_predictions/v1", {"test": labels}, predictions, {"labels": labels, "max_mse": limit})
        declared = outcome(SCORER, {}, predictions, declare(
            {"m": "mean((predictions - labels)**2)"}, ["m <= limit"], {"predictions": {"length": "labels"}}, data={"labels": labels, "limit": limit}))
        assert installed[0] == declared[0] and (installed[1] is None or math.isclose(installed[1], declared[1], rel_tol=1e-4))
        seen.add(installed[0])
    assert seen == {"pass", "fail", "refused"}


def test_same_verdicts_as_the_installed_knapsack_scorer():
    rng, seen = random.Random(2), set()
    for _ in range(300):
        size, capacity = rng.randrange(1, 8), rng.randrange(0, 50)
        weights, values = [rng.randrange(1, 20) for _ in range(size)], [rng.randrange(1, 120) / 4 for _ in range(size)]
        fits = [s for k in range(size + 1) for s in itertools.combinations(range(size), k) if sum(weights[i] for i in s) <= capacity]
        best = max(fits, key=lambda s: sum(values[i] for i in s))
        chosen = list(best) if rng.random() < .5 else [i for i in range(size) if rng.random() < .5]
        chosen += rng.choice([[]] * 6 + [[0], [size], [-1], [0.5], ["0"]])
        inputs = {"weights": weights, "values": values, "capacity": capacity}
        declared = declare({"m": "sum(values[selected])"}, ["m == best"], {"selected": {"min_length": 0, "max_length": 20, "min": 0, "whole": True, "unique": True}},
                           inputs=list(inputs), data={"best": sum(values[i] for i in best)}, valid_when=["sum(weights[selected]) <= capacity"])
        installed = outcome("knapsack_optimum/v1", inputs, {"selected": chosen}, {})
        assert installed == outcome(SCORER, inputs, {"selected": chosen}, declared)
        seen.add(installed[0])
    assert seen == {"pass", "fail", "refused"}


def test_recorded_adam_run_scores_the_same_from_data_alone():
    recorded = json.loads((ROOT / "docs/results/adam-predictions.json").read_text())
    oracle = adam.oracle_trajectories(adam.INPUTS)
    names = ("adam", "amsgrad")
    declared = read_declaration({
        "schema_version": 1,
        "outputs": {**{name: {"length": 30000, "min": -1, "max": 1} for name in names}, **{f"{name}_final": {"min": -1, "max": 1} for name in names}},
        "data": {**{f"true_{name}": oracle[name]["positions"] for name in names},
                 **{f"true_{name}_final": oracle[name]["final_position"] for name in names}},
        "formulas": {"gradient": "cycle([3, -1, -1], 30000)", "gap": "adam_regret - amsgrad_regret",
                     **{f"{name}_regret": f"mean(gradient * ({name} + 1))" for name in names}},
        "valid_when": [f"max(abs({name} - true_{name})) <= 1e-10" for name in names]
        + [f"abs({name}_final - true_{name}_final) <= 1e-10" for name in names],
        "pass_when": ["abs(gap - 0.6150479326113306) <= 1e-10"],
        "metric": {"name": "gap", "id": adam.METRIC, "units": adam.UNITS, "samples": "adam"}})
    reference = adam.build_reference(adam.INPUTS)

    def both(trace):
        flat = {**{name: trace[name]["positions"] for name in names}, **{f"{name}_final": trace[name]["final_position"] for name in names}}
        return adam.score_adam(adam.INPUTS, trace, reference), score_declared({}, flat, declared)

    installed, declared_result = both(recorded)
    assert installed["verdict"] == declared_result["verdict"] == "pass"
    assert installed["value"] == declared_result["value"] == 0.6150479326113306 and declared_result["samples"] == 30000
    # A pair of changes that cancels in the gap still fails, because the trace itself is checked.
    cancelling = json.loads(json.dumps(recorded))
    cancelling["adam"]["positions"][3001] -= 1e-6
    cancelling["adam"]["positions"][3002] += 1e-6
    drifting = json.loads(json.dumps(recorded))
    drifting["amsgrad"]["positions"] = [value * 0.999 for value in drifting["amsgrad"]["positions"]]
    swapped = dict(recorded, adam=recorded["amsgrad"], amsgrad=recorded["adam"])
    for trace in (cancelling, drifting, swapped):
        installed, declared_result = both(trace)
        assert installed["verdict"] == declared_result["verdict"] == "fail"
        assert installed["observation_valid"] is declared_result["observation_valid"] is False
        assert math.isclose(installed["value"], declared_result["value"], abs_tol=1e-15)


# -- a closed language -----------------------------------------------------------------

@pytest.mark.parametrize("formula", [
    "__import__('os').system('true')", "x.__class__", "(lambda: 1)()", "[v for v in x]", "sum(v for v in x)", "open('a')", "eval('1')",
    "x if x else 1", "x and 1", "not x", "x @ x", "x // 2", "x % 2", "x << 9", "x ** 0.5", "x ** 9", "x ** y", "2 ** 2 ** 9", "{1: 2}", "(1, 2)",
    "f'{x}'", "b'x'", "True", "None", "1j", "...", "x[::2]", "x[1.5]", "x[1:x]", "x[(1, 2)]", "sum(x, start=1)", "sum(*x)", "sum(x, x)", "sum()",
    "max", "x := 1", "x; x", "x = 1", "await x", "x is x", "x in x", "1e999", "~x", "[x]", "[]", "[1, [2]]", "", "   ", "x" * 601, "-" * 400 + "x",
    "(" * 300 + "x" + ")" * 300, "x\x00", 7, None, ["x"]])
def test_formulas_outside_the_closed_set_are_refused(formula):
    with pytest.raises(BundleError):
        score_declared({}, {"x": [1, 2]}, declare({"m": formula, "y": "1"}))


@pytest.mark.parametrize(("change", "message"), [
    ({"outputs": {}}, "outputs must map"), ({"outputs": {"x": {"max_length": 5}, "spare": {}}}, "No condition depends on output spare"),
    ({"outputs": {"sum": {}}}, "unusable name"), ({"outputs": {"x y": {}}}, "unusable name"), ({"outputs": {"x": {"type": "image"}}}, "numbers or text"),
    ({"outputs": {"x": {"max_length": 5, "limit": 3}}}, "unsupported rules: limit"), ({"outputs": {"x": {"min_length": 2}}}, "use length"),
    ({"outputs": {"x": {"max_length": 5, "min": 2, "max": 1}}}, "min is above max"), ({"outputs": {"x": {"length": "m"}}}, "must name an input or reference"),
    ({"outputs": {"x": {"length": 0}}}, "from 1 to"), ({"outputs": {"x": {"unique": True}}}, "only a list"),
    ({"pass_when": []}, "must list conditions"), ({"pass_when": ["m"]}, "must be a comparison"), ({"pass_when": ["1 < 2"]}, "never looks at the submission"),
    ({"pass_when": ["sum(x) > 0"]}, "must take part in pass_when"), ({"pass_when": ["m > limit"]}, "undeclared name: limit"),
    ({"formulas": {"m": "sum(x) + a", "a": "b", "b": "a"}}, "in a circle"), ({"formulas": {"m": "m + 1"}}, "in a circle"),
    ({"formulas": {"m": "sum(x)", "x": "1"}}, "its own name"), ({"data": {"m": 1}}, "its own name"), ({"data": {"y": [1, "a"]}}, "finite number"),
    ({"data": {"y": [True]}}, "finite number"), ({"metric": {"name": "m"}}, "needs its units"), ({"metric": {"name": "other", "units": "u"}}, "must name"),
    ({"metric": {"name": "m", "units": "u", "samples": "m"}}, "samples must name"), ({"metric": {"name": "m", "units": "u", "id": "a b"}}, "short identifier"),
    ({"schema_version": True}, "Unsupported"), ({"plugin": "x"}, "Unsupported")])
def test_unsound_declarations_are_refused_before_any_submission(change, message):
    with pytest.raises(BundleError, match=message):
        read_declaration({**declare(), **change})


def test_formula_order_does_not_matter():
    forward = declare({"a": "sum(x)", "b": "a * 2", "m": "b + 1"})
    backward = declare({"m": "b + 1", "b": "a * 2", "a": "sum(x)"})
    assert score_declared({}, {"x": [1, 2]}, forward)["value"] == score_declared({}, {"x": [1, 2]}, backward)["value"] == 7


def test_flags_cannot_be_mistaken_for_positions():
    data = {"flag": [0, 1, 1], "place": [2, 0], "low": [-1]}
    assert measure("sum(x[flag == 1])", {"x": [5, 6, 7]}, data=data) == 13
    assert measure("sum(x[(flag == 1) * (x > 6)])", {"x": [5, 6, 7]}, data=data) == 7
    assert measure("sum(x[place])", {"x": [5, 6, 7]}, data=data) == 12
    for formula in ("sum(x[flag])", "sum(x[1 - flag])", "sum(x[flag * 1])", "sum(x[low])", "sum(x[x])"):
        with pytest.raises(BundleError):
            measure(formula, {"x": [5, 6, 7]}, data=data)
    # With two items a computed flag holds no repeats, so only the rule about names stops it.
    with pytest.raises(BundleError, match="use a comparison"):
        measure("x[1 - flag][0]", {"x": [5, 6]}, data={"flag": [0, 1]})


def test_chained_comparisons_need_every_link():
    assert measure("sum(0 < x < 3)", {"x": [-1, 1, 2, 3, 9]}) == 2
    assert measure("sum(x == x[0] == 4)", {"x": [4, 4, 1]}) == 2


@pytest.mark.parametrize("formula", ["sum(x) / 0", "sum(x / (x - x))", "log(0)", "log(0 - 1)", "sqrt(0 - 1)", "mean(x[x > 99])", "max(x[x > 99])",
                                     "sum(x + x[1:])", "x + 1", "x[7]", "x[5:]", "cycle(x, 0)", "cycle(x, 1.5)", "sum(cycle(x, x))", "sum(3)"])
def test_undefined_results_are_refused_not_guessed(formula):
    with pytest.raises(BundleError):
        measure(formula, {"x": [1, 2, 3]})


# -- the submission --------------------------------------------------------------------

@pytest.mark.parametrize(("rule", "value"), [
    ({"length": 2}, [1]), ({"length": 2}, 1), ({}, [1]), ({"length": 2}, [1, "2"]), ({"length": 2}, [1, True]), ({"length": 2}, [1, None]),
    ({"length": 2}, [1, float("nan")]), ({"length": 2}, [1, float("inf")]), ({"length": 1}, [float("-inf")]),
    ({"length": 2, "max": 1}, [1, 1.0000000001]), ({"length": 2, "min": 0}, [0, -1e-300]), ({"length": 2, "whole": True}, [1, 1.5]),
    ({"length": 2, "unique": True}, [1, 1.0]), ({"type": "text", "length": 1}, [1]), ({"length": 1}, ["1"]),
    ({"type": "text", "length": 1, "choices": ["a"]}, ["b"]), ({"max_length": 2}, []), ({"max_length": 2}, [1, 2, 3]), ({"length": 1}, [[1]]), ({"length": 1}, None)])
def test_answers_in_the_wrong_format_cannot_be_scored(rule, value):
    text = rule.get("type") == "text"
    declared = declare({"m": 'mean(x == "a")' if text else "count(x)"}, outputs={"x": rule})
    with pytest.raises(ContractError):
        score_declared({}, {"x": value}, declared)
    with pytest.raises(ContractError, match="missing"):
        score_declared({}, {}, declared)


def test_invalid_observation_fails_and_reports_no_hidden_values():
    declared = declare({"m": "mean(x) / spread", "spread": "max(x) - min(x)", "secret_total": "sum(secret)", "error": "m - secret_total"},
                       ["abs(error) <= 1"], data={"secret": [0.125, 0.25]}, valid_when=["max(x) > min(x)"])
    constant = score_declared({}, {"x": [4, 4]}, declared)
    assert constant["verdict"] == "fail" and constant["failure_reason"] == "invalid_observation" and constant["value"] is None
    normal = score_declared({}, {"x": [1, 2], "ignored": "extra fields change nothing"}, declared)
    assert normal["verdict"] == "fail" and normal["failure_reason"] == "pass_rule_not_met"
    assert normal["checks"] == [{"condition": "valid_when 1", "holds": True}, {"condition": "pass_when 1", "holds": False}]
    assert "secret_total" not in normal["measurements"] and "0.375" not in json.dumps(normal)


def test_public_contract_says_what_to_write_and_not_how_it_is_judged():
    declared = read_declaration(declare({"m": "mean(x == truth)"}, ["m > 0.77"], {"x": {"type": "text", "length": "truth", "choices": ["a", "b"], "description": "Label"}},
                                        data={"truth": ["a", "b", "b"]}))
    assert output_contract(declared, {}) == {"x": {"type": "list of texts", "length": 3, "choices": ["a", "b"], "description": "Label"}}


# -- limits ----------------------------------------------------------------------------

@pytest.mark.parametrize(("formulas", "predictions"), [
    ({"a": "x**8", "b": "a**8", "c": "b**8", "m": "sum(c)"}, {"x": [1.123456789]}),
    ({"m": "max(exp(x))"}, {"x": [1e6]}), ({"m": "max(exp(x))"}, {"x": [1e308]}), ({"m": "sum(x / 3)"}, {"x": [5e-324]}),
    ({"a": "cycle(x, 1000000)", "b": "cycle(x, 1000001)", "m": "sum(a) + sum(b)"}, {"x": [1]}),
    ({**{f"a{n}": f"rank({'cycle(x, 1000000)' if n == 0 else f'a{n - 1}'})" for n in range(100)}, "m": "sum(a99)"}, {"x": [2, 1, 3]}),
    ({**{f"a{n}": "cycle(x, 1000000) + 0.5" for n in range(100)}, "m": " + ".join(f"sum(a{n})" for n in range(40)),
      "n": " + ".join(f"sum(a{n})" for n in range(40, 80))}, {"x": [2, 1, 3]})])
def test_costly_formulas_are_refused_in_bounded_time(formulas, predictions):
    started = time.monotonic()
    with pytest.raises(BundleError):
        score_declared({}, predictions, declare(formulas, ["m >= 0", "n >= 0"] if "n" in formulas else ["m >= 0"]))
    assert time.monotonic() - started < 25


def test_memory_kept_by_named_results_is_limited(monkeypatch):
    declared = declare({"a": "x + 1", "b": "a + 1", "m": "sum(b)"})
    assert score_declared({}, {"x": [1] * 100}, declared)["value"] == 300
    monkeypatch.setattr(declared_metrics, "MAX_HELD", 6000)
    with pytest.raises(BundleError, match="hold more data"):
        score_declared({}, {"x": [1] * 100}, declared)


def test_random_text_never_escapes_the_parser():
    rng, alphabet = random.Random(11), "xm01.9*+-/()[]<>=!,:'\"\\ eEjJ_@#%&|^~{}\n\tλ²½٣"
    for _ in range(4000):
        try:
            parse("".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 24))))
        except BundleError:
            pass


def test_interpreter_version_is_pinned_like_every_other_scorer():
    assert SCORER_PROTOCOLS[SCORER] == SCORER
    assert score(SCORER, {}, {"x": [1]}, declare())["authority"] == "trusted_recomputation"

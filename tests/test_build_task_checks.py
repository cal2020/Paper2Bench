"""What build-task refuses and what it must let through, on small synthetic tasks."""
import json

import pytest
import yaml

from paper2bench.bundles import BundleError
from paper2bench.task_builder import build_task

LABELS = [3, 1, 4, 1, 5, 9, 2, 6]
NAMES = ["cat", "dog", "dog", "owl", "cat", "red fox"]


def build(tmp_path, scoring, good, bad, *, inputs=None, files=None):
    """Write a description with its files, then build it."""
    source = tmp_path / "source"
    source.mkdir()
    named = {"solution.py": "print(1)\n", "input.json": json.dumps(inputs or {"n": 7}), "good.json": json.dumps(good),
             "bad.json": json.dumps(bad), **(files or {})}
    for name, content in named.items():
        (source / name).write_text(content, encoding="utf-8")
    description = {"schema_version": 1, "task": {"task_id": "small", "research_question": "Synthetic question", "paper_type": "empirical_study",
                                                 "method_kind": "systems", "task_mode": "from_scratch", "readiness": "ready"},
                   "submission": "solution.py", "inputs": "input.json", "files": list(files or {}),
                   "scoring": {"schema_version": 1, "metric": {"name": "result", "units": "units"}, **scoring},
                   "examples": {"good": "good.json", "bad": ["bad.json"]}}
    if "task.yaml" in description["files"]:
        del named["task.yaml"]
    (source / "task.yaml").write_text(yaml.safe_dump(description, sort_keys=False), encoding="utf-8")
    return build_task(source / "task.yaml", tmp_path / "task")


def close_to(truth, **rule):
    return {"outputs": {"answer": rule}, "data": {"truth": truth}, "formulas": {"result": "abs(answer - truth)"}, "pass_when": ["result <= 0.5"]}


def same_as(truth, **rule):
    return {"outputs": {"answer": rule}, "data": {"truth": truth}, "formulas": {"result": "answer == truth"}, "pass_when": ["result == 1"]}


def share_right(items):
    kind = {"type": "text"} if type(items[0]) is str else {}
    return {"outputs": {"answer": {"length": "labels", **kind}}, "data": {"labels": items}, "formulas": {"result": "mean(answer == labels)"},
            "pass_when": ["result >= 0.9"]}


# -- one right value is the answer, not a way to ignore the question ---------------------

@pytest.mark.parametrize(("scoring", "good", "bad"), [
    (close_to(42.5), 42.5, 40), (close_to(-7), -7, 3), (close_to(42.5, min=0, max=100), 42.5, 40), (close_to(12, min=10, whole=True), 12, 11),
    (close_to(-12, max=-10), -12, -11), (same_as("b", type="text", choices=["a", "b", "c"]), "b", "a"), (same_as("Paris", type="text"), "Paris", "Rome")])
def test_a_task_with_one_answer_can_be_built(tmp_path, scoring, good, bad):
    calibration = build(tmp_path, scoring, {"answer": good}, {"answer": bad})["calibration"]
    assert calibration["ignoring_the_question"] and all(item["outcome"] == "fail" for item in calibration["ignoring_the_question"])


def test_a_list_of_one_item_and_several_single_answers_can_be_built(tmp_path):
    scoring = {"outputs": {"slope": {}, "shift": {"length": 1}}, "data": {"truth": 2.5}, "formulas": {"result": "abs(slope - truth) + abs(shift[0] + 8)"},
               "pass_when": ["result <= 0.1"]}
    assert build(tmp_path, scoring, {"slope": 2.5, "shift": [-8]}, {"slope": 1, "shift": [-8]})["readiness"] == "ready"


@pytest.mark.parametrize(("scoring", "good", "bad", "kind"), [
    (close_to(0.3), 0.3, 40, "zero"), (close_to(1), 1, 40, "one"), (close_to(99.8, min=0, max=100), 99.8, 40, "highest"),
    (close_to(5, min=5, max=100), 5, 40, "zero"), (same_as("a", type="text", choices=["a", "b", "c"]), "a", "b", "first choice"),
    (same_as("c", type="text", choices=["a", "b", "c"]), "c", "b", "last choice")])
def test_a_constant_that_needs_no_knowledge_is_still_refused(tmp_path, scoring, good, bad, kind):
    with pytest.raises(BundleError, match=f"ignores the question passes: every value is the {kind}"):
        build(tmp_path, scoring, {"answer": good}, {"answer": bad})


def test_the_best_constant_for_a_whole_list_is_still_tried(tmp_path):
    scoring = {**share_right(LABELS), "formulas": {"result": "mean(abs(answer - labels))"}, "pass_when": ["result <= 2.3"]}
    with pytest.raises(BundleError, match="every value is the average right value"):
        build(tmp_path, scoring, {"answer": LABELS}, {"answer": [90] * 8})

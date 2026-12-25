"""A task description means what its author reads, and an error names the place to repair."""
import json

import pytest

from paper2bench.bundles import BundleError
from paper2bench.task_builder import build_task, load_description

HEAD = """schema_version: 1
task: {task_id: small, research_question: Synthetic question, paper_type: empirical_study, method_kind: systems, task_mode: from_scratch, readiness: ready}
submission: solution.py
inputs: input.json
examples: {good: good.json, bad: [bad.json]}
"""
SCORING = """scoring:
  schema_version: 1
  outputs: {answer: {length: labels}}
  data: {labels: [3, 1, 4, 1]}
  formulas: {right: mean(answer == labels)}
  pass_when: [right >= 0.9]
  metric: {name: right, units: fraction}
"""


def build(tmp_path, scoring, good="[3, 1, 4, 1]", bad="[3, 1, 0, 0]"):
    for name, content in {"solution.py": "print(1)\n", "input.json": '{"n": 7}', "good.json": f'{{"answer": {good}}}', "bad.json": f'{{"answer": {bad}}}',
                          "task.yaml": HEAD + scoring}.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    return build_task(tmp_path / "task.yaml", tmp_path / "task")


def test_the_unchanged_description_builds(tmp_path):
    assert build(tmp_path, SCORING)["readiness"] == "ready"


@pytest.mark.parametrize(("extra", "field", "line"), [
    ("  pass_when: [right >= 0.6]\n", "pass_when", 13), ("  data: {labels: [1, 1, 1, 1]}\n", "data", 13), ("limits: {}\nlimits: {}\n", "limits", 14)])
def test_a_field_given_twice_is_refused(tmp_path, extra, field, line):
    # YAML keeps only the last one, so a stricter rule written first would silently disappear.
    with pytest.raises(BundleError, match=rf"'{field}' is given twice(.|\n)*line {line}"):
        build(tmp_path, SCORING + extra)


def test_a_formula_given_twice_on_one_line_is_refused(tmp_path):
    with pytest.raises(BundleError, match="'right' is given twice"):
        build(tmp_path, SCORING.replace("{right: mean(answer == labels)}", "{right: mean(answer == labels), right: mean(answer)}"))


def test_shared_yaml_blocks_still_work(tmp_path):
    (tmp_path / "task.yaml").write_text("schema_version: 1\ntask: {task_id: a}\nscoring:\n  outputs:\n    a: &shape {length: 4, min: 0}\n"
                                        "    b: &wide {<<: *shape, min: -1}\n    c: {<<: *wide, max: 5}\n", encoding="utf-8")
    assert load_description(tmp_path / "task.yaml")["scoring"]["outputs"] == {
        "a": {"length": 4, "min": 0}, "b": {"length": 4, "min": -1}, "c": {"length": 4, "min": -1, "max": 5}}


@pytest.mark.parametrize(("old", "new", "message"), [
    ("[3, 1, 4, 1]", "[yes, no, no, yes]", "Reference value labels: YAML reads yes, no, on and off as true or false; put them in quotes"),
    ("{length: labels}", "{length: labels, type: text, choices: [yes, no]}", "Output answer: YAML reads yes, no, on and off as true or false; put them in quotes"),
    ("[3, 1, 4, 1]", "[2020-01-01, 2020-01-02]", "put dates in quotes(.|\n)*line 9"),
    ("[3, 1, 4, 1]", '["3", "1", "4", "1"]', r"Text is compared with numbers.*\(formula right\)"),
    ("mean(answer == labels)", "'mean(answer - [1, 2, 3])'", r"Lists of different lengths: 4 and 3 \(formula right\)"),
    ("right >= 0.9", "right / (right - 1) < 0", r"Division by zero in a scoring formula \(pass_when 1\)"),
    ("length: labels", "length: size", "Output answer: length must name an input or reference list"),
    ("mean(answer == labels)", "mean(answer == class)", "Formula right uses class, a word formulas cannot use as a name; rename it")])
def test_errors_name_the_place_to_repair(tmp_path, old, new, message):
    scoring = SCORING.replace(old, new)
    if "size" in new:
        scoring = scoring.replace("labels: [", "size: 4, labels: [")
    if "class" in new:
        scoring = scoring.replace("labels: [", "class: [2, 2, 2, 2], labels: [")
    with pytest.raises(BundleError, match=message):
        build(tmp_path, scoring)


@pytest.mark.parametrize(("good", "message"), [("[3, 1, NaN, 1]", "good.json: Invalid bounded JSON input: Nonfinite"), ("[3, 1", "good.json: Invalid bounded JSON input: Expecting"),
                                               ('1, "answer": 2', "good.json: Invalid bounded JSON input: Duplicate JSON key: answer")])
def test_a_broken_example_file_is_named(tmp_path, good, message):
    with pytest.raises(BundleError, match=message):
        build(tmp_path, SCORING, good=good)


def test_an_example_that_is_not_an_object_is_named(tmp_path):
    build(tmp_path, SCORING)
    (tmp_path / "bad.json").write_text(json.dumps([1, 2]))
    with pytest.raises(BundleError, match="bad.json must hold one JSON object"):
        build_task(tmp_path / "task.yaml", tmp_path / "other")

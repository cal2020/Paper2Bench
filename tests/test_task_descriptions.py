"""A task description means what its author reads, and an error names the place to repair."""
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

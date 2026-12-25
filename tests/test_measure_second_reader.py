"""The second-reader measurement, driven by scripted readers whose results are known in advance."""
import importlib.util
import json
import re

import pytest
import test_grounded_authoring as authoring
from test_grounded_authoring import CORPUS, model_server, profile

from paper2bench.runtime_config import load_runtime_config

SPEC = importlib.util.spec_from_file_location("measure_second_reader", CORPUS.parents[2] / "scripts/measure_second_reader.py")
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


class Reader:
    """Stands in for the model server's script; ``answer`` gets the user message."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def reply(self, stage, user):
        return self.answer(user)


def run(tmp_path, monkeypatch, answer, **options):
    monkeypatch.setitem(authoring.STAGES, "You compare an experiment plan", "reader")
    reader = Reader(answer)
    with model_server(reader) as endpoint:
        settings = profile(endpoint)
        settings["budgets"]["evaluation"]["requests"] = options.pop("requests", 60)
        return script.measure(CORPUS, settings, tmp_path / "runs", papers=("rent-lottery", "dawn-chorus"), announce=lambda text: None, **options), reader


def everything(user):
    return json.dumps({"objections": [{"requirement": tag, "problem": "differs", "why": "x"} for tag in re.findall(r"(?m)^\[(REQ-\d+)\]", user)]})


def test_a_reader_that_never_objects_adds_nothing(tmp_path, monkeypatch):
    result, reader = run(tmp_path, monkeypatch, lambda user: '{"objections": []}')
    totals = result["totals"]
    assert len(reader.calls) == totals["plans"] == 20 and totals["false_alarms_on_faithful_plans"] == 0
    for kind in ("facts", "wording"):
        assert totals[kind]["reader"]["caught"] == 0 and totals[kind]["either"] == totals[kind]["checker"]
    assert totals["facts"]["checker"]["of"] + totals["wording"]["checker"]["of"] == 16


def test_a_reader_that_always_objects_is_exposed_by_its_false_alarms(tmp_path, monkeypatch):
    totals = run(tmp_path, monkeypatch, everything)[0]["totals"]
    assert all(totals[kind]["reader"]["caught"] == totals[kind]["reader"]["of"] for kind in ("facts", "wording"))
    assert totals["faithful_plans_without_a_false_alarm"] == 0 and totals["false_alarms_on_faithful_plans"] == 4 * 11


@pytest.mark.parametrize("answer", ["not json", '{"objections": [{"requirement": "REQ-99", "problem": "differs"}]}', '{"objections": "none"}',
                                    '{"objections": [{"requirement": "REQ-1", "problem": "perhaps"}]}', '{}'])
def test_unusable_answers_are_counted_and_never_read_as_agreement(tmp_path, monkeypatch, answer):
    totals = run(tmp_path, monkeypatch, lambda user: answer, per_paper=1)[0]["totals"]
    assert totals["unusable_answers"] == totals["plans"] == 6 and totals["faithful_plans"] == 0


def test_the_reader_sees_neither_results_nor_which_plan_is_wrong(tmp_path, monkeypatch):
    _, reader = run(tmp_path, monkeypatch, lambda user: '{"objections": []}')
    for _, system, user in reader.calls:
        assert "1.9 percentage points" not in user and "21.4 species" not in user
        assert not re.search(r"planted|defect|faithful|mistake", system + user)


def test_a_budget_that_cannot_cover_the_plans_is_refused_before_any_call(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs 20 judge calls, but the profile's evaluation budget allows 5"):
        run(tmp_path, monkeypatch, everything, requests=5)


def test_the_local_measurement_profile_is_valid_and_large_enough(monkeypatch):
    monkeypatch.setenv("P2B_LOCAL_MODEL", "scripted")
    config = load_runtime_config(CORPUS.parents[1] / "runtime.measure-local.yaml")
    assert config.policy["data_egress"] == "local_only"
    assert sum(1 for _ in script.plans(CORPUS, script.PAPERS, 8, 0)) == 80 <= config.budgets["evaluation"]["requests"]

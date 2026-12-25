"""The real-model harness, driven by the scripted model: it measures, it does not judge a model."""
import importlib.util
import json
import shutil

import pytest
from test_grounded_authoring import CORPUS, RECORDED, Script, fix_recorded_faults, flawed, model_server, profile

SPEC = importlib.util.spec_from_file_location("measure_model_drafts", CORPUS.parents[2] / "scripts/measure_model_drafts.py")
harness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness)


@pytest.fixture
def cases(tmp_path):
    folder = tmp_path / "cases"
    folder.mkdir()
    shutil.copy(CORPUS / "adaptive-steps.yaml", folder)
    return folder


def test_every_draft_is_scored_against_the_stored_requirements(tmp_path, cases):
    script = Script(flawed(*RECORDED), [fix_recorded_faults])
    with model_server(script) as endpoint:
        result = harness.measure(cases, tmp_path / "work", profile(endpoint))
    drafts, totals = result["by_paper"][0]["drafts"], result["totals"]
    assert script.stages().count("plan") == 2 and script.stages().count("repair") == 1
    # The scripted model writes the same draft both times, so only the repair can differ.
    assert drafts["ordinary"] == drafts["grounded_before_repair"]
    assert drafts["ordinary"]["errors"] + drafts["ordinary"]["warnings"] >= 4 and drafts["grounded_after_repair"]["errors"] == 0
    assert drafts["ordinary"]["critical_requirements_reflected"] < drafts["ordinary"]["critical_requirements"]
    assert drafts["grounded_after_repair"]["critical_requirements_reflected"] == drafts["ordinary"]["critical_requirements"]
    assert totals["papers_with_every_draft"] == 1 and totals["grounded_after_repair"]["errors"] == 0
    assert result["human_review"] == "not_done" and result["pdf_reading_exercised"] is False
    json.dumps(result, allow_nan=False)


def test_review_pack_hides_which_draft_is_which(tmp_path, cases):
    script = Script(flawed(*RECORDED), [fix_recorded_faults])
    with model_server(script) as endpoint:
        harness.measure(cases, tmp_path / "work", profile(endpoint))
    review = tmp_path / "work/review"
    key = json.loads((review / "key.json").read_text())["adaptive-steps"]
    texts = {key[label]: (review / f"adaptive-steps/{label}.md").read_text() for label in "AB"}
    assert set(key.values()) == {"ordinary", "grounded_after_repair"}
    assert "Squared distance" in texts["ordinary"] and "Average regret" in texts["grounded_after_repair"]
    # A citation tag would give the answer away.
    assert not any("REQ-" in text or "ground" in text.lower() for text in texts.values())
    orders = set()
    for seed in range(12):
        harness.write_review(tmp_path / f"order-{seed}", [({"id": "p", "research_question": "q", "source": "s"},
                                                          {"ordinary": "x", "grounded_after_repair": "y"})], seed)
        orders.add((tmp_path / f"order-{seed}/p/A.md").read_text())
    assert orders == {"x", "y"}


def test_failed_drafts_are_reported_and_left_out_of_the_comparison(tmp_path, cases):
    shutil.copy(CORPUS / "fraud.yaml", cases)
    script = Script(flawed(*RECORDED), [fix_recorded_faults])
    ordinary = script.reply

    def reply(stage, user):
        return "no usable YAML here: [" if stage == "extract" and "fraud" in user.lower() else ordinary(stage, user)

    script.reply = reply
    with model_server(script) as endpoint:
        result = harness.measure(cases, tmp_path / "work", profile(endpoint))
    assert result["totals"]["papers"] == 2 and result["totals"]["papers_with_every_draft"] == 1
    assert result["totals"]["papers_with_a_failed_draft"] == ["fraud"]
    assert set(result["by_paper"][1]["failed"]) == {"ordinary", "grounded"} and result["by_paper"][1]["drafts"] == {}
    assert result["totals"]["ordinary"]["errors"] == result["by_paper"][0]["drafts"]["ordinary"]["errors"]

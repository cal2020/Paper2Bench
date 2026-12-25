"""The draft checker: one test per kind of finding, its measured record, and hostile input."""
import copy
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from paper2bench.bundles import canonical_json
from paper2bench.evidence import index_text
from paper2bench.grounding import TRACK_RECORD, GroundingError, SourceView, audit_draft, blocks, protected_config, report_markdown
from paper2bench.instruction_generator import render_instruction
from paper2bench.source_facts import (acronyms, attachments, converted, cuts_number, denies, exchanged, forbidden, is_negated, lex, limit_of,
                                      locators, opposite_wording, same_filter, shares, stem, swapped_order, swapped_values, term, unit_of)

ROOT = Path(__file__).resolve().parents[1]
PAPER = """--- Page 1 ---
1 Methods
We train WidgetNet with a learning rate of 0.01 and a batch size of 256 for at most 30 epochs.
The step size decays as 0.1 / sqrt(t). No dropout is used. Heat the sample for 45 min at 350 K.
We use the QM9 dataset and compare with a random forest of 500 trees (Table 1).
Performance is the mean absolute error (MAE) on the test set. Figure 2 shows the setup.
--- Page 2 ---
2 Results
WidgetNet reaches a mean absolute error of 0.043, the forest 0.118.
"""
QUESTION = "Does WidgetNet beat a random forest?"
CONFIG = {"task_id": "widget", "paper_type": "novel_architecture", "research_question": QUESTION,
          "proposed_method": {"name": "WidgetNet", "summary": "A network for molecules.", "key_components": ["Decaying step size"]},
          "baselines": ["random forest"], "datasets": [{"name": "QM9", "source": "unknown", "description": "Molecules."}],
          "constraints": ["Do NOT use web search"]}
PLAN = """## Experimental Design
- Train WidgetNet with a learning rate of 0.01 and a batch size of 256 for at most 30 epochs.
- Decay the step size as 0.1 / sqrt(t). Do not use dropout.
- Heat the sample for 45 min at 350 K.
- Baseline: a random forest of 500 trees (Table 1).
## Evaluation Details
- Mean absolute error on the test set.
"""
QUOTES = {"rate": ("hyperparameter", "Use a learning rate of 0.01 and a batch size of 256", "a learning rate of 0.01 and a batch size of 256"),
          "epochs": ("hyperparameter", "Train for at most 30 epochs", "for at most 30 epochs"),
          "decay": ("method", "Decay the step size as 0.1 / sqrt(t)", "The step size decays as 0.1 / sqrt(t)."),
          "dropout": ("constraint", "Use no dropout", "No dropout is used."),
          "forest": ("method", "Compare with a random forest of 500 trees", "compare with a random forest of 500 trees"),
          "metric": ("metric", "Performance is the mean absolute error on the test set", "Performance is the mean absolute error (MAE) on the test set."),
          "result": ("result", "WidgetNet reaches a mean absolute error of 0.043", "WidgetNet reaches a mean absolute error of 0.043")}


@pytest.fixture(scope="module")
def index():
    return index_text(PAPER)


def requirements(index, *names, **changes):
    items = []
    for name in names or QUOTES:
        kind, text, quote = QUOTES[name]
        span = next(span for span in index["spans"] if quote in _text(index, span))
        items.append({"id": name, "kind": kind, "text": text, "status": "stated", "critical": True, "reason": "",
                      "evidence": [{"span_id": span["id"], "quote": quote}], **changes})
    return items


def _text(index, span):
    page = next(page for page in index["pages"] if page["page"] == span["page"])
    return page["text"][span["start"]:span["end"]]


def audit(index, *, plan=PLAN, config=None, items=None, instruction="", **options):
    return audit_draft(index, requirements(index) if items is None else items, config=config or CONFIG, plan=plan,
                       instruction=instruction, research_question=QUESTION, **options)


def errors(report):
    return [item for item in report["findings"] if item["severity"] == "error"]


def flagged(report):
    """Errors and warnings: everything a person is asked to look at."""
    return [item for item in report["findings"] if item["severity"] != "info"]


def test_faithful_draft_is_clean_and_every_value_carries_a_source_quote(index):
    report = audit(index)
    assert report["status"] == "clean" and not report["findings"]
    assert report["summary"]["critical_requirements_reflected"] == report["summary"]["critical_requirements"] == 6
    assert report["scientific_verdict"] == "not_assessed"
    quoted = {item["subject"]: item["evidence"][0] for item in report["support"] if item["evidence"]}
    assert "learning rate of 0.01" in quoted["0.01"]["quote"]
    spans = {span["id"]: _text(index, span) for span in index["spans"]}
    for entry in quoted.values():
        assert spans[entry["span_id"]][entry["start"]:entry["end"]] == entry["quote"]


@pytest.mark.parametrize(("old", "new", "kind", "severity", "message"), [
    ("learning rate of 0.01", "learning rate of 0.05", "conflicting_value", "error", "gives 0.01 for this setting, not 0.05"),
    ("batch size of 256", "batch size of 64", "conflicting_value", "error", "not 64"),
    ("a random forest of 500 trees", "a random forest of 100 trees", "conflicting_value", "error", "500"),
    ("for 45 min", "for 45 h", "wrong_unit", "error", "in minutes, not hours"),
    ("(Table 1)", "(Table 4)", "unknown_reference", "error", "no table 4, only table 1."),
    ("- Heat the sample for 45 min at 350 K.", "- Heat the sample for 45 min at 350 K, then cool it for 77 min.", "unsupported_value", "warning", "never states 77"),
    ("0.1 / sqrt(t)", "0.1", "incomplete_requirement:missing", "warning", "missing sqrt"),
    ("Decay the step size as 0.1 / sqrt(t).", "Use a constant step size of 0.1.", "reversed_meaning:opposite", "warning", "constant"),
    ("Do not use dropout.", "Use dropout after every layer.", "reversed_meaning:denial", "warning", "rules this out"),
    ("for at most 30 epochs", "for at least 30 epochs", "reversed_meaning:limit", "warning", "a maximum"),
    ("- Mean absolute error on the test set.", "- Accuracy on the test set.", "reversed_meaning:metric", "error", "measures mean absolute error"),
    (" Do not use dropout.", "", "omitted_requirement", "warning", "Use no dropout"),
])
def test_each_kind_of_mistake_is_named_with_its_line(index, old, new, kind, severity, message):
    assert PLAN.count(old) == 1
    found = [item for item in flagged(audit(index, plan=PLAN.replace(old, new))) if (item["kind"], item["severity"]) == (kind, severity)]
    assert any(message in item["message"] for item in found), found
    if found[0]["line"]:
        assert new.split("\n")[0][:12].strip("- ") in PLAN.replace(old, new).splitlines()[found[0]["line"] - 1]


def test_results_may_not_leak_into_text_the_candidate_reads(index):
    config = copy.deepcopy(CONFIG)
    config["proposed_method"]["summary"] = "A network that reaches a mean absolute error of 0.043."
    # Rendered instructions show the summary; before rendering, the field itself is checked.
    for instruction in ("", render_instruction(config)):
        assert "result_leak" in {item["code"] for item in errors(audit(index, config=config, instruction=instruction))}
    assert "result_leak" in {item["code"] for item in errors(audit(index, instruction="Aim for a mean absolute error of 0.043."))}
    # The reference plan is curator-only, so the same words there are not a leak.
    assert "result_leak" not in {item["code"] for item in audit(index, plan=PLAN + "- The paper reports a mean absolute error of 0.043.\n")["findings"]}


def test_names_and_model_ids_must_come_from_the_paper(index):
    config = dict(CONFIG, datasets=[{"name": "ZINC250k", "source": "huggingface", "description": "x",
                                     "loader": 'load_dataset("someone/qm9")'}], baselines=["random forest", "SchNet"],
                  models={"api": ["gpt-4o"], "huggingface": ["acme/WidgetNet"]})
    by_subject = {item["subject"]: item for item in audit(index, config=config)["findings"]}
    assert {by_subject[name]["code"] for name in ("ZINC250k", "SchNet", "gpt-4o")} == {"unsupported_name"}
    # The paper names WidgetNet and QM9, but never these repositories.
    assert by_subject["acme/WidgetNet"]["code"] == by_subject["someone/qm9"]["code"] == "unverified_identifier"
    assert by_subject["acme/WidgetNet"]["severity"] == "warning"


def test_declared_assumptions_are_allowed_and_undeclared_ones_are_not(index):
    line = "- Heat the sample for 45 min at 350 K.\n"
    declared = audit(index, plan=PLAN.replace(line, line + "- Random seed 1234 [assumed: the paper gives none].\n"))
    assert declared["status"] == "clean"
    assert flagged(audit(index, plan=PLAN.replace(line, line + "- Random seed 1234.\n")))


def test_values_the_user_put_in_the_question_need_no_source(index):
    report = audit_draft(index, requirements(index), config=CONFIG, plan=PLAN + "- Stop after 777 rounds.\n",
                         research_question="Compare both over 777 rounds.")
    assert not flagged(report)


def test_an_audit_with_nothing_to_check_is_inconclusive_not_clean(index):
    assert audit(index, items=[])["status"] == "inconclusive"
    assert audit(index, items=requirements(index, "rate", critical=False))["inconclusive_because"] == ["no_critical_requirements"]
    partial = audit(index, extraction={"status": "inconclusive"})
    assert partial["status"] == "inconclusive" and partial["inconclusive_because"] == ["extraction_incomplete"]


def test_requirement_that_overstates_its_own_quote_cannot_judge_a_draft(index):
    items = requirements(index)
    items[0]["text"] = "Use a learning rate of 0.5 and a batch size of 256"
    report = audit(index, items=items)
    verdicts = {item["id"]: item["verdict"] for item in report["coverage"]}
    assert verdicts["rate"] == "not_proven" and not errors(report)
    assert any(item["code"] == "unproven_requirement" for item in report["findings"])


def test_unresolved_critical_requirement_must_be_declared_in_the_draft(index):
    open_item = {"id": "seed", "kind": "hyperparameter", "text": "The random seed", "status": "unresolved", "critical": True,
                 "reason": "The paper gives no seed", "evidence": []}
    assert any(item["code"] == "unresolved_requirement" for item in flagged(audit(index, items=requirements(index) + [open_item])))
    stated = audit(index, items=requirements(index) + [open_item], plan=PLAN + "- Random seed: [uncertain]\n")
    assert not flagged(stated)


def test_citation_tags_must_exist_and_fit_their_line(index):
    unknown = audit(index, plan=PLAN + "- Clean up afterwards. [REQ-99]\n")
    assert any(item["code"] == "unknown_requirement" for item in flagged(unknown))
    wrong = audit(index, plan=PLAN + "\n## Notes\n\nWash the glassware.\nDry it overnight.\nLabel the flasks. [REQ-1]\nStore them.\nClose the lab.\nGo home.\n")
    assert any(item["code"] == "mislabelled_citation" for item in flagged(wrong))
    # A tag cannot stand in for the content it points at.
    tagged = PLAN.replace("0.1 / sqrt(t)", "0.1").replace("Decay the step size as 0.1.", "Decay the step size as 0.1. [REQ-3]")
    assert any(item["requirement"] == "REQ-3" for item in flagged(audit(index, plan=tagged)))


def test_stale_edited_or_foreign_evidence_is_refused(index):
    items = requirements(index)
    items[0]["evidence"][0]["quote"] = "a learning rate of 0.02"
    with pytest.raises(GroundingError, match="do not match this paper"):
        audit(index, items=items)
    with pytest.raises(GroundingError, match="different paper"):
        audit(index, view=SourceView(index_text("Methods\nAnother paper.")))
    tampered = copy.deepcopy(index)
    tampered["pages"][0]["text"] = tampered["pages"][0]["text"].replace("0.01", "0.02")
    with pytest.raises(ValueError):
        audit(tampered, items=[])


# -- how sure a finding is ------------------------------------------------------------

def test_a_kind_of_finding_blocks_only_after_it_was_right_nine_times_in_ten():
    assert blocks(9, 1, 3) and not blocks(8, 1, 3)
    assert not blocks(50, 0, 2)                         # Two papers may share one habit.
    assert not blocks(0, 0, 0)                          # Never seen is not the same as never wrong.


def test_the_record_in_the_checker_is_the_one_counted_from_the_recorded_rounds():
    counted = _script("measure_draft_checker").track_record()
    assert counted == json.loads((ROOT / "docs/results/draft-checker/track-record.json").read_text())
    assert {row["kind"]: (row["right"], row["wrong"], row["papers"]) for row in counted["kinds"]} == TRACK_RECORD
    # The first-run records say the same as the totals counted from their findings.
    rounds = [json.loads((ROOT / f"docs/results/draft-checker/round-{number}-holdout.json").read_text()) for number in range(1, 7)]
    recorded = counted["totals"]["as_recorded"]
    assert recorded["mistakes"]["caught_as_error"] == sum(item["planted_mistakes"]["outcomes"]["error"] for item in rounds) == 188
    assert recorded["correct_plans"]["false_errors"] == sum(item["faithful_drafts"]["errors"] for item in rounds) == 44
    # Grading again changes how sure a finding sounds, never whether there is one.
    for total in counted["totals"].values():
        assert total["mistakes"]["missed"] == recorded["mistakes"]["missed"]
        assert sum(total["correct_plans"][key] for key in ("false_errors", "false_warnings")) == 44 + 137


def test_records_of_new_rounds_can_be_counted_too():
    script = _script("measure_draft_checker")
    record = json.loads((ROOT / "docs/results/draft-checker/development.json").read_text())
    cases = {path.stem: script.yaml.safe_load(path.read_text(encoding="utf-8")) for path in script.PAPERS.glob("*.yaml")}
    counted = [(item, list(script.recorded_findings(item, cases[item["case"]]))) for item in record["planted"]]
    assert {kind for _, found in counted for _, kind, _, _ in found} - set(TRACK_RECORD) == {"unverified_identifier"} | {
        "reversed_meaning:" + rule for rule in ("unit", "function", "sign", "traded", "order")}       # Never came up in a round.
    # Read back from the text of the record, every mistake is caught the way the run itself saw it.
    outcomes = [item["outcome"].replace("off_target", "missed") for item, _ in counted]        # Pointing elsewhere is a miss.
    assert [script.caught(found, None) for _, found in counted] == outcomes


def test_every_finding_says_how_sure_it_is(index):
    config = dict(CONFIG, baselines=["random forest", "SchNet"])
    report = audit(index, config=config, plan=PLAN.replace("0.01", "0.05").replace("Do not use", "Use").replace("(Table 1)", "(Table 4)")
                   + "- Compare with SMOTE. [REQ-99]\n")
    assert len({item["kind"] for item in report["findings"]}) >= 6
    for item in report["findings"]:
        right, wrong, papers = TRACK_RECORD.get(item["kind"], (0, 0, 0))
        assert item["record"] == {"right": right, "wrong": wrong} and item["kind"].split(":")[0] == item["code"]
        assert item["severity"] != "error" or blocks(right, wrong, papers), item
    text = report_markdown(report)
    assert "How sure: 20 of 34 right." in text          # A lost "not".
    assert "How sure: not known." in text               # A tag that names no requirement never came up.
    assert "The errors block this draft." in text


def test_a_draft_with_only_warnings_does_not_read_as_checked(index):
    report = audit(index, plan=PLAN.replace("Do not use dropout.", "Use dropout after every layer."))
    assert not errors(report) and report["summary"]["warnings"] == 1
    assert report["status"] == "warnings"
    # The requirement is contradicted, so it does not count as reflected either.
    assert report["summary"]["critical_requirements_reflected"] == report["summary"]["critical_requirements"] - 1
    text = report_markdown(report)
    assert "Nothing blocks this draft, but it is not fully checked" in text and "Nothing was flagged" not in text
    assert "Nothing was flagged. That does not show that the draft is right" in report_markdown(audit(index))
    # An incomplete extraction outranks warnings: there may be requirements nobody checked.
    assert audit(index, plan=PLAN.replace("Do not use dropout.", "Use dropout."), extraction={"status": "inconclusive"})["status"] == "inconclusive"


def test_check_draft_exits_zero_only_when_nothing_was_flagged(index, tmp_path, capsys):
    from paper2bench.cli import main
    task = tmp_path / "task"
    (task / "grounding").mkdir(parents=True)
    (task / "grounding/evidence_index.json").write_text(json.dumps(index))
    (task / "grounding/requirements.json").write_text(json.dumps({"status": "complete", "requirements": requirements(index)}))
    (task / "task_config.yaml").write_text(json.dumps(CONFIG))
    (task / "instruction.txt").write_text(render_instruction(CONFIG))
    for plan, status, code in ((PLAN, "clean", 0), (PLAN.replace("Do not use dropout.", "Use dropout after every layer."), "warnings", 1),
                               (PLAN.replace("0.01", "0.05"), "findings", 1)):
        (task / "instruction_gt.txt").write_text(render_instruction(CONFIG) + "\n\n---\n\n" + plan)
        try:
            main(["check-draft", "--task", str(task), "-o", str(tmp_path / "check.json")])
            exited = 0
        except SystemExit as stop:
            exited = stop.code or 0
        assert (json.loads(capsys.readouterr().out)["status"], exited) == (status, code)


def test_messages_read_as_sentences():
    long = "Train the model " + "for a very long time " * 20
    paper = index_text("Methods\nThe sketch uses 4 hash functions and is halved after every 10 million requests.\n"
                       "Report latency in microseconds. Run time is the minimum of 15 runs.\n" + long + "\nTable 1 lists all.")
    config = {"task_id": "t", "research_question": "q"}

    def check(text, quote, plan):
        span = next(span for span in paper["spans"] if quote in _text(paper, span))
        item = {"id": "r", "kind": "metric" if "latency" in text else "method", "text": text, "status": "stated", "critical": True, "reason": "",
                "evidence": [{"span_id": span["id"], "quote": quote}]}
        return " ".join(item["message"] for item in flagged(audit_draft(paper, [item], config=config, plan=plan)))

    sketch = "The sketch uses 4 hash functions and is halved after every 10 million requests"
    plan = "- The sketch uses 8 hash functions and is halved after every 10 million requests.\n"
    assert "after every 10 million requests. It is missing 4." in check(sketch, sketch, plan)
    assert "requests. It is missing 4." in check(sketch + ".", sketch, plan)
    assert "It is missing minimum." in check("Run time is the minimum of 15 runs", "Run time is the minimum of 15 runs.", "- Run time is the mean of 15 runs.\n")
    assert "The paper uses µs; the draft uses ms." in check("Report latency in microseconds", "Report latency in microseconds.", "- Report latency in milliseconds.\n")
    # A long requirement is cut where the reader can see it.
    assert re.search(r"does not reflect REQ-1: Train the model for .*\.\.\.$", check(long, long.strip(), "- Nothing.\n"))


# -- reading numbers, names and references -------------------------------------------

@pytest.mark.parametrize(("text", "expected"), [
    ("lr = 1e-4", ["0.0001"]), ("1 × 10⁻⁴", ["0.0001"]), ("30,000 rounds", ["30000"]), ("30 000 rounds", ["30000"]),
    ("thirty-five days", ["35"]), ("two hundred trees", ["200"]), ("GPT-4 and CIFAR-10", []), ("1. First step", []),
    ("version 1.2.3", []), ("28k samples", ["28000"]), ("see [−1, 1]", ["1", "1"]), ("x_1 = 7", ["7"]), ("β 1 = 0.9", ["0.9"]),
    ("one million cycles", ["1000000"]), ("2 thousand steps", ["2000"]), ("two hundred thousand rows", ["200000"]), ("256x256 px", ["256", "256"]),
    ("3x104", ["30000"]), ("every half hour", ["0.5"]), ("half an hour", ["0.5"]), ("an hour", ["1"]), ("a second person", []),
    ("a hundred and four speakers", ["104"]), ("two hundred and fifty-six units", ["256"]), ("one thousand two hundred rows", ["1200"]),
    ("two hundred and fifty thousand", ["250000"]), ("a hundred thousand rows", ["100000"]), ("half a million rows", ["500000"]),
    ("two and a half million", ["2500000"]), ("three and a half hours", ["3.5"]), ("every thirty-fifth cycle", ["35"]), ("thirty-second epochs", ["30"]),
    # Two numbers joined by "and" stay two numbers.
    ("between one hundred and two hundred", ["100", "200"]), ("one thousand and two thousand", ["1000", "2000"]), ("forty and fifty", ["40", "50"]),
    ("a hundred trees and four forests", ["100", "4"]),
    ("120 kops/s", ["120000"]), ("1.2 Mreq/s", ["1200000"]), ("5ktokens", ["5000"]), ("120 km", ["120"]), ("20 Kelvin", ["20"]),
    ("p99.9 read latency", ["99.9"]), ("P95 latency", ["95"]), ("the p53 gene", []), ("a half-millimetre mesh", ["0.5"]), ("half a metre", ["0.5"]),
    ("under a part per million", ["1"]), ("5 parts per billion", ["5"]), ("12 cases per hundred thousand", ["12", "100000"])])
def test_numbers_are_read_as_a_person_would(text, expected):
    assert [token.readings[0] for token in lex(text).tokens if token.kind == "number"] == [Decimal(value) for value in expected]


def test_values_bind_to_the_setting_they_belong_to():
    tokens = lex("lr=0.001, momentum=0.9, 25 ms window, probability 0.04 (β), simulate 180 days").tokens
    names = {token.text: attachments(tokens, i) for i, token in enumerate(tokens) if token.kind == "number"}
    assert names["0.001"][1] == {"learn rat"} and names["0.9"][1] == {"momentum"}
    assert "#window" in names["25"][0] and "beta" in names["0.04"][1]
    assert not names["180"][1]  # A verb beside a number names nothing.


def test_small_language_rules():
    assert stem("projections") == stem("projected") == stem("projecting") and stem("normalized") != stem("normal")
    assert term("analysis") == term("analyzed") and term("studies") == term("study")
    tokens = lex("5.0 µM, 5.0 mM, 20 mm, 8 Å, 16GB, 50%").tokens
    assert [unit_of(tokens, i) for i, token in enumerate(tokens) if token.kind == "number"] == [
        "micromolar", "millimolar", "mm", "angstrom", "gb", "percent"]
    for text, limit in (("at most 5", "upper"), ("no venue with fewer than 5", "lower"), ("cannot run below 5", "lower"),
                        ("65 or older", "lower"), ("exactly 5", None)):
        token = next(token for token in lex(text).tokens if token.kind == "number")
        assert limit_of(text, token) == limit, text
    assert is_negated("leave out the time stamp") and not is_negated("whether or not they replied")
    assert opposite_wording("Keep runs that die out", "Do not discard runs that die out") is None
    assert opposite_wording("paired bootstrap", "unpaired bootstrap") == ("paired", "unpaired")
    assert swapped_order("ratio of legitimate to fraudulent cases", "ratio of fraudulent to legitimate cases")
    assert acronyms("area under the precision-recall curve (AUPRC)") == {"auprc": "area under the precision recall curve"}
    assert [(item.kind, item.label) for item in locators("Tables 2 and 3, Fig. 4(b), Section Results")] == [
        ("table", "2"), ("table", "3"), ("figure", "4")]
    assert cuts_number("rate of 0.15", 8, 11) and not cuts_number("rate of 0.15", 8, 12)


@pytest.mark.parametrize(("required", "written"), [
    ("Inject transits before detrending", "Inject transits after detrending"), ("Halve the rate when it stalls", "Double the rate when it stalls"),
    ("the count divided by the length", "the count multiplied by the length"),
    ("Each day add rainfall and subtract evaporation", "Each day subtract rainfall and add evaporation"),
    ("Switch randomization off during evaluation", "Keep randomization on during evaluation."), ("stars brighter than 11", "stars fainter than 11"),
    ("the interval with the furthest end", "the interval with the nearest end"), ("Report the geometric mean", "Report the arithmetic mean")])
def test_opposites_are_recognized_in_both_directions(required, written):
    assert opposite_wording(required, written) and opposite_wording(written, required)


@pytest.mark.parametrize(("required", "written"), [
    ("Inject transits before detrending", "After removing binaries, inject transits; only then detrend"),
    ("Do not clip points below the median", "Leave everything below the median alone"),
    ("Multiply the loss by the ratio of legitimate to fraudulent cases", "Weight the loss by legitimate divided by fraudulent cases")])
def test_faithful_rewording_is_not_an_opposite(required, written):
    assert opposite_wording(required, written) is None


def test_the_same_quantity_in_another_unit_is_supported(index):
    line = "- Heat the sample for 45 min at 350 K."
    for written in ("0.75 h", "2,700 s", "45 minutes"):
        assert not flagged(audit(index, plan=PLAN.replace(line, f"- Heat the sample for {written} at 350 K."))), written
    for written in ("45 h", "0.45 h", "1.5 h"):
        assert flagged(audit(index, plan=PLAN.replace(line, f"- Heat the sample for {written} at 350 K."))), written
    assert converted(lex("3 months").tokens[0], "month") == {}  # No fixed length, so never converted.


def test_large_spelled_numbers_are_checked_like_digits(index):
    found = flagged(audit(index, plan=PLAN + "- Wait thirty-seven days, then stop after two million rounds.\n- Use three folders.\n"))
    assert [item["message"].split(".")[0] for item in found] == ["The paper never states thirty-seven", "The paper never states two million"]


READING = """Methods
The corpus has 104 speakers. Requests to the store arrive at 120,000 operations per second; half of them are reads and half are updates.
Water in the glovebox stays below 1 ppm. A tenth of the tokens is coded twice. Patients are divided equally among four arms.
"""


@pytest.mark.parametrize(("right", "wrong"), [
    ("Take a hundred and four speakers from the corpus.", "Take a hundred and forty speakers from the corpus."),
    ("Requests arrive at the store at 120 kops/s.", "Requests arrive at the store at 140 kops/s."),
    ("Requests arrive at the store at 120k operations per second.", "Requests arrive at the store at 120 operations per second."),
    ("Requests: 50% reads, 50% updates.", "Requests: 60% reads, 40% updates."),
    ("Water in the glovebox: under a part per million.", "Water in the glovebox: under 50 parts per million."),
    ("Water in the glovebox: under 1,000 ppb.", "Water in the glovebox: under 1 ppb."),
    ("Code 10% of the tokens twice.", "Code 15% of the tokens twice."),
    ("Assign 25% of the patients to each of the arms.", "Assign 35% of the patients to each of the arms.")])
def test_a_value_written_another_way_is_read_and_a_wrong_one_is_still_flagged(right, wrong):
    paper = index_text(READING)
    for plan, expected in ((right, False), (wrong, True)):
        found = flagged(audit_draft(paper, [], config={"task_id": "t", "research_question": "q"}, plan=f"- {plan}\n"))
        assert bool(found) == expected, (plan, [item["message"] for item in found])


def test_a_requirement_is_met_by_the_same_value_written_another_way():
    paper = index_text("Methods\nReport the 99.9th percentile of read latency. The test electrolyte contains 10 vol% TFME. The areal capacity is 2.4 mAh/cm2.\n"
                       "Exclude any profile whose extrapolated part exceeds 20% of the area. Use a kick net of 500 micrometre mesh.")
    page = paper["pages"][0]["text"]

    def check(text, quote, plan):
        span = next(span for span in paper["spans"] if quote in page[span["start"]:span["end"]])
        item = {"id": "r", "kind": "method", "text": text, "status": "stated", "critical": True, "reason": "", "evidence": [{"span_id": span["id"], "quote": quote}]}
        return [item["message"] for item in flagged(audit_draft(paper, [item], config={"task_id": "t", "research_question": "q"}, plan=f"- {plan}\n"))]
    for text, right, wrong in (
            ("Report the 99.9th percentile of read latency", "Report the p99.9 read latency.", "Report the p99 read latency."),
            ("The test electrolyte contains 10 vol% TFME", "The test electrolyte contains a tenth of its volume as TFME.", "The test electrolyte contains a fifth of its volume as TFME."),
            ("The areal capacity is 2.4 mAh/cm2", "The areal capacity is 2.4 mAh per square centimetre.", "The areal capacity is 3.4 mAh per square centimetre."),
            ("Exclude any profile whose extrapolated part exceeds 20% of the area", "Exclude any profile whose extrapolated part exceeds a fifth of the area.",
             "Exclude any profile whose extrapolated part exceeds half of the area."),
            ("Use a kick net of 500 micrometre mesh", "Use a kick net of half-millimetre mesh.", "Use a kick net of half-metre mesh.")):
        assert not check(text, text, right), (right, check(text, text, right))
        assert check(text, text, wrong), wrong


@pytest.mark.parametrize(("text", "labels"), [
    ("Figures 1 to 3", "1 2 3"), ("Figs. 1-3", "1 2 3"), ("Figs. 1–3", "1 2 3"), ("Figures 1 through 4", "1 2 3 4"), ("Tables 2 and 4", "2 4"),
    ("Sections 3.1 to 3.4", "3.1 3.2 3.3 3.4"), ("Figures S1 to S3", "S1 S2 S3"), ("Eqs. (1)-(3)", "1 2 3"), ("Tables 1, 3-5 and 7", "1 3 4 5 7"),
    ("Fig. 3a and b", "3"), ("Figs. 3a, b and 4c", "3 4"), ("Figs. 3a-c and 5", "3 5"), ("Figure 1 to scale", "1"), ("Figure 2 shows 3 runs", "2"),
    ("Tables 2, 30% of the rows", "2"), ("Sections 2 to 3.4", "2 3.4"), ("Figures 5 to 2", "2 5"), ("Figures 1 to 900", "1 900")])
def test_references_given_as_a_range(text, labels):
    assert sorted({item.label for item in locators(text)}) == labels.split(), text


def test_a_figure_inside_a_range_exists_and_one_outside_does_not():
    paper = index_text("Methods\nFigures 1 to 3 describe the design. Figure 4 gives the rates. Sections 3.1 to 3.4 list the settings.")

    def check(plan):
        return [item["message"] for item in flagged(audit_draft(paper, [], config={"task_id": "t", "research_question": "q"}, plan=plan))]
    assert not check("- Follow the design in Figure 2 and Section 3.3.\n") and not check("- Follow Figs. 1-4.\n")
    assert check("- Follow the design in Figure 9.\n") == ["The paper has no figure 9, only figure 1, 2, 3, 4."]
    assert len(check("- Follow the design in Figures 3 to 6 and Section 3.5.\n")) == 3


@pytest.mark.parametrize("extra", ["released: 2024-05-01", "released: 2024-05-01 10:00:00", "sizes: {1: small, large: 2}", "1: first", "limit: .nan", "tags: !!set {a, b}",
                                   "raw: !!binary aGk=", "constraints: [2024-05-01, .inf]"])
def test_a_config_may_hold_whatever_yaml_can(index, extra):
    odd, other = dict(CONFIG, **{}), dict(CONFIG)
    odd.update(yaml.safe_load(extra))
    other.update(yaml.safe_load(extra.replace("05-01", "06-01").replace("small", "tiny").replace("first", "last").replace(".nan", ".inf")
                                .replace("a, b", "a, c").replace("aGk=", "aGo=")))
    if "constraints" in extra:                          # Shown to the tested agent, so it must be plain; the refusal says so.
        with pytest.raises(GroundingError, match="cannot be projected"):
            audit(index, config=odd)
    else:
        report = audit(index, config=odd)
        assert report["status"] == "clean" and json.dumps(report, allow_nan=False)
        assert len({report["draft_sha256"]["config"], audit(index, config=other)["draft_sha256"]["config"], audit(index)["draft_sha256"]["config"]}) == 3
    # The repair loop compares these fields as JSON.
    assert canonical_json(protected_config(odd))
    assert audit(index)["draft_sha256"]["config"] == sha256(canonical_json(CONFIG)).hexdigest()      # Plain configurations keep their hash.


def test_shares_given_in_words():
    for text, value in (("half of them are reads", "0.5"), ("half reads and half updates", "0.5"), ("a tenth of the tokens", "0.1"),
                        ("an even split of reads and updates", "0.5"), ("divided equally among four arms", "0.25"), ("split evenly between the 5 sites", "0.2")):
        assert {share for _, _, share in shares(text)} == {Decimal(value)}, text
    # No number of parts, no exact percentage, or no share at all.
    for text in ("split evenly across participants", "divided equally among three arms", "equal parts of sand, silt and clay", "the second half", "half an hour"):
        assert not shares(text), text


def test_ordinary_words_in_a_name_claim_nothing_but_real_names_are_checked(index):
    def names(*sources):
        config = dict(CONFIG, data_sources=[{"name": name, "source": "unknown", "description": "x"} for name in sources],
                      analytical_tools=["Benchmark harness"])
        return {item["subject"] for item in flagged(audit(index, config=config))}
    assert names("Benchmark traces", "Training logs", "WidgetNet statistics") == set()
    assert names("Shakespeare traces", "WMT22 benchmark", "Survey responses") == {"Shakespeare traces", "WMT22 benchmark", "Survey responses"}


def test_the_rest_of_a_stated_share_is_supported():
    paper = index_text("Methods\nThe battery has a round-trip efficiency of 88%.")
    config = {"task_id": "t", "research_question": "q"}
    assert not flagged(audit_draft(paper, [], config=config, plan="- The battery loses 12% per cycle (efficiency 88%).\n"))
    assert flagged(audit_draft(paper, [], config=config, plan="- The battery loses 12% per cycle.\n"))


def test_denials_without_a_no():
    for text in ("Leave points below the median alone", "A raw comparison is off the table", "Comparing users is ruled out"):
        assert is_negated(text) and denies(text), text
    assert not is_negated("Leave the sensor in place for a week")
    assert forbidden("Never spill intervals that hold an argument") == term("spill")
    assert forbidden("Examples never come from the test document") == term("document") and forbidden("Use dropout") is None


def test_values_and_names_that_trade_places():
    control = "Run the policy at 50 Hz and the PD controller at 400 Hz"
    assert swapped_values(control, "The policy runs at 400 Hz, the PD controller at 50 Hz") == ("50", "400")
    assert swapped_values(control, "The PD controller tracks at 400 Hz; the policy acts at 50 Hz") is None
    levels = "Move to a harder level after more than 80% and to an easier level after less than 40%"
    assert swapped_values(levels, "Move to an easier level after more than 80%. Move to a harder level after less than 40%.")
    cue = "The Swahili word is the cue and the English word is typed"
    assert swapped_values(cue, "Present the English word as the cue; participants type the Swahili word.") == ("Swahili", "English")
    assert swapped_values(cue, "Present the Swahili word as the cue; participants type the English word.") is None


def test_plans_that_name_a_value_before_a_colon():
    lamps = "The dim condition uses 8 lux and the bright condition 300 lux"
    assert swapped_values(lamps, "- Dim condition: 300 lux. Bright condition: 8 lux.") == ("8", "300")
    assert swapped_values(lamps, "- Dim condition: 8 lux. Bright condition: 300 lux.") is None


def test_a_filter_turned_around_twice_is_the_same_filter():
    rule = "Only labels with a confidence of at least 0.7 are kept"
    assert same_filter(rule, "names with a confidence under 0.7 are thrown away")
    for written in ("names with a confidence over 0.7 are thrown away", "names with a confidence under 0.7 are kept", "keep names with at least 0.7"):
        assert not same_filter(rule, written), written
    paper = index_text("Methods\nWe keep a label only if its confidence is at least 0.7.")
    item = {"id": "r", "kind": "method", "text": "Keep a label only if its confidence is at least 0.7", "status": "stated", "critical": True, "reason": "",
            "evidence": [{"span_id": paper["spans"][0]["id"], "quote": "We keep a label only if its confidence is at least 0.7."}]}

    def check(plan):
        return audit_draft(paper, [item], config={"task_id": "t", "research_question": "q"}, plan=plan)
    assert not flagged(check("- Discard every label with a confidence below 0.7.\n"))
    assert flagged(check("- Discard every label with a confidence above 0.7.\n")) and flagged(check("- Keep a label only if its confidence is below 0.7.\n"))


def test_an_exchanged_word_needs_the_rest_of_the_phrase():
    assert list(exchanged("Cluster standard errors by household", "Cluster standard errors by school.")) == [("household", "school")]
    assert list(exchanged("Compute it with the Hargreaves equation", "Compute it with the Penman-Monteith equation"))
    for written in ("Cluster the standard errors at the household level.", "Standard errors: grouped per school", "Cluster by household and by school."):
        assert not list(exchanged("Cluster standard errors by household", written)), written


def test_a_required_value_is_no_rival_of_its_neighbour(index):
    paper = index_text("Methods\nThe target has 16 integer and 16 floating-point registers; 2 of the integer registers are reserved.\n"
                       "Never spill an interval that holds an argument. Layers have 256, 128 and 64 units in a multilayer perceptron with three layers.")
    span = paper["spans"][0]["id"]
    quotes = ["16 integer and 16 floating-point registers; 2 of the integer registers are reserved", "Never spill an interval that holds an argument.",
              "Layers have 256, 128 and 64 units in a multilayer perceptron with three layers."]
    items = [{"id": f"r{n}", "kind": "method", "text": text, "status": "stated", "critical": True, "reason": "", "evidence": [{"span_id": span, "quote": quote}]}
             for n, (text, quote) in enumerate(zip(("16 integer and 16 floating-point registers, 2 integer registers reserved", quotes[1],
                                                    "A multilayer perceptron with three layers of 256, 128 and 64 units"), quotes))]
    plan = "- Registers: 16 integer registers (2 of them reserved) and 16 floating-point registers.\n- {}\n- Network: MLP (256, 128, 64).\n"
    config = {"task_id": "t", "research_question": "q"}
    restated = audit_draft(paper, items, config=config, plan=plan.format("Arguments always stay in their registers."))
    softened = [item for item in flagged(restated) if item["code"] == "reversed_meaning"]
    assert softened and not any(item["repairable"] for item in flagged(restated))       # A question for a person, not for the author model.
    for wrong in (plan.format("First spill an interval that holds an argument."),
                  plan.format("Never spill an argument.").replace("(256, 128, 64)", "(256, 64, 128)")):
        assert any(item["repairable"] for item in flagged(audit_draft(paper, items, config=config, plan=wrong)))


# -- the measured record -------------------------------------------------------------

def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_development_measurement_is_reproducible():
    recorded = json.loads((ROOT / "docs/results/draft-checker/development.json").read_text())
    assert _script("measure_draft_checker").measure(ROOT / "examples/draft-checker/development") == recorded
    assert recorded["papers"] == 29 and recorded["synthetic"] is True


def test_report_does_not_depend_on_pythons_hash_seed():
    code = ("import json, sys; sys.path[:0] = ['.', 'tests']; import test_grounding as t; index = t.index_text(t.PAPER);"
            "plan = t.PLAN.replace('0.01', '0.05').replace('45 min', '45 h').replace('Do not use', 'Use')"
            " + '- Use the same graph and another set for SchNet, ZINC250k and 987 rounds (Table 9).\\n';"
            "print(json.dumps(t.audit(index, plan=plan)))")
    outputs = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=seed), check=True,
                              capture_output=True, text=True).stdout for seed in ("0", "1", "2", "3")}
    assert len(outputs) == 1
    summary = json.loads(outputs.pop())["summary"]
    assert summary["errors"] >= 3 and summary["warnings"] >= 4


def test_value_change_measurement_is_reproducible():
    recorded = json.loads((ROOT / "docs/results/draft-checker/value-changes.json").read_text())
    assert _script("measure_value_changes").measure() == recorded
    assert recorded["false_alarms_on_unchanged_plans"] == 0


def test_holdout_rounds_are_kept_as_first_run_records():
    for number, errors in ((1, 30), (2, 34), (3, 42), (4, 35), (5, 32), (6, 15)):
        record = json.loads((ROOT / f"docs/results/draft-checker/round-{number}-holdout.json").read_text())
        assert record["round"] == number and record["planted_mistakes"]["outcomes"]["error"] == errors
        assert "First and only run" in record["note"] and len(record["checker_commit"]) == 7


# -- hostile input -------------------------------------------------------------------

HOSTILE = [
    "a" * 60000, "a1" * 30000, "[" * 30000, "(" + " " * 60000, "e.g. A " * 12000, "1." * 30000, "10-" * 20000, "- " * 30000,
    "ratio of a " * 8000, "not " * 20000, "same " * 15000, "\\beta_" * 12000, "**" * 30000, "| " * 30000, "0" * 60000,
    "REQ-1, " * 9000, "[REQ-" + "1" * 50000, "`" * 60000, "\u200b" * 60000, "Table " * 12000, "a-" * 30000,
    "12% 88% " * 8000, "the household by school " * 3000, "add x and subtract y " * 4000, "before a after b " * 5000,
    "Swahili and English " * 5000, "leave a b c d e f " * 5000, "a hundred and four " * 4000, "one hundred and " * 5000, "half a half and half of " * 3000,
    "split equally among " * 4000, "1 kops a part per million " * 3000]


@pytest.mark.parametrize("number", range(len(HOSTILE)))
def test_repetitive_text_cannot_stall_the_checker(index, number):
    text = HOSTILE[number]
    started = time.monotonic()
    audit(index, plan=text)
    audit_draft(index_text("Methods\n" + text), [], config=CONFIG, plan=PLAN)
    assert time.monotonic() - started < 12


def test_random_junk_never_crashes_the_checker(index):
    rng = random.Random(7)
    alphabet = "ab1 .,-–−%()[]{}|*#\n\t`$\\_^~βαΣ√×·…“”’0123456789éß中🧪\u0301\u00ad\u202f=<>/;:!?'\"REQFigureTable"
    for _ in range(150):
        plan = "".join(rng.choice(alphabet) for _ in range(rng.randrange(400)))
        config = dict(CONFIG, compute_hint=plan[:80], baselines=[plan[:30]])
        report = audit(index, plan=plan, config=config)
        json.dumps(report, allow_nan=False).encode("utf-8")
        report_markdown(report)


def test_oversized_and_malformed_drafts_are_refused(index):
    with pytest.raises(GroundingError, match="supported size"):
        audit(index, plan="x" * (256 * 1024 + 1))
    for config in (None, [], "text"):
        with pytest.raises(GroundingError):
            audit_draft(index, [], config=config, plan=PLAN)
    odd = {"proposed_method": "text", "datasets": "QM9", "models": ["x"], "baselines": {"a": 1}, "data_sources": [1, None, {"name": 5}]}
    assert audit(index, config=odd)["status"] in {"findings", "warnings", "clean"}


def test_reviewer_report_cannot_carry_live_markup(index):
    nasty = PLAN + "- <img src=x onerror=alert(1)> [click](javascript:alert(1)) uses 987 `code` **bold**\n"
    text = report_markdown(audit(index, plan=nasty))
    assert "<img" not in text and not re.search(r"(?<!\\)\]\(", text) and "never states 987" in text

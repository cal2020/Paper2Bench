"""The review page shows a report only beside the paper, requirements and draft it was made from.

The papers and drafts here are synthetic. `fixtures/review` holds two saved tasks and the
exact documents the page must show for them.
"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import paper2bench.page as page_module
from paper2bench import review_page
from paper2bench.bundles import canonical_json
from paper2bench.evidence import index_text, sha256
from paper2bench.grounding import audit_draft, checked_requirements
from paper2bench.review_page import ReviewError, build_review, review_html, review_task

SAVED = Path(__file__).resolve().parent / "fixtures" / "review"
PAPER = SAVED / "task/grounding"
TEMPLATE = ("<!doctype html><html lang=\"en\"><head><meta http-equiv=\"Content-Security-Policy\" content=\"{{PAGE_POLICY}}\"><title>{{PAGE_TITLE}}</title>"
            "<style>/*PAGE_CSS*/</style></head><body><script type=\"application/json\" id=\"data\">{{PAGE_DATA}}</script><script>show()</script></body></html>")
SOURCE = """--- Page 1 ---
1 Methods
We train the Filter-
Cache model with a learning rate of 0.05 for 30 epochs.
--- Page 2 ---
2 Results
The FilterCache model reaches an accuracy of 91.7% on the held-out set.
"""
CONFIG = """\
task_id: small
research_question: Does the filter help?
proposed_method:
  name: FilterCache
baselines:
  - LRU
"""
PLAN = "Train for 30 epochs.\nUse a learning rate of 0.5.\n"


@pytest.fixture
def template(tmp_path, monkeypatch):
    folder = tmp_path / "templates"
    folder.mkdir()
    (folder / "page.css").write_text("body{color:black}", encoding="utf-8")
    (folder / "review.html").write_text(TEMPLATE, encoding="utf-8")
    monkeypatch.setattr(page_module, "TEMPLATES", folder)


@pytest.fixture
def task(tmp_path):
    shutil.copytree(SAVED / "task", tmp_path / "study")
    return tmp_path / "study"


def load(path):
    return json.loads((SAVED / path).read_text(encoding="utf-8"))


def in_page(page):
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)[1])


def requirement(index, text="Use a learning rate of 0.05", quote="a learning rate of 0.05", **changes):
    page = next(page for page in index["pages"] if quote in page["text"])
    at = page["text"].index(quote)
    span = next(span for span in index["spans"] if span["page"] == page["page"] and span["start"] <= at and at + len(quote) <= span["end"])
    return {"id": "rate", "kind": "hyperparameter", "text": text, "status": "stated", "critical": True, "reason": "",
            "evidence": [{"span_id": span["id"], "quote": quote, "start": at - span["start"], "end": at - span["start"] + len(quote)}], **changes}


def given(config=CONFIG, plan=PLAN, instruction="Study the filter.\n", source=SOURCE, requirements=None, **changes):
    """Arguments of build_review from a real check, with parts of the report replaced."""
    index = index_text(source)
    requirements = [requirement(index)] if requirements is None else requirements
    report = audit_draft(index, requirements, config=yaml.safe_load(config), plan=plan, instruction=instruction,
                         research_question="Does the filter help?", extraction={"status": "complete"})
    return index, requirements, config, plan, instruction, {**report, **changes}


def finding(**fields):
    return {"id": "F1", "severity": "warning", "code": "unsupported_value", "artifact": "config", "location": "", "line": None, "text": "", "message": "m",
            "subject": "", "requirement": None, "evidence": [], "repairable": True, **fields}


def with_findings(*findings, **more):
    """Arguments with these findings instead of the ones the check made."""
    index, requirements, config, plan, instruction, report = given(**more)
    summary = dict(report["summary"], errors=sum(item.get("severity") == "error" for item in findings))
    return index, requirements, config, plan, instruction, dict(report, findings=list(findings), summary=summary)


# -- the documents agreed with the page ---------------------------------------------------

@pytest.mark.parametrize(("name", "paper"), [("findings", {}), ("clean", {"index": PAPER / "evidence_index.json", "requirements": PAPER / "requirements.json"})])
def test_saved_tasks_give_exactly_the_agreed_documents(name, paper, monkeypatch):
    monkeypatch.setattr(review_page, "audit_draft", None)       # The saved report still matches, so nothing is checked again.
    document = review_task(SAVED / {"findings": "task"}.get(name, name), **paper)
    assert json.dumps(document, indent=1, ensure_ascii=False) + "\n" == (SAVED / f"{name}.json").read_text(encoding="utf-8")


def test_a_loaded_index_and_requirements_give_the_same_document():
    index, saved = load("task/grounding/evidence_index.json"), load("task/grounding/requirements.json")
    for requirements in (saved["requirements"], saved, {"requirements": saved["requirements"]}):
        assert review_task(SAVED / "clean", index=index, requirements=requirements) == load("clean.json")
    assert review_task(SAVED / "clean", index=index, requirements=dict(saved, status="partial"))["status"] == "inconclusive"
    assert review_task(SAVED / "clean", index=index, requirements=[])["inconclusive_because"] == ["no_critical_requirements"]
    for unusable in ({}, [5]):
        with pytest.raises(ValueError, match="Requirements must be"):
            review_task(SAVED / "clean", index=index, requirements=unusable)


def test_the_same_input_gives_the_same_bytes(template):
    arguments = given()
    assert review_html(*arguments) == review_html(*copy.deepcopy(arguments))
    # Nothing may follow Python's hash seed either. The edited draft is checked again.
    program = ("import json, sys; from paper2bench.review_page import review_task; index, requirements = sys.argv[2:]\n"
               "sys.stdout.write(json.dumps([review_task(sys.argv[1]), review_task(sys.argv[1], index=index, requirements=requirements)]))")
    runs = [subprocess.run([sys.executable, "-c", program, SAVED / "task", PAPER / "evidence_index.json", PAPER / "requirements.json"],
                           env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(Path(review_page.__file__).parents[1])},
                           capture_output=True, text=True, check=True).stdout for seed in ("1", "2")]
    assert runs[0] == runs[1] and json.loads(runs[0])[0] == load("findings.json")


# -- a report belongs to one draft ----------------------------------------------------------

@pytest.mark.parametrize(("position", "change", "named"), [
    (0, lambda index: index_text(SOURCE.replace("30 epochs", "31 epochs")), "paper"),
    (1, lambda items: [dict(items[0], critical=False)], "requirements"),
    (2, lambda text: text.replace("LRU", "FIFO"), "configuration"),
    (3, lambda text: text.replace("0.5", "0.05"), "plan"),
    (3, lambda text: text + "\n", "plan"),
    (4, lambda text: text.replace("filter", "cache"), "instruction")])
def test_a_report_is_never_shown_beside_other_texts(position, change, named):
    arguments = list(given())
    build_review(*arguments)
    arguments[position] = change(arguments[position])
    if named == "paper":            # The same quote in the changed paper, so that only the paper differs.
        arguments[1] = [requirement(arguments[0])]
    with pytest.raises(ReviewError, match=rf"made for other files.*checked: ([a-z, ]*, )?{named}\b.*Check the draft again"):
        build_review(*arguments)


def test_layout_and_comments_of_a_configuration_are_not_a_change():
    arguments = list(given())
    arguments[2] = "# Reviewed.\n\n" + CONFIG.replace("  - LRU", "  [LRU]")
    assert build_review(*arguments)["draft"]["config"][0]["text"] == "# Reviewed."


@pytest.mark.parametrize(("changes", "message"), [
    ({"draft_sha256": None}, "does not say which draft"), ({"index_sha256": None}, "does not say which draft"),
    ({"draft_sha256": {"plan": "x"}}, "does not say which draft"), ({"findings": None}, "no list of findings"),
    ({"findings": ["F1"]}, "no list of findings"), ({"findings": [], "summary": {"errors": 2}}, "counts 2 errors and lists 0")])
def test_a_damaged_report_is_refused(changes, message):
    with pytest.raises(ReviewError, match=message):
        build_review(*given(**changes))


def test_requirements_that_are_not_in_the_paper_are_refused():
    arguments = list(given())
    arguments[1] = [dict(arguments[1][0], evidence=[{"span_id": "span-x", "quote": "never written"}])]
    with pytest.raises(ReviewError, match="do not match this paper"):
        build_review(*arguments)


def test_requirements_saved_with_the_notes_of_another_version_still_belong():
    """The check hashes its list together with its own notes, and a later version may note other things."""
    index, requirements, config, plan, instruction, report = given()
    saved = [dict(item, unquoted_numbers=["noted by another version"]) for item in checked_requirements(requirements, index)]
    build_review(index, saved, config, plan, instruction, dict(report, requirements_sha256=sha256(canonical_json(saved))))


@pytest.mark.parametrize("change", [{"plan": None}, {"instruction": 5}, {"plan": "a \ud800 b"}])
def test_texts_that_no_file_can_hold_are_refused(change):
    index, requirements, config, plan, instruction, report = given()
    texts = {"plan": plan, "instruction": instruction, **change}
    with pytest.raises(ReviewError, match="must be text|no text file"):
        build_review(index, requirements, config, texts["plan"], texts["instruction"], report)


# -- lines of the configuration ---------------------------------------------------------------

@pytest.mark.parametrize(("config", "expected"), [
    ("proposed_method: {name: FilterCache, summary: Small}\nbaselines: [LRU,\n  FIFO, ARC]\n",
     {"proposed_method.name": 1, "baselines[0]": 2, "baselines[2]": 3, "baselines[3]": None, "baselines[-1]": None}),
    ("shared: &names\n  - LRU\n  - FIFO\nbaselines: *names\n", {"shared[1]": 3, "baselines[1]": 3}),
    ("base: &base\n  name: Old\n  summary: Kept\nproposed_method:\n  <<: *base\n  name: New\n",
     {"proposed_method.name": 6, "proposed_method.summary": 3, "base.name": 2}),
    ("baselines: [LRU]\ncompute_hint: one\nbaselines:\n- FIFO\n- ARC\n", {"baselines[0]": 4, "baselines[1]": 5, "compute_hint": 2}),
    ("proposed_method:\n  name: Nested\nproposed_method.name: Dotted\na.b:\n  c.d: 1\n",
     {"proposed_method.name": 2, "a.b.c.d": 5, "a.b": 5, "a.c": None}),
    ("proposed_method.name: Dotted\n", {"proposed_method.name": 1, "proposed_method": None}),
    ("baselines:\n  LRU:\n    note: a mapping where a list belongs\n", {"baselines": 2, "baselines[0]": None, "baselines.LRU.note": 3}),
    ("other:\n  1: number\n'': empty\nstudy_type: x\n", {"other.1": 2, "study_type": 4, "": None, "[0]": None}),
    ("a: &a\n  - *a\n", None), ("--- {study_type: x}\n", {"study_type": 1})])
def test_a_line_is_found_or_left_out_but_never_wrong(config, expected):
    if expected is None:                # A list that holds itself has no end.
        with pytest.raises(ReviewError, match="more values than can be checked"):
            review_page._Config(config)
        return
    document = build_review(*with_findings(*(finding(id=f"F{n}", location=path) for n, path in enumerate(expected, 1)), config=config))
    assert {item["location"]: item["line"] for item in document["findings"]} == expected


def test_text_inside_a_long_value_points_to_its_own_line():
    config = ("proposed_method:\n  summary: >\n    A small cache with a filter.\n    It keeps a sketch with\n    8 hash functions.\n\n    It is halved often.\n"
              "study_type: once\ncompute_hint: twice\nother: once\n")
    places = [("proposed_method.summary", "It keeps a sketch with 8 hash functions."), ("proposed_method.summary", "It is halved often."),
              ("proposed_method.summary", "Not written here"), ("public configuration", "compute_hint: twice"), ("public configuration", "once"),
              ("public configuration", "absent"), ("study_type", "compute_hint: twice")]
    document = build_review(*with_findings(*(finding(id=f"F{n}", location=place, text=text) for n, (place, text) in enumerate(places)), config=config))
    # "once" is written twice, so no line is given for it. A one-line value stays where its path says.
    assert [item["line"] for item in document["findings"]] == [4, 7, 2, 9, None, None, 8]


def test_a_result_in_the_public_configuration_is_shown_on_its_line():
    index = index_text(SOURCE)
    leak = requirement(index, "The model reaches an accuracy of 91.7%", "reaches an accuracy of 91.7%", id="result", kind="result", critical=False)
    document = build_review(*given(config=CONFIG.replace("name: FilterCache", "name: FilterCache\n  description: Reaches 91.7% accuracy"),
                                   requirements=[requirement(index), leak]))
    leaks = [item for item in document["findings"] if item["code"] == "result_leak"]
    assert [(item["artifact"], item["location"], item["line"]) for item in leaks] == [("config", "public configuration", 5)]


@pytest.mark.parametrize("config", ["a: [", "a: *missing\n", "? [a, b]\n: 1\n", "- a list\n", "", "just words", "a: !!python/object:os.system {}\n", "a: 1\x07\n", "a: [[["])
def test_a_configuration_that_does_not_load_is_refused(config):
    arguments = list(given())
    arguments[2] = config.replace("[[[", "[" * 1500)
    with pytest.raises(ReviewError, match="not valid YAML|must be a mapping"):
        build_review(*arguments)


@pytest.mark.parametrize("line", ["released: 2024-05-01", "1: a number as a name", "ratio: .nan"])
def test_a_configuration_the_check_cannot_compare_is_refused_with_a_reason(task, line):
    with (task / "task_config.yaml").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    with pytest.raises(ReviewError, match="such as a date. Put it in quotes"):
        review_task(task)


@pytest.mark.parametrize("leaf", ["[x, x, x, x, x, x, x, x, x]", '"' + "x" * 100_000 + '"'])
def test_a_configuration_that_expands_without_end_is_refused_at_once(leaf):
    config = f"a0: &a0 {leaf}\n" + "".join(f"a{n}: &a{n} [{', '.join([f'*a{n - 1}'] * 9)}]\n" for n in range(1, 12))
    started = time.monotonic()
    with pytest.raises(ReviewError, match="more values than can be checked"):
        review_page._Config(config)
    assert time.monotonic() - started < 5


@pytest.mark.parametrize(("artifact", "location", "line", "expected"), [
    ("plan", "line 2", None, ("plan", 2)), ("plan", "line 2", 1, ("plan", 1)), ("plan", "line 3", None, ("plan", None)), ("plan", "line 0", 0, ("plan", None)),
    ("plan", "REQ-1", None, ("plan", None)), ("plan", "", True, ("plan", None)), ("instruction", "line 1", None, ("instruction", 1)),
    ("instruction", "baselines[0]", None, ("instruction", None)), ("config", None, None, ("config", None)),
    ("requirements", "line 1", 1, ("requirements", None)), (None, "line 1", 1, ("plan", None)), (["plan"], "line 1", 1, ("plan", None))])
def test_locations_without_a_line_of_the_draft(artifact, location, line, expected):
    document = build_review(*with_findings(finding(artifact=artifact, location=location, line=line)))
    assert [(item["artifact"], item["line"]) for item in document["findings"]] == [expected]


# -- evidence ------------------------------------------------------------------------------------

def test_every_quote_is_exactly_the_text_at_its_offsets_beyond_the_basic_plane():
    source = SOURCE.replace("We train", "\U0001d4a9(0, 1) \U0001f600\U0001f600 and \U00020000. We train").replace("The FilterCache", "\U0001d49c\U0001d49c The FilterCache")
    document = build_review(*given(source=source))
    pages = {page["page"]: page["text"] for page in document["paper"]["pages"]}
    evidence = [entry for part in ("requirements", "findings", "support") for item in document[part] for entry in item["evidence"]]
    assert "\U0001f600" in pages[1] and len(evidence) >= 4
    assert all(pages[entry["page"]][entry["start"]:entry["end"]] == entry["quote"] for entry in evidence)


def test_a_name_split_by_a_line_break_is_shown_where_the_paper_writes_it():
    arguments = given(source=SOURCE.replace("The FilterCache", "The"))
    entry = next(item for item in build_review(*arguments)["support"] if item["subject"] == "FilterCache")["evidence"][0]
    assert entry["page"] == 1 and "Filter-\nCache" in entry["quote"]
    # The check may know that the name is there without knowing where.
    vague = {"span_id": None, "page": None, "quote": "FilterCache", "start": None, "end": None, "note": "found_across_a_line_or_page_break"}
    document = build_review(*with_findings(finding(evidence=[vague]), source=SOURCE.replace("The FilterCache", "The")))
    assert [entry["quote"] for entry in document["findings"][0]["evidence"]] == ["Filter-\nCache"]


@pytest.mark.parametrize(("entry", "expected"), [
    ({"span_id": "span-of-an-older-index", "quote": "an accuracy of 91.7%"}, (2, "an accuracy of 91.7%")),
    ({"span_id": ["odd"], "page": 1, "quote": "learning rate"}, (1, "learning rate")),
    ({"span_id": "unknown", "page": 99, "quote": "filtercache MODEL"}, (1, "Filter-\nCache model")),
    ({"span_id": "unknown", "page": 2, "quote": "filtercache MODEL"}, (2, "FilterCache model")),
    ({"span_id": "unknown", "quote": "30"}, None),                      # Two digits prove nothing.
    ({"span_id": "unknown", "quote": "learning rat"}, (1, "learning rat")),
    ({"span_id": "unknown", "quote": "LEARNING RAT"}, None),            # Not a part of another word.
    ({"span_id": "unknown", "quote": "not in this paper"}, None), ({"quote": None}, None), ({"quote": "   "}, None), ({}, None)])
def test_evidence_with_an_unknown_span_is_found_again_or_left_out(entry, expected):
    document = build_review(*with_findings(finding(evidence=[entry, "not an object"])))
    pages = {page["page"]: page["text"] for page in document["paper"]["pages"]}
    shown = document["findings"][0]["evidence"]
    assert [(item["page"], item["quote"]) for item in shown] == ([expected] if expected else [])
    assert all(pages[item["page"]][item["start"]:item["end"]] == item["quote"] for item in shown)


@pytest.mark.parametrize(("start", "end"), [(0, 5), (900, 950), (-4, 10), (10, 2), (None, None), ("1", 5), (True, 5)])
def test_wrong_offsets_do_not_mark_the_wrong_words(start, end):
    arguments = given()
    span = arguments[0]["spans"][0]["id"]
    found = finding(evidence=[{"span_id": span, "page": 1, "quote": "a learning rate of 0.05", "start": start, "end": end}])
    index, requirements, config, plan, instruction, report = with_findings(found)
    entry = build_review(index, requirements, config, plan, instruction, report)["findings"][0]["evidence"][0]
    assert entry["quote"] == "a learning rate of 0.05" == index["pages"][0]["text"][entry["start"]:entry["end"]]


# -- other checkers ---------------------------------------------------------------------------------

def test_a_report_from_a_newer_checker_still_opens_and_never_looks_clean():
    odd = finding(id="F1", code="figure_mismatch", severity="blocker", message=None, requirement="REQ-99", repairable="yes", record={"right": 1}, evidence=None)
    twin = finding(id="F1", code="", severity="info", requirement="REQ-1")
    index, requirements, config, plan, instruction, report = with_findings(odd, twin, {})
    report.update(status="warnings", protocol="draft-grounding/v9", new_part=[1], summary=dict(report["summary"], unsure=4, ratio=0.5))
    report["coverage"] = [dict(report["coverage"][0], verdict="mostly", confidence=0.4, lines=["plan:line 2", "plan:line 2", "table:line 1", 7])]
    document = build_review(index, requirements, config, plan, instruction, report)
    assert [(item["id"], item["severity"], item["title"], item["requirement"], item["repairable"]) for item in document["findings"]] == [
        ("F1", "warning", "Figure mismatch", None, False), ("F2", "info", "Finding", "REQ-1", True), ("F3", "warning", "Finding", None, False)]
    assert document["status"] == "findings" and document["readiness"] == "needs_review"
    assert document["summary"]["warnings"] == 2 and document["summary"]["unsure"] == 4 and "ratio" not in document["summary"]
    assert document["requirements"][0]["verdict"] == "mostly" and document["requirements"][0]["where"] == [{"artifact": "plan", "line": 2, "location": "line 2"}]


def test_a_report_from_an_older_checker_still_opens():
    index, requirements, config, plan, instruction, report = given()
    kept = {name: report[name] for name in ("status", "index_sha256", "source_sha256", "requirements_sha256", "draft_sha256")}
    document = build_review(index, requirements, config, plan, instruction, {**kept, "findings": [
        {"severity": "error", "code": "conflicting_value", "message": "The paper gives 0.05."}]})
    assert document["findings"][0]["id"] == "F1" and document["findings"][0]["evidence"] == [] and document["support"] == []
    assert document["summary"] == {"errors": 1, "warnings": 0, "notes": 0, "statements_supported": 0, "critical_requirements": 1,
                                   "critical_requirements_reflected": 0, "source_settings_not_cited": 0}
    assert document["requirements"][0]["verdict"] == "stated" and any("source review" in item for item in document["limitations"])


@pytest.mark.parametrize(("status", "severities", "because", "expected"), [
    ("clean", [], [], "clean"), ("clean", ["warning"], [], "clean"), ("clean", ["error"], [], "findings"), ("inconclusive", [], ["extraction_incomplete"], "inconclusive"),
    ("clean", [], ["extraction_incomplete"], "inconclusive"), ("excellent", [], [], "inconclusive"), (["clean"], [], [], "inconclusive"), (None, ["warning"], [], "findings")])
def test_doubt_never_reads_as_clean(status, severities, because, expected):
    index, requirements, config, plan, instruction, report = with_findings(*(finding(severity=severity) for severity in severities))
    document = build_review(index, requirements, config, plan, instruction, dict(report, status=status, inconclusive_because=because))
    assert document["status"] == expected and document["readiness"] == ("blocked" if "error" in severities else "needs_review")
    assert document["inconclusive_because"] or expected != "inconclusive"


def test_repairs_are_counted_and_missing_parts_stay_unknown():
    rounds = [{"round": 1, "errors_before": 3, "errors_after": 1, "outcome": "improved", "decisions": [{"accepted": True}, {"accepted": False}], "refused_edits": [{}, {}]}, {}]
    arguments = given()
    repairs = build_review(*arguments, history=rounds, original_report=arguments[-1])["repairs"]
    assert repairs["original"] == {"status": arguments[-1]["status"], **arguments[-1]["summary"]}
    assert repairs["rounds"] == [
        {"round": 1, "errors_before": 3, "errors_after": 1, "outcome": "improved", "accepted": 1, "refused": 3, "reason": None},
        {"round": 2, "errors_before": None, "errors_after": None, "outcome": "", "accepted": 0, "refused": 0, "reason": None}]
    with pytest.raises(ReviewError, match="first draft was made for another paper"):
        build_review(*arguments, history=rounds, original_report=dict(arguments[-1], index_sha256="0" * 64))
    for damaged in ({}, {"status": "clean"}, {"status": "clean", "summary": {"errors": None}}, "clean"):
        assert build_review(*arguments, history=rounds, original_report=damaged)["repairs"]["original"] is None
    assert build_review(*arguments)["repairs"] is None and build_review(*arguments, history=[])["repairs"] == {"original": None, "rounds": []}


# -- unusual drafts and papers ------------------------------------------------------------------------

def test_an_empty_plan_and_instruction_still_make_a_page(template):
    document = in_page(review_html(*given(plan="", instruction="")))
    assert document["draft"]["plan"] == [] == document["draft"]["instruction"] and document["draft"]["config"]
    assert document["requirements"][0]["verdict"] == "omitted" and document["requirements"][0]["where"] == []


@pytest.mark.parametrize(("config", "title", "task_id"), [
    ("task_id: 2024\nresearch_question: [a, b]\n", "2024", "2024"), ("task_id: {a: b}\n", "Draft review", ""), ("research_question: |\n  One\n  two?\n", "One two?", ""),
    ("task_id: true\nresearch_question: null\n", "Draft review", "")])
def test_a_title_is_always_words(config, title, task_id):
    document = build_review(*given(config=config))
    assert (document["title"], document["task_id"]) == (title, task_id)


HOSTILE = "</script><script>window.pwned=1</script><img src=x onerror=pwned()>\u202e\u2028\u2029'\"&amp;<!-- {{PAGE_DATA}} {{PAGE_TITLE}} \x00 " + "x" * 400


def test_hostile_text_stays_data(template):
    source = SOURCE.replace("We train", HOSTILE.replace("\x00", "") + " We train")
    text = HOSTILE + "\ud800"
    index, requirements, config, plan, instruction, report = given(
        config=yaml.safe_dump({**yaml.safe_load(CONFIG), "research_question": HOSTILE}), plan=PLAN + HOSTILE, instruction=HOSTILE, source=source)
    report["findings"] = [finding(id=text, severity="error", code=text, message=text, text=text, subject=text, location=text, evidence=[{"span_id": text, "quote": text}])]
    report.update(limitations=[text], inconclusive_because=[text], uncited_source_passages=[{"page": 1, "quote": text}, {"page": text, "quote": "no such page"}], summary={"errors": 1})
    rounds = [{"round": 1, "outcome": text, "reason": text}]
    page = review_html(index, requirements, config, plan, instruction, report, history=rounds, original_report={"status": text, "summary": {text: 1}})
    page.encode("utf-8")
    assert page.count("<script") == 2 and "pwned=1</script>" not in page and "\u2028" not in page and page.count("onerror") == page.count("img src=x onerror")
    document = in_page(page)
    assert document["findings"][0]["message"] == HOSTILE + "?"         # Half a character cannot be written to a file.
    assert document["uncited"] == [{"page": 1, "quote": HOSTILE + "?"}]
    assert HOSTILE.replace("\x00", "") in document["paper"]["pages"][0]["text"].replace("\n", "") and document["draft"]["plan"][2]["text"] in HOSTILE


def test_the_packaged_page_holds_the_agreed_document():
    if not (page_module.TEMPLATES / "review.html").exists():
        pytest.skip("this copy of the package has no review page template")
    instruction = (SAVED / "task/instruction.txt").read_text(encoding="utf-8")
    plan = review_page.split_plan(instruction, (SAVED / "task/instruction_gt.txt").read_text(encoding="utf-8"))
    page = review_html(load("task/grounding/evidence_index.json"), load("task/grounding/requirements.json")["requirements"],
                       (SAVED / "task/task_config.yaml").read_text(encoding="utf-8"), plan, instruction, load("task/grounding/report.json"),
                       history=load("task/grounding/repairs.json")["rounds"])
    assert in_page(page) == load("findings.json")


def test_a_page_title_can_be_chosen_and_is_text(template):
    page = review_html(*given(), title="Round <b>2</b>\n of review")
    assert "<title>Round &lt;b&gt;2&lt;/b&gt; of review</title>" in page
    assert "<title>Does the filter help?</title>" in review_html(*given())


def test_a_long_paper_with_300_findings_is_quick_and_small(template):
    """60 pages of 3,000 characters and a plan of 300 wrong values."""
    settings = [f"setting{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(300)]
    pages = []
    for number in range(60):
        lines = [f"The {name} parameter is set to {n + 5}.25 in every run." for n, name in enumerate(settings) if n % 60 == number]
        pages.append(f"--- Page {number + 1} ---\n1 Methods\n" + "\n".join(lines) + "\n" + "Plain words fill the rest of this page. " * 70 + "\n")
    plan = "".join(f"- Set {name} to {n + 5}.75 before the run.\n" for n, name in enumerate(settings))
    index = index_text("".join(pages))
    arguments = given(source="".join(pages), plan=plan, requirements=[requirement(index, "The settingaa parameter is set to 5.25", "The settingaa parameter is set to 5.25")])
    assert len(arguments[-1]["findings"]) >= 300
    started = time.monotonic()
    page = review_html(*arguments)
    elapsed = time.monotonic() - started
    document = in_page(page)
    assert len(document["paper"]["pages"]) == 60 and len(document["findings"]) >= 300 and all(item["line"] for item in document["findings"] if item["code"] == "unsupported_value")
    assert elapsed < 10 and len(page.encode("utf-8")) < 600_000        # It takes about 0.05 seconds; the room is for a busy computer.


# -- a task folder ---------------------------------------------------------------------------------------

def test_an_edited_draft_is_checked_again_without_its_old_repairs(task):
    plan = task / "instruction_gt.txt"
    plan.write_text(plan.read_text(encoding="utf-8").replace("with 8 hash functions", "with 4 hash functions"), encoding="utf-8")
    before, after = load("findings.json"), review_task(task)
    wrong = "The paper gives 4 for this setting, not 8."
    assert wrong in [item["message"] for item in before["findings"]] and wrong not in [item["message"] for item in after["findings"]]
    assert "with 4 hash functions" in after["draft"]["plan"][3]["text"] and "with 8 hash functions" in before["draft"]["plan"][3]["text"]
    assert after["repairs"] is None and before["repairs"] is not None      # They repaired another text.
    assert after["identity"]["draft_sha256"]["plan"] != before["identity"]["draft_sha256"]["plan"]


@pytest.mark.parametrize("damage", [lambda text: "{", lambda text: "[]", lambda text: "{}", lambda text: json.dumps(dict(json.loads(text), findings=[], status="clean"))])
def test_a_missing_or_damaged_report_is_replaced_by_a_new_check(task, damage):
    report = task / "grounding/report.json"
    text = report.read_text(encoding="utf-8")
    report.unlink()
    fresh = review_task(task)
    assert fresh["status"] == "findings" and fresh["repairs"] is None
    report.write_text(damage(text), encoding="utf-8")
    assert review_task(task) == fresh


def test_a_paper_that_was_only_partly_read_is_never_clean(tmp_path):
    shutil.copytree(SAVED / "clean", tmp_path / "study")
    for name in ("evidence_index.json", "requirements.json"):
        shutil.copy(PAPER / name, tmp_path / "study/grounding" / name)
    assert review_task(tmp_path / "study")["status"] == "clean"
    requirements = tmp_path / "study/grounding/requirements.json"
    requirements.write_text(json.dumps(dict(json.loads(requirements.read_text()), status="partial")))
    document = review_task(tmp_path / "study")          # The hashes in the saved report still match.
    assert document["status"] == "inconclusive" and document["inconclusive_because"] == ["extraction_incomplete"]


def test_a_report_on_the_plan_with_its_tags_is_used_while_the_task_is_unchanged(task, monkeypatch):
    saved, plan = task / "grounding", task / "instruction_gt.txt"
    index, extraction = load("task/grounding/evidence_index.json"), load("task/grounding/requirements.json")
    instruction, config = (task / "instruction.txt").read_text(encoding="utf-8"), yaml.safe_load((task / "task_config.yaml").read_text(encoding="utf-8"))
    from paper2bench.grounded_authoring import split_plan
    cited = split_plan(instruction, plan.read_text(encoding="utf-8")).replace("Evict in least-recently-used order.", "Evict in least-recently-used order. [REQ-3]").rstrip()
    report = audit_draft(index, extraction["requirements"], config=config, plan=cited, instruction=instruction, research_question=config["research_question"], extraction=extraction)
    (saved / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (saved / "plan_with_citations.md").write_text(cited, encoding="utf-8")
    with monkeypatch.context() as patched:
        patched.setattr(review_page, "audit_draft", None)
        document = review_task(task)
    assert "order. [REQ-3]" in document["draft"]["plan"][5]["text"] and document["repairs"]["rounds"]
    plan.write_text(plan.read_text(encoding="utf-8").replace("skew 0.9", "skew 0.8"), encoding="utf-8")
    document = review_task(task)
    assert "[REQ-3]" not in document["draft"]["plan"][5]["text"] and any("0.8" in item["text"] for item in document["findings"])


@pytest.mark.parametrize("name", ["instruction.txt", "instruction_gt.txt", "task_config.yaml", "grounding/evidence_index.json", "grounding/requirements.json"])
def test_an_unusable_file_is_named_and_links_are_not_followed(task, tmp_path, name):
    path = task / name
    (tmp_path / "elsewhere").write_bytes(path.read_bytes())
    path.unlink()
    with pytest.raises(ReviewError, match=f"Cannot use {re.escape(path.name)}: it is missing"):
        review_task(task)
    for prepare in (lambda: None, lambda: path.symlink_to(tmp_path / "elsewhere"), lambda: (path.unlink(), path.write_bytes(b"\xff\xfe\x00"))):
        prepare()
        with pytest.raises(ReviewError, match=re.escape(path.name)) as error:
            review_task(task)
        assert str(tmp_path) not in str(error.value)


def test_nothing_shown_names_a_folder_of_this_computer(task, template):
    page = review_html(*given()) + json.dumps(review_task(task)) + json.dumps(review_task(task, index=task / "grounding/evidence_index.json"))
    (task / "instruction_gt.txt").write_text("Train it.\n", encoding="utf-8")
    page += json.dumps(review_task(task))
    for folder in (task, Path.cwd(), Path.home(), Path(review_page.__file__).parent, Path(sys.executable).parent):
        assert str(folder) not in page, folder

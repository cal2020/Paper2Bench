"""The controller finds model quotes in the source; it never trusts model offsets."""
import json
import random

import pytest

from paper2bench.evidence import (EvidenceError, index_text, locate_quote, span_text, unquoted_numbers,
                                  validate_requirements)
from paper2bench.llm import ChatResponse
from paper2bench.paper_context import _chunk_entries, extract_requirements, select_context

TEXT = ("Methods\nWe use a step size of 0.15 divided by the square root of t.\n"
        "Every update is projected onto the interval [−1, 1].\n"
        "The opti-\nmizer keeps the largest second mo-\nment seen so far, with β 1 = 0.9 , β 2 = 0.999.\n"
        "State-of-the-\nart baselines reach a correlation of −0.5 in 50% of 1,200 runs.\n")


def whole(index):
    return [(span["id"], 0, span["end"] - span["start"]) for span in index["spans"]]


def requirement(text, quote, **extra):
    return {"kind": "hyperparameter", "text": text, "status": "stated", "critical": True, "reason": "",
            "evidence": [{"span_id": extra.pop("span_id", None), "quote": quote, **extra}]}


def extract(monkeypatch, index, requirements, **options):
    raw = json.dumps({"requirements": requirements, "unresolved_items": []})
    monkeypatch.setattr("paper2bench.llm.chat", lambda **k: ChatResponse(raw))
    return extract_requirements(index, **options)


@pytest.mark.parametrize(("quote", "expected"), [
    ("a step size of 0.15 divided", "a step size of 0.15 divided"),
    ("Every update is projected onto the interval [-1, 1].", "Every update is projected onto the interval [−1, 1]."),
    ("The optimizer keeps the largest second moment", "The opti-\nmizer keeps the largest second mo-\nment"),
    ("State-of-the-art baselines", "State-of-the-\nart baselines"),
    ("every UPDATE is projected", "Every update is projected"),
    ("with β1 = 0.9, β2 = 0.999", "with β 1 = 0.9 , β 2 = 0.999"),
    (r"$\beta_1 = 0.9$", "β 1 = 0.9"),
    ("“a step size of 0.15”", "a step size of 0.15"),
])
def test_quote_is_found_despite_pdf_and_model_spelling(quote, expected):
    index = index_text(TEXT)
    citations, _ = locate_quote(index, quote, whole(index))
    assert [citation["quote"] for citation in citations] == [expected]
    for citation in citations:
        assert span_text(index, citation["span_id"])[citation["start"]:citation["end"]] == citation["quote"]


@pytest.mark.parametrize("quote", ["a step size of 0.25", "projected onto the unit ball", "correlation of 0.5 in 50%",
                                   "", "   ", "... ...", "a st ... size of 0.15 divided"])
def test_absent_altered_or_empty_quotes_are_refused(quote):
    index = index_text(TEXT)
    with pytest.raises(EvidenceError):
        locate_quote(index, quote, whole(index))


def test_truncated_number_is_widened_to_what_the_paper_says():
    index = index_text(TEXT)
    citations, _ = locate_quote(index, "a step size of 0.1", whole(index))
    assert citations[0]["quote"] == "a step size of 0.15"
    assert unquoted_numbers("Use step size 0.1", [citations[0]["quote"]]) == ["0.1"]
    assert unquoted_numbers("Use step size 0.15", [citations[0]["quote"]]) == []


@pytest.mark.parametrize("quote", ["a step size of 0.1", "0.5 in 50%", "in 50", "of 1"])
def test_strict_validation_rejects_a_quote_that_stops_inside_a_number(quote):
    index = index_text(TEXT)
    span = next(span for span in index["spans"] if quote in span_text(index, span))
    item = {"id": "r", "kind": "hyperparameter", "text": "x", "status": "stated", "critical": True,
            "evidence": [{"span_id": span["id"], "quote": quote}]}
    with pytest.raises(EvidenceError, match="partway through a number"):
        validate_requirements([item], index)


def test_elided_quote_becomes_separate_exact_citations():
    index = index_text(TEXT)
    citations, _ = locate_quote(index, "a step size of 0.15 ... square root of t", whole(index))
    assert [citation["quote"] for citation in citations] == ["a step size of 0.15", "square root of t"]


@pytest.mark.parametrize("offset", [None, 0, 1, -3, 9999])
def test_model_offsets_never_decide_whether_a_true_quote_survives(monkeypatch, offset):
    index = index_text(TEXT)
    quote = "a step size of 0.15"
    extra = {} if offset is None else {"start": offset, "end": offset + len(quote)}
    report = extract(monkeypatch, index, [requirement("Use step size 0.15", quote, **extra)])
    assert len(report["requirements"]) == 1 and report["status"] == "complete"
    citation = report["requirements"][0]["evidence"][0]
    assert span_text(index, citation["span_id"])[citation["start"]:citation["end"]] == quote


def test_one_bad_citation_drops_only_its_own_requirement(monkeypatch):
    index = index_text(TEXT)
    report = extract(monkeypatch, index, [
        requirement("Use step size 0.15", "a step size of 0.15"),
        requirement("Use dropout 0.3", "dropout of 0.3"),
        dict(requirement("Project updates", "Every update is projected"), kind="Methods"),
        dict(requirement("Bad kind", "Every update is projected"), kind="nonsense"),
        "not an object"])
    assert [item["text"] for item in report["requirements"]] == ["Use step size 0.15", "Project updates"]
    assert report["requirements"][1]["kind"] == "method"
    assert report["rejected_requirements"] == 3
    reasons = [item["reason"] for item in report["chunks"][0]["rejected_requirements"]]
    assert "does not appear" in reasons[0] and "kind" in reasons[1] and "objects" in reasons[2]


def test_wrong_span_id_is_corrected_only_when_the_quote_was_shown(monkeypatch):
    index = index_text(TEXT)
    report = extract(monkeypatch, index, [requirement("Use step size 0.15", "a step size of 0.15", span_id="span-wrong")])
    assert report["requirements"][0]["evidence"][0]["span_id"] == index["spans"][0]["id"]
    assert report["relocated_citations"] == 1


def test_requirement_number_missing_from_its_own_quote_is_reported(monkeypatch):
    index = index_text(TEXT)
    report = extract(monkeypatch, index, [requirement("Use step size 0.15 for 300 epochs", "a step size of 0.15")])
    assert report["requirements"][0]["unquoted_numbers"] == ["300"]


def test_checkpoint_reuse_returns_identical_requirements_after_relocation(tmp_path, monkeypatch):
    index = index_text(TEXT)
    checkpoint = tmp_path / "checkpoint.json"
    items = [requirement("Keep the maximum", "The optimizer keeps the largest second moment"),
             requirement("Invented", "never written")]
    first = extract(monkeypatch, index, items, checkpoint_path=checkpoint)
    second = extract(monkeypatch, index, items, checkpoint_path=checkpoint)
    assert second["model_calls"] == 0
    assert second["requirements"] == first["requirements"] and len(first["requirements"]) == 1
    assert second["rejected_requirements"] == first["rejected_requirements"] == 1


def test_chunks_and_excerpts_never_show_half_a_number():
    body = " ".join(f"setting{n} equals {n}.{n * 7919 % 100000:05d}" for n in range(400))
    index = index_text("Methods\n" + body)
    for budget in range(300, 700, 23):
        shown = "".join(entry["text"] for entries in _chunk_entries(index, budget) for entry in entries)
        assert shown == "Methods\n" + body  # Nothing is lost when boundaries move.
        for entries in _chunk_entries(index, budget):
            for entry in entries:
                full = span_text(index, entry["span_id"])
                end = entry["excerpt_end"]
                assert end == len(full) or full[end - 1].isspace() or full[end].isspace()
        for entry in select_context(index, budget_bytes=budget)["spans"]:
            full = span_text(index, entry["span_id"])
            end = entry["excerpt_end"]
            assert end == len(full) or full[end - 1].isspace() or full[end].isspace()


def test_random_pdf_damage_never_produces_a_quote_that_is_not_in_the_source():
    rng = random.Random(20261224)
    words = ("project the update onto a bounded interval after every round using rate 0.15 and window 1,200 with "
             "decay −0.5 for efficient state-of-the-art filtering of β1 weights at 95% coverage").split()
    found = 0
    for _ in range(400):
        clean = " ".join(rng.choice(words) for _ in range(60))
        source = ""
        for character in clean:
            roll = rng.random()
            if character == " " and roll < 0.15:
                source += rng.choice(["\n", "  ", " \n"])
            elif character.isalpha() and roll < 0.02 and source[-1:].isalpha():
                source += "-\n" + character
            else:
                source += character
        source = source.replace("ffi", "ﬃ").replace("fi", "ﬁ")
        index = index_text("Methods\n" + source)
        begin = rng.randrange(len(clean) - 40)
        quote = clean[begin:begin + rng.randrange(12, 40)].strip()
        try:
            citations, _ = locate_quote(index, quote, whole(index))
        except EvidenceError:
            continue
        found += 1
        for citation in citations:
            text = span_text(index, citation["span_id"])
            assert text[citation["start"]:citation["end"]] == citation["quote"]
            validate_requirements([{"id": "r", "kind": "method", "text": "x", "status": "stated",
                                    "evidence": [citation]}], index)
    assert found >= 380, found

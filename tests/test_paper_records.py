"""Paper specifications, paper types, reference plans and short answers from model replies.

The model is a scripted reply; nothing here says how well a real model reads a paper.
"""
import json

import pytest

from paper2bench import conclusion_polisher, paper_classifier, paper_spec, plan_generator
from paper2bench.llm import ChatResponse

SPEC = {"paper": {"title": "Fixture"}, "spec": {"scientific_question": "Does it scale?", "claim": ["It does."]}}
TYPE = {"type": "empirical_study", "confidence": "high", "rationale": "Fixture"}
PLAN = "## Experimental Design\n1. Train for 10 epochs.\n\n```python\nprint(1)\n```"


@pytest.fixture
def model(monkeypatch):
    def script(reply):
        for module in (paper_classifier, paper_spec, plan_generator):
            monkeypatch.setattr(module, "extract_text_from_pdf", lambda *a, **k: "Paper text")
        for module in (paper_classifier, paper_spec, plan_generator, conclusion_polisher):
            monkeypatch.setattr(module, "chat", lambda **k: ChatResponse(reply))
    return script


@pytest.mark.parametrize("wrap", [
    "{}", "Here it is:\n\n```json\n{}\n```\nDone.", "The set {{a, b}} matters.\n{}\nI hope {{this}} helps.",
    '```json\n{{"example": 1}}\n```\nAnd now:\n```json\n{}\n```'])
@pytest.mark.parametrize("read, record", [
    (paper_spec.extract_paper_spec, SPEC), (paper_classifier.classify_paper, TYPE)])
def test_the_record_is_found_among_other_words(model, wrap, read, record):
    model(wrap.format(json.dumps(record)))
    assert read("paper.pdf") == record


@pytest.mark.parametrize("reply", ["", "[1, 2]", "```json\n[1, 2]\n```", "null", json.dumps(SPEC)[:-1], "I cannot read this paper."])
def test_a_reply_without_a_whole_record_is_refused(model, reply):
    model(reply)
    for read in (paper_spec.extract_paper_spec, paper_classifier.classify_paper):
        with pytest.raises(ValueError):
            read("paper.pdf")


def test_formulas_and_code_fences_inside_a_specification_are_kept(model):
    model(r'{"spec": {"claim": ["Cost is $\mathcal{O}(\beta n)$", "Use ```x``` here"]}}')
    assert paper_spec.extract_paper_spec("paper.pdf")["spec"]["claim"] == ["Cost is $\\mathcal{O}(\\beta n)$", "Use ```x``` here"]


# -- the reference plan ------------------------------------------------------------------

@pytest.mark.parametrize("reply", ["", " \n", "```markdown\n```", "---"])
def test_an_empty_reply_is_not_a_reference_plan(model, reply):
    model(reply)
    with pytest.raises(ValueError, match="plan"):
        plan_generator.generate_supplementary_plan("paper.pdf", "Base instruction")


@pytest.mark.parametrize("reply", [PLAN, "```markdown\n" + PLAN + "\n```", "Here is the plan:\n\n```md\n" + PLAN + "\n```\n"])
def test_a_plan_inside_one_fence_is_saved_without_it(model, reply):
    model(reply)
    plan = plan_generator.generate_supplementary_plan("paper.pdf", "Base instruction")
    assert plan == PLAN
    assert plan_generator.build_instruction_gt("Base instruction\n", plan) == "Base instruction\n\n---\n\n" + PLAN + "\n"


# -- short answers --------------------------------------------------------------------------

@pytest.mark.parametrize("reply, answer", [
    ('"Models agree with users."', "Models agree with users."), ('Models show "sycophancy"', 'Models show "sycophancy"'),
    ('"Sycophancy" grows with size.', '"Sycophancy" grows with size.'),
    ('"Wider" layers beat "deeper"', '"Wider" layers beat "deeper"')])
def test_only_quotation_marks_around_the_whole_answer_are_removed(model, reply, answer):
    model(reply)
    assert conclusion_polisher.polish_conclusion("Do they?", "A long conclusion.") == answer


# -- a specification later steps can compare with ---------------------------------------

def test_a_single_claim_or_author_text_still_reaches_the_leak_check(model):
    from paper2bench.benchmark_generator import _build_paper_digest, _strip_self_references
    model(json.dumps({"paper": {"title": "Fixture", "authors": "Ada Byron and Kurt Weill", "year": "2019"},
                      "spec": {"scientific_question": "Does it scale?", "claim": "Wider layers halve the error.",
                               "method": {"summary": "A layer.", "key_components": None}, "future_work": None,
                               "evaluation_protocol": {"datasets": "QM9"}}}))
    spec = paper_spec.extract_paper_spec("paper.pdf")
    digest = _build_paper_digest(spec)
    assert "  - Wider layers halve the error." in digest and "Ada Byron, Kurt Weill" in digest
    variant = {"task_config": {"references": ["Weill 2019", "Jain et al. 2019"]}}
    _strip_self_references(spec, [variant])
    assert variant["task_config"]["references"] == ["Jain et al. 2019"]
    assert spec["spec"]["evaluation_protocol"]["datasets"] == ["QM9"]
    assert spec["spec"]["future_work"] == spec["spec"]["method"]["key_components"] == []


def test_components_beside_the_paper_instead_of_under_spec_are_kept(model):
    model(json.dumps({"paper": SPEC["paper"], **SPEC["spec"]}))
    assert paper_spec.extract_paper_spec("paper.pdf") == SPEC


@pytest.mark.parametrize("reply", ["{}", '{"error": "too long"}', '{"spec": {}}', '{"spec": null}', '{"spec": "see above"}',
                                   '{"paper": {"title": "Fixture"}, "spec": {"claim": [], "method": ""}}'])
def test_a_specification_with_nothing_in_it_is_refused(model, reply):
    model(reply)
    with pytest.raises(ValueError, match="specification"):
        paper_spec.extract_paper_spec("paper.pdf")


# -- reasoning some local models print before the answer ----------------------------------

THINKING = '<think>\nIs it {"type": "llm_evaluation"}? {"spec": {"claim": ["draft"]}} Does the error halve? "It does."\n</think>\n\n'


@pytest.mark.parametrize("before", [THINKING, THINKING.replace("<think>\n", "")])
def test_printed_reasoning_is_not_part_of_any_answer(model, before):
    model(before + json.dumps(TYPE))
    assert paper_classifier.classify_paper("paper.pdf") == TYPE
    model(before + json.dumps(SPEC))
    assert paper_spec.extract_paper_spec("paper.pdf") == SPEC
    model(before + PLAN)
    assert plan_generator.generate_supplementary_plan("paper.pdf", "Base").strip() == PLAN
    model(before + "Models agree with users.")
    assert conclusion_polisher.polish_conclusion("Do they?", "A long conclusion.") == "Models agree with users."


def test_reasoning_without_an_answer_is_not_a_plan(model):
    model("<think>\nThe paper halves the error, so the plan could")
    with pytest.raises(ValueError, match="plan"):
        plan_generator.generate_supplementary_plan("paper.pdf", "Base")


def test_a_plan_about_think_tags_is_kept_whole(model):
    plan = "## Experimental Design\n1. Remove text between <think> and </think>.\n2. Score the rest."
    model(plan)
    assert plan_generator.generate_supplementary_plan("paper.pdf", "Base") == plan

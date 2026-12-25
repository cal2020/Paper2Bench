"""Variant generation driven by fixed model replies; no network and no PDF parser."""
import json
import re

import pytest

from paper2bench import benchmark_generator as generator
from paper2bench import cli
from paper2bench.llm import ChatResponse, ProviderError
from paper2bench.runtime_config import BudgetExceeded

CLEAN = json.dumps({"leaked": False, "leakage_type": "none", "evidence": ""})
SPEC = {"paper": {"title": "Residual learning for images", "authors": ["Kaiming He", "Jian Sun"], "year": 2016},
        "spec": {"claim": ["Residual networks are easier to optimise."]}}


def variant(name, *, kind="perturbation", **config):
    return {"id": name, "title": name, "type": kind, "difficulty": "easy", "scientific_question": f"Question {name}?",
            "task_config": {"task_id": name, "paper_type": "llm_evaluation", "research_question": f"Question {name}?",
                            "models": {"api": ["gpt-4o"]}, "constraints": ["Do NOT use web search"],
                            "datasets": [{"name": "GSM8K", "source": "local", "description": "word problems"}], **config}}


@pytest.fixture
def generate(tmp_path, monkeypatch):
    """Run the generator on one reply; ``leak`` answers the n-th leak check."""
    def run(reply, *, spec=SPEC, leak=lambda number, prompt: CLEAN):
        spec_path = tmp_path / "spec.json"
        spec_path.write_text(json.dumps(spec))
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return ChatResponse(reply if isinstance(reply, str) else json.dumps(reply))
            return ChatResponse(leak(len(calls) - 1, kwargs["messages"][-1]["content"]))

        monkeypatch.setattr(generator, "chat", chat)
        monkeypatch.setattr(generator, "extract_text_from_pdf", lambda path: "paper text")
        monkeypatch.setattr(generator, "_revalidate_task_config", lambda config, model, key: config)
        run.calls = calls
        return generator.generate_variants(str(spec_path), "paper.pdf", paper_type="llm_evaluation")

    return run


def test_a_variant_without_an_instruction_is_never_clean(generate, capsys, monkeypatch):
    render = generator.render_instruction

    def strict(config):
        if config["datasets"] == "broken":
            raise AttributeError("'str' object has no attribute 'get'")
        return render(config)

    monkeypatch.setattr(generator, "render_instruction", strict)
    # A config that cannot be rendered, none at all, and one given as plain text.
    broken = variant("broken", datasets="broken")
    text = dict(variant("text"), task_config="models: gpt-4o")
    instances = generate({"instances": [broken, {"id": "empty", "type": "ablation"}, text, variant("good")]})
    verdicts = {item["id"]: item["leakage_check"] for item in instances}
    assert [verdicts[name]["leaked"] for name in ("broken", "empty", "text", "good")] == [None, None, None, False]
    assert {verdicts[name]["reason"] for name in ("broken", "empty", "text")} == {"no_instruction"}
    assert len(generate.calls) == 2  # Generation and the one variant that can be checked.
    printed = capsys.readouterr().out
    assert "[broken] NOT CHECKED (no_instruction)" in printed and "[broken] clean" not in printed


def test_an_unusable_leak_judgment_is_not_printed_as_clean(generate, capsys):
    instances = generate({"instances": [variant("a")]}, leak=lambda number, prompt: "I think it is fine")
    assert instances[0]["leakage_check"]["leaked"] is None
    assert "[a] NOT CHECKED (invalid_leakage_judgment)" in capsys.readouterr().out


@pytest.mark.parametrize("error,reason", [
    (ProviderError("rate_limit", "provider rate limit reached", retryable=True), "rate_limit"),
    (BudgetExceeded("authoring model budget would be exceeded"), "budget_exhausted"),
])
def test_one_failed_leak_check_keeps_every_variant(generate, error, reason):
    def leak(number, prompt):
        if number == 2:
            raise error
        return CLEAN

    instances = generate({"instances": [variant("a"), variant("b"), variant("c")]}, leak=leak)
    assert [item["id"] for item in instances] == ["a", "b", "c"]
    assert [item["leakage_check"]["leaked"] for item in instances] == [False, None, False]
    assert instances[1]["leakage_check"]["reason"] == reason


def test_every_variant_gets_its_own_folder_safe_id(generate):
    names = ["shift", "Shift", "shift", "cross domain!", "", None, "x" * 100, "shift_2"]
    replies = [dict(variant(f"v{number}"), id=name) for number, name in enumerate(names)]
    instances = generate({"instances": replies})
    ids = [item["id"] for item in instances]
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name) for name in ids)
    assert len({name.lower() for name in ids}) == len(names)
    assert ids[0] == "shift" and ids[3] == "cross_domain"
    assert [item["task_config"]["task_id"] for item in instances] == ids


def test_the_command_writes_one_folder_for_each_variant(generate, tmp_path, monkeypatch):
    first, second = variant("shift"), variant("shift", research_question="Another question?")
    instances = generate({"instances": [first, second]})
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(generator, "generate_variants", lambda *args, **kwargs: instances)
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-fixture")
    cli.main(["generate", "--spec", str(tmp_path / "spec.json"), "--pdf", str(tmp_path / "paper.pdf"),
              "-o", str(tmp_path / "variants")])
    written = sorted(path.read_text() for path in (tmp_path / "variants").glob("*/instruction.txt"))
    assert len(written) == 2
    assert any("Question shift?" in text for text in written) and any("Another question?" in text for text in written)


@pytest.mark.parametrize("wrap", [lambda items: json.dumps(items), lambda items: "Here they are:\n" + json.dumps(items),
                                  lambda items: "```json\n" + json.dumps(items) + "\n```"])
@pytest.mark.parametrize("count", [1, 2])
def test_a_bare_list_of_variants_is_read(generate, wrap, count):
    instances = generate(wrap([variant(name) for name in ("a", "b")[:count]]))
    assert [item["id"] for item in instances] == ["a", "b"][:count]


@pytest.mark.parametrize("reply", [{"instances": []}, {"instances": None}, {"variants": [variant("a")]}, {"instances": ["a"]}, "[]"])
def test_a_reply_without_variants_is_an_error(generate, reply):
    with pytest.raises(ValueError, match="no variants"):
        generate(reply)


def test_only_the_source_paper_is_removed_from_references(generate):
    listed = ["Chen et al. (2016)", "Sunderland et al. (2016)", "He et al. (2016)", "J. Sun, 2016", "He et al. (2015)"]
    instances = generate({"instances": [variant("a", references=listed)]})
    assert instances[0]["task_config"]["references"] == ["Chen et al. (2016)", "Sunderland et al. (2016)", "He et al. (2015)"]


@pytest.mark.parametrize("authors", [["He, Kaiming", "Sun, Jian"], ["Kaiming He et al."], "Kaiming He, Jian Sun",
                                     "Kaiming He and Jian Sun", "He, Kaiming; Sun, Jian"])
def test_other_ways_to_write_the_authors_still_find_the_self_citation(generate, authors):
    spec = {"paper": dict(SPEC["paper"], authors=authors), "spec": SPEC["spec"]}
    listed = ["He et al. (2016)", "Zhou and Kim (2016)"]
    instances = generate({"instances": [variant("a", references=listed)]}, spec=spec)
    assert instances[0]["task_config"]["references"] == ["Zhou and Kim (2016)"]


@pytest.mark.parametrize("claims", [[f"Claim number {n}." for n in range(1, 8)], "Claim number 7."])
def test_the_leak_check_sees_every_claim_of_the_paper(generate, claims):
    spec = {"paper": SPEC["paper"], "spec": {"claim": claims}}
    leaky = variant("a", research_question="Why is it that Claim number 7.")

    def leak(number, prompt):
        digest = prompt.split("VARIANT TASK_CONFIG:")[0]
        found = "Claim number 7." in digest
        return json.dumps({"leaked": found, "leakage_type": "direct_answer" if found else "none", "evidence": ""})

    assert generate({"instances": [leaky]}, spec=spec, leak=leak)[0]["leakage_check"]["leaked"] is True


def test_a_variant_that_differs_only_in_name_is_dropped(generate, capsys):
    same = variant("b", research_question="Question a?")
    instances = generate({"instances": [variant("a"), same, variant("c")]})
    assert [item["id"] for item in instances] == ["a", "c"]
    assert len(generate.calls) == 3
    assert "[b] dropped: same instruction as a" in capsys.readouterr().out


def test_a_variant_keeps_the_type_of_its_paper(generate):
    # The wrong type would render the instruction with another template.
    wrong = variant("a", paper_type="novel architecture", proposed_method={"name": "X"})
    instances = generate({"instances": [wrong]})
    assert instances[0]["task_config"]["paper_type"] == "llm_evaluation"


def test_a_variant_without_a_question_is_not_checked(generate):
    blank = dict(variant("a", research_question=None), scientific_question="")
    asked = variant("b", research_question="")
    instances = generate({"instances": [blank, asked]})
    assert [item["leakage_check"].get("reason") for item in instances] == ["no_instruction", None]
    assert "Question b?" in instances[1]["instruction"]


def test_labels_are_written_one_way(generate, capsys):
    kinds = ["Perturbation", "perturbation", "ablation", "Ablation ", "future-work", "Future Work"]
    replies = [dict(variant(f"v{number}"), type=kind, difficulty="Easy") for number, kind in enumerate(kinds)]
    instances = generate({"instances": replies})
    assert [item["type"] for item in instances] == ["perturbation"] * 2 + ["ablation"] * 2 + ["future_work"] * 2
    assert {item["difficulty"] for item in instances} == {"easy"}
    assert "under-covered" not in capsys.readouterr().out


def test_the_public_leak_check_never_calls_an_empty_text_clean(monkeypatch):
    monkeypatch.setattr(generator, "chat", lambda **kwargs: pytest.fail("Nothing to check"))
    assert generator.check_leakage("  ")["leaked"] is None

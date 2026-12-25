"""Variant generation driven by fixed model replies; no network and no PDF parser."""
import json

import pytest

from paper2bench import benchmark_generator as generator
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


def test_a_variant_without_an_instruction_is_never_clean(generate, capsys):
    # One config cannot be rendered, the other variant has no config at all.
    broken = variant("broken", datasets=["GSM8K"])
    instances = generate({"instances": [broken, {"id": "empty", "type": "ablation"}, variant("good")]})
    verdicts = {item["id"]: item["leakage_check"] for item in instances}
    assert [verdicts[name]["leaked"] for name in ("broken", "empty", "good")] == [None, None, False]
    assert verdicts["broken"]["reason"] == verdicts["empty"]["reason"] == "no_instruction"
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

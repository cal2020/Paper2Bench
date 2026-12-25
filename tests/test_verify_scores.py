"""The F1 verdict must follow from the counted claims and the agent's stated conclusion."""
import json
from types import SimpleNamespace

import pytest

import paper2bench.verify as verify


def judge(monkeypatch, *, candidate, reference, supported):
    """Fake judge: fixed claim lists, and a fixed set of claims it supports."""
    def chat(**kwargs):
        text = kwargs["messages"][-1]["content"]
        if text in {"candidate", "reference"}:
            return SimpleNamespace(content=json.dumps({"subclaims": candidate if text == "candidate" else reference}))
        claim = json.loads(text)["claim"]
        return SimpleNamespace(content=json.dumps({"result": claim in supported, "rationale": "fixture"}))

    monkeypatch.setattr(verify, "chat", chat)
    return verify.evaluate_conclusion("candidate", "reference")


@pytest.mark.parametrize("hits,size,covered,total", [(5, 6, 10, 13), (10, 13, 5, 6), (9, 13, 18, 19), (2, 3, 3, 3)])
def test_an_f1_of_exactly_80_passes(monkeypatch, hits, size, covered, total):
    candidate = [f"finding {n}" for n in range(size)]
    reference = [f"reference {n}" for n in range(total)]
    report = judge(monkeypatch, candidate=candidate, reference=reference,
                   supported=candidate[:hits] + reference[:covered])
    assert report["f1"] == 80.0
    assert report["pass"] is True


def test_an_f1_just_below_80_still_fails(monkeypatch):
    candidate = [f"finding {n}" for n in range(200)]
    reference = [f"reference {n}" for n in range(200)]
    report = judge(monkeypatch, candidate=candidate, reference=reference,
                   supported=candidate[:160] + reference[:159])
    assert report["f1"] == 79.7
    assert report["pass"] is False


def test_no_supported_claim_scores_zero(monkeypatch):
    report = judge(monkeypatch, candidate=["a"], reference=["b"], supported=[])
    assert (report["precision"], report["recall"], report["f1"], report["pass"]) == (0.0, 0.0, 0.0, False)

"""The F1 verdict must follow from the counted claims and the agent's stated conclusion."""
import json
from types import SimpleNamespace

import pytest

import paper2bench.verify as verify
from paper2bench.llm import ProviderError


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


def test_a_repeated_claim_counts_once(monkeypatch):
    # One right finding said eight times must not outweigh the two wrong ones.
    report = judge(monkeypatch, candidate=["The error is 2.5 mm."] * 7 + ["The  error is 2.5 mm.", "wrong one", "wrong two"],
                   reference=["The error is 2.5 mm."], supported=["The error is 2.5 mm."])
    assert report["agent_claims_count"] == 3
    assert report["precision"] == 33.3
    assert report["pass"] is False


def test_claims_that_differ_only_in_unit_case_stay_separate(monkeypatch):
    report = judge(monkeypatch, candidate=["Power is 5 mW", "Power is 5 MW"], reference=["Power is 5 mW"],
                   supported=["Power is 5 mW"])
    assert report["agent_claims_count"] == 2
    assert report["precision"] == 50.0


class Worker:
    def __init__(self):
        self.codes = []

    def preflight(self):
        return {}

    def execute(self, request):
        self.codes.append(request.code)
        return SimpleNamespace(status="succeeded", exit_code=0, stdout="FINAL CONCLUSION: 0.9", stderr="",
                               duration_seconds=0.1, backend="fixture", isolation="test-double", evidence={}, artifacts={})

    def cancel(self):
        return True


def run_agent(monkeypatch, tmp_path, *replies):
    remaining = iter(replies)
    monkeypatch.setattr(verify, "chat", lambda **kwargs: SimpleNamespace(content=next(remaining)))
    instruction = tmp_path / "instruction_gt.txt"
    instruction.write_text("Measure the accuracy.")
    worker = Worker()
    return worker, verify.run_agent_detailed(str(instruction), executor=worker, run_dir=str(tmp_path / "run"))


def test_code_that_prints_the_marker_is_not_the_conclusion(monkeypatch, tmp_path):
    code = 'accuracy = 0.9\nprint("FINAL CONCLUSION:", accuracy)\n'
    worker, result = run_agent(monkeypatch, tmp_path, f"```python\n{code}```", "FINAL CONCLUSION: Accuracy was 0.9.")
    assert worker.codes == [code]
    assert result.conclusion == "Accuracy was 0.9."
    assert (result.status, result.turns) == ("completed", 2)


def test_a_conclusion_beside_marker_printing_code_is_read_from_the_text(monkeypatch, tmp_path):
    worker, result = run_agent(
        monkeypatch, tmp_path, '```python\nprint("FINAL CONCLUSION: draft")\n```\nFINAL CONCLUSION: Accuracy was 0.9.')
    assert len(worker.codes) == 1
    assert result.conclusion == "Accuracy was 0.9."


def verify_with_failing_reference(monkeypatch, tmp_path, error, mode):
    def reference(*args, **kwargs):
        raise error

    monkeypatch.setattr(verify, "extract_ground_truth_conclusion", reference)
    monkeypatch.setattr(verify, "chat", lambda **kwargs: SimpleNamespace(
        content="```python\nprint(1)\n```\nFINAL CONCLUSION: Accuracy was 0.9."))
    instruction = tmp_path / "instruction_gt.txt"
    instruction.write_text("Measure the accuracy.")
    return verify.verify_instruction_gt(str(instruction), "paper.pdf", executor=Worker(), eval_mode=mode,
                                        run_dir=str(tmp_path / "run"))


@pytest.mark.parametrize("mode,score", [("claim_f1", "f1"), ("llm_judge", "score")])
@pytest.mark.parametrize("error", [verify.EvaluationError("Model output is truncated or filtered"),
                                   ProviderError("rate_limit", "provider rate limit reached", retryable=True)])
def test_a_failed_reference_call_keeps_the_finished_agent_run(monkeypatch, tmp_path, capsys, error, mode, score):
    report = verify_with_failing_reference(monkeypatch, tmp_path, error, mode)
    assert f"No score: the paper's own conclusion could not be extracted ({error})" in capsys.readouterr().err
    assert (report["evaluation_status"], report["pass"], report[score]) == ("error", False, None)
    assert report["error"]["type"] == type(error).__name__
    assert report["execution_verified"] is True and len(report["execution_evidence"]) == 1
    saved = json.loads((tmp_path / "run/evaluation_report.json").read_text())
    assert saved["reference_status"] == "unavailable"
    assert json.loads((tmp_path / "run/agent_run.json").read_text())["conclusion"] == "Accuracy was 0.9."

"""The broker calls an outcome unknown only when a request may have been sent."""
import pytest

from paper2bench import model_broker
from paper2bench.bundles import read_json
from paper2bench.journal import RunJournal
from paper2bench.providers import ProviderError
from paper2bench.runtime_config import runtime_scope
from test_model_broker import active, batch, broker, config, fake_chat, subject_server


def answers(workspace):
    return read_json(workspace / "model_responses.json")["responses"]


def test_prompt_above_the_model_context_is_refused_and_can_be_corrected(tmp_path):
    workspace = tmp_path / "workspace"
    batch(workspace, messages=[{"role": "user", "content": "long " * 100}])
    with subject_server() as (url, calls):
        cfg = config(url)
        cfg["models"]["subject"]["context_tokens"] = 256
        with active(tmp_path, cfg) as (_, journal, run_id):
            instance = broker(tmp_path, max_requests=1)
            report = instance.process(workspace)
            assert calls == [] and journal.get(run_id)["budget"]["reserved"] == {}
            assert report["unknown_outcomes"] == 0 and report["model_calls"] == 0
            assert answers(workspace)[0] == {
                "id": "trial_1", "target": "subject", "status": "blocked", "error_code": "context_overflow",
                "cache_hit": False, "request_dispatched": False}
            # A request that was never sent does not use up the operator's limits.
            batch(workspace)
            assert instance.process(workspace)["status"] == "complete"
    assert len(calls) == 1 and answers(workspace)[0]["content"] == "4"


def test_used_up_budget_is_a_refusal_not_an_unknown_model_call(tmp_path):
    workspace = tmp_path / "workspace"
    batch(workspace)
    with subject_server() as (url, calls):
        cfg = config(url)
        cfg["budgets"]["experiments"]["requests"] = 1
        with active(tmp_path, cfg):
            instance = broker(tmp_path)
            instance.process(workspace)
            batch(workspace, identifier="trial_2")
            report = instance.process(workspace)
    assert len(calls) == 1 and report["unknown_outcomes"] == 0
    assert answers(workspace)[0]["status"] == "blocked" and answers(workspace)[0]["error_code"] == "budget_exhausted"


def test_error_after_a_reservation_stays_unknown(tmp_path, monkeypatch):
    """The model may have been billed, whatever the error code says."""
    workspace = tmp_path / "workspace"
    batch(workspace)
    calls = []
    monkeypatch.setattr(model_broker, "chat", fake_chat(calls, error=ProviderError("rate_limit", "safe", retryable=True)))
    with active(tmp_path):
        first = broker(tmp_path).process(workspace)
        second = broker(tmp_path).process(workspace)
    assert first["unknown_outcomes"] == second["unknown_outcomes"] == 1 and len(calls) == 1


@pytest.mark.parametrize("accepted", [True, False])
def test_offline_verifier_of_the_operator_also_decides_about_target_models(tmp_path, accepted):
    workspace = tmp_path / "workspace"
    batch(workspace)
    checked = []

    def verifier(ref):
        checked.append(ref.model)
        return accepted
    with subject_server() as (url, calls):
        cfg = config(url)
        cfg["policy"]["verified_offline_required"] = True
        journal = RunJournal(tmp_path / "runs")
        run_id = journal.create({}, limits={f"{pool}.{name}": value for pool, budget in cfg["budgets"].items()
                                            for name, value in budget.items()})
        with runtime_scope(cfg, budget_journal=journal, budget_run_id=run_id, offline_verifier=verifier):
            report = broker(tmp_path).process(workspace)
    assert set(checked) == {"subject-model"}
    assert len(calls) == int(accepted) and report["status"] == ("complete" if accepted else "partial")


@pytest.mark.parametrize("code", ["truncated", "refusal"])
def test_reply_that_was_received_but_is_not_usable_is_a_known_outcome(tmp_path, monkeypatch, code):
    """The model answered: a reply cut at max_tokens leaves nothing to reconcile."""
    workspace = tmp_path / "workspace"
    batch(workspace, max_tokens=8)
    calls = []
    monkeypatch.setattr(model_broker, "chat", fake_chat(calls, error=ProviderError(code, "safe")))
    with active(tmp_path) as (_, journal, run_id):
        limits = {"max_tokens_per_request": 8, "max_total_output_tokens": 12}
        first = broker(tmp_path, **limits).process(workspace)
        answer = answers(workspace)[0]
        second = broker(tmp_path, **limits).process(workspace)
        repeated = answers(workspace)[0]
        batch(workspace, identifier="trial_2", max_tokens=8)
        broker(tmp_path, **limits).process(workspace)
        assert journal.get(run_id)["budget"]["reserved"]["experiments.requests"] == 1
    assert first["unknown_outcomes"] == second["unknown_outcomes"] == 0
    assert first["model_calls"] == 1 and second["model_calls"] == 0
    assert answer["status"] == "blocked" and answer["error_code"] == code and answer["request_dispatched"] is True
    assert "content" not in answer
    # The same request is not sent again, and its whole output allowance stays used.
    assert len(calls) == 1 and repeated["error_code"] == code and repeated["cache_hit"] is True
    assert answers(workspace)[0]["error_code"] == "broker_output_token_limit"


def test_a_stopped_target_server_leaves_nothing_to_reconcile(tmp_path):
    workspace = tmp_path / "workspace"
    batch(workspace)
    with subject_server() as (url, _):
        pass  # The server is stopped again, so nothing listens at its address.
    with active(tmp_path, config(url)):
        report = broker(tmp_path).process(workspace)
        [answer] = answers(workspace)
    assert (answer["status"], answer["error_code"]) == ("blocked", "unavailable_model")
    assert report["unknown_outcomes"] == 0 and list((tmp_path / "private").rglob("*.json"))[0].name == "broker.json"


def test_reply_with_half_of_a_character_pair_does_not_end_the_broker(tmp_path):
    workspace = tmp_path / "workspace"
    batch(workspace)
    with subject_server(content="cut \ud83d here") as (url, calls), active(tmp_path, config(url)):
        report = broker(tmp_path).process(workspace)
        [answer] = answers(workspace)
        again = broker(tmp_path).process(workspace)
    # The broker leaves every reply that it cannot read to a person, and never pays for it twice.
    assert (answer["status"], answer["error_code"]) == ("reconciliation_required", "malformed_response")
    assert report["unknown_outcomes"] == again["unknown_outcomes"] == 1 and len(calls) == 1


@pytest.mark.parametrize("code", ["context_overflow", "truncated"])
def test_verification_run_goes_on_after_a_refused_or_cut_request(tmp_path, monkeypatch, code):
    from paper2bench import verify
    from paper2bench.executors import ExecutionResult
    from paper2bench.llm import ChatResponse

    cfg = config()
    cfg["execution"] = {"model_broker": {"targets": {"subject": "subject"}, "max_requests": 2}}
    calls, seen = [], []

    def target(*args, **kwargs):
        if len(seen) > 1:
            return fake_chat(calls)(*args, **kwargs)
        if code == "context_overflow":
            raise ProviderError(code, "refused before anything was reserved")
        return fake_chat(calls, error=ProviderError(code, "safe"))(*args, **kwargs)
    monkeypatch.setattr(model_broker, "chat", target)
    replies = iter(["```python\nask()\n```", "```python\nask_again()\n```", "```python\nread()\n```\nFINAL CONCLUSION: Observed 4"])
    monkeypatch.setattr(verify, "chat", lambda *a, **k: ChatResponse(next(replies)))

    class Worker:
        def preflight(self):
            return {}

        def execute(self, request):
            seen.append(answers(request.workspace) if seen else None)
            batch(request.workspace, identifier="trial_" + str(min(len(seen), 2)))
            return ExecutionResult("succeeded", 0, "", "", 0.01, evidence={"cleanup_confirmed": True})
    (tmp_path / "instruction.txt").write_text("Ask the permitted model.")
    with active(tmp_path, cfg):
        result = verify.run_agent_detailed(tmp_path / "instruction.txt", executor=Worker(), run_dir=tmp_path / "run")
    assert result.status == "completed", result.executions[-1]
    assert seen[1][0]["error_code"] == code and seen[2][0]["content"] == "4"

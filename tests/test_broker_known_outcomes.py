"""The broker calls an outcome unknown only when a request may have been sent."""
from paper2bench import model_broker
from paper2bench.bundles import read_json
from paper2bench.providers import ProviderError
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

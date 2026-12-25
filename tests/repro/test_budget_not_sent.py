"""A request that was refused on this side never reached a provider and uses no quota."""

import json

import httpx
import pytest

from paper2bench.repro.budgets import BudgetedProviderClient, BudgetStore
from paper2bench.repro.cli import main
from paper2bench.repro.demo import create_demo
from paper2bench.repro.engine import Engine
from paper2bench.repro.providers import (
    ProviderClient,
    OutcomeUnknown,
    ProviderConfigurationError,
    ProviderProfile,
    ProviderUnreachable,
    UnsupportedCapability,
)

IMAGE = "sha256:" + "a" * 64
LOCAL = {"name": "fixture", "base_url": "http://127.0.0.1:9/v1", "location": "local"}


def request(content="hello"):
    return {
        "model": "fixture-model",
        "messages": [{"role": "user", "content": content}],
        "max_output_tokens": 10,
        "local_only": True,
    }


def test_request_refused_before_sending_releases_its_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(ProviderClient, "MAX_REQUEST_BYTES", 100)
    store = BudgetStore(tmp_path / "budgets.sqlite3")
    store.create("shared", 1, 10)
    client = BudgetedProviderClient(ProviderClient(ProviderProfile(**LOCAL)), store, "shared")
    for _ in range(2):  # Without the release, the second attempt has no quota left.
        with pytest.raises(ProviderConfigurationError, match="size limit"):
            client.generate(**request("x" * 200))
    assert store.get("shared")["used_calls"] == 0
    assert store.get("shared")["used_output_tokens"] == 0
    assert store.events("shared")[-1]["data"]["outcome"] == "rejected"


@pytest.mark.parametrize(
    "failure,raised,used",
    [
        (httpx.ConnectError("refused"), ProviderUnreachable, 0),
        (httpx.ConnectTimeout("no answer"), ProviderUnreachable, 0),
        (httpx.ReadTimeout("sent, then silence"), OutcomeUnknown, 1),
        (httpx.ReadError("sent, then cut off"), OutcomeUnknown, 1),
        (httpx.WriteError("partly sent"), OutcomeUnknown, 1),
    ],
)
def test_only_a_connection_that_was_never_made_uses_no_quota(tmp_path, failure, raised, used):
    def fail(_):
        raise failure

    store = BudgetStore(tmp_path / "budgets.sqlite3")
    store.create("shared", 1, 10)
    provider = ProviderClient(ProviderProfile(**LOCAL), transport=httpx.MockTransport(fail))
    client = BudgetedProviderClient(provider, store, "shared")
    with pytest.raises(raised):
        client.generate(**request())
    assert store.get("shared")["used_calls"] == used
    assert store.get("shared")["used_output_tokens"] == 10 * used


def test_unsupported_answer_was_sent_and_keeps_its_reservation(tmp_path, monkeypatch):
    store = BudgetStore(tmp_path / "budgets.sqlite3")
    store.create("shared", 1, 10)

    def answered(*_, **__):
        raise UnsupportedCapability("Provider returned tool calls; text-only output is required.")

    monkeypatch.setattr(ProviderClient, "generate", answered)
    client = BudgetedProviderClient(ProviderClient(ProviderProfile(**LOCAL)), store, "shared")
    with pytest.raises(UnsupportedCapability):
        client.generate(**request())
    assert store.get("shared")["used_calls"] == 1
    assert store.events("shared")[-1]["data"]["outcome"] == "unknown"


def test_model_run_refused_before_sending_uses_no_shared_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(ProviderClient, "MAX_REQUEST_BYTES", 100)
    engine = Engine(tmp_path / "state")
    engine.budgets.create("shared", 1000, 100000)
    raw = engine.load_spec(create_demo(engine)).model_dump(mode="json")
    raw["workload"] = {
        "kind": "model_classification",
        "provider_profile": engine.register_profile(LOCAL),
        "model": "fixture-model",
        "prompt": "x" * 200,
    }
    raw["policy"].update(max_provider_calls=100, budget_id="shared")
    run = engine.run(engine.freeze(raw), "too-large")
    assert run["state"] == "failed"
    assert engine.budgets.get("shared")["used_calls"] == 0
    assert [call["phase"] for call in engine.runs.calls(run["run_id"])] == ["dispatched", "failed"]


@pytest.mark.parametrize(
    "flags,expected", [([], "Local-only policy"), (["--allow-cloud"], "credential is missing")]
)
def test_draft_with_a_wrong_setting_says_so_and_uses_no_quota(
    tmp_path, monkeypatch, capsys, flags, expected
):
    monkeypatch.delenv("P2B_FORGOTTEN_KEY", raising=False)
    monkeypatch.setattr(
        "paper2bench.repro._cli.DockerRunner.resolve_image", lambda self, reference: IMAGE
    )
    engine = Engine(tmp_path / "state")
    engine.budgets.create("shared", 1, 8192)
    spec = engine.load_spec(create_demo(engine))
    profile = {
        "name": "cloud",
        "base_url": "https://provider.invalid/v1",
        "location": "cloud",
        "api_key_env": "P2B_FORGOTTEN_KEY",
    }
    command = ["--state", str(engine.root), "draft", "--source", spec.source_sha256]
    command += ["--dataset", spec.dataset_sha256, "--profile", engine.register_profile(profile)]
    command += ["--model", "m", "--out", str(tmp_path / "draft.json"), "--budget", "shared"]
    assert main(command + flags) == 2
    assert expected in json.loads(capsys.readouterr().err)["detail"]
    assert engine.budgets.get("shared")["used_calls"] == 0
    assert engine.budgets.events("shared")[-1]["kind"] == "created"

"""Ordinary mistakes in a runtime profile end in a plain message, never in another policy or a traceback."""
import json

import pytest

from paper2bench.runtime_config import (
    PolicyDenied, RunContext, RuntimeConfig, RuntimeConfigError, load_runtime_config,
)

PROFILE = """\
models:
  local: {provider: ollama, model: synthetic, locality_assurance: operator_trusted}
  hosted: {provider: openai, model: synthetic}
roles: {author: local}
"""


def load(tmp_path, text):
    path = tmp_path / "runtime.yaml"
    path.write_text(text)
    return load_runtime_config(path)


@pytest.mark.parametrize("extra, key", [
    ("policy: {data_egress: local_only}\npolicy: {telemetry_content: false}\n", "policy"),
    ("policy: {data_egress: local_only, data_egress: allow}\n", "data_egress"),
    ("roles: {author: hosted}\n", "roles"),
])
def test_a_repeated_key_cannot_silently_replace_the_first(tmp_path, extra, key):
    with pytest.raises(RuntimeConfigError, match=f"repeats the key '{key}'"):
        load(tmp_path, PROFILE + extra)


def test_shared_settings_may_still_be_overridden(tmp_path):
    cfg = load(tmp_path, "models:\n  first: &shared {provider: ollama, model: one, context_tokens: 100}\n"
                         "  second: {<<: *shared, model: two}\nroles: {author: first, judge: second}\n")
    assert (cfg.models["second"].model, cfg.models["second"].context_tokens) == ("two", 100)


def test_dates_in_a_profile_are_text(tmp_path):
    cfg = load(tmp_path, "models:\n  a: {provider: anthropic, model: synthetic, revision: 2026-08-06,\n"
                         "      parameters: {api_version: 2023-06-01}}\nroles: {author: a}\n")
    assert cfg.models["a"].revision == "2026-08-06"
    assert cfg.models["a"].parameters["api_version"] == "2023-06-01"
    json.dumps(cfg.to_dict())


def profile(**binding):
    return {"models": {"local": dict({"provider": "ollama", "model": "synthetic"}, **binding)}, "roles": {"author": "local"}}


@pytest.mark.parametrize("value", [
    profile(provider=["ollama"]), profile(hosting=["local_server"]), profile(locality_assurance={"a": 1}),
    profile(parameters={"max_tokens_parameter": ["max_tokens"]}), profile(revision={"tag": 1}), profile(quantization=[4]),
    profile(**{"endpoint": "http://[bad"}), dict(profile(), policy={"data_egress": ["local_only"]}),
    dict(profile(), **{"extra": 1}) | {7: 1}, {"models": {"local": {"provider": "ollama", "model": "m", 7: 1, "x": 2}}, "roles": {"author": "local"}},
])
def test_values_of_the_wrong_shape_are_configuration_errors(value):
    with pytest.raises(RuntimeConfigError):
        RuntimeConfig.from_dict(value)


@pytest.mark.parametrize("provider, endpoint", [
    ("ollama", "http://127.0.0.1:11434"), ("openai_compatible", "http://127.0.0.1:11434/v1")])
@pytest.mark.parametrize("model", ["synthetic:120b-cloud", "synthetic:cloud"])
def test_local_only_refuses_a_hosted_model_behind_a_local_server(provider, endpoint, model):
    """Ollama forwards these names to its hosted service from either of its two local interfaces."""
    cfg = RuntimeConfig.from_dict(dict(profile(provider=provider, model=model, endpoint=endpoint, hosting="local_server",
                                               locality_assurance="operator_trusted"), policy={"data_egress": "local_only"}))
    with pytest.raises(PolicyDenied):
        RunContext(cfg).resolve("author")


@pytest.mark.parametrize("key", ["gsk_" + "a1" * 20, "hf_" + "Ab3" * 11, "ghp_" + "a1" * 18, "sk_live_" + "a1" * 12])
def test_a_pasted_key_is_refused_as_a_reference_without_repeating_it(key):
    with pytest.raises(RuntimeConfigError, match="never a key value") as caught:
        RuntimeConfig.from_dict(profile(credential_ref=key))
    assert key not in str(caught.value)


@pytest.mark.parametrize("name", ["HF_TOKEN", "hf_token_for_the_judge_model", "OPENAI_API_KEY", "gsk_key"])
def test_names_of_environment_variables_are_still_accepted(name):
    assert RuntimeConfig.from_dict(profile(credential_ref=name)).models["local"].credential_ref == name

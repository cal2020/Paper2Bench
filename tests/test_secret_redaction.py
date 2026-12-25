"""Secrets that reach a run record or a profile by accident stay out of what is shown. All values are made up."""
import json
import time

import pytest

from paper2bench.journal import RunJournal
from paper2bench.mcp_server import events_payload, get_payload, redact
from paper2bench.runtime_config import RuntimeConfig

MARK = "madeup7value8"
BLOCK = "-----BEGIN " + "PRIVATE KEY-----"  # In two parts, so that a secret scanner does not stop here.
NAMES = ["OPENAI_API_KEY", "x-api-key", "X-Api-Key", "apiKey", "APIKEY", "accessToken", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY",
         "client_secret", "secret_key", "private_key", "credentials", "passwd", "Proxy-Authorization", "basic_auth", "Set-Cookie",
         "access_token", "db_password", "api_keys", "passwords", "pwd", "auth_header"]
TEXTS = [f"Authorization: Bearer {MARK}", f"request sent with bearer {MARK}", f"Authorization: Basic {MARK}==",
         f"https://reader:{MARK}@example.org/data", f"https://{MARK}@example.org/data", f"https://example.org/v1?api_key={MARK}&page=2",
         f"--token={MARK}", f'{{"password": "{MARK}"}}', f"OPENAI_API_KEY={MARK}", f"key sk-proj-{MARK}{MARK} was refused",
         f"hf_{MARK}{MARK} expired", f"credentials={MARK}", f"passphrase: {MARK}", f"Set-Cookie: sid={MARK}; Path=/",
         f"worker --api-key {MARK} --verbose", f"client --db-password '{MARK}'", f'{{"password": "two words {MARK}"}}',
         f"{BLOCK} {MARK} {BLOCK.replace('BEGIN', 'END')}", f"eyJ{MARK}abc.eyJ{MARK}abc.{MARK}"]
VISIBLE = {"key": "a1b2:execution", "idempotency_key": "a1b2", "reservation_key": "a1b2", "request_key": "a1b2",
           "max_tokens": 512, "input_tokens": 3, "authoring.output_tokens": 7, "authority": "trusted_recomputation",
           "credential_ref": "OPENAI_API_KEY", "identity_file": "/home/reader/.ssh/id", "container_name": "p2b-" + "a" * 32,
           "text": "Does a risk-adjusted-performance-measure1 help? token: a unit of text", "image": "sk-learn-runtime-image",
           "url": "https://example.org/abs/2401.00001v2", "note": "a bearer of bad news", "error": "too many tokens: 4096",
           "command": "submit SPEC_HASH --key queued-experiment-1 --output-tokens 200000", "budget": "output tokens = 200000",
           "advice": "Name the variable in credential_ref: never the secret itself."}


@pytest.mark.parametrize("name", NAMES)
def test_fields_named_like_secrets_are_hidden(name):
    assert redact({"outer": [{name: MARK}]}) == {"outer": [{name: "[redacted]"}]}


@pytest.mark.parametrize("text", TEXTS)
def test_secrets_inside_text_are_hidden(text):
    shown = redact({"error": text})["error"]
    assert MARK not in shown and "[redacted]" in shown


@pytest.mark.parametrize("text", TEXTS)
def test_hiding_twice_changes_nothing_more(text):
    assert redact(redact(text)) == redact(text)  # A stored profile is compared with a fresh copy.


def test_ordinary_record_fields_stay_readable():
    assert redact(VISIBLE) == VISIBLE


def test_records_shown_over_mcp_hide_secrets_in_specs_events_and_results(tmp_path, monkeypatch):
    journal = RunJournal(tmp_path)
    run = journal.create({"kind": "execution", "headers": {"x-api-key": MARK}, "source": TEXTS[3]})
    attempt = journal.begin_attempt(run)
    journal.event(run, "note", {"OPENAI_API_KEY": MARK, "error": TEXTS[0]})
    journal.finish(run, attempt, "failed", {"error": TEXTS[1]})
    monkeypatch.setenv("PAPER2BENCH_JOURNAL", str(tmp_path))
    shown = json.dumps([get_payload(run), events_payload(run)])
    assert MARK not in shown and shown.count("[redacted]") == 5


def test_profiles_hide_the_same_secrets_when_they_are_printed_or_stored():
    execution = {"env": {name: MARK for name in NAMES}, "arguments": TEXTS, "image": "python:3.11-slim"}
    cfg = RuntimeConfig.from_dict({"models": {"local": {"provider": "ollama", "model": "synthetic"}},
                                   "roles": {"author": "local"}, "execution": execution,
                                   "budgets": {"authoring": {"requests": 1, "input_tokens": 2, "output_tokens": 3}}})
    shown = cfg.to_dict()
    assert MARK not in json.dumps(shown) and shown["execution"]["image"] == "python:3.11-slim"
    assert shown["budgets"] == {"authoring": {"requests": 1, "input_tokens": 2, "output_tokens": 3}}
    assert RuntimeConfig.from_dict(shown).to_dict() == shown


@pytest.mark.parametrize("text", ["a.b-c+" * 40000, "sk-" * 60000, "https://a" * 20000, "token " * 30000])
def test_long_text_does_not_make_the_search_slow(text):
    started = time.monotonic()
    redact(text)
    assert time.monotonic() - started < 10  # Under a second alone; unbounded patterns took over two minutes.

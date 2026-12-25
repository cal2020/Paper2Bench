"""Calling a model by name alone, and answers that are not what they seem."""
import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from paper2bench import llm
from paper2bench.llm import chat
from paper2bench.providers import ProviderError, get_adapter
from paper2bench.runtime_config import DEFAULT_ENDPOINTS, ModelRef, runtime_scope

QUESTION = [{"role": "user", "content": "q"}]
OPENAI = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
OLLAMA = {"message": {"content": "answer"}, "done": True, "prompt_eval_count": 3}


@contextlib.contextmanager
def model_server(answer):
    """``answer(request_body)`` returns (status, headers, JSON body)."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, headers, body = answer(received[-1])
            encoded = json.dumps(body).encode()
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(encoded))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(encoded)
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def ask(provider, endpoint, *, key="test-key", max_tokens=10):
    ref = ModelRef.from_dict({"provider": provider, "model": "m", "endpoint": endpoint})
    return get_adapter(provider).generate(ref, QUESTION, max_tokens=max_tokens, temperature=0, api_key=key)


@pytest.mark.parametrize("model,sent", [
    ("o1-mini", False), ("o3-mini", False), ("o4-mini", False), ("gpt-5-mini", False), ("GPT-5", False),
    ("gpt-4o", True), ("gpt-5-chat-latest", True), ("gpt-5.1", True), ("omni-moderation", True)])
def test_reasoning_models_are_called_without_a_temperature(monkeypatch, model, sent):
    def answer(body):
        # The service refuses any temperature but its default for these models.
        refused = not sent and "temperature" in body
        return (400 if refused else 200), {}, ({"error": {"code": "unsupported_value"}} if refused else OPENAI)
    with model_server(answer) as (endpoint, received):
        monkeypatch.setitem(DEFAULT_ENDPOINTS, "openai", endpoint)
        assert chat(model, QUESTION, api_key="test-key").content == "answer"
    assert received[0].get("temperature") == (0.0 if sent else None)
    assert ("temperature" in received[0]) is sent


def test_a_profile_still_decides_the_temperature_itself():
    with model_server(lambda body: (200, {}, OPENAI)) as (endpoint, received):
        profile = {"models": {"m": {"provider": "openai_compatible", "model": "o3-local", "endpoint": endpoint}},
                   "roles": {"author": "m"},
                   "budgets": {"authoring": {"requests": 1, "input_tokens": 1000, "output_tokens": 1000}}}
        with runtime_scope(profile):
            chat("ignored", QUESTION, max_tokens=10)
    assert received[0]["temperature"] == 0.0


def test_a_model_named_without_a_profile_gets_time_for_a_long_answer(monkeypatch):
    limits = []

    class Adapter:
        def capabilities(self):
            return {"text_generation": "supported"}

        def validate_request(self, *args, **kwargs):
            pass

        def generate(self, ref, *args, **kwargs):
            limits.append(ref.timeout_seconds)
            return llm.ChatResponse("answer")
    monkeypatch.setattr(llm, "get_adapter", lambda provider: Adapter())
    for model in ("o3-mini", "claude-test"):
        chat(model, QUESTION, max_tokens=16384, api_key="test-key")
        chat(model, QUESTION, api_key="test-key", timeout_seconds=5)
    assert limits == [600, 5, 600, 5]


@pytest.mark.parametrize("key", ["sk-abc\u201d", "sk-abc\u00a0", "sk-abc\x7f"])
def test_a_badly_pasted_key_is_named_before_anything_is_sent_or_reserved(key):
    with model_server(lambda body: (200, {}, OPENAI)) as (endpoint, received):
        profile = {"models": {"m": {"provider": "openai_compatible", "model": "m", "endpoint": endpoint}},
                   "roles": {"author": "m"},
                   "budgets": {"authoring": {"requests": 1, "input_tokens": 1000, "output_tokens": 1000}}}
        with runtime_scope(profile) as context, pytest.raises(ProviderError) as caught:
            chat("ignored", QUESTION, max_tokens=10, api_key=key)
        assert context.ledger.snapshot()["usage"] == {}
    assert caught.value.code == "authentication" and not caught.value.outcome_unknown
    assert "abc" not in str(caught.value) and received == []


def test_an_ollama_answer_cut_at_the_limit_is_not_complete():
    # Older servers do not say why an answer ended.
    with model_server(lambda body: (200, {}, {**OLLAMA, "eval_count": 10})) as (endpoint, _):
        with pytest.raises(ProviderError) as caught:
            ask("ollama", endpoint, max_tokens=10)
        assert caught.value.code == "truncated"
        assert ask("ollama", endpoint, max_tokens=11).content == "answer"
    with model_server(lambda body: (200, {}, OLLAMA)) as (endpoint, _):
        assert ask("ollama", endpoint, max_tokens=10).content == "answer"


@pytest.mark.parametrize("status,header,hint", [
    (429, "20", "wait 20 seconds"), (529, "5", "wait 5 seconds"), (429, None, None),
    (429, "sk-secret", None), (429, "Wed, 21 Oct 2026 07:28:00 GMT", None), (429, "\u0661", None), (400, "9", None)])
def test_a_refusal_passes_on_the_wait_the_provider_asks_for(status, header, hint):
    headers = {} if header is None else {"Retry-After": header.encode("utf-8").decode("latin-1")}
    with model_server(lambda body: (status, headers, {"error": {}})) as (endpoint, received):
        with pytest.raises(ProviderError) as caught:
            ask("anthropic", endpoint)
    assert (hint in str(caught.value)) if hint else ("wait" not in str(caught.value))
    assert "secret" not in str(caught.value) and len(received) == 1

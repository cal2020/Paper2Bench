"""Calling a model by name alone, and answers that are not what they seem."""
import contextlib
import http.client
import json
import socket
import ssl
import struct
import threading
import time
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


def _budgeted(endpoint, **binding):
    return {"models": {"m": {"provider": "ollama", "model": "m", "endpoint": endpoint, **binding}}, "roles": {"author": "m"},
            "budgets": {"authoring": {"requests": 2, "input_tokens": 1000, "output_tokens": 1000}}}


def test_a_model_server_that_is_not_running_is_named_and_costs_no_tokens():
    with socket.create_server(("127.0.0.1", 0)) as closed:
        endpoint = f"http://127.0.0.1:{closed.getsockname()[1]}"
    with runtime_scope(_budgeted(endpoint)) as context, pytest.raises(ProviderError) as caught:
        chat("ignored", QUESTION, max_tokens=10)
    assert endpoint in str(caught.value) and "nothing was sent" in str(caught.value)
    assert caught.value.code == "unavailable_model" and not caught.value.outcome_unknown
    used = context.ledger.snapshot()["usage"]["authoring"]
    assert used == {"requests": 1, "input_tokens": 0, "output_tokens": 0, "usage_unknown_requests": 0}


def test_a_connection_lost_after_sending_still_counts_as_possibly_billed():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def hang_up():
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
        thread = threading.Thread(target=hang_up, daemon=True)
        thread.start()
        with runtime_scope(_budgeted(f"http://127.0.0.1:{listener.getsockname()[1]}")) as context, pytest.raises(ProviderError) as caught:
            chat("ignored", QUESTION, max_tokens=10)
        thread.join(timeout=2)
    assert caught.value.code == "transport" and caught.value.outcome_unknown
    assert context.ledger.snapshot()["usage"]["authoring"]["usage_unknown_requests"] == 1


def test_a_server_that_never_accepts_does_not_use_up_a_long_limit(monkeypatch):
    from paper2bench.providers import http
    monkeypatch.setattr(http, "_CONNECT_SECONDS", 0.3)
    with contextlib.ExitStack() as cleanup:
        full = cleanup.enter_context(socket.create_server(("127.0.0.1", 0), backlog=0))
        for _ in range(4):  # Fill the queue, so the next connection waits.
            waiting = cleanup.enter_context(socket.socket())
            waiting.setblocking(False)
            waiting.connect_ex(full.getsockname())
        started = time.monotonic()
        with runtime_scope(_budgeted(f"http://127.0.0.1:{full.getsockname()[1]}", timeout_seconds=30)), pytest.raises(ProviderError) as caught:
            chat("ignored", QUESTION, max_tokens=10)
        assert time.monotonic() - started < 5
    assert caught.value.code == "unavailable_model" and not caught.value.outcome_unknown


def test_a_request_cut_off_while_being_sent_is_not_called_unsent():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def reset():
            connection, _ = listener.accept()
            connection.recv(1000)
            connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            connection.close()  # A reset in the middle of the request.
        thread = threading.Thread(target=reset, daemon=True)
        thread.start()
        ref = ModelRef.from_dict({"provider": "ollama", "model": "m", "endpoint": f"http://127.0.0.1:{listener.getsockname()[1]}"})
        with pytest.raises(ProviderError) as caught:
            get_adapter("ollama").generate(ref, [{"role": "user", "content": "x" * 20_000_000}], max_tokens=10, temperature=0)
        thread.join(timeout=2)
    assert caught.value.code == "transport"
    assert caught.value.outcome_unknown and not caught.value.not_sent


@pytest.mark.parametrize("provider,reply", [
    ("openai", lambda text: {**OPENAI, "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}),
    ("ollama", lambda text: {**OLLAMA, "message": {"content": text}}),
    ("anthropic", lambda text: {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"})])
def test_half_of_a_character_pair_is_a_malformed_reply(provider, reply):
    """A server may escape an emoji that was cut in two. No file and no record can hold that half."""
    with model_server(lambda body: (200, {}, reply("cut \ud83d here"))) as (endpoint, _):
        with pytest.raises(ProviderError) as caught:
            ask(provider, endpoint)
    assert caught.value.code == "malformed_response" and not caught.value.outcome_unknown
    with model_server(lambda body: (200, {}, reply("whole \U0001f920 pair"))) as (endpoint, _):
        assert ask(provider, endpoint).content == "whole \U0001f920 pair"


def test_reaching_a_hosted_server_has_its_own_limit():
    """The limit for a local server is tested above. A hosted one is reached through http.client itself."""
    from paper2bench.providers import http
    limits = []

    class Connection:
        sock = None

        def __init__(self, host, timeout=None):
            self.timeout = timeout

        def connect(self):
            limits.append(self.timeout)

        def send(self, data):
            pass
    state = http._DeadlineState(time.monotonic() + 600)
    state.connection_factory(Connection)("api.example", timeout=600).connect()
    assert 0 < limits[0] <= http._CONNECT_SECONDS < 600 and state.connected


def test_a_refused_certificate_is_not_called_a_stopped_server(monkeypatch):
    def refuse(self):
        raise ssl.SSLCertVerificationError(1, "certificate verify failed")
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", refuse)
    with pytest.raises(ProviderError) as caught:
        chat("gpt-4o", QUESTION, api_key="test-key")
    assert "certificate" in str(caught.value) and "nothing was sent" in str(caught.value) and "is running" not in str(caught.value)
    assert caught.value.not_sent and not caught.value.outcome_unknown

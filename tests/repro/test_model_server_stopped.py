"""A model server that is not running must not use up the runs that wait for it."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from paper2bench.repro.cli import main
from paper2bench.repro.engine import Engine

from .test_budget_engine import model_spec


class ModelServer(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        message = {"role": "assistant", "content": json.dumps({"label": "a"})}
        body = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def queue(engine, port, count):
    raw = model_spec(engine).model_dump(mode="json")
    raw["workload"]["provider_profile"] = engine.register_profile(
        {"name": "test", "base_url": f"http://127.0.0.1:{port}/v1", "location": "local"}
    )
    spec_hash = engine.freeze(raw)
    return [engine.submit(spec_hash, f"model-{i}")["run_id"] for i in range(count)]


def test_model_runs_wait_for_their_local_server(tmp_path, capsys):
    engine = Engine(tmp_path / "state")
    engine.budgets.create("shared", 10, 1000)
    with socket.socket() as reserved:
        # Bound but not listening: connections are refused and nobody else gets the port.
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        runs = queue(engine, port, 3)
        command = ["--state", str(engine.root), "worker", "--once"]
        assert main(command) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert len(captured.err.strip().splitlines()) == 1
        assert f"127.0.0.1:{port}" in captured.err
        assert {engine.runs.get_run(run)["state"] for run in runs} == {"queued"}
        assert engine.budgets.get("shared")["used_calls"] == 0

    server = HTTPServer(("127.0.0.1", 0), ModelServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        engine = Engine(tmp_path / "running")
        engine.budgets.create("shared", 10, 1000)
        runs = queue(engine, server.server_port, 2)
        assert main(["--state", str(engine.root), "worker", "--once"]) == 0
        assert {engine.runs.get_run(run)["state"] for run in runs} == {"completed"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_interrupted_model_run_is_closed_even_when_its_server_is_gone(
    tmp_path, monkeypatch, capsys
):
    engine = Engine(tmp_path / "state")
    engine.budgets.create("shared", 10, 1000)
    now = [1000.0]
    monkeypatch.setattr("paper2bench.repro.storage.time.time", lambda: now[0])
    (run,) = queue(engine, 9, 1)
    engine.runs.claim(run, "crashed-worker", lease_seconds=10)
    now[0] = 1011.0
    assert main(["--state", str(engine.root), "worker", "--once"]) == 0
    assert engine.runs.get_run(run)["state"] == "outcome_unknown"

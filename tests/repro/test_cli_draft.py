"""A draft costs a model request, so everything it needs is checked before that."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from paper2bench.repro.cli import main
from paper2bench.repro.demo import CODE, PAPER, create_demo
from paper2bench.repro.engine import Engine

IMAGE = "sha256:" + "a" * 64


@pytest.fixture
def provider(monkeypatch):
    """A local stand-in for a model server that answers with one valid draft."""
    requests = []
    draft = {
        "title": "Nearest centroid",
        "evidence": [{"start": 0, "end": len(PAPER), "quote": PAPER}],
        "assumptions": [],
        "unresolved": [],
        "claim": {"metric": "accuracy", "target": 1.0},
        "implementation": CODE,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(
                {
                    "model": "stand-in",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": json.dumps(draft)},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        "paper2bench.repro._cli.DockerRunner.resolve_image", lambda self, reference: IMAGE
    )
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def draft_command(tmp_path, provider):
    url, requests = provider
    engine = Engine(tmp_path / "state")
    spec = engine.load_spec(create_demo(engine))
    manifest = {"source_sha256": spec.source_sha256, "original_sha256": spec.source_sha256}

    def command(out, manifest_sha256=None):
        return [
            "--state",
            str(engine.root),
            "draft",
            "--source",
            spec.source_sha256,
            "--source-manifest",
            manifest_sha256 or engine.artifacts.put_json(manifest),
            "--dataset",
            spec.dataset_sha256,
            "--profile",
            engine.register_profile({"name": "stand-in", "base_url": url, "location": "local"}),
            "--model",
            "stand-in",
            "--out",
            str(out),
        ]

    return engine, command, requests


def test_draft_is_written_and_can_be_frozen(tmp_path, draft_command, capsys):
    engine, command, requests = draft_command
    out = tmp_path / "draft.json"
    assert main(command(out)) == 0
    assert len(requests) == 1
    assert main(["--state", str(engine.root), "freeze", str(out)]) == 0


def test_draft_into_a_missing_folder_fails_before_the_model_is_asked(
    tmp_path, draft_command, capsys
):
    _, command, requests = draft_command
    assert main(command(tmp_path / "drafts" / "draft.json")) == 2
    assert "FileNotFoundError" in capsys.readouterr().err
    assert requests == []


def test_draft_with_a_wrong_source_manifest_fails_before_the_model_is_asked(
    tmp_path, draft_command, capsys
):
    engine, command, requests = draft_command
    out = tmp_path / "draft.json"
    other = engine.artifacts.put_json({"source_sha256": "b" * 64, "original_sha256": "b" * 64})
    for manifest in ("not-a-hash", "c" * 64, other):
        assert main(command(out, manifest)) == 2
        assert requests == []
        assert not out.exists()


def test_failed_draft_leaves_no_file_and_never_replaces_one(tmp_path, draft_command, monkeypatch):
    _, command, requests = draft_command
    out = tmp_path / "draft.json"

    def fail(*_, **__):
        raise ValueError("no draft")

    with monkeypatch.context() as patch:
        patch.setattr("paper2bench.repro._cli.draft_experiment", fail)
        assert main(command(out)) == 2
    assert not out.exists()
    out.write_text("my reviewed draft")
    assert main(command(out)) == 2
    assert out.read_text() == "my reviewed draft"
    assert requests == []

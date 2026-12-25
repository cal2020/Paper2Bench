"""Read-only MCP stdio server for one local Paper2Bench journal.

The official MCP Python SDK owns framing. This process only reads
``runs.sqlite3``. It does not create a journal, download a paper, or call a
model. There is no listener.

    PAPER2BENCH_JOURNAL=/path/to/journal python -m paper2bench.mcp_server
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .journal import JournalError, RunJournal

_SECRET = {"api_key", "apikey", "token", "secret", "password", "authorization", "auth"}


def open_journal() -> RunJournal:
    root = os.environ.get("PAPER2BENCH_JOURNAL")
    if not root:
        raise JournalError("Set PAPER2BENCH_JOURNAL to an existing journal directory.")
    path = Path(root)
    if not (path / "runs.sqlite3").is_file():
        raise JournalError("No journal at that path. This server does not create one.")
    return RunJournal(path, read_only=True)


def redact(value):
    if isinstance(value, dict):
        return {
            key: "[redacted]" if key.lower().replace("-", "_") in _SECRET else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def list_payload():
    return open_journal().summaries()


def get_payload(run_id: str):
    return redact(open_journal().get(run_id))


def events_payload(run_id: str):
    return redact(open_journal().events(run_id))


def children_payload(run_id: str):
    return redact(open_journal().children(run_id))


def _dump(payload) -> str:
    return json.dumps(payload, indent=2)


def serve() -> None:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    journal_tools = MCPServer("paper2bench")
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)

    def answer(fn, *args):
        try:
            return _dump(fn(*args))
        except JournalError as exc:
            raise ToolError(str(exc)) from exc

    @journal_tools.tool(annotations=read_only)
    def list_runs() -> str:
        """List runs in the journal. Specs are not included."""
        return answer(list_payload)

    @journal_tools.tool(annotations=read_only)
    def get_run(run_id: str) -> str:
        """One run, its attempts and budget. Key-like fields are redacted."""
        return answer(get_payload, run_id)

    @journal_tools.tool(annotations=read_only)
    def run_events(run_id: str) -> str:
        """Events recorded for one run."""
        return answer(events_payload, run_id)

    @journal_tools.tool(annotations=read_only)
    def child_runs(run_id: str) -> str:
        """Child runs whose spec names this parent."""
        return answer(children_payload, run_id)

    journal_tools.run(transport="stdio")


if __name__ == "__main__":
    serve()

"""Read-only MCP stdio server for a local Paper2Bench reproducibility state directory.

Writes (register, submit, execute, cancel) stay behind the existing CLI and HTTP API.
The official Python MCP SDK owns framing and protocol negotiation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .engine import Engine


def open_engine() -> Engine:
    state = os.environ.get("PAPER2BENCH_STATE")
    if not state:
        raise SystemExit("PAPER2BENCH_STATE environment variable is required")
    path = Path(state)
    if not path.is_dir():
        raise SystemExit(f"PAPER2BENCH_STATE is not a directory: {path}")
    return Engine(path)


def build_server(engine: Engine) -> MCPServer:
    server = MCPServer(
        name="paper2bench-repro",
        version="0.4.0a2",
        description="Read-only view of a local Paper2Bench reproducibility state directory",
    )

    @server.tool(description="List all runs in the local state directory, newest last.")
    def list_runs() -> str:
        runs = engine.runs.list_runs()
        return json.dumps(runs, indent=2, default=str)

    @server.tool(description="Get one run by id, including attempts.")
    def get_run(run_id: str) -> str:
        run = engine.runs.get_run(run_id)
        return json.dumps(run, indent=2, default=str)

    @server.tool(description="Get the full result record for a run (run, assessment, events, ledger).")
    def get_result(run_id: str) -> str:
        record = engine.result(run_id)
        return json.dumps(record, indent=2, default=str)

    @server.tool(description="Get the human-readable text report for a run.")
    def get_report(run_id: str) -> str:
        return engine.report(run_id)

    @server.tool(description="Get a budget by id.")
    def get_budget(budget_id: str) -> str:
        budget = engine.budgets.get(budget_id)
        return json.dumps(budget, indent=2, default=str)

    return server


def serve() -> None:
    engine = open_engine()
    server = build_server(engine)
    server.run(transport="stdio")


if __name__ == "__main__":
    serve()

"""Test the read-only MCP server with the official MCP client."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11), reason="repro core requires Python 3.11+")


def test_mcp_list_runs_empty(tmp_path: Path):
    """Official client connects over stdio and lists tools and runs."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    state = tmp_path / "state"
    state.mkdir()

    async def run():
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "paper2bench.repro.mcp"],
            env={**os.environ, "PAPER2BENCH_STATE": str(state)},
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {tool.name for tool in tools.tools}
                assert {"list_runs", "get_run", "get_result", "get_report", "get_budget"} <= names

                result = await session.call_tool("list_runs", {})
                assert not result.is_error
                text = result.content[0].text
                data = json.loads(text)
                assert data == []

    asyncio.run(run())

"""Test the Paper2Bench MCP server with the official MCP client."""

import asyncio
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.mark.asyncio
async def test_official_client_can_list_and_call_tools():
    server = Path(__file__).resolve().parent.parent / "paper2bench" / "mcp_server.py"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(server)],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            names = {t.name for t in tools_result.tools}
            assert "get_version" in names
            assert "list_examples" in names
            result = await session.call_tool("get_version", {})
            assert result.content
            text = result.content[0].text
            assert text  # non-empty version string

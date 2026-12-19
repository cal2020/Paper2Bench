"""The read-only journal MCP server, including one official SDK client call."""

from __future__ import annotations

import json
import sys

import pytest

from paper2bench.journal import JournalError, RunJournal
from paper2bench.mcp_server import children_payload, events_payload, get_payload, list_payload, redact


def test_reads_are_redacted_and_unknown_ids_fail(tmp_path, monkeypatch):
    journal = RunJournal(tmp_path)
    parent = journal.create({"kind": "scientific", "api_key": "sk-test"})
    child = journal.create({"kind": "execution"}, parent_run=parent)
    journal.event(parent, "note", {"token": "secret-value", "ok": True})
    monkeypatch.setenv("PAPER2BENCH_JOURNAL", str(tmp_path))

    listed = list_payload()
    assert [row["id"] for row in listed] == [parent, child]
    assert "sk-test" not in json.dumps(listed)
    detail = get_payload(parent)
    assert detail["spec"]["api_key"] == "[redacted]"
    assert detail["spec"]["kind"] == "scientific"
    assert events_payload(parent)[1]["payload"]["token"] == "[redacted]"
    assert children_payload(parent)[0]["id"] == child
    with pytest.raises(JournalError):
        get_payload("missing")
    monkeypatch.delenv("PAPER2BENCH_JOURNAL")
    with pytest.raises(JournalError):
        list_payload()


def test_redact_nested():
    assert redact({"auth": "x", "inner": [{"password": "y"}, "z"]}) == {
        "auth": "[redacted]", "inner": [{"password": "[redacted]"}, "z"],
    }


def test_official_sdk_client(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    journal = RunJournal(tmp_path)
    run_id = journal.create({"kind": "authoring", "api_key": "sk-test"})
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "paper2bench.mcp_server"],
        env={"PAPER2BENCH_JOURNAL": str(tmp_path)},
        cwd=str(tmp_path),
    )

    async def run():
        async with stdio_client(params) as (read, write):  # noqa: SIM117
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "list_runs", "get_run", "run_events", "child_runs",
                }
                listed = await session.call_tool("list_runs", {})
                assert listed.is_error is False
                body = json.loads(listed.content[0].text)
                assert body[0]["id"] == run_id
                fetched = await session.call_tool("get_run", {"run_id": run_id})
                assert json.loads(fetched.content[0].text)["spec"]["api_key"] == "[redacted]"
                missing = await session.call_tool("get_run", {"run_id": "missing"})
                assert missing.is_error is True

    anyio.run(run)

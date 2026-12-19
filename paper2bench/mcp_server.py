#!/usr/bin/env python3
"""Read-only MCP server for Paper2Bench.

Exposes local read operations over the official Python MCP SDK (stdio transport).
LLM calls, file writes, and pipeline stages stay behind the existing CLI.
"""

from __future__ import annotations

from pathlib import Path

from mcp.server import MCPServer

try:
    import paper2bench
    VERSION = getattr(paper2bench, "__version__", "0.4.0a2")
except ImportError:
    VERSION = "0.4.0a2"

mcp = MCPServer(
    name="paper2bench",
    version=VERSION,
    description="Read-only access to Paper2Bench local examples and metadata.",
)

# Prefer repo-root docs/examples when running from a checkout.
_REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = _REPO_ROOT / "docs" / "examples"


@mcp.tool()
def get_version() -> str:
    """Return the Paper2Bench package version."""
    return VERSION


@mcp.tool()
def list_examples() -> list[str]:
    """List the names of committed worked examples under docs/examples."""
    if not EXAMPLES_DIR.is_dir():
        return []
    return sorted(p.name for p in EXAMPLES_DIR.iterdir() if p.is_dir())


@mcp.tool()
def get_example_config(name: str) -> str:
    """Return the task_config.yaml content for a named example."""
    # Reject path traversal.
    if "/" in name or "\\" in name or name.startswith("."):
        return "Invalid example name"
    path = EXAMPLES_DIR / name / "task_config.yaml"
    if not path.is_file():
        return f"Example '{name}' not found or has no task_config.yaml"
    return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run()

"""Expose the same tools over the Model Context Protocol (stdio).

Run:  python -m src.tools.mcp_server
Then point any MCP client (Claude Desktop, MCP Inspector, ...) at that command.
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from src.agent import guards
from src.data import datasets
from src.memory import db
from src.tools import chart_tool, file_tool, pyspark_tool, sql_tool

mcp = FastMCP("agentic-data-analyst")


@mcp.tool()
def list_datasets() -> list[dict]:
    """List registered datasets with their locations and descriptions."""
    db.init_db()
    return [{"name": d["name"], "location": d["location"], "description": d["description"]} for d in datasets.list_datasets()]


@mcp.tool()
def describe_dataset(name: str, sample_rows: int = 5) -> dict:
    """Description, schema and sample rows for a dataset."""
    db.init_db()
    return file_tool.describe_dataset(name, sample_rows)


@mcp.tool()
def run_pyspark(code: str, dataset: str) -> dict:
    """Run read-only PySpark on a dataset. Use `df`, assign the answer to `result`."""
    db.init_db()
    verdict = guards.check_python(code)
    if verdict.needs_approval:  # the MCP server never performs writes
        return {"ok": False, "error": "Writes are not allowed over MCP: " + "; ".join(verdict.reasons)}
    return pyspark_tool.run(code, dataset)


@mcp.tool()
def run_sql(query: str) -> dict:
    """Run a read-only Athena SQL query."""
    return sql_tool.run(query, allow_write=False)


@mcp.tool()
def make_chart(rows: list[dict], chart_type: str = "bar", x: str = "", y: str = "", title: str = "") -> dict:
    """Build a Plotly chart (returned as figure JSON) from rows."""
    return chart_tool.make_chart(rows, {"type": chart_type, "x": x or None, "y": y or None, "title": title})


if __name__ == "__main__":
    mcp.run()

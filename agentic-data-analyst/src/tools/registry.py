"""Single place that maps tool names to functions. Used by the agent and the MCP server."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.tools import chart_tool, file_tool, pyspark_tool, sql_tool
from src.tools.base import error


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: str                      # human-readable argument summary for the prompt
    fn: Callable[..., dict]
    agent_visible: bool = True     # charts are built by the answer step, not chosen as a plan step


TOOLS: dict[str, ToolSpec] = {
    "describe_dataset": ToolSpec(
        "describe_dataset",
        "Read a dataset's description, column names/types and a few sample rows.",
        '{"name": "<dataset name>"}',
        lambda name, sample_rows=5, **_: file_tool.describe_dataset(name, sample_rows),
    ),
    "run_pyspark": ToolSpec(
        "run_pyspark",
        "Run PySpark code on the dataset. `df` is the chosen dataset; F, W, T are pyspark "
        "functions/Window/types; load('name') loads another dataset. Assign the final answer "
        "to `result` (a Spark DataFrame or scalar). Prefer aggregating down to a small result.",
        '{"code": "<python source>", "dataset": "<dataset name>"}',
        lambda code, dataset=None, **_: pyspark_tool.run(code, dataset),
    ),
    "run_sql": ToolSpec(
        "run_sql",
        "Run an Athena SQL query over tables in the Glue catalogue (read-only by default).",
        '{"query": "<SQL>"}',
        lambda query, allow_write=False, **_: sql_tool.run(query, allow_write),
    ),
    "make_chart": ToolSpec(
        "make_chart",
        "Build a chart from rows. Spec: type (bar|line|scatter|pie|histogram|box), x, y, title.",
        '{"rows": [...], "spec": {...}}',
        lambda rows, spec, engine="plotly", **_: chart_tool.make_chart(rows, spec, engine),
        agent_visible=False,
    ),
}


def run_tool(name: str | None, args: dict) -> dict:
    spec = TOOLS.get(name or "")
    if spec is None:
        return error(f"Unknown tool '{name}'. Available: {[t for t, s in TOOLS.items() if s.agent_visible]}")
    try:
        return spec.fn(**(args or {}))
    except TypeError as exc:  # wrong or missing arguments
        return error(f"Bad arguments for {name}: {exc}. Expected {spec.args}")
    except Exception as exc:
        return error(f"{type(exc).__name__}: {str(exc)[:500]}")


def describe_tools() -> str:
    return "\n".join(
        f"- {s.name}: {s.description}\n  args: {s.args}" for s in TOOLS.values() if s.agent_visible
    )

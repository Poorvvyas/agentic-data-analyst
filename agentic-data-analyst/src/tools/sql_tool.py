"""Run SQL through Amazon Athena. Read-only unless a human has approved a write."""
from __future__ import annotations

from src.agent import guards
from src.data import aws
from src.tools.base import error, frame_to_result


def run(query: str, allow_write: bool = False) -> dict:
    verdict = guards.check_sql(query)
    if not verdict.allowed:
        return error("Query rejected by the safety filter: " + "; ".join(verdict.reasons))
    if verdict.needs_approval and not allow_write:
        return error("Query changes data and needs human approval: " + "; ".join(verdict.reasons))
    try:
        return frame_to_result(aws.run_athena(query))
    except Exception as exc:
        return error(f"{type(exc).__name__}: {str(exc)[:800]}")

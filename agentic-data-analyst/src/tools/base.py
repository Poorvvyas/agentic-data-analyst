"""Shared helpers for tools. Every tool returns a JSON-safe dict with an `ok` flag."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.config import settings


def error(message: str) -> dict:
    return {"ok": False, "error": message}


def frame_to_result(df: pd.DataFrame, max_rows: int | None = None) -> dict:
    max_rows = max_rows or settings.max_rows
    truncated = len(df) > max_rows
    df = df.head(max_rows)
    rows = json.loads(df.to_json(orient="records", date_format="iso"))
    return {
        "ok": True,
        "columns": [str(c) for c in df.columns],
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


def value_to_result(value: Any) -> dict:
    """Turn whatever generated code left in `result` into a tool result."""
    if value is None:
        return error("Code did not set the variable `result`.")
    if hasattr(value, "toPandas"):  # Spark DataFrame
        return frame_to_result(value.limit(settings.max_rows + 1).toPandas())
    if isinstance(value, pd.DataFrame):
        return frame_to_result(value)
    if isinstance(value, pd.Series):
        return frame_to_result(value.reset_index())
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
        return frame_to_result(pd.DataFrame(list(value)))
    if isinstance(value, dict):
        return frame_to_result(pd.DataFrame([value]))
    if isinstance(value, (int, float, str, bool)):
        return {"ok": True, "scalar": value}
    try:
        return {"ok": True, "scalar": float(value)}
    except (TypeError, ValueError):
        return {"ok": True, "scalar": str(value)}

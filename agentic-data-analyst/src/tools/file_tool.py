"""Read a dataset's description, schema and a few sample rows."""
from __future__ import annotations

from src.data import datasets
from src.tools.base import error


def describe_dataset(name: str, sample_rows: int = 5) -> dict:
    ds = datasets.get_dataset(name)
    if ds is None:
        known = [d["name"] for d in datasets.list_datasets()]
        return error(f"Unknown dataset '{name}'. Known datasets: {known}")
    try:
        sample = datasets.read_sample(ds["location"], sample_rows)
    except Exception as exc:
        sample = []
        note = f"sample unavailable: {type(exc).__name__}: {str(exc)[:200]}"
    else:
        note = ""
    return {
        "ok": True,
        "schema": ds["columns"],
        "name": ds["name"],
        "location": ds["location"],
        "description": ds["description"],
        "rows": sample,
        "note": note,
    }

"""Dataset registry: one record in the application DB plus searchable text in Chroma."""
from __future__ import annotations

import json

import pandas as pd

from src.memory import db, vector


def _read(location: str, nrows: int | None = None) -> pd.DataFrame:
    """Read a CSV or Parquet file from a local path or S3 (via s3fs)."""
    loc = location.lower()
    if loc.endswith(".parquet") or loc.rstrip("/").endswith(".parquet"):
        df = pd.read_parquet(location)
        return df.head(nrows) if nrows else df
    return pd.read_csv(location, nrows=nrows)


def read_sample(location: str, n: int = 5) -> list[dict]:
    df = _read(location, nrows=max(n, 1) * 20).head(n)
    return json.loads(df.to_json(orient="records", date_format="iso"))


def infer_schema(location: str, nrows: int = 1000) -> list[dict]:
    df = _read(location, nrows=nrows)
    return [{"name": str(c), "dtype": str(t)} for c, t in df.dtypes.items()]


def register_dataset(name: str, location: str, description: str = "", columns: list[dict] | None = None) -> dict:
    db.init_db()
    columns = columns or infer_schema(location)
    record = db.upsert_dataset(name, location, description, columns)
    vector.add_dataset_doc(name, description, columns)
    return record


def get_dataset(name: str) -> dict | None:
    return db.get_dataset(name)


def list_datasets() -> list[dict]:
    return db.list_datasets()


def search(query: str, k: int = 5) -> list[dict]:
    return vector.search(query, k=k)

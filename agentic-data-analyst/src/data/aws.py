"""Thin AWS helpers: S3 listing, Glue catalogue lookup, Athena queries."""
from __future__ import annotations

import time
from functools import lru_cache
from urllib.parse import urlparse

import boto3
import pandas as pd

from src.config import settings


@lru_cache(maxsize=None)
def _client(service: str):
    return boto3.client(service, region_name=settings.aws_region)


def split_s3(uri: str) -> tuple[str, str]:
    p = urlparse(uri)
    return p.netloc, p.path.lstrip("/")


# ---- S3 --------------------------------------------------------------------
def s3_list(prefix: str = "", bucket: str | None = None, limit: int = 200) -> list[dict]:
    bucket = bucket or settings.s3_bucket
    paginator = _client("s3").get_paginator("list_objects_v2")
    out = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            out.append({"key": obj["Key"], "size": obj["Size"], "modified": obj["LastModified"].isoformat()})
            if len(out) >= limit:
                return out
    return out


def s3_read_head(uri: str, nbytes: int = 65536) -> bytes:
    bucket, key = split_s3(uri)
    resp = _client("s3").get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{nbytes - 1}")
    return resp["Body"].read()


# ---- Glue ------------------------------------------------------------------
def glue_list_tables(database: str | None = None) -> list[str]:
    database = database or settings.athena_database
    paginator = _client("glue").get_paginator("get_tables")
    return [t["Name"] for page in paginator.paginate(DatabaseName=database) for t in page["TableList"]]


def glue_table(table: str, database: str | None = None) -> dict:
    database = database or settings.athena_database
    t = _client("glue").get_table(DatabaseName=database, Name=table)["Table"]
    sd = t.get("StorageDescriptor", {})
    return {
        "name": t["Name"],
        "location": sd.get("Location", ""),
        "columns": [{"name": c["Name"], "dtype": c["Type"]} for c in sd.get("Columns", [])],
    }


# ---- Athena ----------------------------------------------------------------
def run_athena(sql: str, database: str | None = None, timeout: int | None = None, max_rows: int | None = None) -> pd.DataFrame:
    if not settings.athena_output:
        raise RuntimeError("ATHENA_OUTPUT_LOCATION is not set; Athena is not configured.")
    athena = _client("athena")
    qid = athena.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={"Database": database or settings.athena_database},
        WorkGroup=settings.athena_workgroup,
        ResultConfiguration={"OutputLocation": settings.athena_output},
    )["QueryExecutionId"]

    deadline = time.time() + (timeout or settings.code_timeout)
    delay = 0.5
    while True:
        state = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if state["State"] == "SUCCEEDED":
            break
        if state["State"] in {"FAILED", "CANCELLED"}:
            raise RuntimeError(f"Athena query {state['State'].lower()}: {state.get('StateChangeReason', '')}")
        if time.time() > deadline:
            athena.stop_query_execution(QueryExecutionId=qid)
            raise TimeoutError("Athena query timed out and was cancelled.")
        time.sleep(delay)
        delay = min(delay * 1.5, 5)

    limit = max_rows or settings.max_rows
    rows, header = [], None
    for page in athena.get_paginator("get_query_results").paginate(QueryExecutionId=qid):
        for r in page["ResultSet"]["Rows"]:
            vals = [d.get("VarCharValue") for d in r["Data"]]
            if header is None:
                header = vals
            else:
                rows.append(vals)
        if len(rows) > limit:
            break
    df = pd.DataFrame(rows[: limit + 1], columns=header or [])
    for c in df.columns:  # Athena returns strings; convert numeric columns
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df

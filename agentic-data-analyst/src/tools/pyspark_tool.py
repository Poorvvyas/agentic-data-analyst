"""Run model-generated PySpark in a restricted namespace with a timeout.

Contract for generated code: use `df` (the chosen dataset, already loaded) or
`load("name")`, and assign the final answer to `result` (a DataFrame or scalar).
"""
from __future__ import annotations

import builtins
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from src.agent import guards
from src.config import settings
from src.data import datasets
from src.tools.base import error, value_to_result

_spark = None
_spark_lock = threading.Lock()

_ALLOWED_IMPORTS = (
    "pyspark", "math", "datetime", "statistics", "decimal", "collections",
    "functools", "itertools", "re", "json", "pandas", "numpy",
)
_SAFE_BUILTINS = [
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "len", "list",
    "map", "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple",
    "zip", "print", "isinstance", "True", "False", "None", "Exception", "ValueError",
]


def get_spark():
    """Local SparkSession. S3 paths work when hadoop-aws is available (see README)."""
    global _spark
    with _spark_lock:
        if _spark is None:
            from pyspark.sql import SparkSession

            builder = (
                SparkSession.builder.appName("agentic-data-analyst")
                .master("local[*]")
                .config("spark.ui.enabled", "false")
                .config("spark.sql.shuffle.partitions", "8")
                .config("spark.sql.session.timeZone", "UTC")
            )
            if settings.s3_bucket:
                builder = (
                    builder.config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.4")
                    .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                            "com.amazonaws.auth.DefaultAWSCredentialsProviderChain")
                )
            _spark = builder.getOrCreate()
            _spark.sparkContext.setLogLevel("ERROR")
        return _spark


def _spark_path(location: str) -> str:
    return location.replace("s3://", "s3a://", 1) if location.startswith("s3://") else location


def load_dataset_df(name: str):
    ds = datasets.get_dataset(name)
    if ds is None:
        raise ValueError(f"Unknown dataset '{name}'. Registered: {[d['name'] for d in datasets.list_datasets()]}")
    path = _spark_path(ds["location"])
    reader = get_spark().read
    if path.lower().endswith(".parquet"):
        return reader.parquet(path)
    return reader.option("header", True).option("inferSchema", True).csv(path)


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if not name.split(".")[0] in _ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _namespace(dataset: str | None) -> dict:
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    safe = {n: getattr(builtins, n) for n in _SAFE_BUILTINS if hasattr(builtins, n)}
    safe["__import__"] = _restricted_import
    return {
        "__builtins__": safe,
        "spark": get_spark(),
        "F": F,
        "W": Window,
        "T": T,
        "load": load_dataset_df,
        "df": load_dataset_df(dataset) if dataset else None,
        "result": None,
    }


def run(code: str, dataset: str | None = None) -> dict:
    verdict = guards.check_python(code)
    if not verdict.allowed:
        return error("Code rejected by the safety filter: " + "; ".join(verdict.reasons))

    def _exec():
        ns = _namespace(dataset)
        exec(compile(code, "<generated>", "exec"), ns)  # noqa: S102 - restricted namespace
        return value_to_result(ns.get("result"))

    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(_exec)
    try:
        return future.result(timeout=settings.code_timeout)
    except FutureTimeout:
        try:
            get_spark().sparkContext.cancelAllJobs()
        except Exception:  # pragma: no cover
            pass
        return error(f"Timed out after {settings.code_timeout}s. Use less data or a simpler plan.")
    except Exception as exc:  # generated code errors go back to the agent for a retry
        return error(f"{type(exc).__name__}: {str(exc)[:800]}")
    finally:
        pool.shutdown(wait=False)

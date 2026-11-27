"""Register the sample datasets (SQLite + Chroma) so the agent can find them.

Usage:  python scripts/seed_datasets.py [--parquet] [--s3-prefix s3://bucket/path/]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.datasets import register_dataset  # noqa: E402

SAMPLES = {
    "sales": "Monthly sales orders for 2024-2025 by region (North, South, East, West) and product (A-E). "
             "order_month is the first day of the month; revenue is in rupees.",
    "air_quality": "Daily air-quality readings for 2025 in Delhi, Mumbai, Pune and Chennai. "
                   "pm25 and no2 are in micrograms per cubic metre.",
    "transport": "Bus trips across routes R1-R5 with passenger counts and delay in minutes.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", action="store_true", help="register the .parquet files instead of CSV")
    ap.add_argument("--s3-prefix", help="register files from S3 instead of data/sample/ (upload them first)")
    args = ap.parse_args()
    ext = "parquet" if args.parquet else "csv"
    for name, desc in SAMPLES.items():
        location = f"{args.s3_prefix.rstrip('/')}/{name}.{ext}" if args.s3_prefix else str(ROOT / "data" / "sample" / f"{name}.{ext}")
        rec = register_dataset(name, location, desc)
        print(f"registered {rec['name']:12s} {location}  ({len(rec['columns'])} columns)")


if __name__ == "__main__":
    main()

"""Register all datasets (SQLite + Chroma) so the agent can find them.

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
             "order_month is the first day of the month; revenue is in rupees, units is quantity sold.",
    "air_quality": "Daily air-quality readings for 2025 in Delhi, Mumbai, Pune and Chennai. "
                   "pm25 and no2 are in micrograms per cubic metre.",
    "transport": "Bus trips across routes R1-R5 with passenger counts and delay in minutes.",
    "ecommerce_churn": "1,500 e-commerce user profiles with subscription_tier (Basic, Standard, Premium), "
                       "tenure_months, monthly_spend_usd, total_orders, support_tickets, and binary churned flag (0 or 1).",
    "fintech_fraud": "2,000 credit card transactions with transaction_id, category (Grocery, Electronics, Travel, Dining, Gaming, Jewelry), "
                     "card_type (Visa, Mastercard, Amex, Discover), amount_usd, is_international (0 or 1), and is_fraud flag (0 or 1).",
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
        print(f"registered {rec['name']:16s} {location}  ({len(rec['columns'])} columns)")


if __name__ == "__main__":
    main()

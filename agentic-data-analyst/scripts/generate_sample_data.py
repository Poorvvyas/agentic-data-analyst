"""Create small synthetic sales, air-quality and transport datasets under data/sample/.

The data is built so each evaluation question has a known answer
(see tests/eval_questions.json). Seeded, so output is reproducible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"
rng = np.random.default_rng(42)


def sales() -> pd.DataFrame:
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    regions = {"North": 1.0, "South": 0.9, "East": 0.8, "West": 1.1}
    products = {"A": 1.0, "B": 0.8, "C": 1.5, "D": 0.7, "E": 0.9}  # C sells the most
    rows = []
    for m in months:
        for region, rf in regions.items():
            for product, pf in products.items():
                revenue = 10_000 * rf * pf * rng.uniform(0.95, 1.05)
                if m == pd.Timestamp("2025-03-01"):
                    revenue *= 2.5                       # unusual month: March 2025
                if region == "West" and m >= pd.Timestamp("2025-10-01"):
                    revenue *= 0.45                      # West drops sharply in Q4 2025
                units = max(1, int(revenue / 50))
                rows.append({"order_month": m.strftime("%Y-%m-%d"), "region": region, "product": product,
                             "units": units, "revenue": round(revenue, 2)})
    return pd.DataFrame(rows)                            # 24 * 4 * 5 = 480 rows


def air_quality() -> pd.DataFrame:
    days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    base = {"Delhi": 150, "Mumbai": 70, "Pune": 45, "Chennai": 40}
    rows = []
    for d in days:
        winter = 1.6 if d.month in (11, 12, 1) else 1.0
        for city, b in base.items():
            rows.append({"date": d.strftime("%Y-%m-%d"), "city": city,
                         "pm25": round(b * winter * rng.uniform(0.9, 1.1), 1),
                         "no2": round(rng.uniform(10, 60), 1)})
    return pd.DataFrame(rows)                            # 365 * 4 = 1460 rows


def transport() -> pd.DataFrame:
    routes = {"R1": (120, 4), "R2": (100, 5), "R3": (180, 6), "R4": (90, 3), "R5": (110, 14)}
    rows = []
    for route, (pax, delay) in routes.items():
        for trip in range(200):
            rows.append({"trip_id": f"{route}-{trip:03d}", "route": route,
                         "trip_date": (pd.Timestamp("2025-01-01") + pd.Timedelta(days=trip)).strftime("%Y-%m-%d"),
                         "passengers": int(pax * rng.uniform(0.9, 1.1)),
                         "delay_min": round(delay * rng.uniform(0.8, 1.2), 1)})
    return pd.DataFrame(rows)                            # 5 * 200 = 1000 rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in {"sales": sales(), "air_quality": air_quality(), "transport": transport()}.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"wrote {name}: {len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()

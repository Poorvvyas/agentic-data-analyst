"""Create realistic synthetic datasets under data/sample/:
- sales: regional sales performance
- air_quality: air quality readings across major cities
- transport: public transit routes and delays
- ecommerce_churn: customer demographics, spend, churn status, subscription tier
- fintech_fraud: transactions, merchant category, fraud flag, amounts, card types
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
    return pd.DataFrame(rows)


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
    return pd.DataFrame(rows)


def transport() -> pd.DataFrame:
    routes = {"R1": (120, 4), "R2": (100, 5), "R3": (180, 6), "R4": (90, 3), "R5": (110, 14)}
    rows = []
    for route, (pax, delay) in routes.items():
        for trip in range(200):
            rows.append({"trip_id": f"{route}-{trip:03d}", "route": route,
                         "trip_date": (pd.Timestamp("2025-01-01") + pd.Timedelta(days=trip)).strftime("%Y-%m-%d"),
                         "passengers": int(pax * rng.uniform(0.9, 1.1)),
                         "delay_min": round(delay * rng.uniform(0.8, 1.2), 1)})
    return pd.DataFrame(rows)


def ecommerce_churn() -> pd.DataFrame:
    """1,500 customer records: tenure, subscription tier, support tickets, monthly spend, churn."""
    n = 1500
    tiers = ["Basic", "Standard", "Premium"]
    devices = ["Mobile", "Desktop", "Tablet"]
    tenures = rng.integers(1, 48, size=n)
    tier_choices = rng.choice(tiers, size=n, p=[0.45, 0.35, 0.20])
    spend_base = {"Basic": 29.99, "Standard": 79.99, "Premium": 149.99}
    
    rows = []
    for i in range(n):
        cust_id = f"CUST-{1000 + i}"
        tier = tier_choices[i]
        tenure = int(tenures[i])
        device = rng.choice(devices)
        monthly_spend = round(spend_base[tier] * rng.uniform(0.85, 1.40), 2)
        total_orders = int(tenure * rng.uniform(1.2, 4.0))
        support_calls = int(rng.poisson(2.0))
        # Churn risk increases with high support calls and low tenure
        churn_prob = 0.08 + (0.12 if support_calls > 3 else 0.0) + (0.15 if tenure < 6 else 0.0)
        is_churned = int(rng.uniform(0, 1) < churn_prob)
        
        rows.append({
            "customer_id": cust_id,
            "subscription_tier": tier,
            "tenure_months": tenure,
            "device": device,
            "monthly_spend_usd": monthly_spend,
            "total_orders": total_orders,
            "support_tickets": support_calls,
            "churned": is_churned,
        })
    return pd.DataFrame(rows)


def fintech_fraud() -> pd.DataFrame:
    """2,000 financial transactions with amount, category, card type, and fraud detection flags."""
    n = 2000
    categories = ["Grocery", "Electronics", "Travel", "Dining", "Gaming", "Jewelry"]
    card_types = ["Visa", "Mastercard", "Amex", "Discover"]
    rows = []
    for i in range(n):
        tx_id = f"TX-{50000 + i}"
        cat = rng.choice(categories, p=[0.30, 0.20, 0.15, 0.20, 0.10, 0.05])
        card = rng.choice(card_types)
        is_international = int(rng.uniform(0, 1) < 0.12)
        
        # Base amounts by category
        if cat in ["Electronics", "Jewelry", "Travel"]:
            amount = round(float(rng.exponential(250) + 50), 2)
        else:
            amount = round(float(rng.exponential(45) + 10), 2)
            
        # Higher fraud rate on high amounts and international transactions
        fraud_prob = 0.02
        if is_international:
            fraud_prob += 0.08
        if amount > 500:
            fraud_prob += 0.15
        is_fraud = int(rng.uniform(0, 1) < fraud_prob)
        
        rows.append({
            "transaction_id": tx_id,
            "category": cat,
            "card_type": card,
            "amount_usd": amount,
            "is_international": is_international,
            "is_fraud": is_fraud,
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    datasets_dict = {
        "sales": sales(),
        "air_quality": air_quality(),
        "transport": transport(),
        "ecommerce_churn": ecommerce_churn(),
        "fintech_fraud": fintech_fraud(),
    }
    for name, df in datasets_dict.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"wrote {name}: {len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()

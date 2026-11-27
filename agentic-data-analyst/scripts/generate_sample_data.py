"""Generate modern, high-value, realistic 2025-2026 datasets for big data analytics:

1. sales: Global multi-channel sales (Q1 2025 - Q4 2026) across North America, Europe, APAC, LATAM with modern product categories (AI Devices, Cloud Subscriptions, Smart Hardware, Enterprise Software).
2. air_quality: Real-time air quality index (AQI), PM2.5, PM10, NO2, and CO2 readings across 8 global metropolises throughout 2025-2026.
3. transport: Smart multimodal transit analytics (Metro, High-Speed Rail, EV Bus, Micro-mobility) with passenger flow, live delays, and electrification status.
4. ai_gpu_clusters: Cloud AI GPU cluster usage (H100, B200, H200, A100), job durations, power/MWh, OOM failure rates.
5. crypto_defi_markets: Multi-chain crypto trading volume, gas fees, liquidity pools, staking yields (ETH, SOL, BTC).
6. ev_fleet_telemetry: Electric vehicle battery health, charging speed, degradation %, ambient temp, range efficiency.
7. global_cyber_threats: Enterprise cybersecurity attack logs, attack vectors (DDoS, Ransomware, Phishing), dwell time, severity.
8. saas_cloud_costs: AWS/GCP/Azure multi-cloud billing per engineering team, idle compute waste %, reserved vs spot instances.
9. streaming_content_engagement: OTT streaming video engagement, viewer retention %, binge score, genre, bitrates.
10. healthcare_telemedicine: Telehealth patient consultations, diagnosis categories, wait times, satisfaction ratings.
11. supply_chain_disruptions: Global maritime & air freight routes, port congestion delays, carbon emissions, freight rates.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"
rng = np.random.default_rng(2026)


# -------------------------------------------------------------
# 1. SALES (Updated: 2025 - 2026 Modern Product Lines & Global Regions)
# -------------------------------------------------------------
def sales() -> pd.DataFrame:
    """Monthly enterprise & consumer sales orders across 2025-2026."""
    months = pd.date_range("2025-01-01", "2026-12-01", freq="MS")
    regions = {"North America": 1.35, "Europe": 1.15, "Asia-Pacific": 1.45, "Latin America": 0.85, "Middle East": 1.05}
    products = {
        "AI Copilot Subscription": 2.2,
        "Smart Edge Gateway": 1.4,
        "Enterprise Cloud Suite": 1.8,
        "NextGen Wearables": 1.1,
        "Developer SDK License": 0.9,
    }
    rows = []
    for m in months:
        for region, rf in regions.items():
            for product, pf in products.items():
                base_revenue = 45_000 * rf * pf * rng.uniform(0.92, 1.08)
                # Strong Q4 holiday surge and AI Copilot exponential growth in 2026
                if m.month in (11, 12):
                    base_revenue *= 1.45
                if product == "AI Copilot Subscription" and m.year == 2026:
                    base_revenue *= 1.65
                units = max(5, int(base_revenue / (120 if "Subscription" in product else 450)))
                discount_pct = round(float(rng.uniform(0.0, 15.0)), 1)
                net_revenue = round(base_revenue * (1 - discount_pct / 100.0), 2)
                
                rows.append({
                    "order_month": m.strftime("%Y-%m-%d"),
                    "region": region,
                    "product_line": product,
                    "units_sold": units,
                    "gross_revenue_usd": round(base_revenue, 2),
                    "discount_applied_pct": discount_pct,
                    "net_revenue_usd": net_revenue,
                })
    return pd.DataFrame(rows)


# -------------------------------------------------------------
# 2. AIR QUALITY (Updated: 2025 - 2026 Across Major Global Metros)
# -------------------------------------------------------------
def air_quality() -> pd.DataFrame:
    """Daily air-quality & atmospheric telemetry for 2025-2026."""
    days = pd.date_range("2025-01-01", "2026-12-31", freq="D")
    cities = {
        "Delhi": (160, 240),
        "Beijing": (95, 140),
        "London": (35, 55),
        "New York": (40, 60),
        "Tokyo": (30, 48),
        "Mumbai": (90, 130),
        "Sao Paulo": (50, 75),
    }
    rows = []
    for d in days:
        winter_multiplier = 1.55 if d.month in (11, 12, 1) else 1.0
        for city, (base_pm25, base_aqi) in cities.items():
            noise = rng.uniform(0.85, 1.15)
            pm25 = round(base_pm25 * winter_multiplier * noise, 1)
            pm10 = round(pm25 * rng.uniform(1.4, 2.1), 1)
            aqi = int(base_aqi * winter_multiplier * noise)
            no2 = round(rng.uniform(15.0, 75.0), 1)
            co2_ppm = int(rng.uniform(415, 470))
            
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "city": city,
                "pm25_ug_m3": pm25,
                "pm10_ug_m3": pm10,
                "aqi_index": aqi,
                "no2_level": no2,
                "co2_ppm": co2_ppm,
                "health_category": "Good" if aqi <= 50 else ("Moderate" if aqi <= 100 else ("Unhealthy" if aqi <= 200 else "Hazardous")),
            })
    return pd.DataFrame(rows)


# -------------------------------------------------------------
# 3. TRANSPORT (Updated: 2025 - 2026 Multimodal Transit Network)
# -------------------------------------------------------------
def transport() -> pd.DataFrame:
    """Smart transit routes across Metro, High-Speed Rail, EV Bus, and Tramways."""
    routes = {
        "METRO-M1": ("Express Metro", 420, 2.5, "100% Electric"),
        "METRO-M2": ("Downtown Loop", 310, 3.8, "100% Electric"),
        "HSR-NORTH": ("High-Speed Bullet Rail", 850, 4.2, "Electric Grid"),
        "EVBUS-E10": ("Autonomous Electric Bus", 95, 8.5, "Battery EV"),
        "EVBUS-E25": ("Crosstown Rapid Bus", 140, 11.2, "Hydrogen Hybrid"),
        "TRAM-T3": ("Urban Light Rail", 180, 5.1, "100% Electric"),
    }
    rows = []
    days = pd.date_range("2025-01-01", "2026-06-30", freq="D")
    for d in days:
        for route_id, (route_type, avg_pax, base_delay, power_type) in routes.items():
            pax = int(avg_pax * rng.uniform(0.88, 1.25))
            delay = max(0.0, round(float(rng.normal(base_delay, 2.5)), 1))
            on_time = int(delay <= 5.0)
            
            rows.append({
                "trip_date": d.strftime("%Y-%m-%d"),
                "route_code": route_id,
                "transit_mode": route_type,
                "passengers_carried": pax,
                "delay_minutes": delay,
                "is_on_time": on_time,
                "propulsion_type": power_type,
                "satisfaction_rating": round(float(rng.uniform(3.8, 4.9) - (0.05 * delay)), 2),
            })
    return pd.DataFrame(rows)


# -------------------------------------------------------------
# 4. MODERN ENTERPRISE TECH DATASETS
# -------------------------------------------------------------
def ai_gpu_clusters() -> pd.DataFrame:
    n = 2500
    clusters = ["us-east-cluster-01", "us-west-cluster-04", "eu-central-02", "ap-southeast-01"]
    gpu_models = ["Nvidia-B200", "Nvidia-H100-SXM", "Nvidia-H200", "Nvidia-A100-80G"]
    frameworks = ["PyTorch 2.5", "JAX", "DeepSpeed", "vLLM"]
    workload_types = ["LLM Pretraining", "RLHF Alignment", "Fine-Tuning", "Batch Inference"]
    rows = []
    for i in range(n):
        gpu = rng.choice(gpu_models, p=[0.25, 0.40, 0.20, 0.15])
        power_base = {"Nvidia-B200": 1000, "Nvidia-H100-SXM": 700, "Nvidia-H200": 700, "Nvidia-A100-80G": 400}[gpu]
        nodes = int(rng.choice([8, 16, 32, 64, 128, 256], p=[0.25, 0.25, 0.20, 0.15, 0.10, 0.05]))
        gpu_count = nodes * 8
        duration_hrs = round(float(rng.exponential(14.0) + 0.5), 2)
        power_consumed_kwh = round((gpu_count * power_base * duration_hrs) / 1000.0, 2)
        avg_gpu_util = round(float(rng.uniform(72.0, 98.5)), 1)
        oom_crashes = int(rng.poisson(0.3 if avg_gpu_util < 92 else 1.2))
        cost_usd = round(gpu_count * duration_hrs * (3.85 if "B200" in gpu else 2.65), 2)
        rows.append({
            "job_id": f"JOB-AI-{10000 + i}",
            "cluster_id": rng.choice(clusters),
            "gpu_model": gpu,
            "gpu_count": gpu_count,
            "workload_type": rng.choice(workload_types),
            "framework": rng.choice(frameworks),
            "duration_hours": duration_hrs,
            "gpu_utilization_pct": avg_gpu_util,
            "power_consumed_kwh": power_consumed_kwh,
            "oom_crash_count": oom_crashes,
            "compute_cost_usd": cost_usd,
        })
    return pd.DataFrame(rows)


def crypto_defi_markets() -> pd.DataFrame:
    n = 2000
    blockchains = ["Ethereum", "Solana", "Base", "Arbitrum"]
    protocols = ["Uniswap v4", "Raydium", "Aerodrome", "Aave v3", "Curve"]
    tokens = ["SOL", "ETH", "BTC", "USDC", "SUI", "LINK"]
    rows = []
    for i in range(n):
        chain = rng.choice(blockchains, p=[0.30, 0.40, 0.18, 0.12])
        gas = round(float(rng.uniform(0.001, 0.03) if chain in ["Solana", "Base"] else rng.uniform(2.5, 35.0)), 4)
        vol = round(float(rng.exponential(450_000) + 10_000), 2)
        tvl = round(vol * float(rng.uniform(2.0, 15.0)), 2)
        apy = round(float(rng.uniform(3.5, 34.0)), 2)
        rows.append({
            "pool_id": f"POOL-{i:04d}",
            "blockchain": chain,
            "protocol": rng.choice(protocols),
            "pair": f"{rng.choice(tokens)}-USDC",
            "daily_volume_usd": vol,
            "tvl_usd": tvl,
            "annual_percentage_yield": apy,
            "avg_gas_fee_usd": gas,
            "unique_swappers_24h": int(vol / rng.uniform(400, 1500)),
        })
    return pd.DataFrame(rows)


def ev_fleet_telemetry() -> pd.DataFrame:
    n = 3000
    models = ["Tesla Model Y", "Porsche Taycan", "BYD Seal", "Hyundai Ioniq 6", "Rivian R1T"]
    regions = ["California", "Nordics", "Germany", "Texas", "Japan"]
    rows = []
    for i in range(n):
        model = rng.choice(models)
        region = rng.choice(regions)
        ambient_temp_c = round(float(rng.uniform(-10.0, 42.0) if region in ["Nordics", "Texas"] else rng.uniform(10.0, 28.0)), 1)
        battery_health_pct = round(float(100.0 - rng.uniform(0.5, 12.0)), 1)
        odometer_km = int(rng.uniform(5000, 120_000))
        efficiency_wh_km = round(float(rng.uniform(140.0, 230.0) + (25.0 if ambient_temp_c < 0 else 0)), 1)
        avg_charge_speed_kw = round(float(rng.uniform(65.0, 240.0)), 1)
        rows.append({
            "vehicle_vin": f"VIN-{2025000 + i}",
            "model": model,
            "region": region,
            "odometer_km": odometer_km,
            "state_of_health_pct": battery_health_pct,
            "ambient_temp_c": ambient_temp_c,
            "efficiency_wh_km": efficiency_wh_km,
            "avg_charging_kw": avg_charge_speed_kw,
            "regenerative_braking_kwh": round(odometer_km * 0.045 * rng.uniform(0.8, 1.2), 1),
        })
    return pd.DataFrame(rows)


def global_cyber_threats() -> pd.DataFrame:
    n = 2200
    vectors = ["Ransomware Attempt", "API Credential Abuse", "DDoS Flood", "Phishing Zero-Day", "SQL Injection", "Supply Chain Malicious Dep"]
    severities = ["Low", "Medium", "High", "Critical"]
    industries = ["Fintech", "Healthcare", "Defense", "E-Commerce", "SaaS"]
    rows = []
    for i in range(n):
        sev = rng.choice(severities, p=[0.20, 0.40, 0.25, 0.15])
        dwell = int(rng.exponential(48 if sev in ["High", "Critical"] else 6) + 1)
        blocked_auto = int(rng.uniform(0, 1) < (0.92 if sev in ["Low", "Medium"] else 0.65))
        rows.append({
            "incident_id": f"SEC-{30000 + i}",
            "threat_vector": rng.choice(vectors),
            "target_industry": rng.choice(industries),
            "severity": sev,
            "dwell_time_hours": dwell,
            "records_targeted": int(rng.exponential(25_000) if sev == "Critical" else rng.uniform(10, 500)),
            "automated_containment": blocked_auto,
            "firewall_region": rng.choice(["US-East", "EU-West", "APAC-South", "LATAM"]),
        })
    return pd.DataFrame(rows)


def saas_cloud_costs() -> pd.DataFrame:
    n = 1800
    clouds = ["AWS", "GCP", "Azure"]
    services = ["Kubernetes Cluster", "Object Storage (S3/GCS)", "Vector DB (Pinecone/Milvus)", "Kafka Streaming", "Serverless Functions"]
    teams = ["Platform Core", "Data Platform", "Search & Recs", "AI Labs", "Checkout API"]
    rows = []
    for i in range(n):
        cloud = rng.choice(clouds)
        monthly_cost = round(float(rng.exponential(6500) + 400), 2)
        idle_waste_pct = round(float(rng.uniform(4.0, 38.0)), 1)
        is_spot_instance = int(rng.uniform(0, 1) < 0.35)
        rows.append({
            "billing_record_id": f"FINOPS-{i:05d}",
            "cloud_provider": cloud,
            "service_name": rng.choice(services),
            "engineering_team": rng.choice(teams),
            "monthly_cost_usd": monthly_cost,
            "idle_waste_percentage": idle_waste_pct,
            "is_spot_discount": is_spot_instance,
            "carbon_emission_kg": round(monthly_cost * 0.082 * rng.uniform(0.9, 1.1), 1),
        })
    return pd.DataFrame(rows)


def streaming_content_engagement() -> pd.DataFrame:
    n = 2400
    genres = ["Sci-Fi", "Cyberpunk Anime", "True Crime Doc", "Tech Thriller", "Comedy", "Dark Fantasy"]
    content_types = ["Series Episode", "Feature Movie", "Interactive Special"]
    rows = []
    for i in range(n):
        genre = rng.choice(genres)
        duration_min = int(rng.uniform(22, 140))
        watch_time_min = min(duration_min, round(float(duration_min * rng.beta(2.5, 1.2)), 1))
        completion_pct = round((watch_time_min / duration_min) * 100.0, 1)
        binge_score = round(float(rng.uniform(1.0, 10.0)), 1)
        rows.append({
            "content_id": f"OTT-{i:04d}",
            "genre": genre,
            "content_type": rng.choice(content_types),
            "duration_minutes": duration_min,
            "avg_watch_time_minutes": watch_time_min,
            "completion_rate_pct": completion_pct,
            "binge_score_10": binge_score,
            "resolution": rng.choice(["4K HDR", "1080p FHD", "720p"]),
            "user_rating": round(float(rng.uniform(3.2, 4.9)), 1),
        })
    return pd.DataFrame(rows)


def healthcare_telemedicine() -> pd.DataFrame:
    n = 2000
    specialties = ["General Practice", "Mental Health", "Dermatology", "Cardiology", "Neurology"]
    rows = []
    for i in range(n):
        specialty = rng.choice(specialties)
        wait_time_min = int(rng.exponential(9.0) + 2)
        call_duration = int(rng.uniform(8, 45))
        ai_triage_accuracy = round(float(rng.uniform(84.0, 99.5)), 1)
        satisfaction = round(float(rng.uniform(3.5, 5.0) - (0.4 if wait_time_min > 20 else 0)), 1)
        rows.append({
            "consultation_id": f"MED-{i:05d}",
            "medical_specialty": specialty,
            "wait_time_minutes": wait_time_min,
            "call_duration_minutes": call_duration,
            "ai_triage_confidence_pct": ai_triage_accuracy,
            "prescription_issued": int(rng.uniform(0, 1) < 0.62),
            "patient_satisfaction_5": min(5.0, max(1.0, satisfaction)),
        })
    return pd.DataFrame(rows)


def supply_chain_disruptions() -> pd.DataFrame:
    n = 1600
    ports = ["Shanghai -> Rotterdam", "Singapore -> Los Angeles", "Dubai -> Hamburg", "Mumbai -> New York", "Tokyo -> Vancouver"]
    freight_modes = ["Ocean Container", "Air Cargo Express", "Intermodal Rail"]
    rows = []
    for i in range(n):
        mode = rng.choice(freight_modes, p=[0.65, 0.25, 0.10])
        delay_days = round(float(rng.exponential(4.5)), 1)
        cargo_value_usd = round(float(rng.exponential(180_000) + 15_000), 2)
        freight_cost = round(cargo_value_usd * (0.09 if mode == "Air Cargo Express" else 0.035), 2)
        rows.append({
            "shipment_id": f"FRT-{i:05d}",
            "shipping_corridor": rng.choice(ports),
            "freight_mode": mode,
            "delay_days": delay_days,
            "cargo_value_usd": cargo_value_usd,
            "freight_cost_usd": freight_cost,
            "carbon_offset_purchased": int(rng.uniform(0, 1) < 0.40),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    datasets_dict = {
        "sales": sales(),
        "air_quality": air_quality(),
        "transport": transport(),
        "ai_gpu_clusters": ai_gpu_clusters(),
        "crypto_defi_markets": crypto_defi_markets(),
        "ev_fleet_telemetry": ev_fleet_telemetry(),
        "global_cyber_threats": global_cyber_threats(),
        "saas_cloud_costs": saas_cloud_costs(),
        "streaming_content_engagement": streaming_content_engagement(),
        "healthcare_telemedicine": healthcare_telemedicine(),
        "supply_chain_disruptions": supply_chain_disruptions(),
    }
    for name, df in datasets_dict.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"wrote {name:30s}: {len(df):5d} rows -> {OUT}")


if __name__ == "__main__":
    main()

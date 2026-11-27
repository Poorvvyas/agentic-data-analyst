"""Register all 11 modern and updated 2025-2026 big data datasets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.datasets import register_dataset  # noqa: E402

ALL_DATASETS = {
    "sales": (
        "Global multi-channel sales performance for 2025-2026 across North America, Europe, Asia-Pacific, Latin America, Middle East. "
        "Products: AI Copilot Subscription, Smart Edge Gateway, Enterprise Cloud Suite, NextGen Wearables, Developer SDK License. "
        "Fields: order_month, region, product_line, units_sold, gross_revenue_usd, discount_applied_pct, net_revenue_usd."
    ),
    "air_quality": (
        "Daily atmospheric telemetry and AQI readings for 2025-2026 across Delhi, Beijing, London, New York, Tokyo, Mumbai, Sao Paulo. "
        "Fields: date, city, pm25_ug_m3, pm10_ug_m3, aqi_index, no2_level, co2_ppm, health_category."
    ),
    "transport": (
        "Multimodal transit network operations across 2025-2026 (Express Metro, High-Speed Bullet Rail, Autonomous EV Bus, Light Rail). "
        "Fields: trip_date, route_code, transit_mode, passengers_carried, delay_minutes, is_on_time, propulsion_type, satisfaction_rating."
    ),
    "ai_gpu_clusters": (
        "Cloud AI GPU cluster telemetry for 2025-2026 across Nvidia B200, H100-SXM, H200, and A100. "
        "Fields: job_id, cluster_id, gpu_model, gpu_count, workload_type, framework, duration_hours, "
        "gpu_utilization_pct, power_consumed_kwh, oom_crash_count, compute_cost_usd."
    ),
    "crypto_defi_markets": (
        "Multi-chain DeFi liquidity pools and token trading on Solana, Ethereum, Base, and Arbitrum. "
        "Fields: pool_id, blockchain, protocol, pair, daily_volume_usd, tvl_usd, annual_percentage_yield (APY), "
        "avg_gas_fee_usd, unique_swappers_24h."
    ),
    "ev_fleet_telemetry": (
        "Connected electric vehicle sensor telemetry (Tesla Model Y, Porsche Taycan, BYD Seal, Rivian R1T). "
        "Fields: vehicle_vin, model, region, odometer_km, state_of_health_pct, ambient_temp_c, "
        "efficiency_wh_km, avg_charging_kw, regenerative_braking_kwh."
    ),
    "global_cyber_threats": (
        "Enterprise cybersecurity incident response logs. "
        "Fields: incident_id, threat_vector, target_industry, severity, dwell_time_hours, "
        "records_targeted, automated_containment, firewall_region."
    ),
    "saas_cloud_costs": (
        "Multi-cloud FinOps infrastructure spend across AWS, GCP, Azure. "
        "Fields: billing_record_id, cloud_provider, service_name, engineering_team, monthly_cost_usd, "
        "idle_waste_percentage, is_spot_discount, carbon_emission_kg."
    ),
    "streaming_content_engagement": (
        "Global OTT streaming video analytics. "
        "Fields: content_id, genre, content_type, duration_minutes, avg_watch_time_minutes, "
        "completion_rate_pct, binge_score_10, resolution, user_rating."
    ),
    "healthcare_telemedicine": (
        "Virtual telehealth consultations across specialties (Mental Health, Dermatology, Cardiology, GP). "
        "Fields: consultation_id, medical_specialty, wait_time_minutes, call_duration_minutes, "
        "ai_triage_confidence_pct, prescription_issued, patient_satisfaction_5."
    ),
    "supply_chain_disruptions": (
        "Global container freight routes and shipping bottleneck data. "
        "Fields: shipment_id, shipping_corridor, freight_mode, delay_days, cargo_value_usd, "
        "freight_cost_usd, carbon_offset_purchased."
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", action="store_true", help="register .parquet files instead of CSV")
    ap.add_argument("--s3-prefix", help="register files from S3 instead of data/sample/")
    args = ap.parse_args()
    ext = "parquet" if args.parquet else "csv"
    for name, desc in ALL_DATASETS.items():
        location = f"{args.s3_prefix.rstrip('/')}/{name}.{ext}" if args.s3_prefix else str(ROOT / "data" / "sample" / f"{name}.{ext}")
        rec = register_dataset(name, location, desc)
        print(f"registered {rec['name']:30s} {location}  ({len(rec['columns'])} columns)")


if __name__ == "__main__":
    main()

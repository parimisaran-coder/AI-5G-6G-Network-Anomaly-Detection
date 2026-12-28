"""Generator for simulated 5G/6G-ready network telemetry dataset (educational use only)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_simulated_5g_dataset(
    num_records: int = 1500,
    seed: int = 42,
    anomaly_rate: float = 0.06,
    include_missing_values: bool = True,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create a realistic, reproducible simulated 5G network telemetry dataset.

    All generated values are synthetic and intended strictly for academic
    demonstration and machine learning evaluation.
    """
    if num_records < 100:
        raise ValueError("num_records must be at least 100.")
    if not (0.01 <= anomaly_rate <= 0.30):
        raise ValueError("anomaly_rate must be between 0.01 and 0.30.")

    rng = np.random.default_rng(seed)
    start_time = pd.Timestamp("2026-11-01 00:00:00")
    timestamps = pd.date_range(start=start_time, periods=num_records, freq="5min")

    # Diurnal traffic wave (peaks during afternoon/evening, lower late at night)
    hour_of_day = (timestamps.hour + timestamps.minute / 60.0).to_numpy(dtype=float)
    diurnal = 0.55 + 0.45 * np.sin((hour_of_day - 8.0) * 2 * np.pi / 24.0)
    weekend_boost = np.where(timestamps.day_of_week.to_numpy() >= 5, 1.07, 1.0)
    # Slow upward drift across the observation window for 6G-ready predictive trend demo
    trend_factor = np.linspace(0.96, 1.09, num_records)

    nodes = rng.choice(["gNB-01", "gNB-02", "gNB-03", "gNB-04"], size=num_records, p=[0.30, 0.25, 0.25, 0.20])
    slices = rng.choice(["eMBB", "URLLC", "mMTC"], size=num_records, p=[0.55, 0.25, 0.20])

    # Slice-specific baseline profiles
    slice_throughput_mult = np.where(slices == "eMBB", 1.15, np.where(slices == "URLLC", 0.78, 0.48))
    slice_latency_base = np.where(slices == "URLLC", 6.5, np.where(slices == "eMBB", 12.5, 17.5))

    # Normal telemetry metrics with realistic correlations
    traffic_volume_mb = (
        (680.0 + 520.0 * diurnal) * weekend_boost * trend_factor * slice_throughput_mult
        + rng.normal(0, 48.0, num_records)
    )
    traffic_volume_mb = np.clip(traffic_volume_mb, 120.0, 2600.0)

    bandwidth_usage_pct = (
        28.0 + 44.0 * (traffic_volume_mb / 1800.0) + rng.normal(0, 3.8, num_records)
    )
    bandwidth_usage_pct = np.clip(bandwidth_usage_pct, 12.0, 86.0)

    signal_strength_dbm = (
        -74.0
        + np.where(nodes == "gNB-01", 3.5, np.where(nodes == "gNB-04", -4.5, 0.0))
        + rng.normal(0, 3.1, num_records)
    )
    signal_strength_dbm = np.clip(signal_strength_dbm, -92.0, -56.0)

    throughput_mbps = (
        (690.0 * slice_throughput_mult)
        + 120.0 * ((signal_strength_dbm + 92.0) / 36.0)
        - 135.0 * np.maximum(0.0, (bandwidth_usage_pct - 62.0) / 24.0)
        + rng.normal(0, 34.0, num_records)
    )
    throughput_mbps = np.clip(throughput_mbps, 140.0, 1200.0)

    latency_ms = (
        slice_latency_base
        + 7.5 * (bandwidth_usage_pct / 80.0)
        + 3.0 * np.maximum(0.0, (-signal_strength_dbm - 76.0) / 16.0)
        + rng.normal(0, 1.8, num_records)
    )
    latency_ms = np.clip(latency_ms, 3.0, 29.0)

    packet_loss_pct = (
        0.08
        + 0.32 * (bandwidth_usage_pct / 85.0) ** 2
        + rng.normal(0, 0.06, num_records)
    )
    packet_loss_pct = np.clip(packet_loss_pct, 0.0, 0.85)

    is_anomaly = np.zeros(num_records, dtype=int)
    scenario_tag = np.full(num_records, "normal", dtype=object)

    # Inject structured bursts + isolated point anomalies so time-series plots look realistic
    total_anomalies = int(round(num_records * anomaly_rate))
    anomaly_indices: set[int] = set()

    # Create 6 multi-record anomaly episodes (congestion, latency surge, signal drop, etc.)
    scenario_pool = [
        "congestion_spike",
        "latency_surge",
        "packet_loss_burst",
        "signal_degradation",
        "traffic_anomaly",
    ]
    burst_budget = int(total_anomalies * 0.65)
    burst_len = max(4, burst_budget // 6)
    safe_margin = 35
    candidate_starts = np.linspace(safe_margin, num_records - safe_margin - burst_len, 6, dtype=int)

    for idx, start in enumerate(candidate_starts):
        jitter = int(rng.integers(-12, 13))
        b_start = int(np.clip(start + jitter, 10, num_records - burst_len - 10))
        tag = scenario_pool[idx % len(scenario_pool)]
        for pos in range(b_start, b_start + burst_len):
            anomaly_indices.add(pos)
            is_anomaly[pos] = 1
            scenario_tag[pos] = tag

    # Fill remaining anomaly quota with isolated random point anomalies
    remaining_candidates = [i for i in range(num_records) if i not in anomaly_indices]
    needed = max(0, total_anomalies - len(anomaly_indices))
    if needed > 0 and remaining_candidates:
        picked = rng.choice(remaining_candidates, size=min(needed, len(remaining_candidates)), replace=False)
        for pos in picked:
            anomaly_indices.add(int(pos))
            is_anomaly[pos] = 1
            scenario_tag[pos] = str(rng.choice(scenario_pool))

    # Apply realistic multi-metric anomaly signatures
    for pos in sorted(anomaly_indices):
        tag = scenario_tag[pos]
        if tag == "congestion_spike":
            bandwidth_usage_pct[pos] = np.clip(rng.uniform(91.0, 99.8), 90.0, 100.0)
            traffic_volume_mb[pos] *= rng.uniform(1.65, 2.35)
            throughput_mbps[pos] *= rng.uniform(0.28, 0.52)
            latency_ms[pos] = rng.uniform(52.0, 128.0)
            packet_loss_pct[pos] = rng.uniform(2.4, 8.8)
        elif tag == "latency_surge":
            latency_ms[pos] = rng.uniform(62.0, 165.0)
            packet_loss_pct[pos] = rng.uniform(1.2, 4.9)
            throughput_mbps[pos] *= rng.uniform(0.45, 0.72)
            bandwidth_usage_pct[pos] = np.clip(bandwidth_usage_pct[pos] + rng.uniform(12.0, 26.0), 65.0, 99.0)
        elif tag == "packet_loss_burst":
            packet_loss_pct[pos] = rng.uniform(3.8, 12.5)
            throughput_mbps[pos] *= rng.uniform(0.32, 0.62)
            latency_ms[pos] = rng.uniform(38.0, 98.0)
        elif tag == "signal_degradation":
            signal_strength_dbm[pos] = rng.uniform(-118.0, -99.0)
            throughput_mbps[pos] *= rng.uniform(0.20, 0.48)
            packet_loss_pct[pos] = rng.uniform(1.8, 6.2)
            latency_ms[pos] = rng.uniform(40.0, 105.0)
        else:  # traffic_anomaly
            traffic_volume_mb[pos] = rng.uniform(2400.0, 3900.0)
            bandwidth_usage_pct[pos] = np.clip(rng.uniform(89.0, 99.9), 89.0, 100.0)
            latency_ms[pos] = rng.uniform(44.0, 112.0)
            packet_loss_pct[pos] = rng.uniform(1.5, 5.5)

    df = pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "node_id": nodes,
            "network_slice": slices,
            "throughput_mbps": np.round(throughput_mbps, 2),
            "latency_ms": np.round(latency_ms, 2),
            "packet_loss_pct": np.round(packet_loss_pct, 3),
            "traffic_volume_mb": np.round(traffic_volume_mb, 2),
            "signal_strength_dbm": np.round(signal_strength_dbm, 2),
            "bandwidth_usage_pct": np.round(bandwidth_usage_pct, 2),
            "is_anomaly": is_anomaly,
            "scenario_tag": scenario_tag,
        }
    )

    # Inject a tiny number of sensor dropouts to showcase missing-value preprocessing
    if include_missing_values:
        dropout_cols = [
            "throughput_mbps",
            "latency_ms",
            "signal_strength_dbm",
            "bandwidth_usage_pct",
            "traffic_volume_mb",
        ]
        normal_indices = df.index[df["is_anomaly"] == 0].to_numpy()
        for col in dropout_cols:
            drop_rows = rng.choice(normal_indices, size=2, replace=False)
            df.loc[drop_rows, col] = np.nan

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "simulated_5g_network_data.csv"
    dataset = generate_simulated_5g_dataset(num_records=1500, seed=42, output_path=default_out)
    print(f"Generated {len(dataset)} simulated records at {default_out}")
    print(f"Simulated anomalies: {int(dataset['is_anomaly'].sum())} ({dataset['is_anomaly'].mean():.1%})")

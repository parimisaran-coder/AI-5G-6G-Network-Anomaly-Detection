"""6G-ready predictive analysis: short-horizon trend forecasting & IMT-2030 KPI readiness."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import SIX_G_BENCHMARKS


def forecast_metric_trend(
    df: pd.DataFrame,
    metric: str,
    horizon_steps: int = 24,
    resample_freq: str = "1h",
) -> dict[str, Any]:
    """Forecast short-term trend of a network metric using Ridge regression on time + cyclical features."""
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in dataset.")

    work = df[["timestamp", metric]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.set_index("timestamp").sort_index()
    series = work[metric].resample(resample_freq).mean().interpolate().ffill().bfill()

    if len(series) < 8:
        raise ValueError("Not enough time-series intervals to generate a reliable forecast.")

    n = len(series)
    t_hist = np.arange(n, dtype=float)
    hours_hist = series.index.hour.to_numpy(dtype=float)

    def _design_matrix(t_arr: np.ndarray, h_arr: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                t_arr,
                np.sin(2 * np.pi * h_arr / 24.0),
                np.cos(2 * np.pi * h_arr / 24.0),
            ]
        )

    X_hist = _design_matrix(t_hist, hours_hist)
    y_hist = series.to_numpy(dtype=float)

    model = Ridge(alpha=1.0)
    model.fit(X_hist, y_hist)
    y_fit = model.predict(X_hist)
    residual_std = float(np.std(y_hist - y_fit))

    last_ts = series.index[-1]
    step_delta = pd.Timedelta(resample_freq)
    future_index = pd.date_range(start=last_ts + step_delta, periods=horizon_steps, freq=resample_freq)
    t_fut = np.arange(n, n + horizon_steps, dtype=float)
    hours_fut = future_index.hour.to_numpy(dtype=float)
    X_fut = _design_matrix(t_fut, hours_fut)
    y_fut = model.predict(X_fut)

    # Keep physical bounds reasonable
    if metric in ("packet_loss_pct", "bandwidth_usage_pct"):
        y_fut = np.clip(y_fut, 0.0, 100.0)
    elif metric in ("throughput_mbps", "latency_ms", "traffic_volume_mb"):
        y_fut = np.clip(y_fut, 0.0, None)

    lower = y_fut - 1.64 * residual_std
    upper = y_fut + 1.64 * residual_std
    if metric in ("packet_loss_pct", "bandwidth_usage_pct"):
        lower = np.clip(lower, 0.0, 100.0)
        upper = np.clip(upper, 0.0, 100.0)
    elif metric in ("throughput_mbps", "latency_ms", "traffic_volume_mb"):
        lower = np.clip(lower, 0.0, None)

    hist_df = pd.DataFrame(
        {"timestamp": series.index, "actual": y_hist, "fitted": np.round(y_fit, 3)}
    )
    fut_df = pd.DataFrame(
        {
            "timestamp": future_index,
            "forecast": np.round(y_fut, 3),
            "lower_bound": np.round(lower, 3),
            "upper_bound": np.round(upper, 3),
        }
    )

    slope_per_step = float(model.coef_[0])
    pct_change = 0.0
    if abs(float(np.mean(y_hist[: max(1, n // 4)]))) > 1e-6:
        pct_change = (
            (float(np.mean(y_fut)) - float(np.mean(y_hist)))
            / abs(float(np.mean(y_hist)))
            * 100.0
        )

    trend_direction = "Increasing" if slope_per_step > 0.01 else ("Decreasing" if slope_per_step < -0.01 else "Stable")

    return {
        "metric": metric,
        "history": hist_df,
        "forecast": fut_df,
        "trend_direction": trend_direction,
        "slope_per_hour": round(slope_per_step, 4),
        "projected_change_pct": round(pct_change, 2),
        "residual_std": round(residual_std, 3),
        "r2_score": round(float(model.score(X_hist, y_hist)), 3),
    }


def evaluate_6g_readiness(df: pd.DataFrame) -> dict[str, Any]:
    """Compare observed simulated telemetry against illustrative 5G and 6G (IMT-2030) targets."""
    target_5g = SIX_G_BENCHMARKS["5G_eMBB_Typical"]
    target_6g = SIX_G_BENCHMARKS["6G_IMT2030_Vision"]

    avg_tp = float(df["throughput_mbps"].mean()) if "throughput_mbps" in df.columns else 0.0
    avg_lat = float(df["latency_ms"].mean()) if "latency_ms" in df.columns else 0.0
    avg_loss = float(df["packet_loss_pct"].mean()) if "packet_loss_pct" in df.columns else 0.0
    p95_lat = float(df["latency_ms"].quantile(0.95)) if "latency_ms" in df.columns else 0.0
    avg_bw = float(df["bandwidth_usage_pct"].mean()) if "bandwidth_usage_pct" in df.columns else 0.0

    # Educational normalized readiness sub-scores (0–100) relative to 5G-Advanced/6G transition targets
    tp_score = min(100.0, (avg_tp / target_5g["throughput_mbps"]) * 100.0)
    lat_score = min(100.0, (target_5g["latency_ms"] / max(avg_lat, 0.5)) * 100.0)
    loss_score = min(100.0, (target_5g["packet_loss_pct"] / max(avg_loss, 0.05)) * 100.0)
    headroom_score = max(0.0, min(100.0, (100.0 - avg_bw) * 1.45))

    composite_readiness = round(
        0.30 * tp_score + 0.30 * lat_score + 0.25 * loss_score + 0.15 * headroom_score, 1
    )

    if composite_readiness >= 75:
        tier = "5G-Advanced Ready (Transitioning)"
    elif composite_readiness >= 50:
        tier = "Standard 5G Baseline (Optimization Needed)"
    else:
        tier = "Early Optimization Stage"

    comparison_table = pd.DataFrame(
        [
            {
                "KPI": "Average Throughput (Mbps)",
                "Observed (Simulated)": round(avg_tp, 2),
                "5G eMBB Benchmark": target_5g["throughput_mbps"],
                "6G Vision Reference*": target_6g["throughput_mbps"],
                "Readiness Sub-Score (/100)": round(tp_score, 1),
            },
            {
                "KPI": "Average Latency (ms)",
                "Observed (Simulated)": round(avg_lat, 2),
                "5G eMBB Benchmark": target_5g["latency_ms"],
                "6G Vision Reference*": target_6g["latency_ms"],
                "Readiness Sub-Score (/100)": round(lat_score, 1),
            },
            {
                "KPI": "P95 Latency (ms)",
                "Observed (Simulated)": round(p95_lat, 2),
                "5G eMBB Benchmark": 25.0,
                "6G Vision Reference*": 5.0,
                "Readiness Sub-Score (/100)": round(min(100.0, 25.0 / max(p95_lat, 1.0) * 100.0), 1),
            },
            {
                "KPI": "Packet Loss (%)",
                "Observed (Simulated)": round(avg_loss, 3),
                "5G eMBB Benchmark": target_5g["packet_loss_pct"],
                "6G Vision Reference*": target_6g["packet_loss_pct"],
                "Readiness Sub-Score (/100)": round(loss_score, 1),
            },
            {
                "KPI": "Bandwidth Headroom (% free)",
                "Observed (Simulated)": round(max(0.0, 100.0 - avg_bw), 1),
                "5G eMBB Benchmark": 30.0,
                "6G Vision Reference*": 40.0,
                "Readiness Sub-Score (/100)": round(headroom_score, 1),
            },
        ]
    )

    recommendations: list[str] = []
    if avg_lat > 18.0:
        recommendations.append(
            "Consider edge computing offloading and URLLC slice prioritization to reduce median and tail latency."
        )
    if avg_loss > 0.5:
        recommendations.append(
            "Inspect simulated high-loss episodes for possible congestion buffers, handover jitter, or interference."
        )
    if avg_bw > 68.0:
        recommendations.append(
            "Average bandwidth utilization is elevated; dynamic spectrum sharing or carrier aggregation would add headroom."
        )
    if avg_tp < 500.0:
        recommendations.append(
            "Average throughput trails representative 5G eMBB benchmarks; signal optimization or MIMO expansion could help."
        )
    if not recommendations:
        recommendations.append(
            "Telemetry maintains strong headroom against the illustrative 5G baseline. Continue tracking P95 latency spikes."
        )

    return {
        "composite_score": composite_readiness,
        "readiness_tier": tier,
        "comparison_table": comparison_table,
        "recommendations": recommendations,
        "disclaimer": (
            "*Illustrative educational targets inspired by IMT-2030 (6G) research literature. "
            "No live 6G hardware or commercial telecom network is connected."
        ),
    }

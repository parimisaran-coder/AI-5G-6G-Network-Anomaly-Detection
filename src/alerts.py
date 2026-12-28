"""Alert generation and non-causal investigation message formatting."""

from __future__ import annotations

import pandas as pd

from src.config import CORE_METRIC_COLUMNS, METRIC_LABELS, METRIC_UNITS


DEFAULT_ALERT_MESSAGE = (
    "Unusual network behaviour detected. Possible congestion or another network issue. "
    "Please investigate."
)


def generate_alerts_from_results(
    result_df: pd.DataFrame,
    baselines: dict[str, dict[str, float]],
    max_alerts: int = 250,
) -> pd.DataFrame:
    """Convert anomalous prediction records into structured, actionable network alerts."""
    if result_df is None or result_df.empty or "predicted_anomaly" not in result_df.columns:
        return pd.DataFrame()

    anomalies = result_df[result_df["predicted_anomaly"] == 1].copy()
    if anomalies.empty:
        return pd.DataFrame()

    anomalies = anomalies.sort_values("anomaly_risk_score", ascending=False).head(max_alerts)

    records: list[dict] = []
    for idx, row in anomalies.iterrows():
        metric_snippets: list[str] = []
        for col in CORE_METRIC_COLUMNS:
            if col in row and pd.notna(row[col]):
                val = float(row[col])
                unit = METRIC_UNITS.get(col, "")
                label = METRIC_LABELS.get(col, col).split(" (")[0]
                if col in baselines:
                    base_mean = baselines[col]["mean"]
                    metric_snippets.append(f"{label}: {val:.2f} {unit} (baseline ~{base_mean:.1f})")
                else:
                    metric_snippets.append(f"{label}: {val:.2f} {unit}")

        ts_str = (
            pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
            if pd.notna(row.get("timestamp"))
            else "N/A"
        )

        severity = str(row.get("severity", "Watch"))
        if severity == "Critical":
            prefix = "Critical alert: "
        elif severity == "Warning":
            prefix = "Warning: "
        else:
            prefix = "Advisory: "

        records.append(
            {
                "alert_id": f"ALT-{int(idx) + 1:05d}",
                "timestamp": ts_str,
                "node_id": str(row.get("node_id", "gNB-Default")),
                "network_slice": str(row.get("network_slice", "eMBB")),
                "severity": severity,
                "risk_score": float(row.get("anomaly_risk_score", 0.0)),
                "primary_metric": str(row.get("primary_deviating_metric", "Unknown")),
                "message": prefix + DEFAULT_ALERT_MESSAGE,
                "affected_readings": " | ".join(metric_snippets),
                "deviation_details": str(row.get("deviation_details", "")),
                "status": "Open",
            }
        )

    alerts_df = pd.DataFrame(records)
    return alerts_df.sort_values(
        by=["risk_score", "timestamp"], ascending=[False, False]
    ).reset_index(drop=True)

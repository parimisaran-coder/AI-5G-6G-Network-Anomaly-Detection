"""Isolation Forest anomaly detection engine, scoring, explanations, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import METRIC_LABELS


@dataclass
class AnomalyDetectionResult:
    """Structured output returned after training and scoring Isolation Forest."""

    result_df: pd.DataFrame
    selected_features: list[str]
    params: dict[str, Any]
    total_records: int
    normal_count: int
    anomaly_count: int
    anomaly_rate_pct: float
    health_score: float
    health_status: str
    feature_baselines: dict[str, dict[str, float]]
    evaluation_metrics: dict[str, Any] | None = None
    top_deviating_features: dict[str, int] = field(default_factory=dict)
    model_notes: list[str] = field(default_factory=list)


def compute_network_health_score(df: pd.DataFrame, anomaly_rate_pct: float) -> tuple[float, str]:
    """Calculate an educational 0–100 composite network health score."""
    score = 100.0

    # Penalize anomaly prevalence
    score -= min(40.0, anomaly_rate_pct * 2.8)

    if "latency_ms" in df.columns:
        avg_lat = float(df["latency_ms"].mean())
        if avg_lat > 15.0:
            score -= min(18.0, (avg_lat - 15.0) * 0.45)

    if "packet_loss_pct" in df.columns:
        avg_loss = float(df["packet_loss_pct"].mean())
        if avg_loss > 0.25:
            score -= min(22.0, (avg_loss - 0.25) * 6.5)

    if "bandwidth_usage_pct" in df.columns:
        avg_bw = float(df["bandwidth_usage_pct"].mean())
        if avg_bw > 70.0:
            score -= min(10.0, (avg_bw - 70.0) * 0.35)

    if "signal_strength_dbm" in df.columns:
        avg_sig = float(df["signal_strength_dbm"].mean())
        if avg_sig < -82.0:
            score -= min(10.0, (-82.0 - avg_sig) * 0.45)

    score = float(np.clip(round(score, 1), 0.0, 100.0))

    if score >= 82.0:
        status = "Healthy"
    elif score >= 62.0:
        status = "Moderate Watch"
    else:
        status = "Attention Required"

    return score, status


def _classify_severity(risk_score: float) -> str:
    if risk_score >= 78.0:
        return "Critical"
    if risk_score >= 58.0:
        return "Warning"
    if risk_score >= 42.0:
        return "Watch"
    return "Normal"


def run_isolation_forest(
    df: pd.DataFrame,
    selected_features: list[str],
    contamination: float = 0.06,
    n_estimators: int = 200,
    max_samples: str | int = "auto",
    random_state: int = 42,
    use_scaling: bool = True,
) -> AnomalyDetectionResult:
    """Train Isolation Forest on selected telemetry metrics and return scored results."""
    if df is None or df.empty:
        raise ValueError("Cannot train model on an empty dataset.")

    valid_features = [f for f in selected_features if f in df.columns]
    if len(valid_features) < 2:
        raise ValueError("Select at least 2 numeric metric features for Isolation Forest.")

    if not (0.005 <= float(contamination) <= 0.40):
        raise ValueError("Contamination must be between 0.005 (0.5%) and 0.40 (40%).")

    if int(n_estimators) < 20 or int(n_estimators) > 1000:
        raise ValueError("n_estimators must be between 20 and 1000.")

    out_df = df.copy().reset_index(drop=True)
    X_raw = out_df[valid_features].apply(pd.to_numeric, errors="coerce")

    # Safety net imputation if any caller bypassed data_loader
    for col in valid_features:
        if X_raw[col].isna().any():
            X_raw[col] = X_raw[col].fillna(float(X_raw[col].median()))

    if use_scaling:
        scaler = StandardScaler()
        X_model = scaler.fit_transform(X_raw.to_numpy(dtype=float))
    else:
        X_model = X_raw.to_numpy(dtype=float)

    model = IsolationForest(
        n_estimators=int(n_estimators),
        contamination=float(contamination),
        max_samples=max_samples,
        random_state=int(random_state),
        n_jobs=1,  # Deterministic & gentle on cloud free-tier CPU limits
    )
    model.fit(X_model)

    raw_preds = model.predict(X_model)  # 1 = normal, -1 = anomaly
    decision_scores = model.decision_function(X_model)  # Higher = more normal; negative = anomalous

    # Normalize into an intuitive 0–100 Anomaly Risk Score (100 = most unusual)
    d_min = float(decision_scores.min())
    d_max = float(decision_scores.max())
    if np.isclose(d_max, d_min):
        risk_scores = np.zeros_like(decision_scores, dtype=float)
    else:
        risk_scores = 100.0 * (d_max - decision_scores) / (d_max - d_min)
    risk_scores = np.round(np.clip(risk_scores, 0.0, 100.0), 2)

    is_pred_anomaly = (raw_preds == -1).astype(int)
    labels = np.where(is_pred_anomaly == 1, "Anomaly", "Normal")

    # Compute baseline statistics from records classified as Normal
    normal_mask = is_pred_anomaly == 0
    if normal_mask.sum() < 5:
        normal_mask = np.ones(len(out_df), dtype=bool)

    baselines: dict[str, dict[str, float]] = {}
    z_matrix = np.zeros((len(out_df), len(valid_features)), dtype=float)

    for j, col in enumerate(valid_features):
        norm_vals = X_raw.loc[normal_mask, col]
        mean_v = float(norm_vals.mean())
        std_v = float(norm_vals.std())
        med_v = float(norm_vals.median())
        if std_v < 1e-9:
            std_v = float(X_raw[col].std()) or 1.0
        baselines[col] = {
            "mean": round(mean_v, 3),
            "std": round(std_v, 3),
            "median": round(med_v, 3),
            "min": round(float(X_raw[col].min()), 3),
            "max": round(float(X_raw[col].max()), 3),
        }
        z_matrix[:, j] = (X_raw[col].to_numpy(dtype=float) - mean_v) / std_v

    # Explain top deviating metrics per row (statistical deviation, NOT confirmed root cause)
    primary_metric_list: list[str] = []
    contributing_summary: list[str] = []
    severity_list: list[str] = []
    top_counts: dict[str, int] = {}

    for i in range(len(out_df)):
        if is_pred_anomaly[i] == 0:
            primary_metric_list.append("Within Normal Baseline")
            contributing_summary.append("No major statistical deviation detected.")
            severity_list.append("Normal")
        else:
            abs_z = np.abs(z_matrix[i])
            order = np.argsort(abs_z)[::-1]
            top_idx = int(order[0])
            top_col = valid_features[top_idx]
            top_label = METRIC_LABELS.get(top_col, top_col)
            primary_metric_list.append(top_label)
            top_counts[top_label] = top_counts.get(top_label, 0) + 1

            parts = []
            for k in order[:3]:
                if abs_z[k] >= 1.5 or k == order[0]:
                    col_k = valid_features[int(k)]
                    lbl = METRIC_LABELS.get(col_k, col_k)
                    direction = "high" if z_matrix[i, int(k)] > 0 else "low"
                    parts.append(f"{lbl} ({direction}, z={z_matrix[i, int(k)]:+.1f})")
            contributing_summary.append("; ".join(parts))
            severity_list.append(_classify_severity(float(risk_scores[i])))

    out_df["prediction_raw"] = raw_preds
    out_df["predicted_anomaly"] = is_pred_anomaly
    out_df["prediction_label"] = labels
    out_df["decision_score"] = np.round(decision_scores, 5)
    out_df["anomaly_risk_score"] = risk_scores
    out_df["severity"] = severity_list
    out_df["primary_deviating_metric"] = primary_metric_list
    out_df["deviation_details"] = contributing_summary

    total_records = len(out_df)
    anomaly_count = int(is_pred_anomaly.sum())
    normal_count = total_records - anomaly_count
    anomaly_rate_pct = round(100.0 * anomaly_count / total_records, 2)

    health_score, health_status = compute_network_health_score(out_df, anomaly_rate_pct)

    # Evaluate against ground-truth labels if available (educational validation)
    eval_metrics: dict[str, Any] | None = None
    if "is_anomaly" in out_df.columns:
        y_true = out_df["is_anomaly"].astype(int).to_numpy()
        y_pred = is_pred_anomaly
        if len(np.unique(y_true)) == 2:
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            tn, fp, fn, tp = (int(v) for v in cm.ravel())
            # Negative decision_score indicates higher anomaly likelihood for ROC-AUC
            auc_val = float(roc_auc_score(y_true, -decision_scores))
            eval_metrics = {
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": round(auc_val, 4),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "true_anomalies": int(y_true.sum()),
                "predicted_anomalies": int(y_pred.sum()),
            }

    model_notes = [
        f"Isolation Forest trained on {total_records:,} records using {len(valid_features)} features.",
        "StandardScaler normalization applied." if use_scaling else "Raw unscaled feature values used.",
        "Anomalies represent statistically unusual patterns, not confirmed physical fault root causes.",
    ]

    return AnomalyDetectionResult(
        result_df=out_df,
        selected_features=valid_features,
        params={
            "n_estimators": int(n_estimators),
            "contamination": float(contamination),
            "max_samples": max_samples,
            "random_state": int(random_state),
            "use_scaling": bool(use_scaling),
        },
        total_records=total_records,
        normal_count=normal_count,
        anomaly_count=anomaly_count,
        anomaly_rate_pct=anomaly_rate_pct,
        health_score=health_score,
        health_status=health_status,
        feature_baselines=baselines,
        evaluation_metrics=eval_metrics,
        top_deviating_features=dict(sorted(top_counts.items(), key=lambda kv: kv[1], reverse=True)),
        model_notes=model_notes,
    )

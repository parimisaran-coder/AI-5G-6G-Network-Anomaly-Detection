"""Interactive Plotly visualizations styled cleanly for Dark and Light themes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import METRIC_LABELS


def _palette(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        return {
            "bg": "rgba(0,0,0,0)",
            "paper": "rgba(0,0,0,0)",
            "text": "#E2E8F0",
            "muted": "#94A3B8",
            "grid": "rgba(148, 163, 184, 0.16)",
            "primary": "#38BDF8",
            "secondary": "#818CF8",
            "normal": "#22C55E",
            "anomaly": "#F43F5E",
            "warning": "#F59E0B",
            "accent": "#2DD4BF",
            "template": "plotly_dark",
        }
    return {
        "bg": "rgba(0,0,0,0)",
        "paper": "rgba(0,0,0,0)",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "rgba(15, 23, 42, 0.10)",
        "primary": "#0284C7",
        "secondary": "#4F46E5",
        "normal": "#16A34A",
        "anomaly": "#E11D48",
        "warning": "#D97706",
        "accent": "#0D9488",
        "template": "plotly_white",
    }


def _apply_layout(fig: go.Figure, title: str, dark_mode: bool, height: int = 360) -> go.Figure:
    p = _palette(dark_mode)
    fig.update_layout(
        template=p["template"],
        title=dict(text=title, font=dict(size=15, color=p["text"])),
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        font=dict(color=p["text"], family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=40, r=24, t=52, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor=p["grid"]),
        yaxis=dict(gridcolor=p["grid"]),
    )
    return fig


def build_health_gauge(score: float, status: str, dark_mode: bool = True) -> go.Figure:
    """Create a network health score gauge (0–100)."""
    p = _palette(dark_mode)
    bar_color = p["normal"] if score >= 82 else (p["warning"] if score >= 62 else p["anomaly"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 28, "color": p["text"]}},
            title={"text": f"Network Health — {status}", "font": {"size": 14, "color": p["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": p["muted"]},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(148,163,184,0.10)",
                "steps": [
                    {"range": [0, 62], "color": "rgba(244, 63, 94, 0.16)"},
                    {"range": [62, 82], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [82, 100], "color": "rgba(34, 197, 94, 0.16)"},
                ],
                "threshold": {"line": {"color": p["text"], "width": 2}, "value": score},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        height=270,
        margin=dict(l=24, r=24, t=48, b=16),
    )
    return fig


def build_timeseries_with_anomalies(
    df: pd.DataFrame, metric: str, dark_mode: bool = True, height: int = 360
) -> go.Figure:
    """Plot a telemetry metric over time with detected anomalies highlighted."""
    p = _palette(dark_mode)
    label = METRIC_LABELS.get(metric, metric)
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df[metric],
            mode="lines",
            name=label,
            line=dict(color=p["primary"], width=1.6),
            opacity=0.88,
        )
    )

    if "predicted_anomaly" in df.columns:
        anom = df[df["predicted_anomaly"] == 1]
        if not anom.empty:
            hover_text = [
                f"Severity: {sev}<br>Risk Score: {sc:.1f}/100<br>Node: {nd}<br>Value: {val:.2f}"
                for sev, sc, nd, val in zip(
                    anom.get("severity", ["Anomaly"] * len(anom)),
                    anom.get("anomaly_risk_score", [0.0] * len(anom)),
                    anom.get("node_id", ["gNB"] * len(anom)),
                    anom[metric],
                )
            ]
            fig.add_trace(
                go.Scatter(
                    x=anom["timestamp"],
                    y=anom[metric],
                    mode="markers",
                    name="Detected Anomaly",
                    marker=dict(
                        color=p["anomaly"],
                        size=7,
                        symbol="circle",
                        line=dict(color="#FFFFFF", width=0.8),
                    ),
                    text=hover_text,
                    hovertemplate="%{x}<br>%{text}<extra></extra>",
                )
            )

    fig = _apply_layout(fig, f"{label} Over Time", dark_mode, height=height)
    fig.update_yaxes(title_text=label)
    fig.update_xaxes(title_text="Timestamp")
    return fig


def build_normal_vs_anomaly_pie(normal_count: int, anomaly_count: int, dark_mode: bool = True) -> go.Figure:
    """Donut chart comparing normal vs anomalous records."""
    p = _palette(dark_mode)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Normal", "Anomaly"],
                values=[normal_count, anomaly_count],
                hole=0.60,
                marker=dict(colors=[p["normal"], p["anomaly"]]),
                textinfo="percent+label",
                hovertemplate="%{label}: %{value:,} records (%{percent})<extra></extra>",
            )
        ]
    )
    fig = _apply_layout(fig, "Classification Breakdown", dark_mode, height=300)
    return fig


def build_anomaly_scatter(
    df: pd.DataFrame, x_col: str, y_col: str, dark_mode: bool = True
) -> go.Figure:
    """2D scatter comparing normal and anomalous telemetry points."""
    p = _palette(dark_mode)
    x_label = METRIC_LABELS.get(x_col, x_col)
    y_label = METRIC_LABELS.get(y_col, y_col)

    color_col = "prediction_label" if "prediction_label" in df.columns else None
    if color_col:
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            color_discrete_map={"Normal": p["primary"], "Anomaly": p["anomaly"]},
            opacity=0.72,
            hover_data=[c for c in ["timestamp", "node_id", "network_slice", "anomaly_risk_score", "severity"] if c in df.columns],
        )
    else:
        fig = px.scatter(df, x=x_col, y=y_col, opacity=0.72, color_discrete_sequence=[p["primary"]])

    fig = _apply_layout(fig, f"{y_label} vs {x_label}", dark_mode, height=380)
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text=y_label)
    return fig


def build_score_histogram(df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """Histogram of normalized Isolation Forest anomaly risk scores."""
    p = _palette(dark_mode)
    fig = px.histogram(
        df,
        x="anomaly_risk_score",
        color="prediction_label" if "prediction_label" in df.columns else None,
        color_discrete_map={"Normal": p["primary"], "Anomaly": p["anomaly"]},
        nbins=36,
        barmode="overlay",
        opacity=0.75,
    )
    fig = _apply_layout(fig, "Anomaly Risk Score Distribution (0–100)", dark_mode, height=340)
    fig.update_xaxes(title_text="Anomaly Risk Score (higher = more unusual)")
    fig.update_yaxes(title_text="Record Count")
    return fig


def build_confusion_matrix_chart(cm_dict: dict[str, int], dark_mode: bool = True) -> go.Figure:
    """Heatmap of confusion matrix when labelled evaluation data is available."""
    p = _palette(dark_mode)
    z = [[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]]
    text = [[f"TN: {cm_dict['tn']}", f"FP: {cm_dict['fp']}"], [f"FN: {cm_dict['fn']}", f"TP: {cm_dict['tp']}"]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal", "Predicted Anomaly"],
            y=["Actual Normal", "Actual Anomaly"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues" if not dark_mode else "Teal",
            showscale=False,
        )
    )
    fig = _apply_layout(fig, "Evaluation Confusion Matrix (Simulated Ground Truth)", dark_mode, height=310)
    return fig


def build_correlation_heatmap(df: pd.DataFrame, metric_cols: list[str], dark_mode: bool = True) -> go.Figure:
    """Correlation matrix across selected network metrics."""
    cols = [c for c in metric_cols if c in df.columns]
    corr = df[cols].corr().round(2)
    labels = [METRIC_LABELS.get(c, c).split(" (")[0] for c in cols]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=corr.values,
            texttemplate="%{text:.2f}",
        )
    )
    fig = _apply_layout(fig, "Metric Correlation Heatmap", dark_mode, height=390)
    return fig


def build_metric_distribution(df: pd.DataFrame, metric: str, dark_mode: bool = True) -> go.Figure:
    """Distribution histogram/box for a single metric."""
    p = _palette(dark_mode)
    label = METRIC_LABELS.get(metric, metric)
    fig = px.histogram(
        df,
        x=metric,
        nbins=35,
        marginal="box",
        color_discrete_sequence=[p["accent"]],
    )
    fig = _apply_layout(fig, f"Distribution of {label}", dark_mode, height=350)
    fig.update_xaxes(title_text=label)
    fig.update_yaxes(title_text="Frequency")
    return fig


def build_slice_or_node_bar(
    df: pd.DataFrame, group_col: str, dark_mode: bool = True
) -> go.Figure:
    """Grouped anomaly rate bar chart by node or network slice."""
    p = _palette(dark_mode)
    agg = (
        df.groupby(group_col, as_index=False)
        .agg(
            total=("timestamp", "count"),
            anomalies=("predicted_anomaly", "sum") if "predicted_anomaly" in df.columns else ("timestamp", lambda s: 0),
        )
    )
    agg["anomaly_rate"] = np.where(agg["total"] > 0, agg["anomalies"] / agg["total"] * 100.0, 0.0)
    fig = go.Figure(
        data=[
            go.Bar(
                x=agg[group_col],
                y=agg["anomaly_rate"],
                text=[f"{r:.1f}% ({a}/{t})" for r, a, t in zip(agg["anomaly_rate"], agg["anomalies"], agg["total"])],
                textposition="outside",
                marker_color=p["secondary"],
            )
        ]
    )
    title_label = "Network Slice" if group_col == "network_slice" else "5G Node (gNB)"
    fig = _apply_layout(fig, f"Anomaly Rate by {title_label}", dark_mode, height=340)
    fig.update_yaxes(title_text="Anomaly Rate (%)")
    return fig


def build_forecast_chart(forecast_obj: dict, dark_mode: bool = True) -> go.Figure:
    """Plot historical hourly series alongside Ridge regression 6G-ready short-horizon forecast."""
    p = _palette(dark_mode)
    hist = forecast_obj["history"]
    fut = forecast_obj["forecast"]
    metric = forecast_obj["metric"]
    label = METRIC_LABELS.get(metric, metric)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["timestamp"],
            y=hist["actual"],
            mode="lines",
            name="Historical (Hourly Avg)",
            line=dict(color=p["primary"], width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut["timestamp"],
            y=fut["upper_bound"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut["timestamp"],
            y=fut["lower_bound"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(129, 140, 248, 0.22)",
            name="90% Forecast Interval",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut["timestamp"],
            y=fut["forecast"],
            mode="lines+markers",
            name="Projected Trend",
            line=dict(color=p["warning"], width=2.2, dash="dash"),
            marker=dict(size=4),
        )
    )
    fig = _apply_layout(fig, f"6G-Ready Short-Horizon Forecast: {label}", dark_mode, height=380)
    fig.update_yaxes(title_text=label)
    fig.update_xaxes(title_text="Timestamp")
    return fig


def build_readiness_radar(comparison_df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """Radar chart showing readiness sub-scores relative to illustrative 5G/6G targets."""
    p = _palette(dark_mode)
    categories = comparison_df["KPI"].tolist()
    scores = comparison_df["Readiness Sub-Score (/100)"].tolist()
    categories_closed = categories + [categories[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure(
        data=go.Scatterpolar(
            r=scores_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(45, 212, 191, 0.22)",
            line=dict(color=p["accent"], width=2.2),
            name="Readiness Score",
        )
    )
    fig.update_layout(
        template=p["template"],
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        title=dict(text="6G-Ready KPI Preparedness Profile (/100)", font=dict(size=15, color=p["text"])),
        paper_bgcolor=p["paper"],
        height=370,
        margin=dict(l=55, r=55, t=55, b=40),
    )
    return fig

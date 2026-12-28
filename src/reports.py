"""CSV, Markdown summary, and PDF report generation with embedded Matplotlib charts."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF

from src.config import (
    ANOMALY_DISCLAIMER,
    APP_FULL_TITLE,
    EDUCATIONAL_DISCLAIMER,
    METRIC_LABELS,
)
from src.ml_engine import AnomalyDetectionResult


def _pdf_safe(text: object) -> str:
    """Normalize text to Latin-1 safe characters for built-in FPDF fonts."""
    s = str(text)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b1": "+/-",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def export_anomalies_csv(result_df: pd.DataFrame) -> bytes:
    """Return CSV bytes containing only rows flagged as anomalies."""
    anom = result_df[result_df["predicted_anomaly"] == 1].copy()
    return anom.to_csv(index=False).encode("utf-8")


def export_full_results_csv(result_df: pd.DataFrame) -> bytes:
    """Return CSV bytes containing all records plus model scores and labels."""
    return result_df.to_csv(index=False).encode("utf-8")


def generate_summary_markdown(
    result: AnomalyDetectionResult,
    dataset_name: str,
    alerts_df: pd.DataFrame | None = None,
    readiness: dict | None = None,
) -> str:
    """Create a structured Markdown analysis summary suitable for reports or presentations."""
    df = result.result_df
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# {APP_FULL_TITLE}",
        f"**Analysis Report Generated:** {now_str}",
        f"**Dataset:** {dataset_name}",
        "",
        f"> {EDUCATIONAL_DISCLAIMER}",
        "",
        "## 1. Executive Summary",
        f"- **Total Records Analysed:** {result.total_records:,}",
        f"- **Normal Records:** {result.normal_count:,}",
        f"- **Anomalies Detected:** {result.anomaly_count:,} ({result.anomaly_rate_pct:.2f}%)",
        f"- **Network Health Score:** {result.health_score:.1f} / 100 ({result.health_status})",
        "",
        "## 2. Average Network Telemetry Metrics",
    ]

    for col in result.selected_features:
        if col in df.columns:
            label = METRIC_LABELS.get(col, col)
            lines.append(
                f"- **{label}:** mean = {df[col].mean():.2f}, median = {df[col].median():.2f}, "
                f"min = {df[col].min():.2f}, max = {df[col].max():.2f}"
            )

    lines.extend(
        [
            "",
            "## 3. Isolation Forest Model Configuration",
            f"- **Selected Features:** {', '.join(result.selected_features)}",
            f"- **n_estimators:** {result.params['n_estimators']}",
            f"- **contamination:** {result.params['contamination']}",
            f"- **max_samples:** {result.params['max_samples']}",
            f"- **StandardScaler Applied:** {result.params['use_scaling']}",
            "",
            f"> {ANOMALY_DISCLAIMER}",
        ]
    )

    if result.evaluation_metrics:
        em = result.evaluation_metrics
        lines.extend(
            [
                "",
                "## 4. Model Evaluation (Simulated Ground-Truth Labels)",
                f"- **Accuracy:** {em['accuracy']:.4f}",
                f"- **Precision:** {em['precision']:.4f}",
                f"- **Recall:** {em['recall']:.4f}",
                f"- **F1-Score:** {em['f1_score']:.4f}",
                f"- **ROC-AUC:** {em['roc_auc']:.4f}",
                f"- **Confusion Matrix:** TN={em['confusion_matrix']['tn']}, "
                f"FP={em['confusion_matrix']['fp']}, FN={em['confusion_matrix']['fn']}, "
                f"TP={em['confusion_matrix']['tp']}",
            ]
        )

    if result.top_deviating_features:
        lines.extend(["", "## 5. Most Frequently Deviating Metrics"])
        for feat, count in result.top_deviating_features.items():
            lines.append(f"- **{feat}:** {count} flagged record(s)")

    if readiness:
        lines.extend(
            [
                "",
                "## 6. 6G-Ready Predictive Readiness Overview",
                f"- **Readiness Score:** {readiness['composite_score']:.1f} / 100",
                f"- **Tier:** {readiness['readiness_tier']}",
                "",
                "**Observations & Recommendations:**",
            ]
        )
        for rec in readiness.get("recommendations", []):
            lines.append(f"- {rec}")

    if alerts_df is not None and not alerts_df.empty:
        lines.extend(["", "## 7. Top High-Risk Alerts"])
        for _, r in alerts_df.head(10).iterrows():
            lines.append(
                f"- `{r['alert_id']}` | **{r['severity']}** (Score {r['risk_score']:.1f}) | "
                f"{r['timestamp']} | {r['node_id']} ({r['network_slice']}) — {r['primary_metric']}"
            )

    return "\n".join(lines) + "\n"


def _save_pdf_charts(df: pd.DataFrame, temp_dir: Path) -> list[Path]:
    """Generate clean Matplotlib PNG charts to embed inside the PDF report."""
    paths: list[Path] = []
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#CBD5E1"})

    # Chart 1: Latency & Throughput Timeline with Anomalies
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.3), sharex=True)
    ts = pd.to_datetime(df["timestamp"])
    anom = df[df["predicted_anomaly"] == 1]
    ts_anom = pd.to_datetime(anom["timestamp"]) if not anom.empty else []

    if "throughput_mbps" in df.columns:
        axes[0].plot(ts, df["throughput_mbps"], color="#0284C7", linewidth=0.9, label="Throughput (Mbps)")
        if not anom.empty:
            axes[0].scatter(ts_anom, anom["throughput_mbps"], color="#E11D48", s=11, zorder=4, label="Anomaly")
        axes[0].set_ylabel("Mbps")
        axes[0].set_title("Network Throughput Over Time with Detected Anomalies")
        axes[0].grid(alpha=0.25)
        axes[0].legend(loc="upper right", fontsize=7.5)

    if "latency_ms" in df.columns:
        axes[1].plot(ts, df["latency_ms"], color="#4F46E5", linewidth=0.9, label="Latency (ms)")
        if not anom.empty:
            axes[1].scatter(ts_anom, anom["latency_ms"], color="#E11D48", s=11, zorder=4, label="Anomaly")
        axes[1].set_ylabel("ms")
        axes[1].set_title("Network Latency Over Time with Detected Anomalies")
        axes[1].grid(alpha=0.25)
        axes[1].legend(loc="upper right", fontsize=7.5)

    fig.autofmt_xdate()
    fig.tight_layout()
    chart1 = temp_dir / "timeline.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)
    paths.append(chart1)

    # Chart 2: Risk Score Histogram & Classification Counts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.8))
    normal_scores = df.loc[df["predicted_anomaly"] == 0, "anomaly_risk_score"]
    anom_scores = df.loc[df["predicted_anomaly"] == 1, "anomaly_risk_score"]
    ax1.hist(normal_scores, bins=25, color="#0284C7", alpha=0.75, label="Normal")
    if len(anom_scores) > 0:
        ax1.hist(anom_scores, bins=18, color="#E11D48", alpha=0.80, label="Anomaly")
    ax1.set_title("Anomaly Risk Score Distribution")
    ax1.set_xlabel("Risk Score (0-100)")
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=7.5)
    ax1.grid(alpha=0.25)

    counts = [int((df["predicted_anomaly"] == 0).sum()), int((df["predicted_anomaly"] == 1).sum())]
    ax2.bar(["Normal", "Anomaly"], counts, color=["#16A34A", "#E11D48"], width=0.55)
    ax2.set_title("Normal vs Anomaly Count")
    ax2.set_ylabel("Records")
    for idx, val in enumerate(counts):
        ax2.text(idx, val + max(counts) * 0.02, f"{val:,}", ha="center", va="bottom", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    chart2 = temp_dir / "scores.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    paths.append(chart2)

    return paths


class _ReportPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(71, 85, 105)
        self.cell(0, 6, _pdf_safe("AI-5G/6G NetGuard | Network Monitoring & Anomaly Detection Report"), align="L")
        self.ln(4)
        self.set_draw_color(203, 213, 225)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            8,
            _pdf_safe(f"Educational Simulation Report  |  Page {self.page_no()} / {{nb}}"),
            align="C",
        )


def generate_pdf_report(
    result: AnomalyDetectionResult,
    dataset_name: str,
    alerts_df: pd.DataFrame | None = None,
    readiness: dict | None = None,
) -> bytes:
    """Generate a professionally styled PDF analysis report with embedded charts."""
    pdf = _ReportPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title banner
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, _pdf_safe(APP_FULL_TITLE), fill=True, align="L")
    pdf.ln(3)

    # Metadata bar
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, _pdf_safe(f"Dataset: {dataset_name}   |   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.multi_cell(0, 5, _pdf_safe(EDUCATIONAL_DISCLAIMER), fill=True)
    pdf.ln(4)

    # KPI Summary Cards row
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, "1. Executive KPI Summary", new_x="LMARGIN", new_y="NEXT")

    kpis = [
        ("Total Records", f"{result.total_records:,}"),
        ("Normal Records", f"{result.normal_count:,}"),
        ("Anomalies", f"{result.anomaly_count:,} ({result.anomaly_rate_pct:.1f}%)"),
        ("Health Score", f"{result.health_score:.1f}/100"),
    ]
    col_w = 47.5
    pdf.set_draw_color(203, 213, 225)
    y_start = pdf.get_y()
    for i, (label, val) in enumerate(kpis):
        x = 10 + i * col_w
        pdf.set_xy(x, y_start)
        pdf.set_fill_color(248, 250, 252)
        pdf.rect(x, y_start, col_w - 2, 16, style="DF")
        pdf.set_xy(x + 2, y_start + 2)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(col_w - 6, 5, _pdf_safe(label))
        pdf.set_xy(x + 2, y_start + 8)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w - 6, 6, _pdf_safe(val))
    pdf.set_y(y_start + 20)

    # Average Telemetry Metrics Table
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, "2. Telemetry Metric Statistics", new_x="LMARGIN", new_y="NEXT")

    pdf.set_fill_color(226, 232, 240)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 8.5)
    widths = [66, 30, 30, 30, 34]
    headers = ["Metric", "Mean", "Median", "Min", "Max"]
    for w, h in zip(widths, headers):
        pdf.cell(w, 6.5, h, border=1, fill=True, align="C" if h != "Metric" else "L")
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.5)
    df = result.result_df
    for col in result.selected_features:
        if col not in df.columns:
            continue
        vals = [
            METRIC_LABELS.get(col, col),
            f"{df[col].mean():.2f}",
            f"{df[col].median():.2f}",
            f"{df[col].min():.2f}",
            f"{df[col].max():.2f}",
        ]
        for w, v in zip(widths, vals):
            pdf.cell(w, 6, _pdf_safe(v), border=1, align="L" if v == vals[0] else "C")
        pdf.ln()
    pdf.ln(3)

    # ML Configuration & Evaluation
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, "3. Isolation Forest Model & Evaluation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        0,
        5,
        _pdf_safe(
            f"Features: {', '.join(result.selected_features)} | "
            f"Estimators: {result.params['n_estimators']} | "
            f"Contamination: {result.params['contamination']} | "
            f"Scaling: {'StandardScaler' if result.params['use_scaling'] else 'None'}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    if result.evaluation_metrics:
        em = result.evaluation_metrics
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            0,
            5,
            _pdf_safe(
                f"Evaluation (Simulated Labels): Accuracy={em['accuracy']:.3f}, "
                f"Precision={em['precision']:.3f}, Recall={em['recall']:.3f}, "
                f"F1={em['f1_score']:.3f}, ROC-AUC={em['roc_auc']:.3f} | "
                f"TN={em['confusion_matrix']['tn']}, FP={em['confusion_matrix']['fp']}, "
                f"FN={em['confusion_matrix']['fn']}, TP={em['confusion_matrix']['tp']}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(71, 85, 105)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 4.5, _pdf_safe(ANOMALY_DISCLAIMER), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Embedded Matplotlib charts
    with tempfile.TemporaryDirectory() as tmp:
        chart_paths = _save_pdf_charts(df, Path(tmp))
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(2, 132, 199)
        pdf.cell(0, 7, "4. Visual Performance & Anomaly Analysis", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(chart_paths[0]), x=10, w=190)
        pdf.ln(3)
        if pdf.get_y() > 210:
            pdf.add_page()
        pdf.image(str(chart_paths[1]), x=10, w=190)
        pdf.ln(4)

    # 6G Readiness & Observations
    if readiness:
        if pdf.get_y() > 220:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(2, 132, 199)
        pdf.cell(0, 7, "5. 6G-Ready Predictive Readiness & Observations", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            0,
            5,
            _pdf_safe(
                f"Composite Readiness Score: {readiness['composite_score']:.1f}/100 ({readiness['readiness_tier']})"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        for rec in readiness.get("recommendations", []):
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 5, _pdf_safe(f"* {rec}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    # Top Alerts Table
    if alerts_df is not None and not alerts_df.empty:
        if pdf.get_y() > 210:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(2, 132, 199)
        pdf.cell(0, 7, "6. Top Detected Alerts (Highest Risk)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_fill_color(226, 232, 240)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 8)
        aw = [24, 34, 19, 18, 17, 78]
        ah = ["Alert ID", "Timestamp", "Node", "Severity", "Risk", "Primary Deviating Metric"]
        for w, h in zip(aw, ah):
            pdf.cell(w, 6, h, border=1, fill=True, align="C")
        pdf.ln()

        pdf.set_font("Helvetica", "", 7.5)
        for _, r in alerts_df.head(12).iterrows():
            row_vals = [
                r["alert_id"],
                r["timestamp"],
                r["node_id"],
                r["severity"],
                f"{r['risk_score']:.1f}",
                r["primary_metric"],
            ]
            for w, v in zip(aw, row_vals):
                pdf.cell(w, 5.5, _pdf_safe(v), border=1, align="C" if v != row_vals[-1] else "L")
            pdf.ln()

    output = pdf.output()
    if isinstance(output, (bytes, bytearray)):
        return bytes(output)
    return bytes(BytesIO(output.encode("latin-1")).getvalue())

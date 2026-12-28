"""AI-5G/6G NetGuard — Complete Streamlit Web Application.

AI-Powered Intelligent 5G Network Monitoring, Anomaly Detection
and 6G-Ready Predictive Analysis System (Educational Simulation).
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from data.generate_sample_data import generate_simulated_5g_dataset
from src.alerts import DEFAULT_ALERT_MESSAGE, generate_alerts_from_results
from src.config import (
    ANOMALY_DISCLAIMER,
    APP_FULL_TITLE,
    APP_TITLE,
    APP_VERSION,
    CORE_METRIC_COLUMNS,
    DEFAULT_ISOLATION_FOREST_PARAMS,
    EDUCATIONAL_DISCLAIMER,
    METRIC_LABELS,
    PAGES,
    SAMPLE_DATA_PATH,
)
from src.data_loader import (
    get_sample_csv_bytes,
    load_sample_dataset,
    read_csv_safely,
    validate_and_preprocess,
)
from src.database import (
    get_alerts_for_run,
    get_analysis_history,
    init_db,
    save_analysis_run,
    update_alert_status,
)
from src.ml_engine import run_isolation_forest
from src.predictive_6g import evaluate_6g_readiness, forecast_metric_trend
from src.reports import (
    export_anomalies_csv,
    export_full_results_csv,
    generate_pdf_report,
    generate_summary_markdown,
)
from src.ui_components import (
    inject_custom_css,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
    render_severity_badge,
)
from src.visualizations import (
    build_anomaly_scatter,
    build_confusion_matrix_chart,
    build_correlation_heatmap,
    build_forecast_chart,
    build_health_gauge,
    build_metric_distribution,
    build_normal_vs_anomaly_pie,
    build_readiness_radar,
    build_score_histogram,
    build_slice_or_node_bar,
    build_timeseries_with_anomalies,
)


st.set_page_config(
    page_title=f"{APP_TITLE} | 5G/6G AI Network Monitor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _run_pipeline_on_dataframe(
    clean_df: pd.DataFrame,
    dataset_name: str,
    selected_features: list[str] | None = None,
    contamination: float = DEFAULT_ISOLATION_FOREST_PARAMS["contamination"],
    n_estimators: int = DEFAULT_ISOLATION_FOREST_PARAMS["n_estimators"],
    use_scaling: bool = True,
    random_state: int = DEFAULT_ISOLATION_FOREST_PARAMS["random_state"],
    persist_to_db: bool = True,
) -> None:
    """Run Isolation Forest, alert generation, 6G readiness, and SQLite persistence."""
    available = [c for c in CORE_METRIC_COLUMNS if c in clean_df.columns]
    features = [f for f in (selected_features or available) if f in available]
    if len(features) < 2:
        features = available

    ml_result = run_isolation_forest(
        clean_df,
        selected_features=features,
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        use_scaling=use_scaling,
    )
    alerts_df = generate_alerts_from_results(ml_result.result_df, ml_result.feature_baselines)
    readiness = evaluate_6g_readiness(ml_result.result_df)

    st.session_state["clean_df"] = clean_df
    st.session_state["dataset_name"] = dataset_name
    st.session_state["ml_result"] = ml_result
    st.session_state["alerts_df"] = alerts_df
    st.session_state["readiness"] = readiness

    if persist_to_db:
        run_id = save_analysis_run(
            dataset_name=dataset_name,
            total_records=ml_result.total_records,
            normal_count=ml_result.normal_count,
            anomaly_count=ml_result.anomaly_count,
            anomaly_rate_pct=ml_result.anomaly_rate_pct,
            health_score=ml_result.health_score,
            selected_features=ml_result.selected_features,
            params=ml_result.params,
            alerts_df=alerts_df,
            evaluation_metrics=ml_result.evaluation_metrics,
        )
        st.session_state["current_run_id"] = run_id


def _ensure_initialized() -> None:
    """Initialize session state and load the simulated 5G dataset on first visit."""
    init_db()
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = True
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    if "ml_result" not in st.session_state:
        with st.spinner("Loading simulated 5G network dataset & training Isolation Forest..."):
            df, report = load_sample_dataset(imputation_strategy="median")
            st.session_state["validation_report"] = report
            _run_pipeline_on_dataframe(
                df,
                dataset_name="simulated_5g_network_data.csv (Built-in Sample)",
                persist_to_db=True,
            )


def _navigate_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name


def _render_sidebar() -> str:
    """Render navigation sidebar, theme switch, and quick dataset status."""
    with st.sidebar:
        st.markdown(f'<div class="brand-title">📡 {APP_TITLE}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="brand-sub">5G Monitoring & 6G-Ready AI • v{APP_VERSION}</div>',
            unsafe_allow_html=True,
        )

        dark_mode = st.toggle("Dark Mode", value=st.session_state.get("dark_mode", True))
        st.session_state["dark_mode"] = dark_mode

        st.divider()
        page_names = [p[0] for p in PAGES]
        page_icons = {p[0]: p[1] for p in PAGES}
        current_idx = (
            page_names.index(st.session_state["nav_page"])
            if st.session_state.get("nav_page") in page_names
            else 0
        )

        selected = st.radio(
            "Navigation",
            options=page_names,
            index=current_idx,
            format_func=lambda name: f"{page_icons.get(name, '')}  {name}",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.divider()
        ml_res = st.session_state.get("ml_result")
        ds_name = st.session_state.get("dataset_name", "None")
        if ml_res is not None:
            st.caption("**Active Dataset**")
            st.caption(f"📄 {ds_name}")
            st.caption(
                f"Records: **{ml_res.total_records:,}** | "
                f"Anomalies: **{ml_res.anomaly_count:,}** ({ml_res.anomaly_rate_pct:.1f}%)"
            )
            st.caption(f"Health Score: **{ml_res.health_score:.1f}/100**")

        if st.button("🔄 Reload Sample Dataset", use_container_width=True):
            with st.spinner("Reloading simulated dataset..."):
                df, report = load_sample_dataset()
                st.session_state["validation_report"] = report
                _run_pipeline_on_dataframe(
                    df,
                    dataset_name="simulated_5g_network_data.csv (Built-in Sample)",
                    persist_to_db=True,
                )
            st.rerun()

    return selected


# ---------------------------------------------------------------------------
# PAGE 1: HOME
# ---------------------------------------------------------------------------
def page_home(dark_mode: bool) -> None:
    st.markdown(
        f"""
        <div class="hero-box">
            <span class="hero-badge">Final-Year Engineering Project • Educational Simulation</span>
            <h1>{APP_FULL_TITLE}</h1>
            <p>
                An end-to-end Python &amp; Machine Learning web platform for monitoring 5G telemetry
                (throughput, latency, packet loss, traffic volume, signal strength, and bandwidth usage),
                detecting unusual network patterns with <strong>Isolation Forest</strong>, and forecasting
                short-term trends against <strong>6G IMT-2030</strong> readiness benchmarks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_disclaimer_banner(anomaly_note=False)

    col_cta1, col_cta2, col_cta3, col_cta4 = st.columns(4)
    with col_cta1:
        st.button("📊 Open Dashboard", type="primary", use_container_width=True, on_click=_navigate_to, args=("Dashboard",))
    with col_cta2:
        st.button("📁 Upload CSV Dataset", use_container_width=True, on_click=_navigate_to, args=("Upload Network Dataset",))
    with col_cta3:
        st.button("🤖 Run AI Detection", use_container_width=True, on_click=_navigate_to, args=("AI Anomaly Detection",))
    with col_cta4:
        st.button("📄 Download Reports", use_container_width=True, on_click=_navigate_to, args=("Reports",))

    st.markdown("### Core System Capabilities")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>📡 5G Telemetry Monitoring</h4>
                <p>Tracks throughput, latency, packet loss, traffic volume, signal strength, and bandwidth utilization across simulated gNB nodes and network slices.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🤖 Isolation Forest AI</h4>
                <p>Unsupervised anomaly detection with StandardScaler preprocessing, risk scoring (0–100), statistical deviation explanations, and evaluation metrics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>🔮 6G-Ready Predictive View</h4>
                <p>Ridge regression time-series trend forecasting and preparedness scoring compared against illustrative IMT-2030 (6G) target KPIs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="info-card">
                <h4>🚨 Alerts &amp; PDF Reports</h4>
                <p>Automated investigation alerts persisted in SQLite, plus one-click CSV, Markdown, and chart-embedded PDF report downloads.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    ml_res = st.session_state["ml_result"]
    st.markdown("### Current Session Snapshot")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active Dataset", st.session_state["dataset_name"].split(" (")[0], "Simulated / Uploaded CSV")
    with k2:
        render_kpi_card("Records Analysed", f"{ml_res.total_records:,}", f"{ml_res.normal_count:,} normal records")
    with k3:
        render_kpi_card("Anomalies Flagged", f"{ml_res.anomaly_count:,}", f"{ml_res.anomaly_rate_pct:.2f}% of records", "#F43F5E")
    with k4:
        render_kpi_card("Network Health", f"{ml_res.health_score:.1f} / 100", ml_res.health_status, "#22C55E")


# ---------------------------------------------------------------------------
# PAGE 2: DASHBOARD
# ---------------------------------------------------------------------------
def page_dashboard(dark_mode: bool) -> None:
    render_page_header(
        "Network Operations Dashboard",
        "Executive overview of simulated 5G telemetry, Isolation Forest anomaly detections, and network health.",
    )
    render_disclaimer_banner(anomaly_note=False)

    ml_res = st.session_state["ml_result"]
    df = ml_res.result_df
    alerts_df = st.session_state["alerts_df"]

    if ml_res.anomaly_count > 0:
        st.warning(
            f"🚨 {DEFAULT_ALERT_MESSAGE} "
            f"({ml_res.anomaly_count:,} anomalous record(s) flagged out of {ml_res.total_records:,}.)"
        )

    # Primary KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Records Analysed", f"{ml_res.total_records:,}", st.session_state["dataset_name"])
    with c2:
        render_kpi_card("Normal Records", f"{ml_res.normal_count:,}", f"{100 - ml_res.anomaly_rate_pct:.2f}% within baseline", "#22C55E")
    with c3:
        render_kpi_card("Anomalies Detected", f"{ml_res.anomaly_count:,}", f"{ml_res.anomaly_rate_pct:.2f}% flagged by AI", "#F43F5E")
    with c4:
        render_kpi_card("Network Health Score", f"{ml_res.health_score:.1f} / 100", ml_res.health_status, "#38BDF8")

    # Secondary Average Metric KPI Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        avg_tp = df["throughput_mbps"].mean() if "throughput_mbps" in df.columns else 0.0
        render_kpi_card("Average Throughput", f"{avg_tp:.1f} Mbps", "Downlink simulated rate")
    with m2:
        avg_lat = df["latency_ms"].mean() if "latency_ms" in df.columns else 0.0
        render_kpi_card("Average Latency", f"{avg_lat:.2f} ms", "Round-trip simulated delay")
    with m3:
        avg_loss = df["packet_loss_pct"].mean() if "packet_loss_pct" in df.columns else 0.0
        render_kpi_card("Average Packet Loss", f"{avg_loss:.3f} %", "Packet drop percentage")
    with m4:
        avg_bw = df["bandwidth_usage_pct"].mean() if "bandwidth_usage_pct" in df.columns else 0.0
        render_kpi_card("Avg Bandwidth Usage", f"{avg_bw:.1f} %", "Spectrum / PRB utilization")

    # Health Gauge & Classification Donut
    g_col1, g_col2 = st.columns([1.15, 1])
    with g_col1:
        st.plotly_chart(
            build_health_gauge(ml_res.health_score, ml_res.health_status, dark_mode=dark_mode),
            use_container_width=True,
        )
    with g_col2:
        st.plotly_chart(
            build_normal_vs_anomaly_pie(ml_res.normal_count, ml_res.anomaly_count, dark_mode=dark_mode),
            use_container_width=True,
        )

    # Interactive Time-Series Chart
    available_metrics = [c for c in CORE_METRIC_COLUMNS if c in df.columns]
    selected_metric = st.selectbox(
        "Select Telemetry Metric to Inspect Over Time",
        options=available_metrics,
        format_func=lambda c: METRIC_LABELS.get(c, c),
    )
    st.plotly_chart(
        build_timeseries_with_anomalies(df, selected_metric, dark_mode=dark_mode, height=390),
        use_container_width=True,
    )

    # Anomaly History & SQLite Run Log
    tab_anom, tab_runs = st.tabs(["Recent Detected Anomalies", "Analysis Run History (SQLite)"])
    with tab_anom:
        if alerts_df is not None and not alerts_df.empty:
            st.dataframe(
                alerts_df[
                    ["alert_id", "timestamp", "node_id", "network_slice", "severity", "risk_score", "primary_metric", "affected_readings"]
                ].head(25),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No anomalies flagged in the current run.")

    with tab_runs:
        history_df = get_analysis_history(limit=15)
        if not history_df.empty:
            st.dataframe(history_df, use_container_width=True, hide_index=True)
        else:
            st.info("No saved runs yet.")


# ---------------------------------------------------------------------------
# PAGE 3: UPLOAD NETWORK DATASET
# ---------------------------------------------------------------------------
def page_upload_dataset(dark_mode: bool) -> None:
    render_page_header(
        "Upload & Validate Network Dataset",
        "Upload your own CSV telemetry file, download the bundled simulated dataset, or generate a custom synthetic dataset.",
    )
    render_disclaimer_banner(anomaly_note=False)

    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="⬇️ Download Sample 5G CSV (1,500 rows)",
            data=get_sample_csv_bytes(),
            file_name="simulated_5g_network_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_info:
        st.info(
            "Required columns: **throughput**, **latency**, and **packet_loss** (flexible header aliases supported). "
            "Optional columns: `timestamp`, `traffic_volume_mb`, `signal_strength_dbm`, `bandwidth_usage_pct`, `node_id`, `network_slice`, `is_anomaly`."
        )

    st.markdown("### 1. Upload CSV Telemetry File")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        imputation_strategy = st.selectbox(
            "Missing Value Imputation Strategy",
            options=["median", "mean", "ffill"],
            help="How missing numeric telemetry cells are handled during preprocessing.",
        )
    with p_col2:
        remove_dups = st.checkbox("Remove duplicate rows automatically", value=True)

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        if st.button("🚀 Validate, Preprocess & Analyse Uploaded CSV", type="primary"):
            try:
                with st.spinner("Validating CSV and running Isolation Forest..."):
                    raw_df = read_csv_safely(uploaded_file.getvalue())
                    clean_df, report = validate_and_preprocess(
                        raw_df,
                        imputation_strategy=imputation_strategy,
                        remove_duplicates=remove_dups,
                    )
                    st.session_state["validation_report"] = report
                    if not report.is_valid:
                        for err in report.errors:
                            st.error(err)
                    else:
                        _run_pipeline_on_dataframe(clean_df, dataset_name=uploaded_file.name, persist_to_db=True)
                        st.success(
                            f"Successfully loaded '{uploaded_file.name}' ({report.row_count:,} records) and updated AI predictions!"
                        )
            except Exception as exc:
                st.error(f"Failed to process uploaded CSV: {exc}")

    with st.expander("2. Generate Custom Simulated 5G Dataset (Educational)", expanded=False):
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            num_rows = st.number_input("Number of Records", min_value=1000, max_value=5000, value=1500, step=250)
        with s_col2:
            anom_rate = st.slider("Simulated Anomaly Rate", min_value=0.02, max_value=0.20, value=0.06, step=0.01)
        with s_col3:
            seed_val = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

        if st.button("⚡ Generate & Load Simulated Dataset"):
            with st.spinner("Generating synthetic 5G telemetry and running Isolation Forest..."):
                sim_df = generate_simulated_5g_dataset(
                    num_records=int(num_rows),
                    seed=int(seed_val),
                    anomaly_rate=float(anom_rate),
                    include_missing_values=True,
                )
                clean_df, report = validate_and_preprocess(sim_df, imputation_strategy=imputation_strategy)
                st.session_state["validation_report"] = report
                _run_pipeline_on_dataframe(
                    clean_df,
                    dataset_name=f"simulated_custom_{int(num_rows)}rows.csv",
                    persist_to_db=True,
                )
            st.success(f"Generated and analysed {len(clean_df):,} simulated records!")

    # Validation Report & Data Preview
    report = st.session_state.get("validation_report")
    clean_df = st.session_state.get("clean_df")
    if report is not None:
        st.markdown("### 3. Data Validation & Preprocessing Summary")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card("Valid Rows", f"{report.row_count:,}", f"{report.duplicate_rows_removed} duplicates removed")
        with r2:
            render_kpi_card("Mapped Metrics", f"{len(report.available_metrics)}", ", ".join(report.available_metrics[:3]) + "...")
        with r3:
            render_kpi_card("Missing Values Fixed", f"{report.missing_values_imputed}", f"Strategy: {report.imputation_strategy}")
        with r4:
            render_kpi_card("Ground-Truth Labels", "Present" if report.has_ground_truth else "Not Present", "Used only for evaluation")

        for w in report.warnings:
            st.warning(w)

    if clean_df is not None and not clean_df.empty:
        st.markdown("### 4. Dataset Preview (First 50 Preprocessed Rows)")
        st.dataframe(clean_df.head(50), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 4: AI ANOMALY DETECTION
# ---------------------------------------------------------------------------
def page_ai_detection(dark_mode: bool) -> None:
    render_page_header(
        "AI Anomaly Detection (Isolation Forest)",
        "Configure features and hyperparameters, train the Isolation Forest model, inspect anomaly scores, and evaluate performance.",
    )
    render_disclaimer_banner(anomaly_note=True)

    clean_df = st.session_state["clean_df"]
    available_metrics = [c for c in CORE_METRIC_COLUMNS if c in clean_df.columns]
    current_res = st.session_state["ml_result"]

    with st.form("isolation_forest_form"):
        st.markdown("#### Model Hyperparameters & Feature Selection")
        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            selected_features = st.multiselect(
                "Select Telemetry Features for Training (minimum 2)",
                options=available_metrics,
                default=[f for f in current_res.selected_features if f in available_metrics],
                format_func=lambda c: METRIC_LABELS.get(c, c),
            )
        with f_col2:
            use_scaling = st.checkbox("Apply StandardScaler", value=current_res.params.get("use_scaling", True))
            random_state = st.number_input("Random Seed", min_value=0, max_value=9999, value=int(current_res.params.get("random_state", 42)))

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            contamination = st.slider(
                "Contamination (Expected Anomaly Proportion)",
                min_value=0.01,
                max_value=0.25,
                value=float(current_res.params.get("contamination", 0.06)),
                step=0.005,
            )
        with p_col2:
            n_estimators = st.slider(
                "Number of Trees (n_estimators)",
                min_value=50,
                max_value=500,
                value=int(current_res.params.get("n_estimators", 200)),
                step=25,
            )

        submitted = st.form_submit_button("🤖 Train & Run Isolation Forest", type="primary")
        if submitted:
            if len(selected_features) < 2:
                st.error("Please select at least 2 numeric telemetry features.")
            else:
                with st.spinner("Training Isolation Forest and scoring telemetry records..."):
                    _run_pipeline_on_dataframe(
                        clean_df,
                        dataset_name=st.session_state["dataset_name"],
                        selected_features=selected_features,
                        contamination=contamination,
                        n_estimators=n_estimators,
                        use_scaling=use_scaling,
                        random_state=int(random_state),
                        persist_to_db=True,
                    )
                st.success("Isolation Forest training and scoring completed!")

    ml_res = st.session_state["ml_result"]
    res_df = ml_res.result_df

    # Summary KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Features Used", f"{len(ml_res.selected_features)}", "Standardized" if ml_res.params["use_scaling"] else "Unscaled")
    with k2:
        render_kpi_card("Normal Classified", f"{ml_res.normal_count:,}", "Label = 1")
    with k3:
        render_kpi_card("Anomalies Flagged", f"{ml_res.anomaly_count:,}", f"{ml_res.anomaly_rate_pct:.2f}% (Label = -1)", "#F43F5E")
    with k4:
        max_risk = float(res_df["anomaly_risk_score"].max()) if not res_df.empty else 0.0
        render_kpi_card("Peak Risk Score", f"{max_risk:.1f} / 100", "Normalized decision score")

    # Scatter & Score Histogram
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        x_col = st.selectbox("Scatter X-Axis", options=ml_res.selected_features, index=0, format_func=lambda c: METRIC_LABELS.get(c, c))
    with sc_col2:
        y_default = 1 if len(ml_res.selected_features) > 1 else 0
        y_col = st.selectbox("Scatter Y-Axis", options=ml_res.selected_features, index=y_default, format_func=lambda c: METRIC_LABELS.get(c, c))

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(build_anomaly_scatter(res_df, x_col, y_col, dark_mode=dark_mode), use_container_width=True)
    with ch2:
        st.plotly_chart(build_score_histogram(res_df, dark_mode=dark_mode), use_container_width=True)

    # Model Evaluation (if simulated/labelled ground truth exists)
    if ml_res.evaluation_metrics:
        em = ml_res.evaluation_metrics
        st.markdown("### Model Evaluation (Against Simulated Ground-Truth Labels)")
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            render_kpi_card("Accuracy", f"{em['accuracy']:.3f}")
        with e2:
            render_kpi_card("Precision", f"{em['precision']:.3f}")
        with e3:
            render_kpi_card("Recall", f"{em['recall']:.3f}")
        with e4:
            render_kpi_card("F1-Score", f"{em['f1_score']:.3f}")
        with e5:
            render_kpi_card("ROC-AUC", f"{em['roc_auc']:.3f}")

        cm_col, dev_col = st.columns(2)
        with cm_col:
            st.plotly_chart(build_confusion_matrix_chart(em["confusion_matrix"], dark_mode=dark_mode), use_container_width=True)
        with dev_col:
            st.markdown("#### Top Deviating Metrics in Flagged Records")
            if ml_res.top_deviating_features:
                dev_df = pd.DataFrame(
                    [{"Metric": k, "Flagged Count": v} for k, v in ml_res.top_deviating_features.items()]
                )
                st.dataframe(dev_df, use_container_width=True, hide_index=True)

    # Flagged Anomalies Table
    st.markdown("### Flagged Anomalous Records")
    anom_rows = res_df[res_df["predicted_anomaly"] == 1].sort_values("anomaly_risk_score", ascending=False)
    if anom_rows.empty:
        st.info("No anomalous records were flagged with the current parameters.")
    else:
        display_cols = [
            c for c in [
                "timestamp", "node_id", "network_slice", "severity", "anomaly_risk_score",
                "primary_deviating_metric", "throughput_mbps", "latency_ms", "packet_loss_pct",
                "bandwidth_usage_pct", "deviation_details",
            ] if c in anom_rows.columns
        ]
        st.dataframe(anom_rows[display_cols].head(100), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: NETWORK MONITORING
# ---------------------------------------------------------------------------
def page_network_monitoring(dark_mode: bool) -> None:
    render_page_header(
        "Simulated 5G Network Monitoring",
        "Inspect multi-metric telemetry streams, filter by 5G gNB node or network slice, and review node/slice anomaly rates.",
    )
    render_disclaimer_banner(anomaly_note=False)

    df = st.session_state["ml_result"].result_df.copy()

    f1, f2, f3 = st.columns(3)
    with f1:
        nodes = ["All"] + sorted(df["node_id"].dropna().unique().tolist())
        sel_node = st.selectbox("Filter by 5G Node (gNB)", options=nodes)
    with f2:
        slices = ["All"] + sorted(df["network_slice"].dropna().unique().tolist())
        sel_slice = st.selectbox("Filter by Network Slice", options=slices)
    with f3:
        window_size = st.slider("Telemetry Window (Latest N Records)", min_value=50, max_value=len(df), value=min(400, len(df)), step=50)

    filtered = df.copy()
    if sel_node != "All":
        filtered = filtered[filtered["node_id"] == sel_node]
    if sel_slice != "All":
        filtered = filtered[filtered["network_slice"] == sel_slice]
    filtered = filtered.tail(window_size)

    if filtered.empty:
        st.warning("No records match the selected node/slice filter.")
        return

    # Multi-metric charts (2x2 grid)
    available = [c for c in CORE_METRIC_COLUMNS if c in filtered.columns]
    for i in range(0, len(available), 2):
        cols = st.columns(2)
        for j, col_container in enumerate(cols):
            if i + j < len(available):
                metric = available[i + j]
                with col_container:
                    st.plotly_chart(
                        build_timeseries_with_anomalies(filtered, metric, dark_mode=dark_mode, height=310),
                        use_container_width=True,
                    )

    # Node & Slice Anomaly Breakdown
    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(build_slice_or_node_bar(df, "node_id", dark_mode=dark_mode), use_container_width=True)
    with b2:
        st.plotly_chart(build_slice_or_node_bar(df, "network_slice", dark_mode=dark_mode), use_container_width=True)

    st.markdown("### Latest Telemetry Feed Snapshot")
    feed_cols = [
        c for c in [
            "timestamp", "node_id", "network_slice", "throughput_mbps", "latency_ms",
            "packet_loss_pct", "traffic_volume_mb", "signal_strength_dbm",
            "bandwidth_usage_pct", "prediction_label", "anomaly_risk_score",
        ] if c in filtered.columns
    ]
    st.dataframe(filtered[feed_cols].tail(30).iloc[::-1], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: NETWORK ANALYTICS & 6G PREDICTIVE ANALYSIS
# ---------------------------------------------------------------------------
def page_network_analytics(dark_mode: bool) -> None:
    render_page_header(
        "Network Analytics & 6G-Ready Predictive Analysis",
        "Statistical distributions, metric correlations, short-horizon trend forecasting, and IMT-2030 (6G) readiness evaluation.",
    )
    render_disclaimer_banner(anomaly_note=False)

    df = st.session_state["ml_result"].result_df
    available = [c for c in CORE_METRIC_COLUMNS if c in df.columns]

    tab_stats, tab_6g = st.tabs(["📊 Statistical & Correlation Analytics", "🔮 6G-Ready Predictive Forecasting & Readiness"])

    with tab_stats:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.plotly_chart(build_correlation_heatmap(df, available, dark_mode=dark_mode), use_container_width=True)
        with c2:
            dist_metric = st.selectbox(
                "Select Metric for Distribution Analysis",
                options=available,
                format_func=lambda c: METRIC_LABELS.get(c, c),
            )
            st.plotly_chart(build_metric_distribution(df, dist_metric, dark_mode=dark_mode), use_container_width=True)

        st.markdown("#### Descriptive Statistics Summary")
        desc = df[available].describe().T.round(3)
        desc.index = [METRIC_LABELS.get(idx, idx) for idx in desc.index]
        st.dataframe(desc, use_container_width=True)

    with tab_6g:
        st.markdown("#### Short-Horizon Metric Trend Forecast (Ridge Regression)")
        fc1, fc2 = st.columns([2, 1])
        with fc1:
            fc_metric = st.selectbox(
                "Metric to Forecast",
                options=available,
                format_func=lambda c: METRIC_LABELS.get(c, c),
                key="fc_metric_select",
            )
        with fc2:
            horizon = st.slider("Forecast Horizon (Hours)", min_value=6, max_value=48, value=24, step=6)

        try:
            fc_obj = forecast_metric_trend(df, metric=fc_metric, horizon_steps=horizon, resample_freq="1h")
            fk1, fk2, fk3 = st.columns(3)
            with fk1:
                render_kpi_card("Trend Direction", fc_obj["trend_direction"], f"Slope: {fc_obj['slope_per_hour']:+.4f} / hr")
            with fk2:
                render_kpi_card("Projected Change", f"{fc_obj['projected_change_pct']:+.2f}%", f"Next {horizon} hours vs historical mean")
            with fk3:
                render_kpi_card("Model Fit (R²)", f"{fc_obj['r2_score']:.3f}", f"Residual std: {fc_obj['residual_std']:.2f}")

            st.plotly_chart(build_forecast_chart(fc_obj, dark_mode=dark_mode), use_container_width=True)
        except Exception as exc:
            st.warning(f"Forecast could not be generated for this dataset: {exc}")

        st.divider()
        st.markdown("#### 6G (IMT-2030 Vision) Preparedness Assessment")
        readiness = st.session_state["readiness"]
        rc1, rc2 = st.columns([1, 1.25])
        with rc1:
            render_kpi_card(
                "6G-Ready Preparedness Score",
                f"{readiness['composite_score']:.1f} / 100",
                readiness["readiness_tier"],
                "#2DD4BF",
            )
            st.markdown("**Engineering Observations & Recommendations:**")
            for rec in readiness["recommendations"]:
                st.markdown(f"- {rec}")
            st.caption(readiness["disclaimer"])
        with rc2:
            st.plotly_chart(build_readiness_radar(readiness["comparison_table"], dark_mode=dark_mode), use_container_width=True)

        st.dataframe(readiness["comparison_table"], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: ALERTS AND NOTIFICATIONS
# ---------------------------------------------------------------------------
def page_alerts(dark_mode: bool) -> None:
    render_page_header(
        "Alerts and Notifications",
        "Inspect flagged network anomalies, affected telemetry readings, timestamps, and manage alert investigation status.",
    )
    render_disclaimer_banner(anomaly_note=True)

    run_id = st.session_state.get("current_run_id")
    db_alerts = get_alerts_for_run(run_id)
    alerts_df = db_alerts if not db_alerts.empty else st.session_state.get("alerts_df", pd.DataFrame())

    if alerts_df is None or alerts_df.empty:
        st.success("✅ No network anomalies or active alerts for the current dataset.")
        return

    st.error(f"🚨 **{DEFAULT_ALERT_MESSAGE}**")

    crit_cnt = int((alerts_df["severity"] == "Critical").sum())
    warn_cnt = int((alerts_df["severity"] == "Warning").sum())
    watch_cnt = int((alerts_df["severity"] == "Watch").sum())

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        render_kpi_card("Total Active Alerts", f"{len(alerts_df):,}", "From latest analysis run")
    with a2:
        render_kpi_card("Critical Alerts", f"{crit_cnt:,}", "Risk Score ≥ 78", "#F43F5E")
    with a3:
        render_kpi_card("Warning Alerts", f"{warn_cnt:,}", "Risk Score 58–77", "#F59E0B")
    with a4:
        render_kpi_card("Watch Advisories", f"{watch_cnt:,}", "Risk Score < 58", "#38BDF8")

    # Filters
    fl1, fl2, fl3 = st.columns(3)
    with fl1:
        sev_filter = st.multiselect("Severity", ["Critical", "Warning", "Watch"], default=["Critical", "Warning", "Watch"])
    with fl2:
        node_opts = sorted(alerts_df["node_id"].dropna().unique().tolist())
        node_filter = st.multiselect("Node", node_opts, default=node_opts)
    with fl3:
        status_opts = sorted(alerts_df["status"].dropna().unique().tolist())
        status_filter = st.multiselect("Status", status_opts, default=status_opts)

    filtered = alerts_df[
        alerts_df["severity"].isin(sev_filter)
        & alerts_df["node_id"].isin(node_filter)
        & alerts_df["status"].isin(status_filter)
    ]

    st.markdown(f"### Showing {len(filtered):,} Alert(s)")
    for _, row in filtered.head(20).iterrows():
        ts_val = row.get("event_timestamp") or row.get("timestamp", "N/A")
        code_val = row.get("alert_code") or row.get("alert_id", "ALT")
        badge = render_severity_badge(str(row["severity"]))
        with st.container(border=True):
            top_l, top_r = st.columns([3, 1])
            with top_l:
                st.markdown(
                    f"**{code_val}** &nbsp; {badge} &nbsp; | &nbsp; 🕒 `{ts_val}` &nbsp; | &nbsp; "
                    f"📡 `{row['node_id']}` (`{row['network_slice']}`) &nbsp; | &nbsp; Risk: **{row['risk_score']:.1f}/100**",
                    unsafe_allow_html=True,
                )
                st.write(row["message"])
                st.caption(f"**Affected Readings:** {row['affected_readings']}")
            with top_r:
                if "id" in row and pd.notna(row["id"]):
                    curr_status = str(row["status"])
                    new_status = st.selectbox(
                        "Status",
                        options=["Open", "Reviewed", "Resolved"],
                        index=["Open", "Reviewed", "Resolved"].index(curr_status),
                        key=f"alert_status_{int(row['id'])}",
                    )
                    if new_status != curr_status:
                        update_alert_status(int(row["id"]), new_status)
                        st.toast(f"Updated {code_val} to {new_status}")
                        st.rerun()

    st.markdown("### Full Alerts Table")
    st.dataframe(filtered, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 8: REPORTS
# ---------------------------------------------------------------------------
def page_reports(dark_mode: bool) -> None:
    render_page_header(
        "Reports & Export Center",
        "Download anomaly detection results in CSV, executive summary in Markdown, or a chart-embedded PDF performance report.",
    )
    render_disclaimer_banner(anomaly_note=True)

    ml_res = st.session_state["ml_result"]
    alerts_df = st.session_state["alerts_df"]
    readiness = st.session_state["readiness"]
    ds_name = st.session_state["dataset_name"]

    md_summary = generate_summary_markdown(ml_res, ds_name, alerts_df=alerts_df, readiness=readiness)

    with st.spinner("Preparing downloadable PDF and CSV reports..."):
        pdf_bytes = generate_pdf_report(ml_res, ds_name, alerts_df=alerts_df, readiness=readiness)
        anom_csv = export_anomalies_csv(ml_res.result_df)
        full_csv = export_full_results_csv(ml_res.result_df)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "📕 Download PDF Report",
            data=pdf_bytes,
            file_name="5G_6G_Network_Performance_Report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "🚨 Download Anomalies CSV",
            data=anom_csv,
            file_name="detected_network_anomalies.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "📊 Download Full Scored CSV",
            data=full_csv,
            file_name="full_network_analysis_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d4:
        st.download_button(
            "📝 Download Summary (.md)",
            data=md_summary.encode("utf-8"),
            file_name="network_analysis_summary.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown("### Report Summary Preview")
    st.markdown(md_summary)


# ---------------------------------------------------------------------------
# PAGE 9: ABOUT PROJECT
# ---------------------------------------------------------------------------
def page_about() -> None:
    render_page_header(
        "About the Project",
        APP_FULL_TITLE,
    )
    render_disclaimer_banner(anomaly_note=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            ### Problem Statement
            Modern 5G networks support heterogeneous services (eMBB, URLLC, mMTC) that generate high-dimensional telemetry
            across throughput, latency, packet loss, traffic volume, signal strength, and bandwidth usage. Manual threshold
            monitoring struggles to detect multi-metric anomalies early.

            ### Proposed System
            This project provides an interactive AI-powered monitoring platform that:
            1. Validates and preprocesses simulated or user-uploaded network CSV telemetry.
            2. Trains an **Isolation Forest** unsupervised ML model to score and flag unusual network patterns.
            3. Generates non-causal investigation alerts and persists analysis history in **SQLite**.
            4. Forecasts short-horizon metric trends using **Ridge Regression** and compares KPIs against illustrative **6G (IMT-2030)** benchmarks.
            5. Exports complete CSV, Markdown, and **PDF reports** with embedded charts.
            """
        )
    with c2:
        st.markdown(
            """
            ### Technology Stack
            - **Frontend & App Framework:** Python, Streamlit, Custom HTML/CSS
            - **Data Processing:** Pandas, NumPy
            - **Machine Learning:** Scikit-learn (Isolation Forest, StandardScaler, Ridge Regression)
            - **Visualization:** Plotly, Matplotlib
            - **Persistence & Reporting:** SQLite, FPDF2
            - **Deployment:** Git, GitHub, Streamlit Community Cloud

            ### Limitations & Scope
            - Operates strictly on simulated or offline CSV datasets (does not connect to live telecom towers or commercial 5G/6G hardware).
            - Unsupervised anomaly detection flags statistical deviations; human engineers must confirm root causes.
            """
        )


# ---------------------------------------------------------------------------
# PAGE 10: CONTACT & PROJECT INFO
# ---------------------------------------------------------------------------
def page_contact() -> None:
    render_page_header(
        "Contact & Project Information",
        "Final-year engineering project metadata, academic demonstration guide, and repository details.",
    )
    render_disclaimer_banner(anomaly_note=False)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="info-card">
                <h4>🎓 Academic Project Details</h4>
                <p>
                    <strong>Title:</strong> {APP_FULL_TITLE}<br><br>
                    <strong>Platform Name:</strong> {APP_TITLE} (v{APP_VERSION})<br>
                    <strong>Domain:</strong> Artificial Intelligence, Machine Learning &amp; Next-Gen Networks (5G/6G)<br>
                    <strong>Core ML Model:</strong> Isolation Forest + Ridge Regression Trend Forecaster<br>
                    <strong>Repository Name:</strong> <code>AI-5G-6G-Network-Anomaly-Detection</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎤 Viva / Project Review Demo Guide</h4>
                <p>
                    1. Start on <strong>Home</strong> and <strong>Dashboard</strong> to show KPIs, Health Score, and time-series anomalies.<br>
                    2. Open <strong>Upload Network Dataset</strong> to download the sample CSV or upload a custom file.<br>
                    3. Visit <strong>AI Anomaly Detection</strong> to tune Isolation Forest parameters and inspect Confusion Matrix / ROC-AUC.<br>
                    4. Show <strong>Network Analytics</strong> for 6G-ready forecasting &amp; IMT-2030 radar chart.<br>
                    5. Open <strong>Alerts</strong> and <strong>Reports</strong> to resolve an alert and download the PDF report.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------------------
def main() -> None:
    _ensure_initialized()
    inject_custom_css(dark_mode=st.session_state.get("dark_mode", True))
    selected_page = _render_sidebar()
    dark_mode = st.session_state.get("dark_mode", True)

    if selected_page == "Home":
        page_home(dark_mode)
    elif selected_page == "Dashboard":
        page_dashboard(dark_mode)
    elif selected_page == "Upload Network Dataset":
        page_upload_dataset(dark_mode)
    elif selected_page == "AI Anomaly Detection":
        page_ai_detection(dark_mode)
    elif selected_page == "Network Monitoring":
        page_network_monitoring(dark_mode)
    elif selected_page == "Network Analytics":
        page_network_analytics(dark_mode)
    elif selected_page == "Alerts and Notifications":
        page_alerts(dark_mode)
    elif selected_page == "Reports":
        page_reports(dark_mode)
    elif selected_page == "About Project":
        page_about()
    elif selected_page == "Contact & Project Info":
        page_contact()


if __name__ == "__main__":
    main()

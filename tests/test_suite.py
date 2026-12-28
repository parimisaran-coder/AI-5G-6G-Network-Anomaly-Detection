"""Automated test suite for AI-5G/6G NetGuard."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from data.generate_sample_data import generate_simulated_5g_dataset
from src.alerts import DEFAULT_ALERT_MESSAGE, generate_alerts_from_results
from src.config import CORE_METRIC_COLUMNS
from src.data_loader import read_csv_safely, validate_and_preprocess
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


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return generate_simulated_5g_dataset(num_records=1000, seed=42, anomaly_rate=0.06)


def test_sample_dataset_generation(sample_df: pd.DataFrame) -> None:
    assert len(sample_df) == 1000
    for col in ["timestamp", *CORE_METRIC_COLUMNS, "is_anomaly"]:
        assert col in sample_df.columns
    assert int(sample_df["is_anomaly"].sum()) > 0


def test_data_validation_and_missing_value_imputation(sample_df: pd.DataFrame) -> None:
    clean_df, report = validate_and_preprocess(sample_df, imputation_strategy="median")
    assert report.is_valid is True
    assert report.row_count == len(clean_df)
    assert report.missing_values_imputed > 0
    assert report.has_ground_truth is True
    for col in CORE_METRIC_COLUMNS:
        assert int(clean_df[col].isna().sum()) == 0


def test_invalid_csv_handling() -> None:
    with pytest.raises(ValueError):
        read_csv_safely(b"")

    bad_df = pd.DataFrame({"col_a": [1, 2], "col_b": [3, 4], "col_c": [5, 6]})
    _, report = validate_and_preprocess(bad_df)
    assert report.is_valid is False
    assert len(report.errors) > 0


def test_column_alias_mapping() -> None:
    df = pd.DataFrame(
        {
            "time": pd.date_range("2026-11-01", periods=30, freq="5min").astype(str),
            "throughput": [500.0 + i for i in range(30)],
            "rtt_ms": [12.0 + (i % 5) for i in range(30)],
            "pkt_loss": [0.1] * 30,
        }
    )
    clean_df, report = validate_and_preprocess(df)
    assert report.is_valid is True
    assert "throughput_mbps" in clean_df.columns
    assert "latency_ms" in clean_df.columns
    assert "packet_loss_pct" in clean_df.columns


def test_isolation_forest_training_and_evaluation(sample_df: pd.DataFrame) -> None:
    clean_df, _ = validate_and_preprocess(sample_df)
    result = run_isolation_forest(
        clean_df,
        selected_features=CORE_METRIC_COLUMNS,
        contamination=0.06,
        n_estimators=100,
        random_state=42,
    )
    assert result.total_records == len(clean_df)
    assert result.anomaly_count > 0
    assert result.normal_count + result.anomaly_count == result.total_records
    assert 0.0 <= result.health_score <= 100.0
    assert result.evaluation_metrics is not None
    assert result.evaluation_metrics["roc_auc"] > 0.75


def test_alerts_and_sqlite_persistence(sample_df: pd.DataFrame, tmp_path: Path) -> None:
    clean_df, _ = validate_and_preprocess(sample_df)
    result = run_isolation_forest(clean_df, selected_features=CORE_METRIC_COLUMNS, n_estimators=80)
    alerts_df = generate_alerts_from_results(result.result_df, result.feature_baselines)

    assert not alerts_df.empty
    assert DEFAULT_ALERT_MESSAGE in alerts_df.iloc[0]["message"]

    db_file = tmp_path / "test_monitor.db"
    init_db(db_file)
    run_id = save_analysis_run(
        dataset_name="test_sample.csv",
        total_records=result.total_records,
        normal_count=result.normal_count,
        anomaly_count=result.anomaly_count,
        anomaly_rate_pct=result.anomaly_rate_pct,
        health_score=result.health_score,
        selected_features=result.selected_features,
        params=result.params,
        alerts_df=alerts_df,
        evaluation_metrics=result.evaluation_metrics,
        db_path=db_file,
    )
    assert run_id >= 1

    history = get_analysis_history(db_path=db_file)
    assert len(history) == 1

    persisted_alerts = get_alerts_for_run(run_id, db_path=db_file)
    assert len(persisted_alerts) == len(alerts_df)

    first_alert_id = int(persisted_alerts.iloc[0]["id"])
    update_alert_status(first_alert_id, "Resolved", db_path=db_file)
    updated_alerts = get_alerts_for_run(run_id, db_path=db_file)
    assert updated_alerts.loc[updated_alerts["id"] == first_alert_id, "status"].iloc[0] == "Resolved"


def test_6g_predictive_and_reports(sample_df: pd.DataFrame) -> None:
    clean_df, _ = validate_and_preprocess(sample_df)
    result = run_isolation_forest(clean_df, selected_features=CORE_METRIC_COLUMNS, n_estimators=80)
    alerts_df = generate_alerts_from_results(result.result_df, result.feature_baselines)

    forecast = forecast_metric_trend(clean_df, metric="throughput_mbps", horizon_steps=12)
    assert len(forecast["forecast"]) == 12

    readiness = evaluate_6g_readiness(clean_df)
    assert 0.0 <= readiness["composite_score"] <= 100.0
    assert not readiness["comparison_table"].empty

    anom_csv = export_anomalies_csv(result.result_df)
    full_csv = export_full_results_csv(result.result_df)
    md_text = generate_summary_markdown(result, "test.csv", alerts_df=alerts_df, readiness=readiness)
    pdf_bytes = generate_pdf_report(result, "test.csv", alerts_df=alerts_df, readiness=readiness)

    assert len(anom_csv) > 50
    assert len(full_csv) > len(anom_csv)
    assert "Executive Summary" in md_text
    assert pdf_bytes.startswith(b"%PDF")

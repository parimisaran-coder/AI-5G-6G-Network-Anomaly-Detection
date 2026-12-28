"""CSV loading, schema normalization, data validation, and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from src.config import (
    COLUMN_ALIASES,
    CORE_METRIC_COLUMNS,
    REQUIRED_MINIMUM_METRICS,
    SAMPLE_DATA_PATH,
)


@dataclass
class DataValidationReport:
    """Summary of schema mapping, data quality checks, and preprocessing actions."""

    is_valid: bool
    row_count: int = 0
    column_count: int = 0
    mapped_columns: dict[str, str] = field(default_factory=dict)
    available_metrics: list[str] = field(default_factory=list)
    missing_values_before: dict[str, int] = field(default_factory=dict)
    missing_values_imputed: int = 0
    duplicate_rows_removed: int = 0
    has_timestamp: bool = False
    has_ground_truth: bool = False
    imputation_strategy: str = "median"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _normalize_header(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace("/", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )


def map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map uploaded CSV columns onto canonical project column names."""
    rename_map: dict[str, str] = {}
    used_targets: set[str] = set()

    for col in df.columns:
        norm = _normalize_header(col)
        matched_target = None
        for canonical, aliases in COLUMN_ALIASES.items():
            alias_norms = {_normalize_header(a) for a in aliases}
            if norm in alias_norms and canonical not in used_targets:
                matched_target = canonical
                break
        if matched_target is not None:
            rename_map[col] = matched_target
            used_targets.add(matched_target)

    mapped_df = df.rename(columns=rename_map).copy()
    return mapped_df, rename_map


def read_csv_safely(source: str | Path | bytes | BinaryIO) -> pd.DataFrame:
    """Read a CSV from disk path, raw bytes, or uploaded file-like object."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError("The selected CSV file is empty.")
        df = pd.read_csv(path)
    elif isinstance(source, bytes):
        if len(source.strip()) == 0:
            raise ValueError("The uploaded CSV file is empty.")
        try:
            df = pd.read_csv(BytesIO(source))
        except UnicodeDecodeError:
            df = pd.read_csv(StringIO(source.decode("latin-1")))
    else:
        raw = source.read()
        if isinstance(raw, str):
            if not raw.strip():
                raise ValueError("The uploaded CSV file is empty.")
            df = pd.read_csv(StringIO(raw))
        else:
            if not raw or len(raw.strip()) == 0:
                raise ValueError("The uploaded CSV file is empty.")
            try:
                df = pd.read_csv(BytesIO(raw))
            except UnicodeDecodeError:
                df = pd.read_csv(StringIO(raw.decode("latin-1")))

    if df.empty:
        raise ValueError("The CSV file contains headers but no data rows.")
    if len(df.columns) < 3:
        raise ValueError(
            "The CSV file has too few columns. Please include at least "
            "throughput, latency, and packet loss metrics."
        )
    return df


def validate_and_preprocess(
    raw_df: pd.DataFrame,
    imputation_strategy: str = "median",
    remove_duplicates: bool = True,
    min_rows: int = 20,
) -> tuple[pd.DataFrame, DataValidationReport]:
    """Validate network dataset structure and clean missing/invalid numeric entries."""
    report = DataValidationReport(
        is_valid=False,
        row_count=len(raw_df),
        column_count=len(raw_df.columns),
        imputation_strategy=imputation_strategy,
    )

    if raw_df is None or raw_df.empty:
        report.errors.append("Dataset is empty. Provide a CSV with network telemetry rows.")
        return pd.DataFrame(), report

    df, rename_map = map_columns(raw_df)
    report.mapped_columns = rename_map

    available_metrics = [c for c in CORE_METRIC_COLUMNS if c in df.columns]
    report.available_metrics = available_metrics

    missing_required = [c for c in REQUIRED_MINIMUM_METRICS if c not in df.columns]
    if missing_required:
        report.errors.append(
            "Missing required metric columns: "
            + ", ".join(missing_required)
            + ". Expected headers such as throughput_mbps, latency_ms, packet_loss_pct."
        )
        return pd.DataFrame(), report

    if len(df) < min_rows:
        report.errors.append(
            f"Dataset has only {len(df)} rows. At least {min_rows} rows are required "
            "for reliable Isolation Forest anomaly detection."
        )
        return pd.DataFrame(), report

    # Drop exact duplicates if requested
    if remove_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        report.duplicate_rows_removed = before - len(df)
        if report.duplicate_rows_removed > 0:
            report.warnings.append(
                f"Removed {report.duplicate_rows_removed} duplicate row(s)."
            )

    # Parse timestamp or synthesize sequential index timestamps
    if "timestamp" in df.columns:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
        invalid_ts = int(parsed_ts.isna().sum())
        if invalid_ts == len(df):
            report.warnings.append(
                "Could not parse the timestamp column. Sequential 5-minute timestamps were generated."
            )
            df["timestamp"] = pd.date_range("2026-11-01 00:00:00", periods=len(df), freq="5min")
            report.has_timestamp = False
        else:
            if invalid_ts > 0:
                report.warnings.append(
                    f"{invalid_ts} invalid timestamp(s) were interpolated sequentially."
                )
                parsed_ts = parsed_ts.interpolate().ffill().bfill()
            df["timestamp"] = parsed_ts
            df = df.sort_values("timestamp").reset_index(drop=True)
            report.has_timestamp = True
    else:
        report.warnings.append(
            "No timestamp column found. Generated sequential 5-minute timestamps for plotting."
        )
        df["timestamp"] = pd.date_range("2026-11-01 00:00:00", periods=len(df), freq="5min")
        report.has_timestamp = False

    # Coerce metric columns to numeric and record missing values
    missing_before: dict[str, int] = {}
    valid_metrics: list[str] = []
    for col in available_metrics:
        coerced = pd.to_numeric(df[col], errors="coerce")
        coerced = coerced.replace([np.inf, -np.inf], np.nan)
        na_count = int(coerced.isna().sum())
        if na_count == len(df):
            report.warnings.append(f"Column '{col}' contains no valid numeric values and was excluded.")
            df = df.drop(columns=[col])
            continue
        df[col] = coerced
        valid_metrics.append(col)
        if na_count > 0:
            missing_before[col] = na_count

    report.available_metrics = valid_metrics
    report.missing_values_before = missing_before

    still_missing_req = [c for c in REQUIRED_MINIMUM_METRICS if c not in valid_metrics]
    if still_missing_req:
        report.errors.append(
            "Required columns contain no usable numeric values: " + ", ".join(still_missing_req)
        )
        return pd.DataFrame(), report

    # Impute missing metric values
    total_imputed = 0
    for col in missing_before:
        before_na = int(df[col].isna().sum())
        if imputation_strategy == "mean":
            fill_val = float(df[col].mean())
            df[col] = df[col].fillna(fill_val)
        elif imputation_strategy == "ffill":
            df[col] = df[col].ffill().bfill()
        else:
            fill_val = float(df[col].median())
            df[col] = df[col].fillna(fill_val)
        total_imputed += before_na - int(df[col].isna().sum())

    report.missing_values_imputed = total_imputed
    if total_imputed > 0:
        report.warnings.append(
            f"Imputed {total_imputed} missing numeric value(s) using '{imputation_strategy}' strategy."
        )

    # Validate logical physical bounds (warn, don't crash, so extreme anomalies remain detectable)
    if "packet_loss_pct" in df.columns and (df["packet_loss_pct"] < 0).any():
        neg_cnt = int((df["packet_loss_pct"] < 0).sum())
        df["packet_loss_pct"] = df["packet_loss_pct"].clip(lower=0.0)
        report.warnings.append(f"Clipped {neg_cnt} negative packet loss value(s) to 0%.")

    if "throughput_mbps" in df.columns and (df["throughput_mbps"] < 0).any():
        neg_cnt = int((df["throughput_mbps"] < 0).sum())
        df["throughput_mbps"] = df["throughput_mbps"].clip(lower=0.0)
        report.warnings.append(f"Clipped {neg_cnt} negative throughput value(s) to 0 Mbps.")

    if "latency_ms" in df.columns and (df["latency_ms"] < 0).any():
        neg_cnt = int((df["latency_ms"] < 0).sum())
        df["latency_ms"] = df["latency_ms"].clip(lower=0.0)
        report.warnings.append(f"Clipped {neg_cnt} negative latency value(s) to 0 ms.")

    if "bandwidth_usage_pct" in df.columns:
        out_of_range = int(((df["bandwidth_usage_pct"] < 0) | (df["bandwidth_usage_pct"] > 100)).sum())
        if out_of_range > 0:
            df["bandwidth_usage_pct"] = df["bandwidth_usage_pct"].clip(lower=0.0, upper=100.0)
            report.warnings.append(
                f"Clipped {out_of_range} bandwidth usage value(s) to the 0–100% range."
            )

    # Optional metadata normalization
    if "node_id" not in df.columns:
        df["node_id"] = "gNB-Default"
    else:
        df["node_id"] = df["node_id"].fillna("gNB-Unknown").astype(str)

    if "network_slice" not in df.columns:
        df["network_slice"] = "eMBB"
    else:
        df["network_slice"] = df["network_slice"].fillna("Unknown").astype(str)

    # Optional ground-truth label normalization (for evaluation only)
    if "is_anomaly" in df.columns:
        gt = df["is_anomaly"].copy()
        if gt.dtype == object:
            gt_mapped = (
                gt.astype(str)
                .str.strip()
                .str.lower()
                .map(
                    {
                        "1": 1, "true": 1, "yes": 1, "anomaly": 1, "-1": 1, "fault": 1, "abnormal": 1,
                        "0": 0, "false": 0, "no": 0, "normal": 0,
                    }
                )
            )
            gt = gt_mapped
        else:
            gt = pd.to_numeric(gt, errors="coerce")
            # Convert sklearn convention (-1 anomaly, 1 normal) if encountered
            unique_vals = set(gt.dropna().unique())
            if unique_vals.issubset({-1, 1}) and -1 in unique_vals:
                gt = gt.map({-1: 1, 1: 0})
        if gt.isna().sum() < len(df) * 0.2 and set(gt.dropna().unique()).issubset({0, 1}):
            df["is_anomaly"] = gt.fillna(0).astype(int)
            report.has_ground_truth = True
        else:
            report.warnings.append(
                "Ground-truth label column could not be converted cleanly to binary 0/1; "
                "evaluation metrics were skipped."
            )
            df = df.drop(columns=["is_anomaly"])

    report.row_count = len(df)
    report.column_count = len(df.columns)
    report.is_valid = True
    return df, report


def load_sample_dataset(imputation_strategy: str = "median") -> tuple[pd.DataFrame, DataValidationReport]:
    """Load the bundled simulated 5G dataset, regenerating it if missing."""
    if not SAMPLE_DATA_PATH.exists():
        from data.generate_sample_data import generate_simulated_5g_dataset

        generate_simulated_5g_dataset(num_records=1500, seed=42, output_path=SAMPLE_DATA_PATH)

    raw_df = read_csv_safely(SAMPLE_DATA_PATH)
    return validate_and_preprocess(raw_df, imputation_strategy=imputation_strategy)


def get_sample_csv_bytes() -> bytes:
    """Return raw CSV bytes of the simulated sample dataset for browser download."""
    if not SAMPLE_DATA_PATH.exists():
        from data.generate_sample_data import generate_simulated_5g_dataset

        generate_simulated_5g_dataset(num_records=1500, seed=42, output_path=SAMPLE_DATA_PATH)
    return SAMPLE_DATA_PATH.read_bytes()

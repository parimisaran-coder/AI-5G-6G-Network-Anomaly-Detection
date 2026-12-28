"""SQLite persistence layer for analysis runs and alert acknowledgements."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH


def _connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create SQLite tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                normal_count INTEGER NOT NULL,
                anomaly_count INTEGER NOT NULL,
                anomaly_rate_pct REAL NOT NULL,
                health_score REAL NOT NULL,
                features_json TEXT NOT NULL,
                params_json TEXT NOT NULL,
                evaluation_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                alert_code TEXT NOT NULL,
                event_timestamp TEXT NOT NULL,
                node_id TEXT,
                network_slice TEXT,
                severity TEXT NOT NULL,
                risk_score REAL NOT NULL,
                primary_metric TEXT,
                message TEXT NOT NULL,
                affected_readings TEXT,
                status TEXT NOT NULL DEFAULT 'Open',
                FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def save_analysis_run(
    dataset_name: str,
    total_records: int,
    normal_count: int,
    anomaly_count: int,
    anomaly_rate_pct: float,
    health_score: float,
    selected_features: list[str],
    params: dict[str, Any],
    alerts_df: pd.DataFrame | None = None,
    evaluation_metrics: dict[str, Any] | None = None,
    db_path: Path | str = DB_PATH,
) -> int:
    """Persist an analysis run and its generated alerts, returning the new run ID."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_runs (
                run_timestamp, dataset_name, total_records, normal_count,
                anomaly_count, anomaly_rate_pct, health_score,
                features_json, params_json, evaluation_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                str(dataset_name),
                int(total_records),
                int(normal_count),
                int(anomaly_count),
                float(anomaly_rate_pct),
                float(health_score),
                json.dumps(selected_features),
                json.dumps(params),
                json.dumps(evaluation_metrics) if evaluation_metrics else None,
            ),
        )
        run_id = int(cursor.lastrowid)

        if alerts_df is not None and not alerts_df.empty:
            rows = [
                (
                    run_id,
                    str(r["alert_id"]),
                    str(r["timestamp"]),
                    str(r.get("node_id", "")),
                    str(r.get("network_slice", "")),
                    str(r["severity"]),
                    float(r["risk_score"]),
                    str(r.get("primary_metric", "")),
                    str(r["message"]),
                    str(r.get("affected_readings", "")),
                    str(r.get("status", "Open")),
                )
                for _, r in alerts_df.iterrows()
            ]
            conn.executemany(
                """
                INSERT INTO alerts (
                    run_id, alert_code, event_timestamp, node_id, network_slice,
                    severity, risk_score, primary_metric, message, affected_readings, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        conn.commit()
    return run_id


def get_analysis_history(limit: int = 20, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Retrieve recent analysis runs from SQLite."""
    init_db(db_path)
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT id, run_timestamp, dataset_name, total_records, normal_count,
                   anomaly_count, anomaly_rate_pct, health_score
            FROM analysis_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )
    return df


def get_alerts_for_run(run_id: int | None = None, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Retrieve persisted alerts for a given run ID (or latest run if omitted)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if run_id is None:
            row = conn.execute("SELECT id FROM analysis_runs ORDER BY id DESC LIMIT 1").fetchone()
            if row is None:
                return pd.DataFrame()
            run_id = int(row["id"])
        df = pd.read_sql_query(
            """
            SELECT id, run_id, alert_code, event_timestamp, node_id, network_slice,
                   severity, risk_score, primary_metric, message, affected_readings, status
            FROM alerts
            WHERE run_id = ?
            ORDER BY risk_score DESC
            """,
            conn,
            params=(int(run_id),),
        )
    return df


def update_alert_status(alert_db_id: int, new_status: str, db_path: Path | str = DB_PATH) -> None:
    """Update an alert's acknowledgement status ('Open', 'Reviewed', or 'Resolved')."""
    if new_status not in ("Open", "Reviewed", "Resolved"):
        raise ValueError("Invalid alert status.")
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("UPDATE alerts SET status = ? WHERE id = ?", (new_status, int(alert_db_id)))
        conn.commit()

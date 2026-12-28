# AI-Powered Intelligent 5G Network Monitoring, Anomaly Detection and 6G-Ready Predictive Analysis System

> **Educational Simulation Notice:** This application is an academic final-year engineering project using simulated or user-uploaded network telemetry CSV datasets. It does **not** connect to real telecom towers, commercial core networks, or operate a live 5G/6G network.

## Overview

**AI-5G/6G NetGuard** is a full-stack Python & Streamlit web application that monitors simulated 5G network telemetry, detects unusual multi-metric patterns using **Scikit-learn Isolation Forest**, generates investigation alerts backed by **SQLite**, forecasts short-horizon trends with **Ridge Regression**, evaluates preparedness against illustrative **6G (IMT-2030)** benchmarks, and exports **CSV**, **Markdown**, and **chart-embedded PDF** reports.

## Key Features

- **10-Page Responsive Web Interface** with Dark/Light theme toggle:
  1. **Home** — Project overview, quick navigation, and live session snapshot
  2. **Dashboard** — KPI cards, Network Health Gauge, Classification Donut, Time-Series Anomaly Plot, and SQLite Run History
  3. **Upload Network Dataset** — CSV upload with flexible header mapping, missing-value imputation, downloadable 1,500-row sample CSV, and custom synthetic generator
  4. **AI Anomaly Detection** — Interactive Isolation Forest training, risk scoring (0–100), 2D scatter, score histogram, confusion matrix, ROC-AUC, and statistical deviation explanations
  5. **Network Monitoring** — Node (`gNB-01`–`gNB-04`) and slice (`eMBB`, `URLLC`, `mMTC`) filters, multi-metric streams, and node/slice anomaly rates
  6. **Network Analytics** — Correlation heatmap, metric distributions, Ridge Regression short-horizon forecast, and 6G IMT-2030 readiness radar
  7. **Alerts and Notifications** — Severity-tiered alerts (`Critical`, `Warning`, `Watch`) with affected readings and SQLite status workflow (`Open` / `Reviewed` / `Resolved`)
  8. **Reports** — One-click PDF report (with Matplotlib charts), Anomalies CSV, Full Scored CSV, and Markdown summary downloads
  9. **About Project** — Architecture, methodology, and academic scope
  10. **Contact & Project Info** — Project metadata and viva/review demonstration checklist

## Project Structure

```text
AI_5G_6G_PROJECT/
├── app.py                              # Main 10-page Streamlit application
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore rules
├── .streamlit/
│   └── config.toml                     # Streamlit server & theme config
├── data/
│   ├── generate_sample_data.py         # Reproducible 1,500-row simulated 5G generator
│   └── simulated_5g_network_data.csv   # Bundled simulated sample dataset
├── src/
│   ├── __init__.py
│   ├── config.py                       # Constants, column aliases, 6G benchmarks
│   ├── data_loader.py                  # CSV ingestion, validation & preprocessing
│   ├── ml_engine.py                    # Isolation Forest training, scoring & evaluation
│   ├── alerts.py                       # Alert generation & non-causal messaging
│   ├── database.py                     # SQLite persistence for runs & alert statuses
│   ├── predictive_6g.py                # Ridge trend forecasting & 6G readiness scoring
│   ├── reports.py                      # CSV, Markdown, and FPDF2 PDF generation
│   ├── ui_components.py                # Custom CSS (Dark/Light) & KPI cards
│   └── visualizations.py               # Interactive Plotly charts
├── tests/
│   └── test_suite.py                   # Automated unit & integration tests
└── docs/
    └── PROJECT_DOCUMENTATION.md        # Complete final-year academic documentation
```

## Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate the 1,500-record simulated dataset
python data/generate_sample_data.py

# 3. Run automated tests
pytest -v

# 4. Launch the web application
streamlit run app.py
```

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (`AI-5G-6G-Network-Anomaly-Detection`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Click **New app**, select the repository and branch, set Main file path to `app.py`, and click **Deploy**.

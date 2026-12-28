# Final-Year Engineering Project Documentation

## Title
**AI-Powered Intelligent 5G Network Monitoring, Anomaly Detection and 6G-Ready Predictive Analysis System**

---

## 1. Abstract
Fifth-generation (5G) wireless networks support diverse service classes—enhanced Mobile Broadband (eMBB), Ultra-Reliable Low-Latency Communications (URLLC), and massive Machine-Type Communications (mMTC). Managing these networks requires continuous monitoring of correlated telemetry metrics such as throughput, latency, packet loss, traffic volume, signal strength, and bandwidth utilization. Traditional rule-based threshold systems often fail to capture subtle multi-dimensional anomalies and cannot anticipate short-term performance trends.

This project presents **AI-5G/6G NetGuard**, an educational, full-stack Python and Streamlit web application for intelligent network telemetry monitoring, unsupervised anomaly detection using **Isolation Forest**, and 6G-ready predictive trend analysis using **Ridge Regression**. The system validates and preprocesses simulated or user-uploaded CSV datasets, computes a composite Network Health Score, generates non-causal investigation alerts stored in SQLite, compares performance against illustrative IMT-2030 (6G) benchmarks, and exports downloadable CSV, Markdown, and chart-embedded PDF reports.

---

## 2. Introduction
Modern telecommunications infrastructure is evolving from static, reactive management toward AI-native, proactive network operations. While live commercial 5G/6G core networks are proprietary and inaccessible to undergraduate laboratories, academic simulation and telemetry analysis provide an effective way to design, test, and demonstrate AI-driven Network Operations Center (NOC) workflows.

This project bridges machine learning and network engineering by providing an interactive 10-page web dashboard where students, researchers, and evaluators can inspect simulated 5G telemetry, tune an Isolation Forest anomaly detector, evaluate model accuracy on labelled synthetic anomalies, and explore short-horizon predictive analytics aligned with 6G research goals.

---

## 3. Problem Statement
1. **High Dimensionality of Network Telemetry:** Network performance depends on simultaneous interactions among throughput, latency, packet loss, traffic load, signal quality, and spectrum utilization.
2. **Limitations of Static Thresholds:** Fixed single-metric rules trigger false alarms during normal peak traffic or miss combined anomalies (e.g., moderate latency rise paired with signal degradation).
3. **Lack of Accessible Educational Tools:** Students need an end-to-end, reproducible platform that demonstrates data preprocessing, unsupervised ML, alerting, and reporting without requiring expensive telecom hardware.

---

## 4. Existing System
Traditional network monitoring tools rely primarily on:
- **Static Threshold Alerts:** Triggering alarms only when a single KPI crosses a fixed boundary.
- **Manual Log Inspection:** Engineers manually correlate CSV logs or spreadsheets after user complaints occur.
- **Disconnected Scripts:** Academic prototypes often exist only as standalone Jupyter notebooks without a user interface, database persistence, or downloadable reports.

**Drawbacks of Existing Systems:** High false-positive rates, inability to detect multi-metric anomalies, no predictive trend visibility, and poor usability for non-programmers.

---

## 5. Proposed System
The proposed system (**AI-5G/6G NetGuard**) is a modular web application featuring:
- **Automated CSV Ingestion & Preprocessing:** Flexible column-alias mapping, timestamp parsing, duplicate removal, and configurable missing-value imputation (`median`, `mean`, `ffill`).
- **Unsupervised AI Anomaly Detection:** Scikit-learn `IsolationForest` with `StandardScaler` normalization, normalized 0–100 Anomaly Risk Scores, and Z-score deviation explanations.
- **Alert Management & Persistence:** Severity-tiered alerts (`Critical`, `Warning`, `Watch`) saved to a local SQLite database with `Open`, `Reviewed`, and `Resolved` status tracking.
- **6G-Ready Predictive Analysis:** Cyclical-feature Ridge Regression forecasting and an illustrative IMT-2030 (6G) readiness scorecard.
- **Automated Reporting:** One-click export of Anomalies CSV, Full Scored CSV, Markdown summaries, and multi-page PDF reports with embedded Matplotlib charts.

---

## 6. Objectives
1. To build a 1,500-record simulated 5G telemetry dataset containing realistic diurnal cycles, network slices, and multi-metric anomaly episodes.
2. To implement robust data validation, missing-value handling, and schema normalization for user-uploaded CSV files.
3. To train and evaluate an Isolation Forest model for unsupervised network anomaly detection.
4. To design a modern, responsive 10-page Streamlit web interface with interactive Plotly charts and Dark/Light themes.
5. To implement SQLite persistence, non-causal alert generation, 6G-ready trend forecasting, and PDF/CSV report downloads.
6. To test, document, version-control on GitHub, and deploy the application online via Streamlit Community Cloud.

---

## 7. Literature Review
- **Liu et al. (2008), "Isolation Forest" (IEEE ICDM):** Introduced Isolation Forest, demonstrating that anomalies can be isolated in fewer random tree splits than normal points, achieving linear time complexity without requiring labelled training data.
- **3GPP Release 16–18 & Network Data Analytics Function (NWDAF):** Standardized AI/ML-assisted analytics in 5G core networks for load balancing, anomaly detection, and slice performance monitoring.
- **ITU-R IMT-2030 (6G Vision):** Outlines next-generation targets including ultra-high peak throughput, sub-millisecond latency, extreme reliability (99.999%), and AI-native network management.

---

## 8. System Architecture

```text
+-------------------------------------------------------------------+
|                     User / Browser (Streamlit UI)                 |
|  10 Pages: Home | Dashboard | Upload | AI | Monitor | Analytics   |
|            Alerts | Reports | About | Contact & Project Info      |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                   Data Ingestion & Preprocessing                  |
|  src/data_loader.py: Alias Mapping, Validation, Imputation        |
+---------------------------------+---------------------------------+
                                  |
          +-----------------------+-----------------------+
          v                                               v
+-------------------------------+       +---------------------------+
|     ML Anomaly Engine         |       |   6G Predictive Module    |
|  src/ml_engine.py             |       |  src/predictive_6g.py     |
|  - StandardScaler             |       |  - Ridge Regression       |
|  - IsolationForest            |       |  - IMT-2030 Readiness     |
|  - Risk Score & Z-Deviations  |       +---------------------------+
+---------------+---------------+
                |
                v
+-------------------------------+       +---------------------------+
|   Alert & Persistence Layer   |       |  Visualization & Reports  |
|  src/alerts.py & database.py  |       |  src/visualizations.py    |
|  - SQLite (runs & alerts)     |       |  src/reports.py (PDF/CSV) |
+-------------------------------+       +---------------------------+
```

---

## 9. Data Flow Diagram (DFD)

```text
[CSV Upload / Simulated Generator]
        |
        v
(1. Validate & Preprocess) ---> [Validation Report & Clean DataFrame]
        |
        v
(2. Train Isolation Forest) --> [Normal/Anomaly Labels & Risk Scores]
        |
        +---> (3. Generate Alerts) ---> [SQLite Database: runs & alerts]
        |
        +---> (4. 6G Trend Forecast) -> [Plotly Charts & Readiness Radar]
        |
        +---> (5. Export Reports) ----> [CSV / Markdown / PDF Download]
```

---

## 10. Methodology
1. **Data Collection / Simulation:** Generate 1,500 synthetic 5G records at 5-minute intervals across four simulated nodes (`gNB-01` to `gNB-04`) and three slices (`eMBB`, `URLLC`, `mMTC`), injecting realistic congestion, latency surge, packet loss burst, and signal degradation episodes.
2. **Preprocessing:** Normalize column headers, parse timestamps, remove duplicates, impute missing numeric values (`median`/`mean`/`ffill`), and enforce non-negative physical bounds.
3. **Feature Scaling & Model Training:** Standardize selected telemetry features (`StandardScaler`) and fit `IsolationForest`.
4. **Scoring & Interpretation:** Convert decision function outputs to a 0–100 Anomaly Risk Score and compute per-feature Z-scores relative to normal records to highlight primary deviating metrics.
5. **Evaluation:** When ground-truth `is_anomaly` labels are available (such as in the simulated dataset), compute Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
6. **Forecasting & Reporting:** Resample metrics hourly, fit Ridge Regression with cyclical hour-of-day features, and render interactive charts and downloadable PDF/CSV reports.

---

## 11. Algorithms

### 11.1 Isolation Forest
- Builds an ensemble of `n_estimators` binary isolation trees by randomly selecting a feature and a split value between its minimum and maximum.
- Anomalous points lie in sparse regions and require shorter average path lengths $h(x)$ from the root to a leaf node.
- Anomaly score:
  $$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$
- Points with `predict(x) == -1` are flagged as anomalies; `predict(x) == 1` are normal.

### 11.2 Ridge Regression with Cyclical Time Features
- Models hourly resampled telemetry $y_t$ using linear trend $t$ and diurnal sine/cosine terms:
  $$\hat{y}_t = w_0 + w_1 t + w_2 \sin\left(\frac{2\pi h_t}{24}\right) + w_3 \cos\left(\frac{2\pi h_t}{24}\right)$$
- L2 regularization ($\alpha = 1.0$) prevents overfitting on short time windows.

---

## 12. Implementation
- `app.py`: Entrypoint hosting the 10-page Streamlit interface and session state pipeline.
- `data/generate_sample_data.py`: Reproducible synthetic 5G telemetry generator.
- `src/config.py`: Application constants, metric metadata, column aliases, and 6G benchmark targets.
- `src/data_loader.py`: Safe CSV reader, alias mapper, validator, and imputer.
- `src/ml_engine.py`: Isolation Forest training, risk scoring, health score calculation, and evaluation.
- `src/alerts.py`: Converts flagged anomalies into severity-tagged alert records.
- `src/database.py`: SQLite schema initialization, run logging, and alert status updates.
- `src/predictive_6g.py`: Short-horizon Ridge forecasting and IMT-2030 readiness comparison.
- `src/visualizations.py`: Plotly gauges, time-series, scatter plots, heatmaps, and radar charts.
- `src/reports.py`: CSV, Markdown, and FPDF2 PDF report builder with Matplotlib charts.
- `src/ui_components.py`: Responsive Dark/Light CSS themes and styled KPI cards.

---

## 13. Results
- On the bundled 1,500-record simulated 5G dataset (6% injected anomalies), Isolation Forest accurately isolates multi-metric anomaly bursts (congestion spikes, latency surges, packet loss bursts, and signal degradation) with high ROC-AUC and F1 performance.
- The Dashboard and Network Monitoring pages clearly visualize affected timestamps, nodes, and slices.
- All export formats (Anomalies CSV, Full CSV, Markdown Summary, and PDF Report) generate cleanly in real time.

---

## 14. Testing
Automated verification is implemented in `tests/test_suite.py` using `pytest`, covering:
- Synthetic dataset generation (>= 1,000 rows, valid columns, reproducible seed).
- CSV validation, alias mapping, missing-value imputation, and invalid-input error handling.
- Isolation Forest training, scoring bounds (0–100), and evaluation metrics.
- Alert generation and SQLite CRUD operations (`save_analysis_run`, `get_analysis_history`, `update_alert_status`).
- 6G trend forecasting and readiness evaluation.
- CSV, Markdown, and PDF report byte generation.

---

## 15. Advantages
- End-to-end working web application ready for live academic demonstration.
- Unsupervised ML works even when uploaded CSVs lack ground-truth labels.
- Clear separation between statistical anomaly detection and human root-cause investigation.
- Persistent SQLite history and professional PDF reports with embedded charts.

---

## 16. Limitations
- Uses simulated or offline CSV datasets; does not connect to live 5G/6G base stations or telecom APIs.
- Isolation Forest detects statistical outliers rather than diagnosing physical hardware faults.
- Short-horizon Ridge forecasting assumes smooth linear + diurnal continuation and does not predict sudden external outages.

---

## 17. Future Scope
- Integration with streaming message brokers (e.g., Apache Kafka / MQTT) for real-time telemetry ingestion.
- Deep learning sequence models (LSTM / Transformer autoencoders) for temporal anomaly detection.
- Automated root-cause correlation graphs across multi-cell topologies.
- Role-based authentication and multi-tenant NOC deployment.

---

## 18. Conclusion
**AI-5G/6G NetGuard** successfully demonstrates how Python, Scikit-learn, Plotly, SQLite, and Streamlit can be combined to build a complete, deployable, and educational 5G network monitoring and 6G-ready predictive analysis platform suitable for final-year engineering review.

---

## 19. References
1. F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," *2008 Eighth IEEE International Conference on Data Mining*, Pisa, Italy, 2008, pp. 413–422.
2. Scikit-learn Documentation: `sklearn.ensemble.IsolationForest` and `sklearn.linear_model.Ridge`.
3. ITU-R Recommendation M.2160, "Framework and overall objectives of the future development of IMT for 2030 and beyond (6G)."
4. 3GPP TS 23.288, "Architecture enhancements for 5G System (5GS) to support network data analytics services (NWDAF)."
5. Streamlit & Plotly Official Documentation.

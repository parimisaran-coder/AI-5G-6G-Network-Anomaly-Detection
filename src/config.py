"""Application configuration, constants, and 6G-ready illustrative KPI targets."""

from pathlib import Path

APP_TITLE = "AI-5G/6G NetGuard"
APP_FULL_TITLE = (
    "AI-Powered Intelligent 5G Network Monitoring, Anomaly Detection "
    "and 6G-Ready Predictive Analysis System"
)
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_PATH = DATA_DIR / "simulated_5g_network_data.csv"
DB_PATH = DATA_DIR / "network_monitor.db"

EDUCATIONAL_DISCLAIMER = (
    "Educational Simulation Notice: This software uses simulated or user-uploaded "
    "network telemetry datasets for academic demonstration. It does not connect to "
    "real telecom towers, commercial core networks, or operate a live 5G/6G network."
)

ANOMALY_DISCLAIMER = (
    "Model Interpretation Note: Isolation Forest identifies unusual statistical "
    "patterns relative to the dataset baseline. A flagged record does not confirm "
    "the root cause of a network fault—human engineering investigation is required."
)

# Canonical column definitions used across ingestion, ML, visualization, and reporting
CORE_METRIC_COLUMNS = [
    "throughput_mbps",
    "latency_ms",
    "packet_loss_pct",
    "traffic_volume_mb",
    "signal_strength_dbm",
    "bandwidth_usage_pct",
]

REQUIRED_MINIMUM_METRICS = [
    "throughput_mbps",
    "latency_ms",
    "packet_loss_pct",
]

METRIC_LABELS = {
    "throughput_mbps": "Throughput (Mbps)",
    "latency_ms": "Latency (ms)",
    "packet_loss_pct": "Packet Loss (%)",
    "traffic_volume_mb": "Traffic Volume (MB)",
    "signal_strength_dbm": "Signal Strength (dBm)",
    "bandwidth_usage_pct": "Bandwidth Usage (%)",
}

METRIC_UNITS = {
    "throughput_mbps": "Mbps",
    "latency_ms": "ms",
    "packet_loss_pct": "%",
    "traffic_volume_mb": "MB",
    "signal_strength_dbm": "dBm",
    "bandwidth_usage_pct": "%",
}

# Direction indicates whether higher values are generally better ("up") or worse ("down")
METRIC_HEALTH_DIRECTION = {
    "throughput_mbps": "up",
    "latency_ms": "down",
    "packet_loss_pct": "down",
    "traffic_volume_mb": "neutral",
    "signal_strength_dbm": "up",
    "bandwidth_usage_pct": "down",
}

# Flexible column aliases so user-uploaded CSVs with slightly different headers still work
COLUMN_ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "date_time", "date", "ts", "recorded_at"],
    "throughput_mbps": [
        "throughput_mbps", "throughput", "dl_throughput", "download_mbps",
        "data_rate_mbps", "speed_mbps", "throughput (mbps)", "rate_mbps",
    ],
    "latency_ms": [
        "latency_ms", "latency", "rtt_ms", "rtt", "delay_ms", "ping_ms", "latency (ms)",
    ],
    "packet_loss_pct": [
        "packet_loss_pct", "packet_loss", "loss_pct", "packet_loss_percent",
        "pkt_loss", "packet loss (%)", "loss_rate", "packet_loss_%",
    ],
    "traffic_volume_mb": [
        "traffic_volume_mb", "traffic_volume", "traffic_mb", "data_volume_mb",
        "volume_mb", "traffic", "traffic volume (mb)", "load_mb",
    ],
    "signal_strength_dbm": [
        "signal_strength_dbm", "signal_strength", "rsrp_dbm", "rsrp", "rssi",
        "signal_dbm", "signal strength (dbm)", "snr_db",
    ],
    "bandwidth_usage_pct": [
        "bandwidth_usage_pct", "bandwidth_usage", "bandwidth_pct", "bw_usage",
        "bandwidth_utilization", "prb_utilization", "bandwidth usage (%)", "bw_util_pct",
    ],
    "node_id": ["node_id", "cell_id", "gnb_id", "station_id", "tower_id", "node", "sector"],
    "network_slice": ["network_slice", "slice", "slice_type", "service_type"],
    "is_anomaly": ["is_anomaly", "anomaly", "label", "target", "ground_truth", "fault_label"],
    "scenario_tag": ["scenario_tag", "scenario", "event_type", "anomaly_type", "category"],
}

# Illustrative benchmark thresholds for educational 5G health scoring
HEALTH_THRESHOLDS = {
    "throughput_mbps": {"good": 450.0, "warn": 220.0},
    "latency_ms": {"good": 18.0, "warn": 38.0},
    "packet_loss_pct": {"good": 0.4, "warn": 1.5},
    "signal_strength_dbm": {"good": -80.0, "warn": -95.0},
    "bandwidth_usage_pct": {"good": 70.0, "warn": 88.0},
}

# Illustrative 6G (IMT-2030 vision) educational comparison reference targets
SIX_G_BENCHMARKS = {
    "5G_eMBB_Typical": {
        "throughput_mbps": 1000.0,
        "latency_ms": 10.0,
        "packet_loss_pct": 0.1,
        "reliability_pct": 99.9,
        "note": "Representative commercial 5G enhanced Mobile Broadband benchmark.",
    },
    "6G_IMT2030_Vision": {
        "throughput_mbps": 5000.0,
        "latency_ms": 1.0,
        "packet_loss_pct": 0.01,
        "reliability_pct": 99.999,
        "note": "Illustrative scaled lab/simulation reference inspired by IMT-2030 goals (not live hardware).",
    },
}

PAGES = [
    ("Home", "🏠"),
    ("Dashboard", "📊"),
    ("Upload Network Dataset", "📁"),
    ("AI Anomaly Detection", "🤖"),
    ("Network Monitoring", "📡"),
    ("Network Analytics", "📈"),
    ("Alerts and Notifications", "🚨"),
    ("Reports", "📄"),
    ("About Project", "ℹ️"),
    ("Contact & Project Info", "📬"),
]

DEFAULT_ISOLATION_FOREST_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.06,
    "max_samples": "auto",
    "random_state": 42,
}

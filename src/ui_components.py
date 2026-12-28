"""Reusable custom CSS styling (Dark/Light themes) and modern UI card components."""

from __future__ import annotations

import html
import streamlit as st

from src.config import ANOMALY_DISCLAIMER, EDUCATIONAL_DISCLAIMER


def inject_custom_css(dark_mode: bool = True) -> None:
    """Inject responsive modern CSS tailored for either Dark or Light mode."""
    if dark_mode:
        bg_app = "#0B1120"
        bg_sidebar = "#0F172A"
        bg_card = "rgba(30, 41, 59, 0.78)"
        border_card = "rgba(148, 163, 184, 0.18)"
        text_primary = "#F1F5F9"
        text_secondary = "#94A3B8"
        accent = "#38BDF8"
        accent_2 = "#818CF8"
        hero_bg = "linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0C4A6E 100%)"
        banner_bg = "rgba(56, 189, 248, 0.10)"
        banner_border = "rgba(56, 189, 248, 0.35)"
        warn_bg = "rgba(245, 158, 11, 0.12)"
        warn_border = "rgba(245, 158, 11, 0.40)"
    else:
        bg_app = "#F8FAFC"
        bg_sidebar = "#FFFFFF"
        bg_card = "#FFFFFF"
        border_card = "rgba(15, 23, 42, 0.10)"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        accent = "#0284C7"
        accent_2 = "#4F46E5"
        hero_bg = "linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0284C7 100%)"
        banner_bg = "rgba(2, 132, 199, 0.08)"
        banner_border = "rgba(2, 132, 199, 0.28)"
        warn_bg = "rgba(217, 119, 6, 0.08)"
        warn_border = "rgba(217, 119, 6, 0.32)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_app};
            color: {text_primary};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_card};
        }}
        section[data-testid="stSidebar"] * {{
            color: {text_primary};
        }}
        .main .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: {text_primary};
        }}
        .hero-box {{
            background: {hero_bg};
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 18px;
            padding: 2rem 2.2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.18);
        }}
        .hero-box h1 {{
            color: #FFFFFF !important;
            font-size: 2.0rem;
            line-height: 1.25;
            margin: 0.4rem 0 0.7rem 0;
            font-weight: 700;
        }}
        .hero-box p {{
            color: #E2E8F0 !important;
            font-size: 1.02rem;
            margin: 0;
            max-width: 900px;
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.20);
            border: 1px solid rgba(125, 211, 252, 0.45);
            color: #BAE6FD !important;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}
        .kpi-card {{
            background: {bg_card};
            border: 1px solid {border_card};
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
            transition: transform 0.18s ease, border-color 0.18s ease;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {accent};
        }}
        .kpi-label {{
            font-size: 0.78rem;
            color: {text_secondary} !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.68rem;
            font-weight: 700;
            color: {text_primary} !important;
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.80rem;
            color: {text_secondary} !important;
            margin-top: 0.25rem;
        }}
        .info-card {{
            background: {bg_card};
            border: 1px solid {border_card};
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            height: 100%;
        }}
        .info-card h4 {{
            margin-top: 0;
            margin-bottom: 0.45rem;
            color: {accent} !important;
        }}
        .info-card p {{
            color: {text_secondary} !important;
            font-size: 0.92rem;
            margin-bottom: 0;
        }}
        .edu-banner {{
            background: {banner_bg};
            border-left: 4px solid {banner_border};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.88rem;
            color: {text_primary} !important;
        }}
        .warn-banner {{
            background: {warn_bg};
            border-left: 4px solid {warn_border};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.88rem;
            color: {text_primary} !important;
        }}
        .sev-critical {{
            display: inline-block;
            background: rgba(244, 63, 94, 0.20);
            color: #FB7185 !important;
            border: 1px solid rgba(244, 63, 94, 0.45);
            border-radius: 999px;
            padding: 0.14rem 0.6rem;
            font-size: 0.74rem;
            font-weight: 700;
        }}
        .sev-warning {{
            display: inline-block;
            background: rgba(245, 158, 11, 0.20);
            color: #FBBF24 !important;
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 999px;
            padding: 0.14rem 0.6rem;
            font-size: 0.74rem;
            font-weight: 700;
        }}
        .sev-watch {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.18);
            color: #38BDF8 !important;
            border: 1px solid rgba(56, 189, 248, 0.42);
            border-radius: 999px;
            padding: 0.14rem 0.6rem;
            font-size: 0.74rem;
            font-weight: 700;
        }}
        .brand-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {accent} !important;
            margin-bottom: 0.1rem;
        }}
        .brand-sub {{
            font-size: 0.76rem;
            color: {text_secondary} !important;
            margin-bottom: 0.8rem;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, {accent}, {accent_2});
            color: #FFFFFF !important;
            border: none;
            border-radius: 10px;
            font-weight: 600;
        }}
        .stButton > button[kind="primary"] span {{
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", border_color: str | None = None) -> None:
    """Render a styled metric card."""
    style_override = f' style="border-top: 3px solid {border_color};"' if border_color else ""
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card"{style_override}>
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner(anomaly_note: bool = False) -> None:
    """Render educational simulation disclaimer banner (and optional ML interpretation note)."""
    st.markdown(
        f'<div class="edu-banner"><strong>Notice:</strong> {html.escape(EDUCATIONAL_DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )
    if anomaly_note:
        st.markdown(
            f'<div class="warn-banner"><strong>AI Interpretation:</strong> {html.escape(ANOMALY_DISCLAIMER)}</div>',
            unsafe_allow_html=True,
        )


def render_severity_badge(severity: str) -> str:
    """Return HTML pill badge for an alert severity level."""
    cls = {
        "Critical": "sev-critical",
        "Warning": "sev-warning",
        "Watch": "sev-watch",
    }.get(severity, "sev-watch")
    return f'<span class="{cls}">{html.escape(severity)}</span>'


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent header block across all pages."""
    st.markdown(
        f"""
        <div style="margin-bottom: 0.9rem;">
            <h1 style="margin:0; font-size:1.75rem; font-weight:700;">{html.escape(title)}</h1>
            <p style="margin:0.2rem 0 0 0; opacity:0.78; font-size:0.96rem;">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

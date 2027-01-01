"""Streamlit dashboard for historical AgentWeather data and offline status."""

from contextlib import contextmanager
import base64
import html
import logging
import math
import os
from pathlib import Path
import sys
from datetime import timedelta
from textwrap import dedent
from typing import Any, Iterator

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentweather.agent.state import AIR_QUALITY_TARGETS, WEATHER_TARGETS
from agentweather.dashboard.data import (
    CHART_LABELS,
    CHART_UNITS,
    filter_date_range,
    historical_data_path,
    load_historical_data,
    prepare_chart_data,
    project_root,
)
from agentweather.dashboard.status import (
    build_system_status,
    load_drift_report,
    load_forecast_metrics,
    load_registry_summary,
    summarize_execution_kinds,
)
from agentweather.structured_logging import configure_structured_logger, log_event

COLOR_TOKENS = {
    "background": "#262A21",
    "sidebar": "#21241C",
    "card": "#2F3329",
    "text": "#F4F1E8",
    "secondary-text": "#B8BDB0",
    "muted": "rgba(184,189,176,0.76)",
    "border": "#3D4236",
    "border-soft": "rgba(184,189,176,0.18)",
    "border-medium": "rgba(184,189,176,0.28)",
    "border-strong": "rgba(184,189,176,0.42)",
    "accent-overview": "#D4B56A",
    "accent-weather": "#38BDF8",
    "accent-air-quality": "#2DD4BF",
    "accent-forecasting": "#A78BFA",
    "accent-monitoring": "#FBBF24",
    "accent-system-status": "#FB7185",
    "success": "#4ADE80",
    "warning": "#FBBF24",
    "error": "#FB7185",
    "success-bg": "rgba(74,222,128,0.12)",
    "warning-bg": "rgba(251,191,36,0.12)",
    "error-bg": "rgba(251,113,133,0.12)",
    "neutral-bg": "rgba(184,189,176,0.10)",
    "info-bg": "rgba(56,189,248,0.10)",
    "hero-overlay": "rgba(33,36,28,0.74)",
    "hero-panel": "rgba(47,51,41,0.94)",
    "chart-grid": "rgba(184,189,176,0.18)",
    "aqi-good": "#4ADE80",
    "aqi-moderate": "#FBBF24",
    "aqi-sensitive": "#FB923C",
    "aqi-unhealthy": "#FB7185",
    "aqi-very-unhealthy": "#A78BFA",
    "aqi-hazardous": "#E879F9",
}

CHART_COLORS = {
    "temperature_2m": "#38BDF8",
    "precipitation": "#2DD4BF",
    "rain_flag": "#2DD4BF",
    "relative_humidity_2m": "#4ADE80",
    "pressure_msl": "#38BDF8",
    "cloud_cover": "#A78BFA",
    "wind_speed_10m": "#FBBF24",
    "wind_direction_10m": "#A78BFA",
    "wind_gusts_10m": "#FB7185",
    "us_aqi": "#FB7185",
    "pm2_5": "#FB7185",
    "pm10": "#FBBF24",
    "uv_index": "#A78BFA",
}

AQI_CATEGORIES = (
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
    "Very Unhealthy",
    "Hazardous",
)
AQI_COLORS = (
    COLOR_TOKENS["aqi-good"],
    COLOR_TOKENS["aqi-moderate"],
    COLOR_TOKENS["aqi-sensitive"],
    COLOR_TOKENS["aqi-unhealthy"],
    COLOR_TOKENS["aqi-very-unhealthy"],
    COLOR_TOKENS["aqi-hazardous"],
)

ICON_PATHS = {
    "check": '<path d="m5 12 4 4L19 6"/>',
    "alert": '<path d="M12 8v5"/><path d="M12 17h.01"/><path d="M10.3 3.9 2.8 17a2 2 0 0 0 1.7 3h15a2 2 0 0 0 1.7-3l-7.5-13.1a2 2 0 0 0-3.4 0Z"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l3 2"/>',
    "models": '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z"/><path d="m4.5 7.8 7.5 4.3 7.5-4.3"/><path d="M12 12v9"/>',
    "forecast": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "air": '<path d="M3 8h12a3 3 0 1 0-3-3"/><path d="M2 12h17a2 2 0 1 1-2 2"/><path d="M4 16h8a2 2 0 1 1-2 2"/>',
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "drift": '<path d="M4 17 10 11l4 4 6-8"/><path d="M15 7h5v5"/>',
    "pin": '<path d="M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.5"/>',
}
OVERVIEW_LOGO_SVG = """
<svg class="aw-overview-logo" viewBox="0 0 76 64" role="img"
     aria-label="AgentWeather cloud, rain, and data pulse logo"
     xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="aw-overview-logo-gradient" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#D4B56A"/>
      <stop offset="100%" stop-color="#F0D18A"/>
    </linearGradient>
  </defs>
  <path d="M19 35h37a10 10 0 0 0 0-20 15 15 0 0 0-29-2 11 11 0 0 0-8 22Z"
        fill="rgba(212,181,106,.08)" stroke="url(#aw-overview-logo-gradient)"
        stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M22 26h9l4-6 6 13 5-8h8"
        fill="none" stroke="url(#aw-overview-logo-gradient)" stroke-width="2.5"
        stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M24 41c0 2.4-3.5 5.3-3.5 7.7a3.5 3.5 0 0 0 7 0c0-2.4-3.5-5.3-3.5-7.7Z
           M38 41c0 2.4-3.5 5.3-3.5 7.7a3.5 3.5 0 0 0 7 0c0-2.4-3.5-5.3-3.5-7.7Z
           M52 41c0 2.4-3.5 5.3-3.5 7.7a3.5 3.5 0 0 0 7 0c0-2.4-3.5-5.3-3.5-7.7Z"
        fill="none" stroke="url(#aw-overview-logo-gradient)" stroke-width="2.3"
        stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""
OVERVIEW_ICON_PATHS = {
    "temperature": '<path d="M14 4a3 3 0 0 0-6 0v10.2a6 6 0 1 0 6 0V4Z"/><path d="M11 8v12"/><path d="M18 7h3M18 12h2"/>',
    "precipitation": '<path d="M12 3C9 8 5 12 5 16a7 7 0 0 0 14 0c0-4-4-8-7-13Z"/><path d="M9 17a3 3 0 0 0 3 3"/>',
    "rainfall": '<path d="M6 17h12a4 4 0 0 0 .2-8A6 6 0 0 0 7 8a4.5 4.5 0 0 0-1 9Z"/><path d="m8 20-1 2m6-2-1 2m6-2-1 2"/>',
    "humidity": '<path d="M12 3C9 8 5 12 5 16a7 7 0 0 0 14 0c0-4-4-8-7-13Z"/><path d="M9 17a3 3 0 0 0 3 3"/>',
    "wind": '<path d="M3 8h13a3 3 0 1 0-3-3"/><path d="M2 12h18a2 2 0 1 1-2 2"/><path d="M4 16h10a3 3 0 1 1-3 3"/>',
    "air": '<path d="M3 8h12a3 3 0 1 0-3-3"/><path d="M2 12h17a2 2 0 1 1-2 2"/><path d="M4 16h8"/><circle cx="18" cy="18" r="1"/>',
    "uv": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/>',
}
OVERVIEW_EXPLORE_ITEMS = (
    ("Temperature", "Follow hourly temperature patterns.", "temperature"),
    ("Precipitation", "Review accumulated precipitation.", "precipitation"),
    ("Rainfall", "Explore recorded rain occurrence.", "rainfall"),
    ("Humidity", "Track changes in relative humidity.", "humidity"),
    ("Wind speed and direction", "Compare wind speed and direction.", "wind"),
    ("Air quality", "Review AQI and particulate history.", "air"),
    ("UV index", "Explore historical UV patterns.", "uv"),
)
STATUS_ICONS = {
    "success": "check",
    "warning": "alert",
    "error": "close",
    "info": "info",
    "neutral": "info",
}
SECTION_OPTIONS = (
    "Overview",
    "Weather analytics",
    "Air Quality",
    "Forecasting",
    "Monitoring",
    "System Status",
)
MODULE_ACCENT_TOKENS = {
    "Overview": "accent-overview",
    "Weather analytics": "accent-weather",
    "Air Quality": "accent-air-quality",
    "Forecasting": "accent-forecasting",
    "Monitoring": "accent-monitoring",
    "System Status": "accent-system-status",
}

st.set_page_config(
    page_title="AgentWeather | Weather Intelligence",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _overview_background_image() -> str:
    image_path = (project_root() / "image-29-1-600x410.jpg").resolve()
    if not image_path.is_file():
        return "none"
    image_bytes = image_path.read_bytes()
    if not image_bytes:
        raise ValueError(f"Overview background image is empty: {image_path}")
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"url('data:image/jpeg;base64,{encoded}')"


@st.cache_data(show_spinner="Loading and validating historical records...")
def _cached_historical_data(path: str, modified_ns: int) -> pd.DataFrame:
    return load_historical_data(Path(path))


def _configured_path(root: Path, environment_name: str) -> Path | None:
    raw_path = os.environ.get(environment_name, "").strip()
    if not raw_path:
        return None
    path = Path(raw_path)
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


PUBLIC_DATA_UNAVAILABLE = (
    "Historical dataset is currently unavailable. "
    "Historical analytics will be available when the archive is published."
)


def _load_dashboard_data(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    try:
        stat = path.stat()
        return _cached_historical_data(str(path), stat.st_mtime_ns), None
    except FileNotFoundError:
        return None, PUBLIC_DATA_UNAVAILABLE
    except (OSError, ValueError, pd.errors.ParserError):
        return None, PUBLIC_DATA_UNAVAILABLE


def _log_dashboard_view(root: Path) -> tuple[bool, bool]:
    log_path = _configured_path(root, "AGENTWEATHER_LOG_FILE")
    logger = configure_structured_logger(
        logger_name="agentweather.dashboard",
        log_file=log_path,
        console=True,
    )
    emitted = log_event(
        logger,
        event="dashboard.viewed",
        component="dashboard",
        outcome="offline",
    )
    file_logging = any(
        isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    return emitted, file_logging


def _select_dashboard_section(section: str) -> None:
    st.session_state["dashboard_section"] = section
    st.session_state["mobile_dashboard_section"] = section


def _sync_sidebar_section() -> None:
    st.session_state["dashboard_section"] = st.session_state["mobile_dashboard_section"]


def _inject_styles(section: str = "Overview") -> None:
    variables = "\n".join(
        f"  --aw-{name}: {value};" for name, value in COLOR_TOKENS.items()
    )
    variables += f"\n  --aw-background-photo: {_overview_background_image()};"
    variables += "\n  --aw-weather-fallback-visible: none;"
    accent_token = MODULE_ACCENT_TOKENS.get(section, MODULE_ACCENT_TOKENS["Overview"])
    stylesheet = """
    <style>
    :root {
    __TOKEN_VARIABLES__
      --aw-module-accent: var(--aw-__MODULE_ACCENT__);
    }
    html, body, [data-testid="stAppViewContainer"] {
      background-color: var(--aw-background) !important;
      background-image:
        linear-gradient(rgba(38, 42, 33, 0.83), rgba(38, 42, 33, 0.88)),
        var(--aw-background-photo);
      background-attachment: fixed;
      background-position: center;
      background-repeat: no-repeat;
      background-size: cover;
      color: var(--aw-text);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 16px;
      line-height: 1.55;
    }
    button, input, select { font: inherit; }
    [data-testid="stMainBlockContainer"] {
      max-width: 1280px;
      padding: 32px 32px 56px;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"] {
      background: transparent !important;
    }
    [data-testid="stSidebar"] {
      background: var(--aw-sidebar) !important;
      border-right: 1px solid var(--aw-border);
    }
    [data-testid="stSidebar"] > div:first-child {
      background: var(--aw-sidebar) !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stText"],
    [data-testid="stCaptionContainer"] {
      color: var(--aw-secondary-text);
    }
    [data-testid="stCaptionContainer"] {
      color: var(--aw-muted) !important;
      font-size: 13px;
    }
    h1, h2, h3, h4, label, [data-testid="stMetricLabel"] {
      color: var(--aw-text) !important;
      font-family: Georgia, "Times New Roman", serif !important;
    }
    h1 { font-size: 36px; font-weight: 700; letter-spacing: -0.02em; }
    h2 { font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }
    h3 { font-size: 18px; font-weight: 650; }
    label { font-family: inherit; font-size: 16px !important; }
    [data-testid="stVerticalBlockBorderWrapper"] {
      background: rgba(47, 51, 41, 0.92) !important;
      border: 1px solid var(--aw-border) !important;
      border-radius: 16px !important;
      box-shadow: 0 16px 38px rgba(0, 0, 0, 0.22) !important;
      padding: 20px !important;
      backdrop-filter: blur(14px);
    }
    [data-testid="stMetric"] {
      background: transparent;
      border: 0;
      padding: 0;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
      color: var(--aw-text) !important;
      font-variant-numeric: tabular-nums;
    }
    [data-testid="stDataFrame"] {
      border: 1px solid var(--aw-border);
      border-radius: 12px;
      overflow: hidden;
    }
    [data-testid="stSpinner"], [data-testid="stSpinner"] p {
      color: var(--aw-secondary-text) !important;
    }
    [data-testid="stSelectbox"] { display: none; }
    [data-testid="stTextInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
      background: var(--aw-card) !important;
      color: var(--aw-text) !important;
      border-color: var(--aw-border) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button {
      align-items: center;
      background: transparent !important;
      border: 0 !important;
      border-left: 4px solid transparent !important;
      border-radius: 0 7px 7px 0 !important;
      color: var(--aw-secondary-text) !important;
      cursor: pointer;
      display: flex;
      font-family: inherit;
      font-size: 16px !important;
      justify-content: flex-start;
      min-height: 44px;
      padding: 9px 14px !important;
      text-align: left;
      transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
      width: 100%;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
      background: var(--aw-card) !important;
      color: var(--aw-text) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
      background: #4A5242 !important;
      border-left-color: var(--aw-module-accent) !important;
      color: var(--aw-text) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]:hover {
      background: color-mix(in srgb, #4A5242 82%, var(--aw-module-accent)) !important;
    }
    button:focus-visible, input:focus-visible, [role="combobox"]:focus-visible {
      outline: 2px solid var(--aw-module-accent) !important;
      outline-offset: 3px;
    }
    [data-testid="stHorizontalBlock"] {
      align-items: stretch;
      gap: 24px;
    }
    [data-testid="stColumn"] { min-width: 0; }
    [data-testid="stAlert"] {
      background: transparent !important;
      border: 1px solid var(--aw-border) !important;
      border-radius: 0 !important;
      color: var(--aw-secondary-text) !important;
    }
    .aw-brand { display: flex; align-items: center; gap: 16px; margin: 8px 0; }
    .aw-brand-mark {
      align-items: center; background: var(--aw-accent-overview); border-radius: 7px;
      color: var(--aw-background); display: inline-flex; font-size: 13px;
      font-weight: 850; height: 40px; justify-content: center; letter-spacing: -0.04em;
      width: 40px;
    }
    .aw-brand-name { color: var(--aw-text); font-size: 17px; font-weight: 750; }
    .aw-brand-subtitle { color: var(--aw-muted); font-size: 13px; margin-top: 2px; }
    .aw-sidebar-footer {
      border-top: 1px solid var(--aw-border); color: var(--aw-secondary-text);
      font-size: 13px; line-height: 1.6; margin-top: 20px; padding: 16px 4px 0;
    }
    .aw-sidebar-footer strong { align-items: center; color: var(--aw-module-accent); display: inline-flex; gap: 6px; }
    .aw-page-header {
      border-bottom: 1px solid var(--aw-border);
      margin: 0 0 28px;
      padding-bottom: 20px;
      position: relative;
    }
    .aw-page-header::after {
      background: var(--aw-module-accent);
      bottom: -1px;
      content: "";
      height: 3px;
      left: 0;
      position: absolute;
      width: 72px;
    }
    .aw-eyebrow {
      color: var(--aw-module-accent); font-size: 13px; font-weight: 700;
      letter-spacing: 0.08em; margin: 0 0 8px; text-transform: uppercase;
    }
    .aw-page-title {
      color: var(--aw-text); font-family: Georgia, "Times New Roman", serif;
      font-size: 36px; font-weight: 700; letter-spacing: -0.02em;
      line-height: 1.15; margin: 0;
    }
    .aw-page-subtitle { color: var(--aw-secondary-text); font-size: 16px; line-height: 1.55; margin: 10px 0 0; }
    .aw-overview-page {
      --aw-overview-navy: #21241C;
      --aw-overview-slate: #2F3329;
      --aw-overview-cyan: #38BDF8;
      --aw-overview-indigo: #A78BFA;
      --aw-overview-text: #F4F1E8;
      color: var(--aw-overview-text);
      display: flex;
      flex-direction: column;
      gap: 24px;
      margin: 0 0 12px;
    }
    .aw-overview-page .aw-overview-hero {
      background-color: var(--aw-overview-navy);
      background-image:
        linear-gradient(135deg, rgba(56, 189, 248, 0.12), transparent 38%),
        linear-gradient(25deg, transparent 0 58%, rgba(212, 181, 106, 0.12) 58.5%, transparent 59.5%),
        linear-gradient(145deg, transparent 0 48%, rgba(47, 51, 41, 0.92) 48.5%, transparent 49.5%),
        var(--aw-background-photo);
      background-position: center 54%;
      background-repeat: no-repeat;
      background-size: cover;
      border: 1px solid rgba(241, 245, 249, 0.17);
      border-radius: 22px;
      isolation: isolate;
      min-height: clamp(440px, 60vh, 590px);
      overflow: hidden;
      position: relative;
    }
    .aw-overview-page .aw-overview-hero::before {
      background:
        linear-gradient(90deg, rgba(33, 36, 28, 0.84) 0%, rgba(33, 36, 28, 0.66) 43%, rgba(33, 36, 28, 0.24) 100%),
        linear-gradient(0deg, rgba(33, 36, 28, 0.48) 0%, transparent 62%);
      content: "";
      inset: 0;
      pointer-events: none;
      position: absolute;
      z-index: 0;
    }
    .aw-overview-page .aw-overview-rain-layer {
      animation: aw-overview-rain-fall 5.4s linear infinite;
      background-image: repeating-linear-gradient(
        108deg, transparent 0 18px, rgba(56, 189, 248, 0.26) 19px 20px, transparent 21px 66px
      );
      background-size: 190px 280px;
      inset: -35% -18%;
      opacity: 0.22;
      pointer-events: none;
      position: absolute;
      transform: rotate(4deg);
      z-index: 1;
    }
    .aw-overview-page .aw-overview-rain-layer--distant {
      animation-duration: 8.2s;
      background-image: repeating-linear-gradient(
        106deg, transparent 0 26px, rgba(129, 140, 248, 0.22) 27px 28px, transparent 29px 92px
      );
      background-size: 250px 360px;
      opacity: 0.13;
      transform: rotate(2deg) scale(1.12);
    }
    .aw-overview-page .aw-overview-rain-layer--near {
      animation-duration: 3.8s;
      background-position: 70px 20px;
      background-size: 160px 235px;
      opacity: 0.12;
      transform: rotate(6deg) scale(0.94);
    }
    .aw-overview-page .aw-overview-mist {
      background: radial-gradient(ellipse at 50% 100%, rgba(56, 189, 248, 0.24), transparent 68%);
      bottom: -28%;
      filter: blur(26px);
      height: 58%;
      left: -12%;
      pointer-events: none;
      position: absolute;
      width: 124%;
      z-index: 2;
    }
    .aw-overview-page .aw-overview-hero-content {
      align-items: flex-start;
      display: flex;
      flex-direction: column;
      justify-content: center;
      min-height: clamp(440px, 60vh, 590px);
      padding: clamp(32px, 6vw, 76px);
      position: relative;
      z-index: 3;
    }
    .aw-overview-page .aw-overview-brand {
      align-items: center;
      display: flex;
      gap: 14px;
      margin-bottom: 34px;
    }
    .aw-overview-page .aw-overview-logo {
      display: block;
      flex: 0 0 auto;
      height: 58px;
      width: 68px;
    }
    .aw-overview-page .aw-overview-wordmark {
      color: var(--aw-overview-text);
      font-size: 22px;
      font-weight: 750;
      letter-spacing: 0.01em;
      margin: 0;
    }
    .aw-overview-page .aw-overview-kicker {
      color: var(--aw-overview-cyan);
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.13em;
      margin: 0 0 14px;
      text-transform: uppercase;
    }
    .aw-overview-page .aw-overview-title {
      color: var(--aw-overview-text);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: clamp(2.5rem, 6.2vw, 5rem);
      font-weight: 760;
      letter-spacing: -0.055em;
      line-height: 1.02;
      margin: 0;
      max-width: 900px;
      text-wrap: balance;
    }
    .aw-overview-page .aw-overview-title-accent {
      background: linear-gradient(100deg, var(--aw-overview-cyan), var(--aw-overview-indigo) 78%);
      background-clip: text;
      -webkit-background-clip: text;
      color: transparent;
    }
    .aw-overview-page .aw-overview-description {
      color: rgba(241, 245, 249, 0.91);
      font-size: clamp(16px, 1.7vw, 19px);
      line-height: 1.6;
      margin: 20px 0 0;
      max-width: 650px;
    }
    .aw-overview-page .aw-overview-location {
      align-items: center;
      background: rgba(33, 36, 28, 0.74);
      border: 1px solid rgba(241, 245, 249, 0.23);
      border-radius: 999px;
      color: var(--aw-overview-text);
      display: inline-flex;
      font-size: 14px;
      font-weight: 600;
      gap: 9px;
      margin-top: 26px;
      padding: 9px 14px;
    }
    .aw-overview-page .aw-overview-location-icon {
      color: var(--aw-overview-cyan);
      height: 18px;
      width: 18px;
    }
    .aw-overview-page .aw-overview-metrics {
      display: grid;
      gap: 18px;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .aw-overview-page .aw-overview-metric-card,
    .aw-overview-page .aw-overview-data-card {
      backdrop-filter: blur(14px);
      background: linear-gradient(135deg, rgba(47, 51, 41, 0.94), rgba(33, 36, 28, 0.92));
      border: 1px solid var(--aw-border);
      border-radius: 16px;
      box-shadow: 0 12px 34px rgba(0, 0, 0, 0.17);
      cursor: default;
      transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
    }
    .aw-overview-page .aw-overview-metric-card {
      min-height: 138px;
      padding: 22px 24px;
    }
    .aw-overview-page .aw-overview-metric-label {
      color: rgba(203, 213, 225, 0.88);
      font-size: 14px;
      font-weight: 650;
      letter-spacing: 0.02em;
      margin: 0;
    }
    .aw-overview-page .aw-overview-metric-value {
      color: var(--aw-overview-text);
      font-size: clamp(25px, 3vw, 34px);
      font-weight: 750;
      letter-spacing: -0.035em;
      line-height: 1.2;
      margin: 12px 0 0;
    }
    .aw-overview-page .aw-overview-metric-detail {
      color: rgba(203, 213, 225, 0.82);
      font-size: 14px;
      line-height: 1.4;
      margin: 5px 0 0;
    }
    .aw-overview-page .aw-overview-explore-heading {
      margin: 10px 0 16px;
    }
    .aw-overview-page .aw-overview-explore-kicker {
      color: var(--aw-overview-cyan);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.12em;
      margin: 0 0 6px;
      text-transform: uppercase;
    }
    .aw-overview-page .aw-overview-explore-title {
      color: var(--aw-overview-text);
      font-size: clamp(25px, 3vw, 32px);
      font-weight: 720;
      letter-spacing: -0.035em;
      margin: 0;
    }
    .aw-overview-page .aw-overview-data-grid {
      display: grid;
      gap: 16px;
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }
    .aw-overview-page .aw-overview-data-card {
      min-height: 148px;
      padding: 20px;
    }
    .aw-overview-page .aw-overview-data-icon {
      color: var(--aw-overview-cyan);
      fill: none;
      height: 26px;
      stroke: currentColor;
      stroke-linecap: round;
      stroke-linejoin: round;
      stroke-width: 1.8;
      width: 26px;
    }
    .aw-overview-page .aw-overview-data-title {
      color: var(--aw-overview-text);
      font-size: 16px;
      font-weight: 680;
      line-height: 1.3;
      margin: 13px 0 5px;
    }
    .aw-overview-page .aw-overview-data-copy {
      color: rgba(203, 213, 225, 0.83);
      font-size: 14px;
      line-height: 1.45;
      margin: 0;
    }
    .aw-overview-page .aw-overview-provenance {
      border-top: 1px solid rgba(241, 245, 249, 0.14);
      color: rgba(203, 213, 225, 0.84);
      font-size: 13px;
      line-height: 1.5;
      margin: 0;
      padding: 16px 2px 0;
    }
    @keyframes aw-overview-rain-fall {
      from { background-position: 0 0; }
      to { background-position: 0 360px; }
    }
    @media (hover: hover) and (prefers-reduced-motion: no-preference) {
      .aw-overview-page .aw-overview-metric-card:hover,
      .aw-overview-page .aw-overview-data-card:hover {
        border-color: rgba(56, 189, 248, 0.42);
        box-shadow: 0 16px 38px rgba(0, 0, 0, 0.25), 0 0 24px rgba(56, 189, 248, 0.08);
        transform: translateY(-2px);
      }
    }
    @media (prefers-reduced-motion: reduce) {
      .aw-overview-page .aw-overview-rain-layer { animation: none; }
      .aw-overview-page .aw-overview-metric-card,
      .aw-overview-page .aw-overview-data-card { transition: none; }
    }
    .aw-location { color: var(--aw-secondary-text); font-size: 16px; }
    .aw-metric-card {
      background: linear-gradient(145deg, rgba(47, 51, 41, 0.98), rgba(38, 42, 33, 0.98));
      border: 1px solid var(--aw-border);
      border-radius: 14px; box-shadow: 0 10px 24px rgba(0, 0, 0, 0.18);
      height: 100%; min-height: 144px; padding: 20px;
    }
    .aw-metric-top { align-items: center; display: flex; justify-content: space-between; gap: 8px; }
    .aw-metric-label { color: var(--aw-secondary-text); font-size: 14px; font-weight: 600; }
    .aw-metric-icon {
      align-items: center; background: transparent; border-radius: 0;
      color: var(--aw-module-accent); display: inline-flex; font-size: 16px; height: 32px;
      justify-content: center; width: 32px;
    }
    .aw-metric-value {
      color: var(--aw-module-accent); font-size: 30px; font-weight: 700;
      font-variant-numeric: tabular-nums; letter-spacing: -0.035em;
      line-height: 1.2; margin-top: 16px; overflow-wrap: anywhere;
    }
    .aw-metric-detail { color: var(--aw-muted); font-size: 13px; line-height: 1.5; margin-top: 8px; }
    .aw-badge {
      align-items: center; border: 1px solid currentColor; border-radius: 4px;
      display: inline-flex; font-size: 13px; font-weight: 650; gap: 7px;
      line-height: 1.25; padding: 8px 12px; vertical-align: middle;
    }
    .aw-badge-icon { align-items: center; display: inline-flex; height: 18px; justify-content: center; width: 18px; }
    .aw-icon { display: inline-block; flex: 0 0 auto; height: 16px; width: 16px; }
    .aw-badge-icon .aw-icon { height: 13px; width: 13px; }
    .aw-metric-icon .aw-icon { height: 18px; width: 18px; }
    .aw-notice-icon .aw-icon { height: 18px; width: 18px; }
    .aw-empty-title .aw-icon { height: 16px; vertical-align: -3px; width: 16px; }
    .aw-success { background: var(--aw-success-bg); color: var(--aw-success); }
    .aw-warning { background: var(--aw-warning-bg); color: var(--aw-warning); }
    .aw-error { background: var(--aw-error-bg); color: var(--aw-error); }
    .aw-info { background: var(--aw-info-bg); color: var(--aw-secondary-text); }
    .aw-neutral { background: var(--aw-neutral-bg); color: var(--aw-secondary-text); }
    .aw-indigo { background: var(--aw-neutral-bg); color: var(--aw-module-accent); }
    .aw-notice {
      align-items: flex-start; background: rgba(47, 51, 41, 0.94);
      border: 1px solid var(--aw-border); border-radius: 12px; display: flex;
      gap: 16px; margin: 16px 0; padding: 16px;
    }
    .aw-notice.aw-warning { border-left: 4px solid var(--aw-warning); }
    .aw-notice-icon { font-size: 17px; font-weight: 750; line-height: 1.4; }
    .aw-notice-title { color: var(--aw-text); font-family: Georgia, "Times New Roman", serif; font-size: 18px; font-weight: 700; }
    .aw-notice-message { color: var(--aw-secondary-text); font-size: 16px; line-height: 1.55; margin-top: 3px; }
    .aw-card-heading {
      border-bottom: 1px solid var(--aw-border);
      color: var(--aw-text);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: -0.01em;
      margin: 0 0 8px;
      padding-bottom: 12px;
    }
    .aw-card-description { color: var(--aw-muted); font-size: 13px; margin: 0 0 16px; }
    .aw-empty {
      background: transparent; border-bottom: 1px solid var(--aw-border);
      border-top: 1px solid var(--aw-border); color: var(--aw-secondary-text);
      padding: 24px 0; text-align: left;
    }
    .aw-empty-title { color: var(--aw-text); font-size: 16px; font-weight: 650; margin-bottom: 5px; }
    .aw-empty-message { font-size: 13px; line-height: 1.55; }
    .aw-chart-caption { color: var(--aw-muted); font-size: 13px; margin-top: 8px; }
    .aw-aqi-legend { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 24px; }
    .aw-aqi-chip { align-items: center; background: transparent; border: 0; color: var(--aw-secondary-text); display: inline-flex; font-size: 13px; gap: 8px; padding: 4px 0; }
    .aw-aqi-dot { border-radius: 50%; height: 8px; width: 8px; }
    .aw-flow { display: grid; gap: 24px; grid-template-columns: repeat(3, minmax(0, 1fr)); margin: 8px 0 24px; }
    .aw-flow-step { background: rgba(47, 51, 41, 0.72); border: 1px solid var(--aw-border); border-radius: 12px; min-height: 120px; padding: 16px; }
    .aw-flow-index { color: var(--aw-module-accent); font-size: 13px; font-weight: 750; letter-spacing: 0.08em; }
    .aw-flow-title { color: var(--aw-text); font-family: Georgia, "Times New Roman", serif; font-size: 18px; font-weight: 700; margin-top: 8px; }
    .aw-flow-copy { color: var(--aw-muted); font-size: 13px; line-height: 1.5; margin-top: 5px; }
    .aw-target-grid { display: grid; gap: 16px; grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .aw-target {
      background: linear-gradient(145deg, rgba(47, 51, 41, 0.96), rgba(38, 42, 33, 0.94));
      border: 1px solid var(--aw-border); border-radius: 12px;
      height: 100%; min-height: 190px; padding: 16px;
    }
    .aw-target-head { align-items: center; display: flex; justify-content: space-between; gap: 8px; }
    .aw-target-name { color: var(--aw-text); font-family: Georgia, "Times New Roman", serif; font-size: 16px; font-weight: 700; overflow-wrap: anywhere; }
    .aw-target-index { color: var(--aw-module-accent); font-size: 12px; font-weight: 750; }
    .aw-target-visual {
      align-items: end; background: linear-gradient(180deg, rgba(184,189,176,0.03), rgba(184,189,176,0.10));
      border: 1px solid var(--aw-border-soft); border-radius: 8px; display: flex; height: 78px;
      gap: 5px; margin: 14px 0 10px; padding: 10px;
    }
    .aw-target-bar { background: var(--aw-module-accent); border-radius: 2px 2px 0 0; flex: 1; opacity: 0.28; }
    .aw-target-status { color: var(--aw-muted); font-size: 12px; line-height: 1.4; }
    .aw-target .aw-badge { margin-top: 12px; }
    .aw-status-panel { background: rgba(47, 51, 41, 0.78); border: 1px solid var(--aw-border); border-radius: 12px; min-height: 112px; padding: 18px; }
    .aw-status-label { color: var(--aw-muted); font-size: 13px; font-weight: 650; text-transform: uppercase; letter-spacing: 0.07em; }
    .aw-status-value { color: var(--aw-text); font-size: 16px; font-weight: 650; line-height: 1.45; margin-top: 10px; overflow-wrap: anywhere; }
    .aw-status-detail { color: var(--aw-secondary-text); font-size: 15px; line-height: 1.55; margin-top: 8px; max-width: 64ch; }
    .aw-standard { color: var(--aw-muted); font-size: 13px; }
    @media (max-width: 900px) {
      [data-testid="stMainBlockContainer"] { padding: 24px 16px 40px; }
      .aw-flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .aw-target-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
      [data-testid="stColumn"] { flex: 1 1 100% !important; max-width: 100% !important; width: 100% !important; }
    }
    @media (max-width: 640px) {
      [data-testid="stMainBlockContainer"] { padding: 68px 16px 32px; }
      [data-testid="stSidebar"],
      [data-testid="stHeader"] button[aria-label="Expand sidebar"] {
        display: none !important;
      }
      [data-testid="stSelectbox"] { display: block !important; }
      .aw-page-title { font-size: 32px; }
      .aw-page-subtitle { font-size: 16px; }
      .aw-metric-card { min-height: 120px; padding: 16px; }
      .aw-flow { grid-template-columns: minmax(0, 1fr); }
      .aw-target-grid { grid-template-columns: minmax(0, 1fr); }
    }
    @media (max-width: 900px) {
      .aw-overview-page .aw-overview-data-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .aw-overview-page .aw-overview-hero-content { padding: 48px 40px; }
    }
    @media (max-width: 640px) {
      .aw-overview-page { gap: 18px; }
      .aw-overview-page .aw-overview-hero { background-position: 64% center; min-height: 500px; }
      .aw-overview-page .aw-overview-hero-content { min-height: 500px; padding: 30px 24px; }
      .aw-overview-page .aw-overview-brand { gap: 10px; margin-bottom: 30px; }
      .aw-overview-page .aw-overview-logo { height: 50px; width: 58px; }
      .aw-overview-page .aw-overview-wordmark { font-size: 19px; }
      .aw-overview-page .aw-overview-title { font-size: clamp(2.35rem, 10vw, 3.45rem); }
      .aw-overview-page .aw-overview-description { font-size: 16px; margin-top: 16px; }
      .aw-overview-page .aw-overview-location { margin-top: 20px; }
      .aw-overview-page .aw-overview-metrics { gap: 12px; grid-template-columns: minmax(0, 1fr); }
      .aw-overview-page .aw-overview-metric-card { min-height: 122px; padding: 18px; }
      .aw-overview-page .aw-overview-data-grid { gap: 12px; }
      .aw-overview-page .aw-overview-data-card { min-height: 140px; padding: 16px; }
      .aw-overview-page .aw-overview-data-title { font-size: 15px; }
      .aw-overview-page .aw-overview-data-copy { font-size: 13px; }
    }
    </style>
    """
    st.markdown(
        stylesheet.replace("__TOKEN_VARIABLES__", variables).replace(
            "__MODULE_ACCENT__", accent_token
        ),
        unsafe_allow_html=True,
    )


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _icon(name: str, class_name: str) -> str:
    path = ICON_PATHS.get(name, ICON_PATHS["info"])
    return (
        f'<svg class="{class_name}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true" focusable="false">{path}</svg>'
    )


def _overview_icon(name: str) -> str:
    return (
        '<svg class="aw-overview-data-icon" viewBox="0 0 24 24" '
        f'aria-hidden="true" focusable="false">{OVERVIEW_ICON_PATHS[name]}</svg>'
    )


def _status_badge(label: str, variant: str = "info") -> str:
    safe_variant = variant if variant in STATUS_ICONS else "neutral"
    return (
        f'<span class="aw-badge aw-{safe_variant}" role="status">'
        f'<span class="aw-badge-icon">{_icon(STATUS_ICONS[safe_variant], "aw-icon")}</span>'
        f'<span>{_escape(label)}</span></span>'
    )


def _metric_card_markup(
    label: str,
    value: str,
    detail: str,
    *,
    icon: str = "•",
    variant: str = "info",
    overview: bool = False,
) -> str:
    overview_class = " aw-overview-metric" if overview else ""
    return f"""
        <div class="aw-metric-card{overview_class}">
          <div class="aw-metric-top">
            <div class="aw-metric-label">{_escape(label)}</div>
            <span class="aw-metric-icon aw-{_escape(variant)}">{_icon(icon, "aw-icon")}</span>
          </div>
          <div class="aw-metric-value">{_escape(value)}</div>
          <div class="aw-metric-detail">{_escape(detail)}</div>
        </div>
        """


def _metric_card(
    label: str,
    value: str,
    detail: str,
    *,
    icon: str = "•",
    variant: str = "info",
    overview: bool = False,
) -> None:
    st.markdown(
        _metric_card_markup(
            label,
            value,
            detail,
            icon=icon,
            variant=variant,
            overview=overview,
        ),
        unsafe_allow_html=True,
    )


def _page_header(
    title: str,
    subtitle: str,
    *,
    eyebrow: str = "AGENTWEATHER / ABBOTTABAD",
    badge: tuple[str, str] | None = None,
) -> None:
    badge_markup = ""
    if badge is not None:
        badge_markup = _status_badge(badge[0], badge[1])
    st.markdown(
        f"""
        <header class="aw-page-header">
          <div class="aw-eyebrow">{_escape(eyebrow)}</div>
          <h1 class="aw-page-title">{_escape(title)}</h1>
          <p class="aw-page-subtitle">{_escape(subtitle)}</p>
          {badge_markup}
        </header>
        """,
        unsafe_allow_html=True,
    )


def _notice_panel(title: str, message: str, variant: str = "info") -> None:
    safe_variant = variant if variant in STATUS_ICONS else "info"
    st.markdown(
        f"""
        <div class="aw-notice aw-{safe_variant}" role="status">
          <span class="aw-notice-icon">{_icon(STATUS_ICONS[safe_variant], "aw-icon")}</span>
          <div>
            <div class="aw-notice-title">{_escape(title)}</div>
            <div class="aw-notice-message">{_escape(message)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _empty_state(title: str, message: str, icon: str = "i") -> None:
    st.markdown(
        f"""
        <div class="aw-empty" role="status">
          <div class="aw-empty-title">{_icon(icon, "aw-icon")} {_escape(title)}</div>
          <div class="aw-empty-message">{_escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@contextmanager
def _section_card(title: str, description: str = "") -> Iterator[None]:
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="aw-card-heading">{_escape(title)}</div>
            {f'<div class="aw-card-description">{_escape(description)}</div>' if description else ""}
            """,
            unsafe_allow_html=True,
        )
        yield


def _date_window(data: pd.DataFrame) -> tuple[Any, Any] | None:
    minimum = data["time"].min().date()
    maximum = data["time"].max().date()
    default_start = max(minimum, maximum - timedelta(days=29))
    with _section_card("Date range", "Select an inclusive range of historical UTC dates."):
        start_col, end_col = st.columns(2)
        with start_col:
            start = st.date_input(
                "From (UTC)",
                value=default_start,
                min_value=minimum,
                max_value=maximum,
                key="weather_date_start",
            )
        with end_col:
            end = st.date_input(
                "To (UTC)",
                value=maximum,
                min_value=minimum,
                max_value=maximum,
                key="weather_date_end",
            )
    selected = (start, end)
    if not isinstance(selected, (tuple, list)) or len(selected) != 2:
        _notice_panel("Choose both dates", "Select a start and end date to filter the charts.", "warning")
        return None
    if selected[0] is None or selected[1] is None:
        _notice_panel("Choose both dates", "Select a start and end date to filter the charts.", "warning")
        return None
    if selected[0] > selected[1]:
        _notice_panel("Date range is invalid", "The start date must be on or before the end date.", "warning")
        return None
    return selected[0], selected[1]


def _chart(
    data: pd.DataFrame,
    column: str,
    *,
    chart_type: str = "line",
) -> None:
    if column not in data:
        _empty_state(
            "Variable not available",
            f"The validated dataset does not contain {column}.",
        )
        return
    label = CHART_LABELS[column]
    unit = CHART_UNITS[column]
    numeric = pd.to_numeric(data[column], errors="coerce")
    records = []
    for timestamp, raw_value in zip(data["time"], numeric):
        finite = not pd.isna(raw_value) and math.isfinite(float(raw_value))
        value = float(raw_value) if finite else None
        record: dict[str, Any] = {
            "time": pd.Timestamp(timestamp).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "value": value,
        }
        if column == "us_aqi" and value is not None:
            record["category"] = _aqi_category(value)
        records.append(record)
    if not any(record["value"] is not None for record in records):
        _empty_state(
            f"No {label.lower()} values for this range",
            "Try a wider date range or check whether this variable has validated observations.",
        )
        return

    color = CHART_COLORS.get(column, COLOR_TOKENS["accent-weather"])
    spec: dict[str, Any] = {
        "data": {"values": records},
        "width": "container",
        "height": 260,
        "mark": {
            "type": "bar" if chart_type == "bar" else "line",
            "color": color,
            "invalid": "break-paths-filter-domains",
            "point": {"filled": True, "size": 20},
        },
        "encoding": {
            "x": {
                "field": "time",
                "type": "temporal",
                "axis": {
                    "title": "Time (UTC)",
                    "format": "%b %d",
                    "labelAngle": -20,
                    "grid": False,
                },
            },
            "y": {
                "field": "value",
                "type": "quantitative",
                "axis": {"title": f"{label} ({unit})", "format": "~s"},
            },
            "tooltip": [
                {
                    "field": "time",
                    "type": "temporal",
                    "title": "Time (UTC)",
                    "format": "%Y-%m-%d %H:%M",
                },
                {
                    "field": "value",
                    "type": "quantitative",
                    "title": f"{label} ({unit})",
                    "format": ".2f",
                },
            ],
        },
        "config": {
            "background": "transparent",
            "view": {"stroke": "transparent"},
            "tooltip": {
                "fill": COLOR_TOKENS["card"],
                "stroke": COLOR_TOKENS["border"],
                "color": COLOR_TOKENS["text"],
                "titleColor": COLOR_TOKENS["text"],
                "labelColor": COLOR_TOKENS["secondary-text"],
                "fontSize": 13,
                "titleFontSize": 13,
                "cornerRadius": 8,
                "padding": 10,
            },
            "axis": {
                "labelColor": COLOR_TOKENS["secondary-text"],
                "titleColor": COLOR_TOKENS["text"],
                "gridColor": COLOR_TOKENS["border-soft"],
                "domainColor": COLOR_TOKENS["border-strong"],
                "tickColor": COLOR_TOKENS["border-strong"],
                "labelFontSize": 14,
                "titleFontSize": 14,
                "titleFontWeight": 600,
            },
            "legend": {
                "labelColor": COLOR_TOKENS["secondary-text"],
                "titleColor": COLOR_TOKENS["text"],
                "labelFontSize": 14,
                "titleFontSize": 14,
            },
        },
    }

    if column == "us_aqi":
        spec["mark"] = {
            "type": "point",
            "filled": True,
            "size": 42,
            "opacity": 0.95,
        }
        spec["encoding"]["color"] = {
            "field": "category",
            "type": "nominal",
            "scale": {"domain": list(AQI_CATEGORIES), "range": list(AQI_COLORS)},
            "legend": {"title": "US EPA AQI category", "orient": "bottom"},
        }
        spec["encoding"]["tooltip"].append(
            {"field": "category", "type": "nominal", "title": "US EPA category"}
        )
    elif chart_type != "bar":
        spec["mark"]["strokeWidth"] = 3
        spec["mark"]["opacity"] = 0.95

    with _section_card(
        label,
        f"{_sum_finite(records):,} validated hourly observations · UTC",
    ):
        st.vega_lite_chart(
            spec,
            width="stretch",
            height=300,
            theme=None,
        )
        st.markdown(
            f'<div class="aw-chart-caption">{_sum_finite(records):,} plotted observations</div>',
            unsafe_allow_html=True,
        )


def _sum_finite(records: list[dict[str, Any]]) -> int:
    return sum(record["value"] is not None for record in records)


def _aqi_category(value: float) -> str:
    if value <= 50:
        return AQI_CATEGORIES[0]
    if value <= 100:
        return AQI_CATEGORIES[1]
    if value <= 150:
        return AQI_CATEGORIES[2]
    if value <= 200:
        return AQI_CATEGORIES[3]
    if value <= 300:
        return AQI_CATEGORIES[4]
    return AQI_CATEGORIES[5]


def _latest_value(data: pd.DataFrame, column: str) -> tuple[str, str] | None:
    if column not in data:
        return None
    chart_data = prepare_chart_data(data, column)
    if chart_data.empty:
        return None
    latest = chart_data.iloc[-1]
    timestamp = pd.Timestamp(latest["time"]).strftime("%Y-%m-%d %H:%M")
    return f"{float(latest['value']):,.1f}", f"Latest validated value · {timestamp} UTC"


def _render_overview(data: pd.DataFrame | None) -> None:
    history_available = data is not None and not data.empty
    records_value = f"{len(data):,}" if history_available else "Unavailable"
    coverage_value = (
        f"{data['time'].min().strftime('%Y-%m-%d')} to "
        f"{data['time'].max().strftime('%Y-%m-%d')}"
        if history_available
        else "Unavailable"
    )
    logo_svg = " ".join(OVERVIEW_LOGO_SVG.split())
    metric_cards = (
        '<article class="aw-overview-metric-card">'
        '<p class="aw-overview-metric-label">Historical records</p>'
        f'<p class="aw-overview-metric-value">{_escape(records_value)}</p>'
        '<p class="aw-overview-metric-detail">validated hourly rows</p>'
        '</article>'
        '<article class="aw-overview-metric-card">'
        '<p class="aw-overview-metric-label">Coverage</p>'
        f'<p class="aw-overview-metric-value">{_escape(coverage_value)}</p>'
        '<p class="aw-overview-metric-detail">hourly · UTC</p>'
        '</article>'
    )
    explore_cards = "".join(
        (
            '<article class="aw-overview-data-card">'
            f'{_overview_icon(icon_name)}'
            f'<div class="aw-overview-data-title" role="heading" aria-level="3">{_escape(title)}</div>'
            f'<p class="aw-overview-data-copy">{_escape(description)}</p>'
            '</article>'
        )
        for title, description, icon_name in OVERVIEW_EXPLORE_ITEMS
    )
    overview_markup = dedent(
        f"""
        <div class="aw-overview-page" role="region" aria-label="AgentWeather historical analytics">
          <section class="aw-overview-hero" aria-labelledby="aw-overview-title">
            <div class="aw-overview-rain-layer aw-overview-rain-layer--distant" aria-hidden="true"></div>
            <div class="aw-overview-rain-layer" aria-hidden="true"></div>
            <div class="aw-overview-rain-layer aw-overview-rain-layer--near" aria-hidden="true"></div>
            <div class="aw-overview-mist" aria-hidden="true"></div>
            <div class="aw-overview-hero-content">
              <div class="aw-overview-brand">
                {logo_svg}
                <p class="aw-overview-wordmark">AgentWeather</p>
              </div>
              <p class="aw-overview-kicker">Historical weather intelligence</p>
              <div class="aw-overview-title" id="aw-overview-title" role="heading" aria-level="1">
                Weather Intelligence for <span class="aw-overview-title-accent">Abbottabad</span>
              </div>
              <p class="aw-overview-description">
                Explore historical weather patterns, air quality, and atmospheric
                conditions through intelligent analytics.
              </p>
              <span class="aw-overview-location">
                {_icon("pin", "aw-overview-location-icon")}
                <span>Abbottabad, Pakistan</span>
              </span>
            </div>
          </section>
          <section class="aw-overview-metrics" aria-label="Historical archive summary">
            {metric_cards}
          </section>
          <section class="aw-overview-explore" aria-labelledby="aw-overview-explore-title">
            <div class="aw-overview-explore-heading">
              <p class="aw-overview-explore-kicker">Historical patterns</p>
              <div class="aw-overview-explore-title" id="aw-overview-explore-title"
                   role="heading" aria-level="2">Explore the data</div>
            </div>
            <div class="aw-overview-data-grid">{explore_cards}</div>
          </section>
          <p class="aw-overview-provenance">
            <strong>Weather:</strong> Historical weather data has been processed and combined.
            Weather data by <a href="https://open-meteo.com/">Open-Meteo.com</a>.
            License: <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
            <br />
            <strong>Air quality and UV:</strong> Historical values were obtained through the
            <a href="https://open-meteo.com/en/docs/air-quality-api">Open-Meteo Air Quality API</a>
            using CAMS Global atmospheric model estimates, not local ground-station measurements.
            Contains modified <a href="https://atmosphere.copernicus.eu/">Copernicus Atmosphere
            Monitoring Service</a> Information 2022–2025. Neither the European Commission nor
            ECMWF is responsible for any use that may be made of the information.
          </p>
        </div>
        """,
    )
    st.markdown(
        overview_markup,
        unsafe_allow_html=True,
    )


def _render_weather(data: pd.DataFrame | None) -> None:
    _page_header(
        "Weather analytics",
        "Explore observed historical weather conditions by UTC date range.",
    )
    if data is None:
        weather_columns = (
            ("temperature_2m", "Temperature", "line"),
            ("precipitation", "Precipitation", "bar"),
            ("rain_flag", "Rain occurrence", "bar"),
            ("relative_humidity_2m", "Relative humidity", "line"),
            ("pressure_msl", "Sea-level pressure", "line"),
            ("cloud_cover", "Cloud cover", "line"),
            ("wind_speed_10m", "Wind speed", "line"),
            ("wind_direction_10m", "Wind direction", "line"),
            ("wind_gusts_10m", "Wind gusts", "line"),
        )
        _notice_panel(
            "Historical weather unavailable",
            PUBLIC_DATA_UNAVAILABLE,
            "warning",
        )
        for row_start in range(0, len(weather_columns), 2):
            row = st.columns(2)
            for slot, (column, label, _chart_type) in zip(row, weather_columns[row_start:row_start + 2]):
                with slot:
                    with _section_card(label):
                        _empty_state(
                            "Visualization waiting for archive",
                            "Historical data is currently unavailable. These visualizations will appear when the authorized archive is available.",
                            "history",
                        )
        return
    selected = _date_window(data)
    if selected is None:
        return
    filtered = filter_date_range(data, selected[0], selected[1])
    if filtered.empty:
        _empty_state(
            "No records in this range",
            "Choose a date range that includes records from the historical archive.",
        )
        return
    _notice_panel(
        "Range selected",
        f"{len(filtered):,} hourly records · {selected[0]} through {selected[1]} · UTC",
        "info",
    )
    weather_rows = (
        (("temperature_2m", "line"), ("precipitation", "bar")),
        (("rain_flag", "bar"), ("relative_humidity_2m", "line")),
        (("pressure_msl", "line"), ("cloud_cover", "line")),
        (("wind_speed_10m", "line"), ("wind_direction_10m", "line")),
        (("wind_gusts_10m", "line"), (None, "line")),
    )
    for left, right in weather_rows:
        row = st.columns(2)
        for slot, (column, chart_type) in zip(row, (left, right)):
            if column is None:
                continue
            with slot:
                _chart(filtered, column, chart_type=chart_type)


def _render_air_quality(data: pd.DataFrame | None) -> None:
    _page_header(
        "Air quality",
        "Historical pollutant and UV indices from the processed Open-Meteo archive.",
    )
    _notice_panel(
        "CAMS model estimates",
        "CAMS pollutant, AQI, and UV values are model estimates, not station measurements.",
        "info",
    )
    if data is None:
        _notice_panel(
            "Air-quality history unavailable",
            "Historical data is currently unavailable. These visualizations will appear when the authorized archive is available.",
            "warning",
        )
        for row_start in range(0, 4, 2):
            row = st.columns(2)
            for slot, column in zip(row, ("us_aqi", "pm2_5", "pm10", "uv_index")[row_start:row_start + 2]):
                with slot:
                    with _section_card(CHART_LABELS[column]):
                        _empty_state(
                            "Visualization waiting for archive",
                            "Historical data is currently unavailable. These visualizations will appear when the authorized archive is available.",
                            "history",
                        )
        return
    selected = _date_window(data)
    if selected is None:
        return
    filtered = filter_date_range(data, selected[0], selected[1])
    if filtered.empty:
        _empty_state(
            "No records in this range",
            "Choose a date range that includes records from the historical archive.",
        )
        return

    pollutant_columns = ["us_aqi", "pm2_5", "pm10"]
    pollutant_cards = st.columns(len(pollutant_columns))
    for column, slot in zip(pollutant_columns, pollutant_cards):
        latest = _latest_value(filtered, column)
        with slot:
            if latest is None:
                _metric_card(
                    CHART_LABELS[column],
                    "Unavailable",
                    f"{CHART_UNITS[column]} · no validated values in range",
                    icon="info",
                    variant="neutral",
                )
                continue
            value, detail = latest
            if column == "us_aqi":
                numeric_value = float(
                    prepare_chart_data(filtered, column).iloc[-1]["value"]
                )
                detail = f"{_aqi_category(numeric_value)} · US EPA AQI · {detail}"
            _metric_card(
                CHART_LABELS[column],
                value,
                f"{CHART_UNITS[column]} · {detail}",
                icon="air",
                variant="warning" if column == "us_aqi" else "info",
            )

    aqi_legend = "".join(
        f'<span class="aw-aqi-chip"><span class="aw-aqi-dot" '
        f'style="background:{color}" aria-hidden="true"></span>{_escape(category)}</span>'
        for category, color in zip(AQI_CATEGORIES, AQI_COLORS)
    )
    st.markdown(
        '<div class="aw-card-description">US EPA AQI category bands</div>'
        f'<div class="aw-aqi-legend" aria-label="US EPA AQI category legend">{aqi_legend}</div>',
        unsafe_allow_html=True,
    )

    first_row = st.columns(2)
    with first_row[0]:
        _chart(filtered, "us_aqi")
    with first_row[1]:
        _chart(filtered, "pm2_5")
    second_row = st.columns(2)
    with second_row[0]:
        _chart(filtered, "pm10")
    with second_row[1]:
        if "uv_index" in filtered and not prepare_chart_data(filtered, "uv_index").empty:
            _chart(filtered, "uv_index")
        else:
            _empty_state(
                "UV index not available",
                "The archive does not contain validated UV index values for this range.",
            )


def _render_forecasting() -> None:
    _page_header(
        "Forecast architecture",
        "Intended 24-hour pipeline; no forecasts are run here.",
    )
    st.info(
        "Live forecast generation is currently unavailable. "
        "Historical analytics remain available."
    )
    with _section_card("Forecast targets", "Eight target cards · 24-hour horizon · archive-dependent output"):
        targets = WEATHER_TARGETS + AIR_QUALITY_TARGETS
        target_cards = []
        for index, target in enumerate(targets, start=1):
            label = "Rain probability" if target == "rain_flag" else CHART_LABELS[target]
            bars = "".join(
                f'<span class="aw-target-bar" style="height:{18 + ((index * 11 + bar) % 42)}px"></span>'
                for bar in range(12)
            )
            target_cards.append(
                f'<article class="aw-target">'
                f'<div class="aw-target-head"><div class="aw-target-name">{_escape(label)}</div>'
                f'<div class="aw-target-index">T{index:02}</div></div>'
                f'<div class="aw-target-visual" aria-label="Unavailable target visualization">{bars}</div>'
                f'<div class="aw-target-status">24 hourly horizons<br>Data unavailable</div>'
                f'</article>'
            )
        st.markdown(
            '<div class="aw-target-grid" aria-label="Eight forecast targets">'
            + "".join(target_cards)
            + "</div>",
            unsafe_allow_html=True,
        )

    steps = (
        ("01", "Validate input", "UTC timestamps and required input schema"),
        ("02", "Build features", "169-hour historical context window"),
        ("03", "Resolve models", "Approved registry versions only"),
        ("04", "Forecast horizon", "24 hourly steps when enabled"),
        ("05", "Parallel branches", "Weather and air-quality targets"),
        ("06", "Validate output", "Check target names, shape, and values"),
    )
    flow_markup = "".join(
        f'<div class="aw-flow-step"><div class="aw-flow-index">{index}</div>'
        f'<div class="aw-flow-title">{_escape(title)}</div>'
        f'<div class="aw-flow-copy">{_escape(description)}</div></div>'
        for index, title, description in steps
    )
    with _section_card("Intended 24-hour flow"):
        st.markdown(
            f'<div class="aw-flow" aria-label="Intended forecasting architecture">{flow_markup}</div>',
            unsafe_allow_html=True,
        )


def _render_monitoring(
    metrics_path: Path | None,
    drift_path: Path | None,
    logging_emitted: bool,
    file_logging: bool,
) -> None:
    _page_header(
        "Monitoring",
        "Local run metrics, logging status, and supplied drift reports.",
    )
    with _section_card(
        "Forecast run outcomes",
        "Synthetic and production counts are separate.",
    ):
        if metrics_path is None:
            _empty_state(
                "No metrics file supplied",
                "Set AGENTWEATHER_METRICS_FILE to a validated local metrics JSONL file.",
            )
        else:
            try:
                snapshot = load_forecast_metrics(metrics_path)
                rows = summarize_execution_kinds(snapshot)
                run_columns = st.columns(2)
                for row, slot in zip(rows, run_columns):
                    kind = row["run_kind"]
                    is_synthetic = kind == "synthetic"
                    with slot:
                        _metric_card(
                            "Synthetic runs" if is_synthetic else "Production runs",
                            f"{row['total_runs']:,}",
                            f"{row['successful_runs']:,} successful · "
                            f"{row['failed_runs']:,} failed",
                            icon="activity",
                            variant="info" if is_synthetic else "warning",
                        )
                        st.markdown(
                            _status_badge(
                                "Synthetic/test records" if is_synthetic else "Production records",
                                "info" if is_synthetic else "warning",
                            ),
                            unsafe_allow_html=True,
                        )
            except (OSError, TypeError, ValueError) as exc:
                _notice_panel(
                    "Metrics could not be validated",
                    f"Configured metrics file error: {type(exc).__name__}.",
                    "error",
                )

    with _section_card("Structured logging", "Status only; log contents are not displayed."):
        _metric_card(
            "Dashboard event",
            "Emitted" if logging_emitted else "Unavailable",
            "Persistent file logging is configured."
            if file_logging
            else "Structured console logging is active; no log file is configured.",
            icon="activity",
            variant="success" if logging_emitted else "warning",
        )

    with _section_card(
        "Data drift",
        "Reports appear only when an explicit Phase 7C report path is configured.",
    ):
        if drift_path is None:
            _empty_state(
                "No drift report supplied",
                "The dashboard does not calculate PSI or infer drift from historical charts.",
            )
            return
        try:
            report = load_drift_report(drift_path)
        except (OSError, TypeError, ValueError) as exc:
            _notice_panel(
                "Drift report could not be validated",
                f"Configured report error: {type(exc).__name__}.",
                "error",
            )
            return

        baseline_kind = report["reference_metadata"]["baseline_kind"]
        summary = report["summary"]
        baseline_label = (
            "Synthetic reference baseline"
            if baseline_kind == "synthetic"
            else "Unapproved reference baseline"
        )
        st.markdown(
            _status_badge(baseline_label, "info" if baseline_kind == "synthetic" else "warning"),
            unsafe_allow_html=True,
        )
        drift_columns = st.columns(2)
        with drift_columns[0]:
            _metric_card(
                "Drifted features",
                f"{summary['drifted_feature_count']} / {summary['feature_count']}",
                "PSI threshold flags in the supplied report",
                icon="drift",
                variant="warning" if summary["drift_detected"] else "success",
            )
        with drift_columns[1]:
            _metric_card(
                "Reference provenance",
                "Synthetic" if baseline_kind == "synthetic" else "Unapproved",
                "No approved production baseline is available",
                icon="info",
                variant="warning",
            )
        if report["features"]:
            safe_features = [
                {
                    "Feature": feature.get("feature_name", "unknown"),
                    "PSI": feature.get("psi"),
                    "Threshold": feature.get("threshold"),
                    "Flagged": feature.get("drift_detected"),
                }
                for feature in report["features"]
                if isinstance(feature, dict)
            ]
            st.dataframe(pd.DataFrame(safe_features), hide_index=True, width="stretch")
        _notice_panel(
            "Interpretation boundary",
            "PSI indicates distribution shift only; it does not establish concept drift or model degradation.",
            "warning",
        )


def _render_system_status(
    data: pd.DataFrame | None,
    registry: dict[str, Any],
    workflow_configured: bool,
) -> None:
    _page_header(
        "System status",
        "Historical archive, model governance, and offline workflow status.",
    )
    status = build_system_status(
        data_available=data is not None,
        registry=registry,
        workflow_configured=workflow_configured,
    )
    historical_range = (
        f"{data['time'].min().strftime('%Y-%m-%d')} – "
        f"{data['time'].max().strftime('%Y-%m-%d')}"
        if data is not None and not data.empty
        else "Processed historical archive unavailable."
    )
    registry_value = (
        f"{registry.get('candidate_count', 0)} candidate versions / "
        f"{registry.get('approved_count', 0)} approved versions"
        if registry.get("available")
        else "Registry metadata unavailable"
    )
    status_items = (
        (
            "Historical archive",
            _status_badge(status["historical_data"], "success" if data is not None else "warning"),
            historical_range,
        ),
        (
            "Model registry",
            _status_badge(registry_value, "neutral"),
            "The dashboard does not load or promote model artifacts.",
        ),
        (
            "Offline automation",
            _status_badge(
                "Manual-only workflow configured"
                if workflow_configured
                else "Workflow not configured",
                "info" if workflow_configured else "neutral",
            ),
            "Validation is offline; workflow run results are not queried here.",
        ),
        (
            "Production readiness",
            _status_badge("Not production-ready", "warning"),
            "Live forecasting requires verified live data sources and approved models. Neither is active; "
            "production inference, automatic retraining, and scheduled forecasts are inactive.",
        ),
    )
    with _section_card("Readiness at a glance"):
        status_columns = st.columns(2)
        for index, (label, value, detail) in enumerate(status_items):
            with status_columns[index % 2]:
                st.markdown(
                    f"""
                    <div class="aw-status-panel">
                      <div class="aw-status-label">{_escape(label.replace("_", " "))}</div>
                      <div class="aw-status-value">{value}</div>
                      <div class="aw-status-detail">{_escape(detail)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with _section_card("Data provenance"):
        st.markdown(
            "**Historical weather:** processed Open-Meteo archive. "
            "**Air quality and UV:** CAMS Global atmospheric model estimates, not ground-station measurements. "
            "The dashboard makes no live provider calls and does not access Phase 4 held-out evaluation reports."
        )


def main() -> None:
    section = st.session_state.get("dashboard_section", SECTION_OPTIONS[0])
    if section not in MODULE_ACCENT_TOKENS:
        section = SECTION_OPTIONS[0]
    st.session_state["dashboard_section"] = section
    st.session_state.setdefault("mobile_dashboard_section", section)
    _inject_styles(section)
    root = project_root()
    data_path = historical_data_path(root)
    data, data_error = _load_dashboard_data(data_path)
    if data_error and section != "Overview":
        _notice_panel("Historical data unavailable", data_error, "warning")

    registry = load_registry_summary(root)
    workflow_configured = (root / ".github" / "workflows" / "offline-validation.yml").is_file()
    logging_emitted, file_logging = _log_dashboard_view(root)
    if data_error:
        log_event(
            logging.getLogger("agentweather.dashboard"),
            event="dashboard.historical_data_unavailable",
            component="dashboard",
            outcome="archive_unavailable",
            level=logging.WARNING,
        )
    metrics_path = _configured_path(root, "AGENTWEATHER_METRICS_FILE")
    drift_path = _configured_path(root, "AGENTWEATHER_DRIFT_REPORT_FILE")

    st.sidebar.markdown(
        """
        <div class="aw-brand">
          <div class="aw-brand-mark" aria-hidden="true">AW</div>
          <div>
            <div class="aw-brand-name">AgentWeather</div>
            <div class="aw-brand-subtitle">Weather Intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sidebar_location = "Abbottabad, Pakistan"
    if section != "Overview":
        sidebar_location += " · Offline analytics"
    st.sidebar.markdown(
        f'<div class="aw-location">{_escape(sidebar_location)}</div>',
        unsafe_allow_html=True,
    )
    for nav_section in SECTION_OPTIONS:
        nav_key = MODULE_ACCENT_TOKENS[nav_section].replace("-", "_")
        st.sidebar.button(
            nav_section,
            key=f"nav_{nav_key}",
            type="primary" if nav_section == section else "secondary",
            width="stretch",
            on_click=_select_dashboard_section,
            args=(nav_section,),
        )
    if section != "Overview":
        st.sidebar.divider()
        st.sidebar.markdown(
            f'<div class="aw-sidebar-footer"><strong>{_icon("info", "aw-icon")} System status</strong><br>'
            f'Historical archive: {_escape("available" if data is not None else "unavailable")}<br>'
            "Offline analytics</div>",
            unsafe_allow_html=True,
        )
    st.selectbox(
        "Mobile dashboard section",
        SECTION_OPTIONS,
        label_visibility="collapsed",
        key="mobile_dashboard_section",
        on_change=_sync_sidebar_section,
    )
    section = st.session_state["dashboard_section"]

    if section == "Overview":
        _render_overview(data)
    elif section == "Weather analytics":
        _render_weather(data)
    elif section == "Air Quality":
        _render_air_quality(data)
    elif section == "Forecasting":
        _render_forecasting()
    elif section == "Monitoring":
        _render_monitoring(metrics_path, drift_path, logging_emitted, file_logging)
    else:
        _render_system_status(data, registry, workflow_configured)


if __name__ == "__main__":
    main()

"""DocRouter - Enterprise AI Document Classification & Routing Dashboard."""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import html
import importlib
import inspect
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "general_doc_router_svc_c05.joblib"
ASSETS_DIR = ROOT / "assets"
BRAND_IMAGE_SOURCE = Path(
    r"D:\Uni_Bedo\Courses\DEPI\AI-Document-Classification\Ai-document-classification\Gemini_Generated_Image_nc2ceknc2ceknc2c.jpeg"
)
BRAND_IMAGE_LOCAL = ASSETS_DIR / "Gemini_Generated_Image_nc2ceknc2ceknc2c.jpeg"
USER = "local_user"
APP_VERSION = "v1.2.0"
MAX_MB = 25
ALLOWED = {".pdf", ".docx", ".txt"}

DEPARTMENTS = [
    "Administration",
    "Business Development",
    "Compliance",
    "Customer Service",
    "Engineering",
    "Executive Management",
    "Facilities",
    "Finance",
    "HR",
    "IT Security",
    "Internal Audit",
    "Internal Communications",
    "Legal",
    "Maintenance",
    "Management",
    "Marketing",
    "Operations",
    "Procurement",
    "Project Management",
    "Public Relations",
    "Quality Assurance",
    "Risk Management",
    "Sales",
    "Technical Department",
]

WORKSPACE_PAGES = [
    "Overview",
    "Upload Documents",
    "Document History",
    "Human Review",
]
MANAGEMENT_PAGES = [
    "Departments",
    "Analytics",
    "Audit Log",
]
PAGE_ICONS = {
    "Overview": "layout-dashboard",
    "Upload Documents": "cloud-upload",
    "Document History": "history",
    "Human Review": "clipboard-check",
    "Departments": "building-2",
    "Analytics": "chart-no-axes-combined",
    "Audit Log": "scroll-text",
}

st.set_page_config(
    page_title="DocRouter — AI Document Classification & Routing",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Design System (Enterprise Graphite & Cyan/Blue Dark SaaS)
# --------------------------------------------------------------------------- #
CSS = """
:root {
  --bg-app: #0F141B;
  --bg-sidebar: #111821;
  --bg-surface: #171F2A;
  --bg-surface-2: #1E2836;
  --bg-surface-hover: #263447;
  --border: #2A374A;
  --border-strong: #3A4B64;
  --text-primary: #F8FAFC;
  --text-secondary: #94A3B8;
  --text-muted: #64748B;
  --accent: #38BDF8;
  --accent-blue: #3B82F6;
  --accent-soft: rgba(56, 189, 248, 0.13);
  --success: #10B981;
  --success-soft: rgba(16, 185, 129, 0.14);
  --warning: #F59E0B;
  --warning-soft: rgba(245, 158, 11, 0.14);
  --danger: #EF4444;
  --danger-soft: rgba(239, 68, 68, 0.14);
}

.stApp, [data-testid="stAppViewContainer"] {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background-color: var(--bg-app) !important;
  color: var(--text-primary) !important;
}

#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"] {
  display: none !important;
}

header[data-testid="stHeader"] {
  background: rgba(15, 20, 27, 0.78) !important;
  backdrop-filter: blur(8px);
}

/* Keep sidebar toggle / menu control visible and clean */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
button[kind="header"] {
  display: inline-flex !important;
  visibility: visible !important;
  opacity: 1 !important;
  color: var(--text-primary) !important;
  background: var(--bg-surface-2) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
}

.block-container {
  padding: 1.3rem 2.1rem 3rem !important;
  max-width: 1400px !important;
}

/* Responsive Dark Sidebar */
[data-testid="stSidebar"] {
  background-color: var(--bg-sidebar) !important;
  border-right: 1px solid var(--border) !important;
  width: 276px !important;
}
@media (max-width: 768px) {
  [data-testid="stSidebar"] {
    width: 82vw !important;
  }
  .block-container {
    padding: 1rem 1rem 2.5rem !important;
  }
}
[data-testid="stSidebar"] > div:first-child {
  padding: 1.15rem 0.9rem 1.25rem !important;
}

.sb-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 6px 8px 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 14px;
}
.sb-logo {
  width: 36px;
  height: 36px;
  border-radius: 9px;
  background: #141E30;
  border: 1px solid #2A3B5C;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: #38BDF8;
}
.sb-brand-title {
  color: #F8FAFC;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
.sb-brand-sub {
  color: var(--text-muted);
  font-size: 11px;
  line-height: 1.3;
  margin-top: 2px;
}

.sb-section {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-muted);
  padding: 10px 10px 6px;
}

/* Sidebar Navigation Row (Icon + Label side-by-side cleanly) */
.sb-nav-row {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  color: var(--text-secondary);
}
.sb-nav-ic {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  flex-shrink: 0;
  color: var(--text-secondary);
}

[data-testid="stSidebar"] .stButton > button {
  width: 100% !important;
  justify-content: flex-start !important;
  text-align: left !important;
  background: transparent !important;
  border: 1px solid transparent !important;
  color: var(--text-secondary) !important;
  padding: 0.52rem 0.75rem !important;
  border-radius: 8px !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  margin-bottom: 3px !important;
  transition: all 0.14s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: var(--bg-surface-2) !important;
  color: #F8FAFC !important;
  border-color: var(--border) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: rgba(56, 189, 248, 0.14) !important;
  border: 1px solid rgba(56, 189, 248, 0.36) !important;
  color: #F8FAFC !important;
  font-weight: 600 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
  color: #F8FAFC !important;
}

.sb-status-card {
  margin-top: 18px;
  padding: 12px 13px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  font-size: 12px;
}
.sb-status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 3.5px 0;
  color: var(--text-secondary);
}
.sb-status-row b {
  color: var(--text-primary);
  font-weight: 600;
}
.sb-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--success);
  margin-right: 6px;
}
.sb-dot.warn {
  background: var(--warning);
}
.sb-footer {
  margin-top: 10px;
  padding: 6px 8px 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
  color: var(--text-muted);
}

/* Page Header & Brand Visual */
.dr-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 16px;
  padding: 16px 18px;
  margin-bottom: 20px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 12px;
}
.dr-header-left {
  display: flex;
  align-items: center;
  gap: 14px;
  min-width: 0;
  flex: 1 1 320px;
}
.dr-header-ic {
  width: 42px;
  height: 42px;
  border-radius: 10px;
  background: var(--bg-surface-2);
  border: 1px solid var(--border-strong);
  color: var(--accent);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.dr-header h1 {
  margin: 0;
  font-size: 23px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--text-primary);
  line-height: 1.2;
}
.dr-header p {
  margin: 4px 0 0;
  font-size: 13px;
  color: var(--text-secondary);
}
.dr-brand-media {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 6px 10px;
  background: var(--bg-surface-2);
  border: 1px solid var(--border-strong);
  border-radius: 10px;
  max-width: 172px;
  max-height: 68px;
  flex-shrink: 0;
}
.dr-brand-img {
  width: auto;
  height: auto;
  max-width: 152px;
  max-height: 54px;
  object-fit: contain;
  border-radius: 6px;
  display: block;
}

/* KPI Grids & Cards */
.kpi-grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 14px;
}
.kpi-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}
@media (max-width: 1100px) {
  .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  .kpi-grid-4, .kpi-grid-3 { grid-template-columns: 1fr; }
}

.kpi-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 16px 18px;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}
.kpi-card:hover {
  border-color: var(--border-strong);
  background: var(--bg-surface-2);
}
.kpi-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.kpi-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-secondary);
}
.kpi-badge-ic {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.tone-accent { background: var(--accent-soft); color: var(--accent); }
.tone-success { background: var(--success-soft); color: var(--success); }
.tone-warning { background: var(--warning-soft); color: var(--warning); }
.tone-danger { background: var(--danger-soft); color: var(--danger); }
.tone-neutral { background: rgba(148, 163, 184, 0.14); color: #E2E8F0; }

.kpi-metric {
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--text-primary);
  margin-top: 10px;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.kpi-foot {
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 6px;
}

/* Containers & Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--bg-surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  box-shadow: none !important;
}
.card-title {
  font-size: 15px;
  font-weight: 600;
  color: var(--text-primary);
  margin: 0 0 2px;
}
.card-sub {
  font-size: 12.5px;
  color: var(--text-secondary);
  margin-bottom: 10px;
}

/* Tables */
.dr-table-wrap {
  overflow-x: auto;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 12px;
}
.dr-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.dr-table th {
  background: var(--bg-surface-2);
  color: var(--text-secondary);
  font-weight: 600;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  text-align: left;
  padding: 11px 14px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
.dr-table td {
  padding: 11px 14px;
  border-bottom: 1px solid var(--border);
  color: var(--text-primary);
  vertical-align: middle;
}
.dr-table tr:last-child td {
  border-bottom: none;
}
.dr-table tbody tr:hover td {
  background: var(--bg-surface-hover);
}
.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 12px;
  color: var(--text-secondary);
}

/* Status Badges */
.dr-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  white-space: nowrap;
  border: 1px solid transparent;
}
.pill-auto {
  background: var(--success-soft);
  color: #34D399;
  border-color: rgba(16, 185, 129, 0.28);
}
.pill-approved {
  background: rgba(56, 189, 248, 0.14);
  color: #7DD3FC;
  border-color: rgba(56, 189, 248, 0.28);
}
.pill-pending {
  background: var(--warning-soft);
  color: #FBBF24;
  border-color: rgba(245, 158, 11, 0.28);
}
.pill-rejected, .pill-failed {
  background: var(--danger-soft);
  color: #F87171;
  border-color: rgba(239, 68, 68, 0.28);
}
.pill-other {
  background: rgba(148, 163, 184, 0.14);
  color: #CBD5E1;
  border-color: rgba(148, 163, 184, 0.25);
}

/* Confidence Bar */
.conf-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 112px;
}
.conf-track {
  flex: 1;
  height: 5px;
  border-radius: 999px;
  background: #232B3D;
  overflow: hidden;
}
.conf-fill {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
}
.conf-fill.high { background: var(--success); }
.conf-fill.mid { background: var(--warning); }
.conf-fill.low { background: var(--danger); }
.conf-val {
  font-size: 12px;
  color: var(--text-secondary);
  font-variant-numeric: tabular-nums;
}

/* Upload Dropzone & Result Cards */
[data-testid="stFileUploaderDropzone"] {
  background: var(--bg-surface) !important;
  border: 1.5px dashed var(--border-strong) !important;
  border-radius: 12px !important;
  padding: 28px 20px !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important;
  background: var(--bg-surface-2) !important;
}
[data-testid="stFileUploaderDropzone"] * {
  color: var(--text-secondary) !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background: var(--bg-surface-2) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--text-primary) !important;
  border-radius: 8px !important;
}

.res-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-left-width: 3px;
  border-radius: 11px;
  padding: 14px 16px;
  margin-bottom: 10px;
  display: flex;
  gap: 14px;
  align-items: flex-start;
}
.res-card.st-routed { border-left-color: var(--success); }
.res-card.st-review { border-left-color: var(--warning); }
.res-card.st-failed, .res-card.st-invalid { border-left-color: var(--danger); }
.res-card.st-duplicate { border-left-color: var(--text-muted); }

.res-icon {
  width: 36px;
  height: 36px;
  border-radius: 9px;
  background: var(--bg-surface-2);
  border: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: var(--accent);
}
.res-body { flex: 1; min-width: 0; }
.res-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.res-name {
  font-weight: 600;
  font-size: 14px;
  color: var(--text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.res-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 22px;
  margin-top: 8px;
  font-size: 12.5px;
  color: var(--text-secondary);
}
.res-meta b {
  color: var(--text-primary);
  font-weight: 600;
}
.res-note {
  margin-top: 7px;
  font-size: 12.5px;
  color: var(--text-secondary);
}

/* Department Cards */
.dept-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
  margin-bottom: 8px;
  transition: border-color 0.15s ease;
}
.dept-card:hover {
  border-color: var(--border-strong);
}
.dept-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.dept-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.dept-ic {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  background: var(--accent-soft);
  color: var(--accent);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.dept-name {
  font-size: 14px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dept-count {
  font-size: 20px;
  font-weight: 700;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
}
.dept-sub {
  font-size: 11.5px;
  color: var(--text-muted);
  margin-top: 6px;
}
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 10px;
  min-height: 48px;
  align-content: flex-start;
}
.dr-chip {
  background: var(--bg-surface-2);
  border: 1px solid var(--border);
  color: var(--text-secondary);
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 11px;
}

/* Info Banner & Empty State */
.dr-banner {
  background: var(--bg-surface);
  border: 1px solid var(--border-strong);
  border-left: 3px solid var(--accent);
  color: var(--text-secondary);
  border-radius: 10px;
  padding: 11px 14px;
  font-size: 13px;
  margin-bottom: 14px;
}
.dr-banner b {
  color: var(--text-primary);
}
.dr-empty {
  text-align: center;
  padding: 44px 20px;
  background: var(--bg-surface);
  border: 1px dashed var(--border-strong);
  border-radius: 12px;
}
.dr-empty-ic {
  width: 48px;
  height: 48px;
  border-radius: 12px;
  background: var(--accent-soft);
  color: var(--accent);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 10px;
}
.dr-empty h4 {
  margin: 0 0 4px;
  font-size: 15.5px;
  color: var(--text-primary);
}
.dr-empty p {
  margin: 0;
  font-size: 13px;
  color: var(--text-secondary);
}

/* Form Controls & Buttons */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  background: var(--bg-surface-2) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--text-primary) !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 13px !important;
  transition: all 0.14s ease !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
  background: var(--bg-surface-hover) !important;
  border-color: var(--accent) !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] {
  background: #2563EB !important;
  border-color: #3B82F6 !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {
  background: #1D4ED8 !important;
  border-color: #60A5FA !important;
}

.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div, .stDateInput input {
  background: var(--bg-surface-2) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
}
[data-testid="stWidgetLabel"] p {
  color: var(--text-secondary) !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
  background: var(--bg-surface-2) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--text-primary) !important;
}
[data-testid="stExpander"] {
  background: var(--bg-surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 11px !important;
}
[data-testid="stExpander"] summary {
  color: var(--text-primary) !important;
  font-weight: 600 !important;
}
hr {
  border-color: var(--border) !important;
}
"""

# --------------------------------------------------------------------------- #
# Lucide SVG Icons
# --------------------------------------------------------------------------- #
LUCIDE_ICONS = {
    "layout-dashboard": (
        '<rect width="7" height="9" x="3" y="3" rx="1"/>'
        '<rect width="7" height="5" x="14" y="3" rx="1"/>'
        '<rect width="7" height="9" x="14" y="12" rx="1"/>'
        '<rect width="7" height="5" x="3" y="16" rx="1"/>'
    ),
    "cloud-upload": (
        '<path d="M12 13v8"/>'
        '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>'
        '<path d="m8 17 4-4 4 4"/>'
    ),
    "history": (
        '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/>'
        '<path d="M12 7v5l4 2"/>'
    ),
    "clipboard-check": (
        '<rect width="8" height="4" x="8" y="2" rx="1" ry="1"/>'
        '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>'
        '<path d="m9 14 2 2 4-4"/>'
    ),
    "building-2": (
        '<path d="M6 22V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v18Z"/>'
        '<path d="M6 12H4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/>'
        '<path d="M18 9h2a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-2"/>'
        '<path d="M10 6h4"/><path d="M10 10h4"/><path d="M10 14h4"/><path d="M10 18h4"/>'
    ),
    "chart-no-axes-combined": (
        '<path d="M12 16v5"/><path d="M16 14v7"/><path d="M20 10v11"/>'
        '<path d="m22 3-8.646 8.646a.5.5 0 0 1-.708 0L9.354 8.354a.5.5 0 0 0-.707 0L2 15"/>'
        '<path d="M4 18v3"/><path d="M8 14v7"/>'
    ),
    "scroll-text": (
        '<path d="M15 12h-5"/><path d="M15 8h-5"/>'
        '<path d="M19 17V5a2 2 0 0 0-2-2H4"/>'
        '<path d="M8 21h12a2 2 0 0 0 2-2v-1a1 1 0 0 0-1-1H11a1 1 0 0 0-1 1v1a2 2 0 1 1-4 0V5a2 2 0 1 0-4 0v2a1 1 0 0 0 1 1h3"/>'
    ),
    "file-text": (
        '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
        '<path d="M14 2v4a2 2 0 0 0 2 2h4"/>'
        '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>'
    ),
    "check-circle-2": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "alert-triangle": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
    ),
    "gauge": (
        '<path d="m12 14 4-4"/>'
        '<path d="M3.34 19a10 10 0 1 1 17.32 0"/>'
    ),
    "sparkles": (
        '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>'
    ),
    "user-check": (
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
        '<circle cx="9" cy="7" r="4"/>'
        '<polyline points="16 11 18 13 22 9"/>'
    ),
    "inbox": (
        '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/>'
        '<path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>'
    ),
    "x-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m15 9-6 6"/><path d="m9 9 6 6"/>'
    ),
}


def icon(name: str, size: int = 18) -> str:
    body = LUCIDE_ICONS.get(name, LUCIDE_ICONS["file-text"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.85" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    )


def ensure_local_assets() -> None:
    """Create local assets folders and mirror the brand image safely on Windows."""
    try:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        icons_dir = ASSETS_DIR / "icons"
        icons_dir.mkdir(parents=True, exist_ok=True)
        for name, body in LUCIDE_ICONS.items():
            svg_path = icons_dir / f"{name}.svg"
            if not svg_path.exists():
                svg_content = (
                    '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
                    'viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="1.85" '
                    f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>\n'
                )
                svg_path.write_text(svg_content, encoding="utf-8")

        if BRAND_IMAGE_SOURCE.is_file() and not BRAND_IMAGE_LOCAL.exists():
            shutil.copy2(BRAND_IMAGE_SOURCE, BRAND_IMAGE_LOCAL)
    except OSError:
        pass


@st.cache_data(show_spinner=False)
def get_brand_image_data_uri() -> str | None:
    """Return a data URI for the local brand JPEG if available on disk."""
    for candidate in (BRAND_IMAGE_LOCAL, BRAND_IMAGE_SOURCE):
        try:
            if candidate.is_file():
                raw = candidate.read_bytes()
                if raw:
                    encoded = base64.b64encode(raw).decode("ascii")
                    return f"data:image/jpeg;base64,{encoded}"
        except OSError:
            continue
    return None


esc = lambda v: html.escape("" if v is None else str(v))  # noqa: E731


def md(snippet: str) -> None:
    st.markdown(snippet, unsafe_allow_html=True)


def render_header(title: str, subtitle: str, icon_name: str, show_brand_image: bool = False) -> None:
    brand_uri = get_brand_image_data_uri() if show_brand_image else None
    brand_html = ""
    if brand_uri:
        brand_html = (
            f'<div class="dr-brand-media" title="DocRouter Visual Identity">'
            f'<img src="{brand_uri}" alt="DocRouter emblem" class="dr-brand-img" />'
            f'</div>'
        )
    md(
        f'<div class="dr-header">'
        f'<div class="dr-header-left">'
        f'<div class="dr-header-ic">{icon(icon_name, 20)}</div>'
        f'<div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>'
        f'</div>'
        f'{brand_html}'
        f'</div>'
    )


def render_empty(title: str, description: str, icon_name: str = "inbox") -> None:
    md(
        f'<div class="dr-empty">'
        f'<div class="dr-empty-ic">{icon(icon_name, 24)}</div>'
        f'<h4>{esc(title)}</h4>'
        f'<p>{esc(description)}</p>'
        f'</div>'
    )


def kpi_card(title: str, value, footer: str, icon_name: str, tone: str = "accent") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-head"><span class="kpi-title">{esc(title)}</span>'
        f'<span class="kpi-badge-ic tone-{tone}">{icon(icon_name, 16)}</span></div>'
        f'<div class="kpi-metric">{esc(value)}</div>'
        f'<div class="kpi-foot">{esc(footer)}</div>'
        f'</div>'
    )


# --------------------------------------------------------------------------- #
# Defensive Adapter Layer (Preserves all existing backend modules intact)
# --------------------------------------------------------------------------- #
_GROUPS = {
    "bytes": ("file_bytes", "content", "data", "file_content", "raw_bytes", "file_data", "bytes_data", "contents", "blob"),
    "filename": ("filename", "file_name", "original_filename", "name", "original_name", "uploaded_filename"),
    "fileobj": ("uploaded_file", "upload", "uploaded", "file_obj", "file_object", "fileobj", "file_like", "stream"),
    "path": ("path", "file_path", "filepath", "source_path", "temp_path", "upload_path", "input_path", "document_path"),
    "text": ("text", "extracted_text", "raw_text", "document_text", "content_text", "full_text", "doc_text", "cleaned_text"),
    "theme": ("theme", "predicted_theme", "label", "predicted_label", "category", "final_theme"),
    "department": (
        "department", "predicted_department", "suggested_department", "final_department",
        "target_department", "selected_department", "new_department", "assigned_department",
        "approved_department", "dept",
    ),
    "confidence": ("confidence", "score", "predicted_confidence", "prediction_confidence"),
    "reason": ("reason", "routing_reason", "rejection_reason", "explanation"),
    "status": ("status", "routing_status", "route_status", "document_status", "decision", "routing_decision"),
    "prediction": ("prediction", "result", "prediction_result", "classification", "routing_result", "pred", "router_result"),
    "hash": ("hash", "file_hash", "sha256", "content_hash", "document_hash", "checksum", "sha256_hash"),
    "doc_id": ("doc_id", "document_id", "id", "docid"),
    "reviewer": (
        "reviewer", "user", "approved_by", "reviewed_by", "performed_by",
        "actor", "username", "changed_by", "decided_by", "rejected_by",
    ),
    "notes": ("notes", "note", "details", "comment", "comments", "message", "review_notes"),
    "limit": ("limit", "max_rows", "max_results"),
    "mime": ("mime_type", "content_type", "mimetype"),
    "ext": ("extension", "file_extension", "ext", "suffix", "file_type"),
    "size": ("file_size", "size", "size_bytes"),
    "action": ("action", "event", "event_type", "action_type"),
    "old": ("old_value", "previous_value", "old_status", "prev_value", "before", "old", "previous"),
    "new": ("new_value", "new_status", "after", "new"),
    "auto": ("auto_routed", "auto_route", "is_auto_routed"),
    "review": ("needs_review", "requires_review", "needs_human_review"),
}
_REV = {alias: canon for canon, names in _GROUPS.items() for alias in names}


def call(fn, *args, **c):
    """Call a project function safely using its real signature and known aliases."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    positional_params = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    bound_names = {p.name for p in positional_params[:len(args)]}
    kwargs = {}

    for p in params:
        if p.name in bound_names:
            continue
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        candidates = [p.name]
        canonical = _REV.get(p.name)
        if canonical:
            candidates.extend(_GROUPS.get(canonical, ()))
        value_found = False
        for candidate in candidates:
            if candidate in c:
                kwargs[p.name] = c[candidate]
                value_found = True
                break

        if not value_found and p.default is inspect.Parameter.empty:
            raise TypeError(
                f"{getattr(fn, '__name__', 'function')}() missing required argument: '{p.name}'"
            )

    return fn(*args, **kwargs)


def to_dict(x) -> dict:
    if x is None:
        return {}
    if isinstance(x, dict):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.asdict(x)
    if hasattr(x, "_asdict"):
        return dict(x._asdict())
    if hasattr(x, "keys"):
        try:
            return dict(x)
        except Exception:
            pass
    if hasattr(x, "__dict__") and not isinstance(x, (str, bytes, int, float)):
        return {k: v for k, v in vars(x).items() if not k.startswith("_")}
    return {}


def pick(d: dict, *keys):
    for k in keys:
        v = d.get(k)
        if v is not None and v != "":
            return v
    return None


def to_conf(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f / 100 if f > 1 else f


def sclass(s) -> str:
    t = str(s or "").lower()
    if "reject" in t:
        return "rejected"
    if "fail" in t or "error" in t:
        return "failed"
    if "pend" in t or "review" in t or "uncertain" in t:
        return "pending"
    if "approv" in t:
        return "approved"
    if "auto" in t or "rout" in t:
        return "auto"
    return "other"


LABELS = {
    "auto": "Auto-Routed",
    "pending": "Pending Review",
    "approved": "Approved",
    "rejected": "Rejected",
    "failed": "Failed",
    "other": "Other",
}
COLORS = {
    "Auto-Routed": "#10B981",
    "Pending Review": "#F59E0B",
    "Approved": "#38BDF8",
    "Rejected": "#EF4444",
    "Failed": "#F87171",
    "Other": "#64748B",
}


def canon_dept(v):
    if not v:
        return None
    low = str(v).strip().lower()
    for d in DEPARTMENTS:
        if d.lower() == low:
            return d
    return str(v)


@st.cache_resource(show_spinner=False)
def boot():
    ensure_local_assets()
    mods, errors = {}, []
    for n in ("database", "document_manager", "text_extractor", "inference"):
        try:
            mods[n] = importlib.import_module(n)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{n}: {e}")
    db = mods.get("database")
    if db and hasattr(db, "init_database"):
        try:
            call(db.init_database)
        except Exception as e:  # noqa: BLE001
            errors.append(f"init_database: {e}")
    dm = mods.get("document_manager")
    for src in (dm, db):
        for n in (
            "init_storage", "init_storage_folders", "ensure_storage_folders",
            "setup_storage", "ensure_directories", "initialize_storage", "ensure_storage_dirs",
        ):
            fn = getattr(src, n, None) if src else None
            if callable(fn):
                try:
                    call(fn)
                except Exception:  # noqa: BLE001
                    pass
    return mods, errors


MODS, BOOT_ERRORS = boot()


def find(*names):
    for n in names:
        for m in ("document_manager", "database", "inference"):
            fn = getattr(MODS.get(m), n, None) if MODS.get(m) else None
            if callable(fn):
                return fn
    return None


@st.cache_resource(show_spinner="Loading classification model...")
def get_router():
    cls = MODS["inference"].DocumentRouter
    try:
        return call(cls, model_path=str(MODEL_PATH), path=str(MODEL_PATH))
    except TypeError:
        return cls()


def find_threshold():
    sources = [v for v in MODS.values()]
    try:
        sources.append(get_router())
    except Exception:  # noqa: BLE001
        pass
    for src in sources:
        names = (
            vars(src)
            if inspect.ismodule(src)
            else {n: getattr(src, n, None) for n in dir(src) if not n.startswith("__")}
        )
        for n, v in names.items():
            if "THRESHOLD" in n.upper() and isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return None


@st.cache_data(show_spinner=False)
def routing_map() -> dict:
    sources = list(MODS.values())
    try:
        sources.append(get_router())
    except Exception:  # noqa: BLE001
        pass
    known = {d.lower() for d in DEPARTMENTS}
    for src in sources:
        items = vars(src).items() if (inspect.ismodule(src) or hasattr(src, "__dict__")) else []
        for _, v in list(items):
            if isinstance(v, dict) and len(v) >= 3:
                parsed = {}
                for k, val in v.items():
                    if isinstance(k, str):
                        if isinstance(val, str):
                            parsed[k] = val
                        elif isinstance(val, (tuple, list)) and val and isinstance(val[0], str):
                            parsed[k] = val[0]
                if len(parsed) >= 3:
                    hit = sum(1 for b in parsed.values() if b.lower() in known)
                    if hit / len(parsed) >= 0.6:
                        return parsed
    return {}


def norm_doc(raw) -> dict:
    d = to_dict(raw)
    status_raw = pick(d, "status", "routing_status", "document_status", "route_status")
    cls = sclass(status_raw)
    final = canon_dept(pick(d, "final_department", "assigned_department", "routed_department", "department"))
    sugg = canon_dept(pick(d, "predicted_department", "suggested_department", "department"))
    return {
        "id": pick(d, "id", "document_id", "doc_id"),
        "filename": pick(d, "original_filename", "filename", "file_name", "name") or "Untitled",
        "extension": pick(d, "file_extension", "extension", "ext"),
        "file_size": pick(d, "file_size", "size"),
        "theme": pick(d, "theme", "predicted_theme", "final_theme", "label"),
        "department": final,
        "suggested": sugg or final,
        "dept_view": final if cls in ("auto", "approved") and final else (sugg or final),
        "confidence": to_conf(pick(d, "confidence", "predicted_confidence", "prediction_confidence", "score")),
        "status_raw": status_raw,
        "cls": cls,
        "status": LABELS[cls],
        "uploaded_at": pd.to_datetime(
            pick(d, "uploaded_at", "created_at", "upload_date", "upload_time", "timestamp"),
            errors="coerce",
        ),
        "reviewed_by": pick(d, "reviewed_by", "approved_by"),
        "review_reason": pick(d, "review_reason"),
        "reason": pick(d, "routing_reason", "reason", "explanation"),
    }


def unwrap_list(out):
    if isinstance(out, dict):
        for v in out.values():
            if isinstance(v, (list, tuple)):
                return list(v)
        return []
    return list(out or [])


def load_docs():
    fn = find("get_documents")
    if not fn:
        return [], "database.get_documents was not found."
    try:
        return [norm_doc(r) for r in unwrap_list(call(fn, limit=100000))], None
    except Exception as e:  # noqa: BLE001
        return [], f"Could not read documents: {e}"


def get_audit(docs):
    fn = find("get_audit_logs")
    if not fn:
        return []
    names = {str(d["id"]): d["filename"] for d in docs}
    rows = []
    for r in unwrap_list(call(fn, limit=1000)):
        d = to_dict(r)
        did = pick(d, "document_id", "doc_id")
        old_v = pick(d, "old_value", "previous_value", "old_status", "prev_value", "before")
        new_v = pick(d, "new_value", "new_status", "after")
        rows.append({
            "action": pick(d, "action", "event", "event_type", "action_type"),
            "document": pick(d, "filename", "document_name", "original_filename") or names.get(str(did)) or did,
            "old": old_v,
            "new": new_v,
            "transition": f"{old_v or '—'} → {new_v or '—'}",
            "user": pick(d, "user", "performed_by", "actor", "username", "reviewer", "reviewed_by", "changed_by"),
            "ts": pd.to_datetime(pick(d, "timestamp", "created_at", "performed_at", "time", "date"), errors="coerce"),
            "notes": pick(d, "notes", "details", "note", "comment", "reason"),
        })
    rows.sort(key=lambda x: (pd.isna(x["ts"]), x["ts"] if not pd.isna(x["ts"]) else 0), reverse=True)
    return rows


def to_bytes(x):
    if x is None:
        return None
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    if isinstance(x, (str, Path)):
        for p in (Path(x), ROOT / str(x)):
            try:
                if p.is_file():
                    return p.read_bytes()
            except OSError:
                pass
        return None
    if isinstance(x, (tuple, list)):
        for i in x:
            b = to_bytes(i)
            if b:
                return b
        return None
    d = to_dict(x)
    return to_bytes([d.get(k) for k in ("content", "data", "bytes", "path", "file_path") if d.get(k)])


def fetch_file(doc_id):
    fn = find("get_document_file")
    if not fn:
        return None
    try:
        return to_bytes(call(fn, doc_id))
    except Exception:  # noqa: BLE001
        return None


def clean_err(e: Exception) -> str:
    return str(e).replace(str(ROOT), "...")[:320]


# --------------------------------------------------------------------------- #
# Document Upload & Classification Pipeline
# --------------------------------------------------------------------------- #
def _fallback_extract_text(data: bytes, name: str, ext: str) -> str:
    if ext == ".txt":
        return data.decode("utf-8-sig", errors="replace").strip()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError(
                "PDF support is not installed in this Python environment. Run: python -m pip install pypdf"
            ) from e
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n".join(part for part in pages if part)
        if not text.strip():
            raise RuntimeError(
                "This PDF contains no selectable text (it may be a scanned/image-only PDF)."
            )
        return text

    if ext == ".docx":
        try:
            from docx import Document
        except ImportError as e:
            raise RuntimeError(
                "DOCX support is not installed in this Python environment. Run: python -m pip install python-docx"
            ) from e
        document = Document(io.BytesIO(data))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table_obj in document.tables:
            for row in table_obj.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(parts).strip()

    raise RuntimeError(f"No text extractor available for {ext or 'this file type'}.")


def extract_text(data: bytes, name: str, ext: str) -> str:
    te = MODS.get("text_extractor")
    fn = None
    for n in (
        "extract_text", "extract_text_from_file", "extract_document_text",
        "extract_text_from_path", "extract_file_text", "extract", "read_document",
    ):
        if te is not None and callable(getattr(te, n, None)):
            fn = getattr(te, n)
            break

    if fn is None:
        return _fallback_extract_text(data, name, ext)

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
        temp_file.write(data)
        tmp = temp_file.name

    last_error = None
    try:
        stream = io.BytesIO(data)
        stream.name = name
        attempts = [
            lambda: call(fn, tmp, path=tmp, file_path=tmp, filename=name, ext=ext, extension=ext),
            lambda: call(
                fn, file=stream, fileobj=stream, uploaded_file=stream,
                bytes=data, content=data, filename=name, ext=ext, extension=ext,
            ),
        ]
        for attempt in attempts:
            try:
                output = attempt()
                if isinstance(output, (tuple, list)):
                    output = next(
                        (item for item in output if isinstance(item, str) and item.strip()), ""
                    )
                elif isinstance(output, dict):
                    output = pick(output, "text", "extracted_text", "content") or ""
                if isinstance(output, str) and output.strip():
                    return output.strip()
                if output is not None and not isinstance(output, str):
                    output = str(output).strip()
                    if output:
                        return output
            except Exception as exc:  # noqa: BLE001
                last_error = exc

        try:
            return _fallback_extract_text(data, name, ext)
        except Exception as fallback_error:  # noqa: BLE001
            detail = clean_err(last_error) if last_error else clean_err(fallback_error)
            raise RuntimeError(f"Text extraction failed: {detail}") from fallback_error
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def run_prediction(router, text: str, name: str) -> dict:
    out = call(router.predict, text, filename=name)
    if isinstance(out, (list, tuple)) and out and not isinstance(out[0], (str, int, float)):
        out = out[0]
    raw = to_dict(out)
    if not raw and isinstance(out, (list, tuple)) and len(out) >= 2:
        raw = {"theme": out[0], "confidence": out[1]}
    conf = to_conf(pick(raw, "confidence", "predicted_confidence", "score", "probability"))
    status_raw = pick(raw, "routing_status", "status", "decision", "route_status")
    auto = pick(raw, "auto_route", "auto_routed", "should_auto_route", "can_auto_route", "auto_routable", "eligible")
    if auto is None:
        if status_raw is not None and sclass(status_raw) in ("auto", "pending"):
            auto = sclass(status_raw) == "auto"
        else:
            th = find_threshold()
            auto = bool(conf is not None and th is not None and conf >= (th / 100 if th > 1 else th))
    return {
        "raw": raw,
        "theme": pick(raw, "theme", "predicted_theme", "label", "predicted_label", "category"),
        "department": canon_dept(
            pick(raw, "department", "predicted_department", "suggested_department", "target_department")
        ),
        "confidence": conf,
        "reason": pick(raw, "routing_reason", "reason", "explanation"),
        "status_raw": status_raw,
        "auto": bool(auto),
    }


def extract_id(out):
    if isinstance(out, bool):
        return None
    if isinstance(out, (int, str)):
        return out
    d = to_dict(out)
    if d:
        return pick(d, "id", "document_id", "doc_id")
    if isinstance(out, (tuple, list)) and out:
        return extract_id(out[0])
    return None


def validate(name: str, data: bytes):
    if Path(name).suffix.lower() not in ALLOWED:
        return "Unsupported file type. Use PDF, DOCX, or TXT."
    if not data:
        return "The file is empty."
    if len(data) > MAX_MB * 1024 * 1024:
        return f"The file exceeds the {MAX_MB} MB limit."
    return None


def process_file(uf, router, seen: set) -> dict:
    name = Path(uf.name).name
    ext = Path(name).suffix.lower()
    uf.seek(0)
    data = uf.getvalue()
    r = {
        "filename": name,
        "size": len(data),
        "state": "error",
        "msg": "",
        "theme": None,
        "department": None,
        "confidence": None,
        "reason": None,
    }
    problem = validate(name, data)
    if problem:
        r.update(state="invalid", msg=problem)
        return r
    h = hashlib.sha256(data).hexdigest()
    if h in seen:
        r.update(state="duplicate", msg="Duplicate file skipped within the same upload batch.")
        return r
    seen.add(h)
    try:
        dup_fn = find("get_document_by_hash")
        if dup_fn:
            try:
                dup = call(dup_fn, h, hash=h)
            except Exception:  # noqa: BLE001
                dup = None
            if dup:
                dd = norm_doc(dup) if to_dict(dup) else {}
                r.update(
                    state="duplicate",
                    msg=f"Already stored in library as \u201c{dd.get('filename', 'an existing document')}\u201d.",
                )
                return r
        text = extract_text(data, name, ext)
        if not text.strip():
            r.update(state="invalid", msg="No readable text was found in this document.")
            return r
        p = run_prediction(router, text, name)
        r.update(theme=p["theme"], department=p["department"], confidence=p["confidence"], reason=p["reason"])
        save = find("save_uploaded_document")
        if not save:
            raise RuntimeError("document_manager.save_uploaded_document was not found.")
        status_val = p["status_raw"] or ("auto_routed" if p["auto"] else "pending_review")
        threshold_value = find_threshold()
        threshold_value = to_conf(threshold_value) if threshold_value is not None else 0.75
        uf.seek(0)
        out = call(
            save,
            file=uf,
            fileobj=uf,
            bytes=data,
            filename=name,
            ext=ext,
            size=len(data),
            mime=getattr(uf, "type", None),
            hash=h,
            text=text,
            prediction=p["raw"] or p,
            theme=p["theme"],
            department=p["department"],
            confidence=p["confidence"],
            confidence_threshold=threshold_value,
            reason=p["reason"],
            status=status_val,
            auto=p["auto"],
            review=not p["auto"],
            reviewer=USER,
        )
        if isinstance(out, dict) and out.get("success") is False:
            if out.get("duplicate"):
                r.update(state="duplicate", msg=out.get("message") or "Duplicate document detected.")
            else:
                r.update(state="error", msg=out.get("message") or "Failed to save document.")
            return r

        final_cls = None
        did = extract_id(out)
        getter = find("get_document")
        if did is not None and getter:
            try:
                final_cls = norm_doc(call(getter, did))["cls"]
            except Exception:  # noqa: BLE001
                pass
        if final_cls is None:
            final_cls = (
                norm_doc(out)["cls"]
                if to_dict(out) and pick(to_dict(out), "status", "routing_status")
                else ("auto" if p["auto"] else "pending")
            )
        if final_cls in ("auto", "approved"):
            r["state"] = "routed"
        elif final_cls == "pending":
            r["state"] = "review"
        else:
            r.update(state="error", msg="The document was saved but its routing status could not be verified.")
    except Exception as e:  # noqa: BLE001
        message = clean_err(e)
        if "pypdf" in message.lower() or "missing dependency for .pdf" in message.lower():
            message += " | Run: python -m pip install pypdf"
        r.update(state="error", msg=message)
    return r


# --------------------------------------------------------------------------- #
# Formatting & Reusable UI Components
# --------------------------------------------------------------------------- #
def fmt_dt(v) -> str:
    return "\u2014" if v is None or pd.isna(v) else pd.Timestamp(v).strftime("%d %b %Y, %H:%M")


def fmt_size(n: int) -> str:
    if n is None:
        return "\u2014"
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def pill(cls: str, label=None) -> str:
    return f'<span class="dr-pill pill-{cls}">{esc(label or LABELS.get(cls, cls))}</span>'


def conf_bar(v) -> str:
    if v is None:
        return "\u2014"
    pct = max(0.0, min(100.0, v * 100))
    tone = "high" if pct >= 75 else ("mid" if pct >= 50 else "low")
    return (
        f'<div class="conf-wrap">'
        f'<div class="conf-track"><i class="conf-fill {tone}" style="width:{pct:.0f}%"></i></div>'
        f'<span class="conf-val">{pct:.1f}%</span>'
        f'</div>'
    )


def render_table(rows: list, cols: list) -> None:
    dash = "\u2014"
    head = "".join(f"<th>{esc(h)}</th>" for h, _, _ in cols)
    body = []
    for r in rows:
        tds = []
        for _, k, kind in cols:
            v = r.get(k)
            if kind == "pill":
                cell = pill(r.get("cls", "other"), r.get("status"))
            elif kind == "conf":
                cell = conf_bar(v)
            elif kind == "date":
                cell = fmt_dt(v)
            elif kind == "mono":
                val_text = esc(v) if v not in (None, "") else dash
                cell = f'<span class="mono">{val_text}</span>'
            else:
                cell = esc(v) if v not in (None, "") else dash
            tds.append(f"<td>{cell}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    md(
        f'<div class="dr-table-wrap"><table class="dr-table">'
        f'<thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody>'
        f'</table></div>'
    )


def flash() -> None:
    f = st.session_state.pop("flash", None)
    if f:
        (st.success if f[0] == "success" else st.error)(f[1])


def navigate_to(page: str) -> None:
    st.session_state["nav"] = page


def style_fig(fig, height: int = 310):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=12, b=8),
        paper_bgcolor="#171F2A",
        plot_bgcolor="#171F2A",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#CBD5E1", size=12),
        legend=dict(orientation="h", y=-0.18, font=dict(color="#94A3B8")),
        hoverlabel=dict(bgcolor="#263447", bordercolor="#3A4B64", font_color="#F8FAFC"),
    )
    fig.update_xaxes(gridcolor="#2A374A", zeroline=False, color="#94A3B8")
    fig.update_yaxes(gridcolor="#2A374A", zeroline=False, color="#94A3B8")
    return fig


def show_fig(fig) -> None:
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


def counts_df(docs, key, only=None, label="Documents"):
    c = {}
    for d in docs:
        if only and d["cls"] not in only:
            continue
        v = d.get(key)
        if v:
            c[v] = c.get(v, 0) + 1
    return pd.DataFrame({"name": list(c.keys()), label: list(c.values())}).sort_values(label, ascending=False)


def chart_hbar(df, color="#38BDF8", height=320):
    fig = px.bar(df, x="Documents", y="name", orientation="h")
    fig.update_traces(marker_color=color, hovertemplate="%{y}: %{x}<extra></extra>")
    fig.update_yaxes(title=None, categoryorder="total ascending")
    fig.update_xaxes(title=None)
    return style_fig(fig, max(height, 26 * len(df) + 60))


def chart_donut(labels, values, height=300, palette=None):
    colors = palette or [COLORS.get(lbl, "#38BDF8") for lbl in labels]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.64,
            sort=False,
            marker=dict(colors=colors, line=dict(color="#171F2A", width=2)),
            textinfo="percent",
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        )
    )
    return style_fig(fig, height)


def preview_document(doc: dict, ctx: str) -> None:
    data = fetch_file(doc["id"])
    if not data:
        st.info("Original file bytes are not available on disk for this record.")
        return
    ext = Path(str(doc["filename"])).suffix.lower()
    if ext == ".pdf" and len(data) <= 8 * 1024 * 1024:
        b64 = base64.b64encode(data).decode()
        md(
            f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="500" '
            f'style="border:1px solid #3A4B64;border-radius:10px;background:#111821"></iframe>'
        )
    elif ext == ".txt":
        st.text_area(
            "Document text preview",
            data.decode("utf-8", "replace")[:8000],
            height=320,
            disabled=True,
            key=f"pv_{ctx}_{doc['id']}",
        )
    else:
        st.caption("Inline preview is supported for PDF and TXT files. Download the original file below.")
    st.download_button(
        "Download original file",
        data,
        file_name=str(doc["filename"]),
        key=f"dl_{ctx}_{doc['id']}",
    )


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview(docs):
    render_header(
        "Overview",
        "Monitor document classification, routing activity, and system performance.",
        "layout-dashboard",
        show_brand_image=True,
    )
    flash()

    total = len(docs)
    n = {k: sum(1 for d in docs if d["cls"] == k) for k in LABELS}
    failed_count = n["failed"] + n["rejected"]
    auto_rate = (n["auto"] / total * 100) if total else 0.0
    review_rate = ((n["pending"] + n["approved"] + n["rejected"]) / total * 100) if total else 0.0
    confs = [d["confidence"] for d in docs if d["confidence"] is not None]
    avg_conf = (sum(confs) / len(confs) * 100) if confs else None

    md(
        '<div class="kpi-grid-4">'
        + kpi_card("Total Documents", total, "Indexed in SQLite repository", "file-text", "neutral")
        + kpi_card("Auto-Routed", n["auto"], "Dispatched automatically", "check-circle-2", "success")
        + kpi_card("Pending Review", n["pending"], "Awaiting human verification", "clock", "warning")
        + kpi_card("Failed Documents", failed_count, "Rejected or processing errors", "alert-triangle", "danger")
        + "</div>"
    )

    md(
        '<div class="kpi-grid-3">'
        + kpi_card("Auto-Routing Rate", f"{auto_rate:.1f}%", "Share routed without manual review", "sparkles", "accent")
        + kpi_card(
            "Average Confidence",
            f"{avg_conf:.1f}%" if avg_conf is not None else "—",
            f"Across {len(confs)} scored documents" if confs else "No confidence scores yet",
            "gauge",
            "success",
        )
        + kpi_card("Human Review Rate", f"{review_rate:.1f}%", "Escalated to review queue", "user-check", "warning")
        + "</div>"
    )

    if not docs:
        render_empty(
            "No documents in repository yet",
            "Upload PDF, DOCX, or TXT files in Upload Documents to populate live telemetry.",
            "cloud-upload",
        )
        return

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        md('<div class="card-title">Document Processing Activity</div><div class="card-sub">Daily ingestion volume over time</div>')
        dated = [pd.Timestamp(d["uploaded_at"]).normalize() for d in docs if not pd.isna(d["uploaded_at"])]
        if not dated:
            render_empty("No timestamped activity", "Upload dates are not available yet.", "clock")
        else:
            ts_df = pd.Series(dated).value_counts().sort_index().reset_index()
            ts_df.columns = ["Date", "Documents"]
            fig = go.Figure(
                go.Scatter(
                    x=ts_df["Date"],
                    y=ts_df["Documents"],
                    mode="lines+markers",
                    line=dict(color="#38BDF8", width=2.4),
                    marker=dict(size=6, color="#38BDF8"),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.10)",
                    hovertemplate="%{x|%d %b %Y}: %{y} docs<extra></extra>",
                )
            )
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None, rangemode="tozero")
            show_fig(style_fig(fig, 290))

    with c2.container(border=True):
        md('<div class="card-title">Routing Status Distribution</div><div class="card-sub">Breakdown by current lifecycle state</div>')
        active_keys = [k for k in LABELS if n[k] > 0]
        show_fig(chart_donut([LABELS[k] for k in active_keys], [n[k] for k in active_keys], 290))

    c3, c4 = st.columns(2)
    with c3.container(border=True):
        md('<div class="card-title">Department Distribution</div><div class="card-sub">Documents assigned or suggested per department</div>')
        dept_df = counts_df(docs, "dept_view")
        if dept_df.empty:
            render_empty("No department assignments", "Routed documents will appear here.", "building-2")
        else:
            show_fig(chart_hbar(dept_df.head(10), "#38BDF8", 300))

    with c4.container(border=True):
        md('<div class="card-title">Document Theme Distribution</div><div class="card-sub">Top predicted document themes</div>')
        theme_df = counts_df(docs, "theme")
        if theme_df.empty:
            render_empty("No themes predicted yet", "Classified document themes appear here.", "file-text")
        else:
            show_fig(chart_hbar(theme_df.head(10), "#3B82F6", 300))

    md('<div class="card-title" style="margin:18px 0 8px">Recent Documents</div>')
    recent = sorted(
        docs,
        key=lambda d: (pd.isna(d["uploaded_at"]), d["uploaded_at"] if not pd.isna(d["uploaded_at"]) else 0),
        reverse=True,
    )[:8]
    render_table(
        recent,
        [
            ("Filename", "filename", ""),
            ("Theme", "theme", ""),
            ("Department", "dept_view", ""),
            ("Confidence", "confidence", "conf"),
            ("Status", "status", "pill"),
            ("Uploaded", "uploaded_at", "date"),
        ],
    )


def page_upload(docs):
    render_header(
        "Upload Documents",
        "Drag and drop PDF, DOCX, or TXT files for automated ML classification and routing.",
        "cloud-upload",
    )
    th = find_threshold()
    th_text = f" Auto-route threshold: <b>{th * 100 if th <= 1 else th:.0f}%</b>." if th else ""
    md(
        f'<div class="dr-banner">Supported formats: <b>PDF</b>, <b>DOCX</b>, and <b>TXT</b> up to '
        f'<b>{MAX_MB} MB</b> per file. Each file is hashed with SHA-256 to prevent duplicates and processed '
        f'independently.{th_text}</div>'
    )

    uk = st.session_state.setdefault("uk", 0)
    files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"up_{uk}",
        label_visibility="collapsed",
    )

    if files:
        rows = []
        for f in files:
            problem = validate(f.name, f.getvalue())
            rows.append({
                "filename": f.name,
                "ext": Path(f.name).suffix.upper().lstrip("."),
                "size": fmt_size(f.size),
                "cls": "failed" if problem else "auto",
                "status": problem or "Ready to process",
            })
        render_table(
            rows,
            [
                ("Filename", "filename", ""),
                ("Format", "ext", "mono"),
                ("Size", "size", "mono"),
                ("Validation", "status", "pill"),
            ],
        )
        st.write("")
        if st.button(
            f"Classify & Route {len(files)} Document{'s' if len(files) != 1 else ''}",
            type="primary",
            key="proc_btn",
        ):
            try:
                router = get_router()
            except Exception as e:  # noqa: BLE001
                st.error(f"Classification model failed to load: {clean_err(e)}")
                return

            progress = st.progress(0.0, text="Initializing batch pipeline...")
            seen, results = set(), []
            for i, f in enumerate(files):
                progress.progress(i / len(files), text=f"Processing ({i + 1}/{len(files)}): {f.name}")
                try:
                    results.append(process_file(f, router, seen))
                except Exception as exc:  # noqa: BLE001
                    results.append({
                        "filename": Path(f.name).name,
                        "size": getattr(f, "size", None),
                        "state": "error",
                        "msg": clean_err(exc),
                        "theme": None,
                        "department": None,
                        "confidence": None,
                        "reason": None,
                    })
            progress.progress(1.0, text="Batch complete")
            progress.empty()
            st.session_state["results"] = results
            st.session_state["uk"] = uk + 1
            st.rerun()

    results = st.session_state.get("results")
    if results:
        st.write("")
        c1, c2 = st.columns([5, 1.2])
        counts_res = {
            k: sum(1 for r in results if r["state"] == k)
            for k in ("routed", "review", "duplicate", "invalid", "error")
        }
        c1.markdown(
            f"**Batch Summary:** {counts_res['routed']} Auto-Routed · "
            f"{counts_res['review']} Pending Review · "
            f"{counts_res['duplicate']} Duplicate · "
            f"{counts_res['invalid'] + counts_res['error']} Failed"
        )
        if c2.button("Clear Results", key="clr_res"):
            st.session_state.pop("results", None)
            st.rerun()

        pill_map = {
            "routed": ("auto", "Auto-Routed"),
            "review": ("pending", "Pending Review"),
            "duplicate": ("other", "Duplicate"),
            "invalid": ("failed", "Failed"),
            "error": ("failed", "Failed"),
        }
        for r in results:
            pc, pl = pill_map[r["state"]]
            conf_str = f"{r['confidence'] * 100:.1f}%" if r["confidence"] is not None else "—"
            size_str = fmt_size(r.get("size")) if r.get("size") is not None else "—"
            meta_html = (
                f'<div class="res-meta">'
                f'<span>Theme: <b>{esc(r["theme"] or "—")}</b></span>'
                f'<span>Assigned Department: <b>{esc(r["department"] or "—")}</b></span>'
                f'<span>Confidence: <b>{conf_str}</b></span>'
                f'<span>Size: <b>{size_str}</b></span>'
                f'</div>'
            )
            detail = r["msg"] or r["reason"]
            detail_html = f'<div class="res-note">{esc(detail)}</div>' if detail else ""
            md(
                f'<div class="res-card st-{r["state"]}">'
                f'<div class="res-icon">{icon("file-text", 18)}</div>'
                f'<div class="res-body">'
                f'<div class="res-top"><span class="res-name">{esc(r["filename"])}</span>{pill(pc, pl)}</div>'
                f'{meta_html}{detail_html}'
                f'</div></div>'
            )
    elif not files:
        st.write("")
        render_empty(
            "Ready for document ingestion",
            "Select or drag one or more PDF, DOCX, or TXT files above to classify and route them.",
            "cloud-upload",
        )


def page_history(docs):
    render_header(
        "Document History",
        "Search, filter, preview, and download all processed documents.",
        "history",
    )
    if not docs:
        render_empty("No documents found", "Uploaded documents will appear in this searchable ledger.", "history")
        return

    f1, f2, f3, f4 = st.columns([2.2, 1.3, 1.3, 1.2])
    q = f1.text_input("Search filename or theme", placeholder="Filter by filename or theme...", key="hist_q")
    dep = f2.selectbox("Department", ["All"] + sorted({d["dept_view"] for d in docs if d["dept_view"]}), key="hist_dep")
    thm = f3.selectbox("Theme", ["All"] + sorted({d["theme"] for d in docs if d["theme"]}), key="hist_thm")
    sts = f4.selectbox("Status", ["All"] + list(LABELS.values()), key="hist_sts")

    valid_dates = [pd.Timestamp(d["uploaded_at"]).date() for d in docs if not pd.isna(d["uploaded_at"])]
    start_date, end_date = None, None
    if valid_dates:
        d1, d2, _ = st.columns([1.2, 1.2, 3.6])
        start_date = d1.date_input("From date", value=min(valid_dates), key="hist_from")
        end_date = d2.date_input("To date", value=max(valid_dates), key="hist_to")

    rows = []
    for d in docs:
        if q and q.lower() not in str(d["filename"]).lower() and q.lower() not in str(d["theme"] or "").lower():
            continue
        if dep != "All" and d["dept_view"] != dep:
            continue
        if thm != "All" and d["theme"] != thm:
            continue
        if sts != "All" and d["status"] != sts:
            continue
        if start_date and end_date and not pd.isna(d["uploaded_at"]):
            doc_d = pd.Timestamp(d["uploaded_at"]).date()
            if doc_d < start_date or doc_d > end_date:
                continue
        rows.append(d)

    rows.sort(
        key=lambda d: (pd.isna(d["uploaded_at"]), d["uploaded_at"] if not pd.isna(d["uploaded_at"]) else 0),
        reverse=True,
    )
    st.caption(f"Showing {len(rows)} of {len(docs)} documents")

    if not rows:
        render_empty("No matching documents", "Adjust your search query or filter criteria.", "history")
        return

    render_table(
        rows[:300],
        [
            ("Filename", "filename", ""),
            ("Theme", "theme", ""),
            ("Department", "dept_view", ""),
            ("Confidence", "confidence", "conf"),
            ("Status", "status", "pill"),
            ("Upload Date", "uploaded_at", "date"),
        ],
    )

    st.write("")
    with st.expander("Document Preview & Download", expanded=False):
        pool = rows[:300]
        sel = st.selectbox(
            "Select document",
            range(len(pool)),
            format_func=lambda i: f"{pool[i]['filename']} ({pool[i]['status']})",
            key="hist_preview_sel",
        )
        preview_document(pool[sel], "hist")


def reject_document(doc_id, reason: str) -> None:
    fn = find("reject_document", "reject_and_archive_document", "reject_pending_document", "mark_document_rejected")
    if fn:
        call(fn, doc_id, notes=reason, reason=reason, reviewer=USER)
        return
    upd = find("update_document_status", "set_document_status")
    if not upd:
        raise RuntimeError("No reject function was found in document_manager or database.")
    call(upd, doc_id, doc_id=doc_id, status="rejected", notes=reason, reason=reason, reviewer=USER)
    log = find(
        "add_audit_log", "log_audit", "create_audit_log", "log_audit_event",
        "insert_audit_log", "add_audit_entry", "record_audit", "log_action",
    )
    if log:
        call(log, doc_id=doc_id, action="document_rejected", old="pending", new="rejected", reviewer=USER, notes=reason)


def page_review(docs):
    render_header(
        "Human Review",
        "Inspect uncertain classifications, verify content, and approve or reject routing.",
        "clipboard-check",
    )
    flash()

    pending_docs = [d for d in docs if d["cls"] == "pending"]
    approved_count = sum(1 for d in docs if d["cls"] == "approved")
    rejected_count = sum(1 for d in docs if d["cls"] == "rejected")

    md(
        '<div class="kpi-grid-3">'
        + kpi_card("Pending Queue", len(pending_docs), "Requires human decision", "clock", "warning")
        + kpi_card("Approved", approved_count, "Manually verified & routed", "check-circle-2", "success")
        + kpi_card("Rejected", rejected_count, "Declined during review", "x-circle", "danger")
        + "</div>"
    )

    if not pending_docs:
        render_empty(
            "Review queue is clear",
            "All documents have been processed. Low-confidence or edge-case uploads will appear here.",
            "clipboard-check",
        )
        return

    sel = st.selectbox(
        f"Review Queue ({len(pending_docs)} pending)",
        range(len(pending_docs)),
        key="rv_sel",
        format_func=lambda i: f"{pending_docs[i]['filename']} — {pending_docs[i]['theme'] or 'Unclassified'}",
    )
    d = pending_docs[sel]

    left, right = st.columns([3, 2])
    with left.container(border=True):
        md('<div class="card-title">Document Preview</div><div class="card-sub">Inspect original file before approving</div>')
        preview_document(d, "rev")

    with right:
        with st.container(border=True):
            md('<div class="card-title">Classification Diagnostics</div>')
            md(
                f'<div style="font-size:13px;line-height:1.9;color:#CBD5E1">'
                f'Filename: <b style="color:#F8FAFC">{esc(d["filename"])}</b><br>'
                f'Predicted Theme: <b style="color:#F8FAFC">{esc(d["theme"] or "—")}</b><br>'
                f'Suggested Department: <b style="color:#38BDF8">{esc(d["suggested"] or "—")}</b>'
                f'</div>'
            )
            st.write("")
            md(conf_bar(d["confidence"]))
            if d["reason"]:
                md(f'<div class="res-note" style="margin-top:10px"><b>Review Trigger:</b> {esc(d["reason"])}</div>')

        with st.container(border=True):
            md('<div class="card-title">Approve & Route</div>')
            with st.form(f"approve_form_{d['id']}"):
                idx = DEPARTMENTS.index(d["suggested"]) if d["suggested"] in DEPARTMENTS else 0
                target_dept = st.selectbox("Target Department", DEPARTMENTS, index=idx)
                approve_notes = st.text_input(
                    "Review Notes (optional)",
                    placeholder="Add context for the audit log...",
                )
                if st.form_submit_button("Approve & Route", type="primary"):
                    try:
                        note_val = approve_notes.strip() or "Approved in Human Review"
                        call(
                            find("approve_and_move_document"),
                            d["id"],
                            department=target_dept,
                            reviewer=USER,
                            theme=d["theme"],
                            notes=note_val,
                        )
                        st.session_state["flash"] = ("success", f"Approved and routed '{d['filename']}' to {target_dept}.")
                        st.rerun()
                    except Exception as e:  # noqa: BLE001
                        if type(e).__name__ in ("RerunException", "StopException"):
                            raise
                        st.error(f"Could not approve document: {clean_err(e)}")

        with st.container(border=True):
            md('<div class="card-title">Reject Document</div>')
            with st.form(f"reject_form_{d['id']}"):
                reject_reason = st.text_area(
                    "Rejection Reason",
                    placeholder="Specify why this document is rejected (recorded in audit log)...",
                    height=84,
                )
                if st.form_submit_button("Reject"):
                    if not reject_reason.strip():
                        st.error("Please provide a rejection reason.")
                    else:
                        try:
                            reject_document(d["id"], reject_reason.strip())
                            st.session_state["flash"] = ("success", f"Rejected '{d['filename']}'.")
                            st.rerun()
                        except Exception as e:  # noqa: BLE001
                            if type(e).__name__ in ("RerunException", "StopException"):
                                raise
                            st.error(f"Could not reject document: {clean_err(e)}")


def page_departments(docs):
    render_header(
        "Departments",
        "Directory of all 24 enterprise routing destinations and assigned documents.",
        "building-2",
    )
    rmap = routing_map()
    by_dept = {}
    for theme_name, dept_name in rmap.items():
        by_dept.setdefault(canon_dept(dept_name), []).append(theme_name)

    routed_docs = {}
    for d in docs:
        if d["cls"] in ("auto", "approved") and d["department"]:
            routed_docs.setdefault(d["department"], []).append(d)

    q = st.text_input("Filter departments or themes", placeholder="Search department name or mapped theme...", key="dept_q")
    visible_depts = []
    for dp in DEPARTMENTS:
        themes = sorted(by_dept.get(dp, []))
        if not q or q.lower() in dp.lower() or any(q.lower() in t.lower() for t in themes):
            visible_depts.append((dp, themes))

    cols = st.columns(3)
    for idx, (dp, themes) in enumerate(visible_depts):
        dept_items = routed_docs.get(dp, [])
        chips = "".join(f'<span class="dr-chip">{esc(t)}</span>' for t in themes[:5])
        if len(themes) > 5:
            chips += f'<span class="dr-chip">+{len(themes) - 5} more</span>'
        with cols[idx % 3]:
            md(
                f'<div class="dept-card">'
                f'<div class="dept-head">'
                f'<div class="dept-title-wrap"><div class="dept-ic">{icon("building-2", 16)}</div>'
                f'<span class="dept-name">{esc(dp)}</span></div>'
                f'<span class="dept-count">{len(dept_items)}</span>'
                f'</div>'
                f'<div class="dept-sub">{len(dept_items)} routed document{"s" if len(dept_items) != 1 else ""}</div>'
                f'<div class="chip-row">{chips or "<span class=dr-chip>No themes mapped</span>"}</div>'
                f'</div>'
            )
            if st.button(f"View Documents ({len(dept_items)})", key=f"vd_{dp}"):
                st.session_state["selected_dept"] = dp

    selected_dept = st.session_state.get("selected_dept")
    if selected_dept:
        st.write("")
        with st.container(border=True):
            h1, h2 = st.columns([5, 1])
            h1.markdown(f"#### Documents Routed to {selected_dept}")
            if h2.button("Close", key="close_dept_view"):
                st.session_state.pop("selected_dept", None)
                st.rerun()
            dept_items = routed_docs.get(selected_dept, [])
            if not dept_items:
                render_empty(
                    f"No documents routed to {selected_dept} yet",
                    "Documents auto-routed or approved for this department will appear here.",
                    "building-2",
                )
            else:
                render_table(
                    dept_items,
                    [
                        ("Filename", "filename", ""),
                        ("Theme", "theme", ""),
                        ("Confidence", "confidence", "conf"),
                        ("Status", "status", "pill"),
                        ("Uploaded", "uploaded_at", "date"),
                    ],
                )


def page_analytics(docs):
    render_header(
        "Analytics",
        "Business intelligence across classification confidence, routing volume, and department workload.",
        "chart-no-axes-combined",
    )
    if not docs:
        render_empty("No analytics data available", "Upload documents to generate live charts and metrics.", "chart-no-axes-combined")
        return

    f1, f2 = st.columns([1.6, 4.4])
    status_filter = f1.selectbox("Filter by Status", ["All"] + list(LABELS.values()), key="an_sts")
    filtered = [d for d in docs if status_filter == "All" or d["status"] == status_filter]
    f2.caption(f"Analyzing {len(filtered)} of {len(docs)} documents")

    if not filtered:
        render_empty("No records for selected filter", "Choose another status filter above.", "chart-no-axes-combined")
        return

    r1a, r1b = st.columns([3, 2])
    with r1a.container(border=True):
        md('<div class="card-title">Processing Trends</div><div class="card-sub">Daily document volume segmented by status</div>')
        df_time = pd.DataFrame([
            {"Date": pd.Timestamp(x["uploaded_at"]).normalize(), "Status": x["status"]}
            for x in filtered if not pd.isna(x["uploaded_at"])
        ])
        if df_time.empty:
            render_empty("No dated records", "Timestamps are missing for filtered items.", "clock")
        else:
            grouped = df_time.groupby(["Date", "Status"]).size().reset_index(name="Documents")
            fig = px.bar(grouped, x="Date", y="Documents", color="Status", color_discrete_map=COLORS)
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            show_fig(style_fig(fig, 310))

    with r1b.container(border=True):
        md('<div class="card-title">Routing Status Breakdown</div><div class="card-sub">Distribution across lifecycle states</div>')
        n = {k: sum(1 for x in filtered if x["cls"] == k) for k in LABELS}
        active = [k for k in LABELS if n[k] > 0]
        show_fig(chart_donut([LABELS[k] for k in active], [n[k] for k in active], 310))

    r2a, r2b = st.columns(2)
    with r2a.container(border=True):
        md('<div class="card-title">Department Workload</div><div class="card-sub">Documents per department</div>')
        df_dept = counts_df(filtered, "dept_view")
        if df_dept.empty:
            render_empty("No department data", "No department assignments in current filter.", "building-2")
        else:
            show_fig(chart_hbar(df_dept, "#38BDF8", 340))

    with r2b.container(border=True):
        md('<div class="card-title">Theme Distribution</div><div class="card-sub">Predicted document categories</div>')
        df_theme = counts_df(filtered, "theme")
        if df_theme.empty:
            render_empty("No theme data", "No predicted themes in current filter.", "file-text")
        else:
            show_fig(chart_hbar(df_theme.head(15), "#3B82F6", 340))

    r3a, r3b = st.columns(2)
    with r3a.container(border=True):
        md('<div class="card-title">Confidence Score Distribution</div><div class="card-sub">Calibrated model probability histogram</div>')
        confs = [x["confidence"] * 100 for x in filtered if x["confidence"] is not None]
        if not confs:
            render_empty("No confidence scores", "Model confidence values are not present.", "gauge")
        else:
            fig = go.Figure(
                go.Histogram(
                    x=confs,
                    nbinsx=10,
                    xbins=dict(start=0, end=100, size=10),
                    marker_color="#38BDF8",
                    marker_line=dict(color="#171F2A", width=1.2),
                    hovertemplate="Confidence %{x}%: %{y} docs<extra></extra>",
                )
            )
            fig.update_xaxes(title="Confidence (%)", range=[0, 100])
            fig.update_yaxes(title="Documents")
            show_fig(style_fig(fig, 300))

    with r3b.container(border=True):
        md('<div class="card-title">Auto-Routing vs. Human Review</div><div class="card-sub">Automation efficiency split</div>')
        auto_n = sum(1 for x in filtered if x["cls"] == "auto")
        reviewed_n = sum(1 for x in filtered if x["cls"] in ("approved", "rejected"))
        awaiting_n = sum(1 for x in filtered if x["cls"] == "pending")
        labels_split = ["Auto-Routed", "Human Reviewed", "Awaiting Review"]
        vals_split = [auto_n, reviewed_n, awaiting_n]
        palette_split = ["#10B981", "#38BDF8", "#F59E0B"]
        pairs = [(lbl, val, col) for lbl, val, col in zip(labels_split, vals_split, palette_split) if val > 0]
        if not pairs:
            render_empty("No routing split data", "No routed or reviewed items in selection.", "clipboard-check")
        else:
            show_fig(
                chart_donut(
                    [p[0] for p in pairs],
                    [p[1] for p in pairs],
                    300,
                    palette=[p[2] for p in pairs],
                )
            )


def page_audit(docs):
    render_header(
        "Audit Log",
        "Immutable chronological trail of uploads, routing decisions, approvals, and rejections.",
        "scroll-text",
    )
    try:
        rows = get_audit(docs)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read audit logs: {clean_err(e)}")
        return

    if not rows:
        render_empty("No audit log entries", "System and human review actions will appear here automatically.", "scroll-text")
        return

    c1, c2 = st.columns([3, 1.5])
    q = c1.text_input("Search audit trail", placeholder="Search by document, action, user, or notes...", key="aud_q")
    actions = ["All"] + sorted({str(r["action"]) for r in rows if r.get("action")})
    act_filter = c2.selectbox("Action Type", actions, key="aud_act")

    filtered = [
        r for r in rows
        if (act_filter == "All" or str(r.get("action")) == act_filter)
        and (not q or q.lower() in " ".join(str(v) for v in r.values()).lower())
    ]
    st.caption(f"Showing {len(filtered)} of {len(rows)} audit events")

    if not filtered:
        render_empty("No matching audit records", "Try clearing your search or action filter.", "scroll-text")
        return

    render_table(
        filtered[:500],
        [
            ("Document", "document", ""),
            ("Action", "action", "mono"),
            ("Previous → New", "transition", "mono"),
            ("Performed By", "user", ""),
            ("Timestamp", "ts", "date"),
            ("Notes", "notes", ""),
        ],
    )


PAGE_FUNCS = {
    "Overview": page_overview,
    "Upload Documents": page_upload,
    "Document History": page_history,
    "Human Review": page_review,
    "Departments": page_departments,
    "Analytics": page_analytics,
    "Audit Log": page_audit,
}


# --------------------------------------------------------------------------- #
# Application Entrypoint
# --------------------------------------------------------------------------- #
def main():
    md(f"<style>{CSS}</style>")

    missing = [m for m in ("database", "document_manager", "inference", "text_extractor") if m not in MODS]
    if missing:
        st.error("Required project modules could not be imported: " + "; ".join(BOOT_ERRORS))
        st.info(
            "Place app.py in your project root directory next to database.py, "
            "document_manager.py, inference.py, and text_extractor.py."
        )
        st.stop()

    docs, err = load_docs()
    pending = sum(1 for d in docs if d["cls"] == "pending")
    current_page = st.session_state.setdefault("nav", "Overview")
    if current_page not in PAGE_FUNCS:
        current_page = "Overview"
        st.session_state["nav"] = current_page

    with st.sidebar:
        md(
            f'<div class="sb-brand">'
            f'<div class="sb-logo">{icon("file-text", 19)}</div>'
            f'<div><div class="sb-brand-title">DocRouter</div>'
            f'<div class="sb-brand-sub">AI Document Classification &amp; Routing</div></div>'
            f'</div>'
        )

        md('<div class="sb-section">Workspace</div>')
        for p in WORKSPACE_PAGES:
            label = f"{p} ({pending})" if p == "Human Review" and pending else p
            if st.button(
                label,
                key=f"nav_{p}",
                type="primary" if current_page == p else "secondary",
                use_container_width=True,
            ):
                navigate_to(p)
                st.rerun()

        md('<div class="sb-section">Management</div>')
        for p in MANAGEMENT_PAGES:
            if st.button(
                p,
                key=f"nav_{p}",
                type="primary" if current_page == p else "secondary",
                use_container_width=True,
            ):
                navigate_to(p)
                st.rerun()

        th = find_threshold()
        th_display = f"{th * 100 if th <= 1 else th:.0f}%" if th else "—"
        dot_cls = "sb-dot warn" if err else "sb-dot"
        sys_label = "Degraded" if err else "Operational"
        md(
            f'<div class="sb-status-card">'
            f'<div class="sb-status-row"><span><span class="{dot_cls}"></span>System</span><b>{sys_label}</b></div>'
            f'<div class="sb-status-row"><span>Documents</span><b>{len(docs)}</b></div>'
            f'<div class="sb-status-row"><span>Pending Review</span><b>{pending}</b></div>'
            f'<div class="sb-status-row"><span>Threshold</span><b>{th_display}</b></div>'
            f'</div>'
            f'<div class="sb-footer"><span>SQLite · Local</span><span>{APP_VERSION}</span></div>'
        )

    if err:
        st.error(err)
    PAGE_FUNCS[current_page](docs)


if __name__ == "__main__":
    main()
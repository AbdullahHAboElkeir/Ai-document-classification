"""DocRouter - enterprise document routing dashboard (single-file Streamlit app)."""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import html
import importlib
import inspect
import io
import os
import re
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
USER = "local_user"
MAX_MB = 25
ALLOWED = {".pdf", ".docx", ".txt"}
DEPARTMENTS = [
    "Administration", "Business Development", "Compliance", "Customer Service",
    "Engineering", "Executive Management", "Facilities", "Finance", "HR",
    "IT Security", "Internal Audit", "Internal Communications", "Legal",
    "Maintenance", "Management", "Marketing", "Operations", "Procurement",
    "Project Management", "Public Relations", "Quality Assurance",
    "Risk Management", "Sales", "Technical Department",
]
PAGES = ["Overview", "Upload Documents", "Document History", "Human Review",
         "Departments", "Analytics", "Audit Log"]

st.set_page_config(page_title="DocRouter", layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Design system
# --------------------------------------------------------------------------- #
CSS = """
:root{--navy:#0B1530;--navy2:#131F42;--blue:#2563EB;--ink:#0F172A;--muted:#64748B;--line:#E2E8F0;--bg:#F5F7FB;}
html,body,[class*="st-"],.stApp{font-family:Inter,"Segoe UI",system-ui,-apple-system,sans-serif;}
.stApp{background:var(--bg);color:var(--ink);}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDeployButton"],[data-testid="stDecoration"]{display:none!important;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding:1.6rem 2.2rem 3rem;max-width:1280px;}
[data-testid="stSidebar"]{background:var(--navy);border-right:1px solid #1B2A55;}
[data-testid="stSidebar"] *{color:#C5CEE3;}
.brand{display:flex;align-items:center;gap:10px;padding:6px 6px 18px;}
.brand b{color:#fff!important;font-size:17px;letter-spacing:.2px;}
.brand small{display:block;color:#7F8DB0!important;font-size:11.5px;margin-top:1px;}
.logo{width:32px;height:32px;border-radius:9px;background:var(--blue);display:flex;align-items:center;justify-content:center;}
[data-testid="stSidebar"] .stRadio [role="radiogroup"]{gap:3px;}
[data-testid="stSidebar"] .stRadio label{padding:9px 12px;border-radius:8px;width:100%;cursor:pointer;transition:background .15s;}
[data-testid="stSidebar"] .stRadio label>div:first-child{display:none;}
[data-testid="stSidebar"] .stRadio label:hover{background:#16244A;}
[data-testid="stSidebar"] .stRadio label:has(input:checked){background:var(--blue);}
[data-testid="stSidebar"] .stRadio label:has(input:checked) *{color:#fff!important;font-weight:600;}
.side-foot{margin-top:28px;padding:12px;border:1px solid #1F2E5C;border-radius:10px;background:var(--navy2);font-size:12px;line-height:1.6;}
.side-foot b{color:#fff!important;}
.ph{display:flex;align-items:center;gap:14px;margin-bottom:18px;}
.ph .ic{width:42px;height:42px;border-radius:11px;background:#E8EFFE;color:var(--blue);display:flex;align-items:center;justify-content:center;}
.ph h1{font-size:25px;font-weight:700;margin:0;color:var(--ink);letter-spacing:-.3px;line-height:1.2;}
.ph p{margin:2px 0 0;color:var(--muted);font-size:13.5px;}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:6px 0 18px;}
.kpi{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:0 1px 2px rgba(15,23,42,.04);}
.kpi-top{display:flex;justify-content:space-between;align-items:center;}
.kpi-label{font-size:12.5px;color:var(--muted);font-weight:500;}
.kpi-ic{width:30px;height:30px;border-radius:8px;display:flex;align-items:center;justify-content:center;}
.kpi-ic.blue{background:#E8EFFE;color:#2563EB;}.kpi-ic.amber{background:#FEF3C7;color:#B45309;}
.kpi-ic.green{background:#DCFCE7;color:#15803D;}.kpi-ic.slate{background:#EEF2F7;color:#475569;}
.kpi-val{font-size:30px;font-weight:700;letter-spacing:-.8px;margin-top:8px;color:var(--ink);}
.kpi-sub{font-size:12px;color:var(--muted);margin-top:2px;}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid var(--line)!important;border-radius:12px!important;box-shadow:0 1px 2px rgba(15,23,42,.04);}
.ct{font-weight:650;font-size:15px;color:var(--ink);margin:2px 0 2px;}
.cs{font-size:12.5px;color:var(--muted);margin-bottom:6px;}
.tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:#fff;}
.tbl{width:100%;border-collapse:collapse;font-size:13.2px;}
.tbl th{background:#F8FAFC;color:var(--muted);font-weight:600;text-align:left;padding:10px 14px;border-bottom:1px solid var(--line);white-space:nowrap;font-size:12.3px;}
.tbl td{padding:11px 14px;border-bottom:1px solid #EEF2F7;color:#1E293B;vertical-align:middle;}
.tbl tr:last-child td{border-bottom:none;}.tbl tbody tr:hover{background:#F8FAFF;}
.pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11.8px;font-weight:600;white-space:nowrap;}
.p-auto{background:#DBEAFE;color:#1D4ED8;}.p-pending{background:#FEF3C7;color:#B45309;}
.p-approved{background:#DCFCE7;color:#15803D;}.p-rejected{background:#FEE2E2;color:#B91C1C;}
.p-failed,.p-other{background:#E2E8F0;color:#475569;}
.conf{display:flex;align-items:center;gap:8px;min-width:110px;}
.conf .bar{flex:1;height:6px;border-radius:4px;background:#E2E8F0;overflow:hidden;}
.conf .bar i{display:block;height:100%;background:var(--blue);border-radius:4px;}
.conf span{font-size:12px;color:#334155;font-variant-numeric:tabular-nums;}
.empty{text-align:center;padding:42px 20px;background:#fff;border:1px dashed #CBD5E1;border-radius:12px;}
.empty .eic{width:52px;height:52px;border-radius:14px;background:#EEF4FF;color:var(--blue);display:inline-flex;align-items:center;justify-content:center;margin-bottom:10px;}
.empty h4{margin:0 0 4px;font-size:16px;color:var(--ink);}.empty p{margin:0;color:var(--muted);font-size:13.5px;}
.res{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:10px;display:flex;gap:14px;}
.res .ri{width:36px;height:36px;border-radius:9px;background:#EEF4FF;color:var(--blue);display:flex;align-items:center;justify-content:center;flex:none;}
.res .rb{flex:1;min-width:0;}.res .rt{display:flex;justify-content:space-between;gap:10px;align-items:center;}
.res .rn{font-weight:600;font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.res .rm{display:flex;flex-wrap:wrap;gap:6px 22px;margin-top:8px;font-size:12.5px;color:var(--muted);}
.res .rm b{color:var(--ink);font-weight:600;}.res .rr{margin-top:6px;font-size:12.5px;color:#475569;}
.dgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px;}
.dcard{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px;box-shadow:0 1px 2px rgba(15,23,42,.04);}
.dcard .dh{display:flex;justify-content:space-between;align-items:center;gap:8px;}
.dcard .dn{font-weight:650;font-size:14.5px;}.dcard .dc{font-size:22px;font-weight:700;color:var(--blue);}
.dcard .dl{font-size:11.5px;color:var(--muted);}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:10px;}
.chip{background:#F1F5F9;border:1px solid #E2E8F0;color:#475569;border-radius:6px;padding:2px 8px;font-size:11.5px;}
.note{background:#EEF4FF;border:1px solid #D6E4FF;color:#1E3A8A;border-radius:10px;padding:10px 14px;font-size:13px;margin-bottom:12px;}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:2px dashed #BFD0F5;border-radius:14px;padding:34px 20px;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--blue);background:#F8FBFF;}
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{border-radius:9px;font-weight:600;border:1px solid #CBD5E1;background:#fff;color:#1E293B;}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primaryFormSubmit"]{background:var(--blue);border-color:var(--blue);color:#fff;}
.stButton>button[kind="primary"]:hover,.stFormSubmitButton>button[kind="primaryFormSubmit"]:hover{background:#1D4ED8;border-color:#1D4ED8;color:#fff;}
.stTextInput input,.stTextArea textarea,div[data-baseweb="select"]>div{background:#fff!important;color:var(--ink)!important;border-radius:9px;}
[data-testid="stWidgetLabel"] p{color:#334155!important;font-weight:500;font-size:13px;}
@media (max-width:768px){.block-container{padding:1rem;}.ph h1{font-size:21px;}}
"""

# Near-black / graphite theme overrides.
dark_css = """
:root{--navy:#090b10;--navy2:#11151d;--blue:#668cff;--ink:#edf1f7;--muted:#9aa5b5;--line:#293241;--bg:#0b0e14;}
.stApp,[data-testid="stAppViewContainer"]{background:#0b0e14!important;color:#edf1f7!important;}
.block-container{background:transparent!important;}
.ph h1,.ct,.kpi-val,.dcard .dn,.res .rn,.empty h4{color:#edf1f7!important;}
.ph p,.kpi-label,.kpi-sub,.cs,.res .rm,.res .rr,.dcard .dl,.empty p{color:#9aa5b5!important;}
[data-testid="stVerticalBlockBorderWrapper"],.kpi,.tbl-wrap,.dcard,.empty,.res{background:#121720!important;border-color:#293241!important;box-shadow:none!important;}
.tbl{background:#121720!important;}.tbl th{background:#1a2230!important;color:#aab5c5!important;border-color:#293241!important;}
.tbl td{background:#121720!important;color:#dce3ed!important;border-color:#252e3b!important;}
.tbl tbody tr:hover td{background:#1a2230!important;}
.p-auto{background:#172b4b;color:#9bbcff}.p-pending{background:#45351b;color:#ffd18a}
.p-approved{background:#15382d;color:#8de0bd}.p-rejected{background:#45232a;color:#ffabb5}
.p-failed,.p-other{background:#293241;color:#c2cad5}
.conf .bar{background:#293241}.conf span{color:#cbd5e1!important}
.empty .eic,.res .ri,.ph .ic,.kpi-ic.blue,.kpi-ic.amber,.kpi-ic.green,.kpi-ic.slate{background:#202a3a!important;color:#9bbcff!important;}
.chip{background:#1b2431!important;border-color:#303b4b!important;color:#c4cedb!important;}
.note{background:#17243a!important;border-color:#2a4268!important;color:#c6d8ff!important;}
[data-testid="stFileUploaderDropzone"]{background:#121720!important;border-color:#3a4b67!important;color:#e5eaf2!important;}
[data-testid="stFileUploaderDropzone"] *{color:#dce3ed!important;}
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{background:#1a2230!important;color:#e7edf6!important;border-color:#354154!important;}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primaryFormSubmit"]{background:#315bd6!important;border-color:#315bd6!important;color:white!important;}
.stTextInput input,.stTextArea textarea,div[data-baseweb="select"]>div{background:#151c27!important;color:#edf1f7!important;border-color:#354154!important;}
[data-testid="stWidgetLabel"] p,label, [data-testid="stMarkdownContainer"] p{color:#d2dae5;}
[data-testid="stDataFrame"]{background:#121720!important;}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"]{background:#151c27!important;color:#edf1f7!important;}
[data-testid="stSidebar"]{background:#080b11!important;border-right:1px solid #202a38!important;}
[data-testid="stSidebar"] *{color:#c4cedb;}
[data-testid="stSidebar"] .stRadio label:has(input:checked){background:#315bd6!important;}
hr{border-color:#293241!important;}
"""

ICONS = {
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "upload": '<path d="M12 16V4m0 0l-4 4m4-4l4 4"/><path d="M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"/>',
    "file": '<path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z"/><path d="M14 3v5h5"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/>',
    "building": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M9 7h2M13 7h2M9 11h2M13 11h2M10 21v-4h4v4"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "route": '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/><path d="M8.5 6H15a3 3 0 010 6H9a3 3 0 000 6h6.5"/>',
    "inbox": '<path d="M4 13l2-8h12l2 8"/><path d="M4 13v6h16v-6h-5l-1 2h-4l-1-2z"/>',
    "alert": '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17.5v.01"/>',
}


def icon(name: str, size: int = 18) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


esc = lambda v: html.escape("" if v is None else str(v))  # noqa: E731


def md(h: str) -> None:
    st.markdown(h, unsafe_allow_html=True)


def header(title: str, sub: str, ic: str) -> None:
    md(f'<div class="ph"><div class="ic">{icon(ic, 22)}</div><div><h1>{esc(title)}</h1><p>{esc(sub)}</p></div></div>')


def empty(title: str, text: str, ic: str = "inbox") -> None:
    md(f'<div class="empty"><div class="eic">{icon(ic, 26)}</div><h4>{esc(title)}</h4><p>{esc(text)}</p></div>')


def kpi(label, value, sub, ic, tone="blue") -> str:
    return (f'<div class="kpi"><div class="kpi-top"><span class="kpi-label">{esc(label)}</span>'
            f'<span class="kpi-ic {tone}">{icon(ic, 16)}</span></div><div class="kpi-val">{esc(value)}</div>'
            f'<div class="kpi-sub">{esc(sub)}</div></div>')


# --------------------------------------------------------------------------- #
# Defensive adapter layer (keeps existing modules untouched)
# --------------------------------------------------------------------------- #
_GROUPS = {
    "bytes": ("file_bytes", "content", "data", "file_content", "raw_bytes", "file_data", "bytes_data", "contents", "blob"),
    "filename": ("filename", "file_name", "original_filename", "name", "original_name", "uploaded_filename"),
    "fileobj": ("uploaded_file", "upload", "uploaded", "file_obj", "file_object", "fileobj", "file_like", "stream"),
    "path": ("path", "file_path", "filepath", "source_path", "temp_path", "upload_path", "input_path", "document_path"),
    "text": ("text", "extracted_text", "raw_text", "document_text", "content_text", "full_text", "doc_text", "cleaned_text"),
    "theme": ("theme", "predicted_theme", "label", "predicted_label", "category", "final_theme"),
    "department": ("department", "predicted_department", "suggested_department", "final_department", "target_department",
                   "selected_department", "new_department", "assigned_department", "approved_department", "dept"),
    "confidence": ("confidence", "score", "predicted_confidence", "prediction_confidence"),
    "reason": ("reason", "routing_reason", "rejection_reason", "explanation"),
    "status": ("status", "routing_status", "route_status", "document_status", "decision", "routing_decision"),
    "prediction": ("prediction", "result", "prediction_result", "classification", "routing_result", "pred", "router_result"),
    "hash": ("hash", "file_hash", "sha256", "content_hash", "document_hash", "checksum", "sha256_hash"),
    "doc_id": ("doc_id", "document_id", "id", "docid"),
    "reviewer": ("reviewer", "user", "approved_by", "reviewed_by", "performed_by", "actor", "username", "changed_by",
                 "decided_by", "rejected_by"),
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
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                      inspect.Parameter.POSITIONAL_OR_KEYWORD)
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
                f"{getattr(fn, '__name__', 'function')}() missing required "
                f"argument: '{p.name}'"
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


LABELS = {"auto": "Auto-routed", "pending": "Pending review", "approved": "Approved",
          "rejected": "Rejected", "failed": "Failed", "other": "Other"}
COLORS = {"Auto-routed": "#2563EB", "Pending review": "#D97706", "Approved": "#059669",
          "Rejected": "#DC2626", "Failed": "#64748B", "Other": "#94A3B8"}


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
        for n in ("init_storage", "init_storage_folders", "ensure_storage_folders", "setup_storage",
                  "ensure_directories", "initialize_storage", "ensure_storage_dirs"):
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
        names = vars(src) if inspect.ismodule(src) else {n: getattr(src, n, None) for n in dir(src) if not n.startswith("__")}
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
            if isinstance(v, dict) and len(v) >= 3 and all(isinstance(a, str) and isinstance(b, str) for a, b in v.items()):
                hit = sum(1 for b in v.values() if b.lower() in known)
                if hit / len(v) >= 0.6:
                    return dict(v)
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
        "theme": pick(d, "theme", "predicted_theme", "final_theme", "label"),
        "department": final, "suggested": sugg or final,
        "dept_view": final if cls in ("auto", "approved") and final else (sugg or final),
        "confidence": to_conf(pick(d, "confidence", "predicted_confidence", "prediction_confidence", "score")),
        "status_raw": status_raw, "cls": cls, "status": LABELS[cls],
        "uploaded_at": pd.to_datetime(pick(d, "uploaded_at", "created_at", "upload_date", "upload_time", "timestamp"),
                                      errors="coerce"),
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
        rows.append({
            "action": pick(d, "action", "event", "event_type", "action_type"),
            "document": pick(d, "filename", "document_name", "original_filename") or names.get(str(did)) or did,
            "old": pick(d, "old_value", "previous_value", "old_status", "prev_value", "before"),
            "new": pick(d, "new_value", "new_status", "after"),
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
    return str(e).replace(str(ROOT), "...")[:300]


# --------------------------------------------------------------------------- #
# Upload pipeline
# --------------------------------------------------------------------------- #
def _fallback_extract_text(data: bytes, name: str, ext: str) -> str:
    """Small, explicit fallback for text-based PDF, DOCX and TXT files."""
    if ext == ".txt":
        return data.decode("utf-8-sig", errors="replace").strip()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError(
                "PDF support is not installed. Run: python -m pip install pypdf"
            ) from e
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\\n".join(part for part in pages if part)
        if not text.strip():
            raise RuntimeError(
                "This PDF has no selectable text. It may be a scanned/image-only PDF; OCR is required."
            )
        return text

    if ext == ".docx":
        try:
            from docx import Document
        except ImportError as e:
            raise RuntimeError(
                "DOCX support is not installed. Run: python -m pip install python-docx"
            ) from e
        document = Document(io.BytesIO(data))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table_obj in document.tables:
            for row in table_obj.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\\n".join(parts).strip()

    raise RuntimeError(f"No fallback text extractor is available for {ext or 'this file type'}.")


def extract_text(data: bytes, name: str, ext: str) -> str:
    te = MODS.get("text_extractor")
    fn = None
    for n in ("extract_text", "extract_text_from_file", "extract_document_text",
              "extract_text_from_path", "extract_file_text", "extract", "read_document"):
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
        # Try the temp path first; the adapter filters arguments against the
        # actual extractor signature and avoids duplicate positional/keyword args.
        attempts = [
            lambda: call(fn, tmp, path=tmp, file_path=tmp, filename=name,
                         ext=ext, extension=ext),
            lambda: call(fn, file=stream, fileobj=stream, uploaded_file=stream,
                         bytes=data, content=data, filename=name, ext=ext,
                         extension=ext),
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

        # If the project's extractor failed (including a missing dependency),
        # use the standard library-facing fallback for the supported formats.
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
    return {"raw": raw, "theme": pick(raw, "theme", "predicted_theme", "label", "predicted_label", "category"),
            "department": canon_dept(pick(raw, "department", "predicted_department", "suggested_department",
                                          "target_department")),
            "confidence": conf, "reason": pick(raw, "routing_reason", "reason", "explanation"),
            "status_raw": status_raw, "auto": bool(auto)}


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
        return "Unsupported file type. Use PDF, DOCX or TXT."
    if not data:
        return "The file is empty."
    if len(data) > MAX_MB * 1024 * 1024:
        return f"The file is larger than {MAX_MB} MB."
    return None


def process_file(uf, router, seen: set) -> dict:
    name = Path(uf.name).name
    ext = Path(name).suffix.lower()
    uf.seek(0)
    data = uf.getvalue()
    r = {"filename": name, "state": "error", "msg": "", "theme": None, "department": None,
         "confidence": None, "reason": None}
    problem = validate(name, data)
    if problem:
        r.update(state="invalid", msg=problem)
        return r
    h = hashlib.sha256(data).hexdigest()
    if h in seen:
        r.update(state="duplicate", msg="This file appears more than once in the current batch.")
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
                r.update(state="duplicate", msg=f"Already uploaded as \u201c{dd.get('filename', 'an existing document')}\u201d.")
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
        out = call(save, file=uf, fileobj=uf, bytes=data, filename=name, ext=ext, size=len(data),
                   mime=getattr(uf, "type", None), hash=h, text=text, prediction=p["raw"] or p,
                   theme=p["theme"], department=p["department"], confidence=p["confidence"],
                   confidence_threshold=threshold_value,
                   reason=p["reason"], status=status_val, auto=p["auto"], review=not p["auto"],
                   reviewer=USER)
        final_cls = None
        did = extract_id(out)
        getter = find("get_document")
        if did is not None and getter:
            try:
                final_cls = norm_doc(call(getter, did))["cls"]
            except Exception:  # noqa: BLE001
                pass
        if final_cls is None:
            final_cls = norm_doc(out)["cls"] if to_dict(out) and pick(to_dict(out), "status", "routing_status") else \
                ("auto" if p["auto"] else "pending")
        if final_cls in ("auto", "approved"):
            r["state"] = "routed"
        elif final_cls in ("pending",):
            r["state"] = "review"
        else:
            r.update(state="error", msg="The document was saved but its routing status is unclear.")
    except Exception as e:  # noqa: BLE001
        message = clean_err(e)
        if "pypdf" in message.lower() or "missing dependency for .pdf" in message.lower():
            message += " | Install with: python -m pip install pypdf"
        r.update(state="error", msg=message)
    return r


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def fmt_dt(v) -> str:
    return "\u2014" if v is None or pd.isna(v) else pd.Timestamp(v).strftime("%d %b %Y, %H:%M")


def fmt_size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def pill(cls: str, label=None) -> str:
    return f'<span class="pill p-{cls}">{esc(label or LABELS.get(cls, cls))}</span>'


def conf_bar(v) -> str:
    if v is None:
        return "\u2014"
    pct = max(0.0, min(100.0, v * 100))
    return f'<div class="conf"><div class="bar"><i style="width:{pct:.0f}%"></i></div><span>{pct:.1f}%</span></div>'


def table(rows: list, cols: list) -> None:
    head = "".join(f"<th>{esc(h)}</th>" for h, _, _ in cols)
    body = []
    for r in rows:
        tds = []
        for _, k, kind in cols:
            v = r.get(k)
            if kind == "pill":
                cell = pill(r.get("cls", "other"))
            elif kind == "conf":
                cell = conf_bar(v)
            elif kind == "date":
                cell = fmt_dt(v)
            else:
                cell = esc(v) if v not in (None, "") else "\u2014"
            tds.append(f"<td>{cell}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    md(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def flash() -> None:
    f = st.session_state.pop("flash", None)
    if f:
        (st.success if f[0] == "success" else st.error)(f[1])


def go(page: str) -> None:
    st.session_state["nav"] = page


def style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=6, r=6, t=10, b=6),
                      paper_bgcolor="#11151D", plot_bgcolor="#11151D",
                      font=dict(family="Inter, Segoe UI, sans-serif", color="#D7DFEA", size=12),
                      legend=dict(orientation="h", y=-0.18, font=dict(color="#C7D0DE")),
                      hoverlabel=dict(bgcolor="#202938", font_color="#F1F5FB"))
    fig.update_xaxes(gridcolor="#293241", zeroline=False, color="#AAB6C7")
    fig.update_yaxes(gridcolor="#293241", zeroline=False, color="#AAB6C7")
    return fig


def show(fig) -> None:
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


def counts(docs, key, only=None, label="Documents"):
    c = {}
    for d in docs:
        if only and d["cls"] not in only:
            continue
        v = d.get(key)
        if v:
            c[v] = c.get(v, 0) + 1
    return pd.DataFrame({"name": list(c.keys()), label: list(c.values())}).sort_values(label, ascending=False)


def hbar(df, color="#2563EB", h=340):
    fig = px.bar(df, x="Documents", y="name", orientation="h")
    fig.update_traces(marker_color=color, hovertemplate="%{y}: %{x}<extra></extra>")
    fig.update_yaxes(title=None, categoryorder="total ascending")
    fig.update_xaxes(title=None)
    return style(fig, max(h, 26 * len(df) + 60))


def donut(labels, values, h=300):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.62, sort=False,
                           marker=dict(colors=[COLORS.get(l, "#2563EB") for l in labels]),
                           textinfo="percent", hovertemplate="%{label}: %{value}<extra></extra>"))
    return style(fig, h)


def preview(doc: dict, ctx: str) -> None:
    data = fetch_file(doc["id"])
    if not data:
        st.info("The original file is not available for this document.")
        return
    ext = Path(str(doc["filename"])).suffix.lower()
    if ext == ".pdf" and len(data) <= 8 * 1024 * 1024:
        b64 = base64.b64encode(data).decode()
        md(f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="520" '
           f'style="border:1px solid #E2E8F0;border-radius:10px;background:#fff"></iframe>')
    elif ext == ".txt":
        st.text_area("Preview", data.decode("utf-8", "replace")[:6000], height=320, disabled=True,
                     key=f"pv_{ctx}_{doc['id']}")
    else:
        st.caption("Inline preview is not available for this file type. Download the original to view it.")
    st.download_button("Download original", data, file_name=str(doc["filename"]), key=f"dl_{ctx}_{doc['id']}")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview(docs):
    header("Overview", "Routing activity across your document library.", "grid")
    flash()
    _, c = st.columns([5, 1.4])
    c.button("Upload documents", type="primary", on_click=go, args=("Upload Documents",), key="ov_up")
    total = len(docs)
    n = {k: sum(1 for d in docs if d["cls"] == k) for k in LABELS}
    rate = (n["auto"] / total * 100) if total else 0
    md('<div class="kpis">'
       + kpi("Total documents", total, "In the library", "file", "slate")
       + kpi("Automatically routed", n["auto"], "No human review needed", "route", "blue")
       + kpi("Pending reviews", n["pending"], "Waiting for a decision", "clock", "amber")
       + kpi("Approved documents", n["approved"], "Confirmed by a reviewer", "check", "green")
       + kpi("Routing rate", f"{rate:.1f}%", "Auto-routed of all documents", "chart", "blue") + "</div>")
    if not docs:
        empty("No documents yet", "Upload your first documents to see routing activity here.", "upload")
        return
    a, b = st.columns([3, 2])
    with a.container(border=True):
        md('<div class="ct">Department distribution</div><div class="cs">Documents routed or approved per department</div>')
        df = counts(docs, "department", only=("auto", "approved"))
        if df.empty:
            empty("Nothing routed yet", "Routed and approved documents appear here.", "building")
        else:
            show(hbar(df.head(10)))
    with b.container(border=True):
        md('<div class="ct">Document status</div><div class="cs">Current state of every document</div>')
        lab = [LABELS[k] for k in LABELS if n[k]]
        show(donut(lab, [n[k] for k in LABELS if n[k]]))
    md('<div class="ct" style="margin:18px 0 8px">Recent document activity</div>')
    recent = sorted(docs, key=lambda d: (pd.isna(d["uploaded_at"]), d["uploaded_at"] if not pd.isna(d["uploaded_at"]) else 0),
                    reverse=True)[:8]
    table(recent, [("Document", "filename", ""), ("Theme", "theme", ""), ("Department", "dept_view", ""),
                   ("Confidence", "confidence", "conf"), ("Status", "status", "pill"), ("Uploaded", "uploaded_at", "date")])


def page_upload(docs):
    header("Upload documents", "Classify files and route them to the right department.", "upload")
    th = find_threshold()
    md('<div class="note">Accepted formats: PDF, DOCX and TXT, up to '
       f'{MAX_MB} MB each. Documents the model is confident about are routed automatically; the rest go to Human Review.'
       + (f" Auto-route confidence threshold: <b>{th * 100 if th <= 1 else th:.0f}%</b>." if th else "") + "</div>")
    uk = st.session_state.setdefault("uk", 0)
    files = st.file_uploader("Drop files here", type=["pdf", "docx", "txt"], accept_multiple_files=True,
                             key=f"up_{uk}", label_visibility="collapsed")
    if files:
        rows = []
        for f in files:
            p = validate(f.name, f.getvalue())
            rows.append({"name": f.name, "type": Path(f.name).suffix.upper().lstrip("."), "size": fmt_size(f.size),
                         "state": p or "Ready", "cls": "failed" if p else "approved"})
        table(rows, [("File", "name", ""), ("Type", "type", ""), ("Size", "size", ""), ("Validation", "state", "")])
        st.write("")
        if st.button(f"Process {len(files)} document{'s' if len(files) != 1 else ''}", type="primary", key="proc"):
            try:
                router = get_router()
            except Exception as e:  # noqa: BLE001
                st.error(f"The classification model could not be loaded: {clean_err(e)}")
                return
            prog, seen, results = st.progress(0.0, text="Processing..."), set(), []
            for i, f in enumerate(files):
                prog.progress(i / len(files), text=f"Processing {f.name}")
                try:
                    results.append(process_file(f, router, seen))
                except Exception as exc:  # noqa: BLE001
                    results.append({
                        "filename": Path(f.name).name, "state": "error",
                        "msg": clean_err(exc), "theme": None, "department": None,
                        "confidence": None, "reason": None,
                    })
            prog.progress(1.0, text="Batch processing complete")
            prog.empty()
            st.session_state["results"] = results
            st.session_state["uk"] = uk + 1
            st.rerun()
    results = st.session_state.get("results")
    if results:
        st.write("")
        c1, c2 = st.columns([5, 1])
        done = {k: sum(1 for r in results if r["state"] == k) for k in ("routed", "review", "duplicate", "invalid", "error")}
        c1.markdown(f"**Results:** {done['routed']} routed \u00b7 {done['review']} sent to review \u00b7 "
                    f"{done['duplicate'] + done['invalid'] + done['error']} not saved")
        if c2.button("Clear results", key="clr"):
            st.session_state.pop("results", None)
            st.rerun()
        pill_map = {"routed": ("auto", "Auto-routed"), "review": ("pending", "Sent to review"),
                    "duplicate": ("other", "Duplicate"), "invalid": ("failed", "Invalid"), "error": ("rejected", "Failed")}
        for r in results:
            pc, pl = pill_map[r["state"]]
            meta = ""
            if r["theme"] or r["department"]:
                conf = f"{r['confidence'] * 100:.1f}%" if r["confidence"] is not None else "\u2014"
                meta = (f'<div class="rm"><span>Theme <b>{esc(r["theme"] or chr(8212))}</b></span>'
                        f'<span>Department <b>{esc(r["department"] or chr(8212))}</b></span>'
                        f'<span>Confidence <b>{conf}</b></span></div>')
            line = r["msg"] or r["reason"]
            md(f'<div class="res"><div class="ri">{icon("file", 18)}</div><div class="rb"><div class="rt">'
               f'<span class="rn">{esc(r["filename"])}</span>{pill(pc, pl)}</div>{meta}'
               + (f'<div class="rr">{esc(("Routing reason: " if r["state"] in ("routed", "review") else "") + str(line))}</div>' if line else "")
               + "</div></div>")
    elif not files:
        st.write("")
        empty("No files selected", "Drag files into the area above, or browse your computer, to get started.", "upload")


def page_history(docs):
    header("Document history", "Search, filter and open every uploaded document.", "file")
    if not docs:
        empty("No documents yet", "Documents you upload will be listed here.", "file")
        return
    c1, c2, c3, c4 = st.columns([2.2, 1.4, 1.4, 1.4])
    q = c1.text_input("Search", placeholder="Search by file name or theme", key="h_q")
    dep = c2.selectbox("Department", ["All"] + sorted({d["dept_view"] for d in docs if d["dept_view"]}), key="h_d")
    thm = c3.selectbox("Theme", ["All"] + sorted({d["theme"] for d in docs if d["theme"]}), key="h_t")
    sts = c4.selectbox("Status", ["All"] + list(LABELS.values()), key="h_s")
    rows = [d for d in docs
            if (not q or q.lower() in str(d["filename"]).lower() or q.lower() in str(d["theme"] or "").lower())
            and (dep == "All" or d["dept_view"] == dep) and (thm == "All" or d["theme"] == thm)
            and (sts == "All" or d["status"] == sts)]
    rows.sort(key=lambda d: (pd.isna(d["uploaded_at"]), d["uploaded_at"] if not pd.isna(d["uploaded_at"]) else 0), reverse=True)
    st.caption(f"{len(rows)} of {len(docs)} documents")
    if not rows:
        empty("No matching documents", "Try a different search or clear the filters.", "file")
        return
    table(rows[:300], [("Filename", "filename", ""), ("Theme", "theme", ""), ("Department", "dept_view", ""),
                       ("Confidence", "confidence", "conf"), ("Status", "status", "pill"), ("Uploaded", "uploaded_at", "date")])
    st.write("")
    with st.expander("Preview or download a document"):
        pool = rows[:300]
        sel = st.selectbox("Document", range(len(pool)), format_func=lambda i: pool[i]["filename"], key="h_sel")
        preview(pool[sel], "hist")


def page_review(docs):
    header("Human review", "Confirm or correct documents the model was unsure about.", "check")
    flash()
    pend = [d for d in docs if d["cls"] == "pending"]
    if not pend:
        empty("Nothing to review", "Every document has been routed. New uncertain documents will appear here.", "check")
        return
    sel = st.selectbox(f"{len(pend)} pending", range(len(pend)), key="rv_sel",
                       format_func=lambda i: pend[i]["filename"])
    d = pend[sel]
    left, right = st.columns([3, 2])
    with left.container(border=True):
        md('<div class="ct">Document preview</div>')
        preview(d, "rev")
    with right:
        with st.container(border=True):
            md('<div class="ct">Model suggestion</div>')
            md(f'<div style="font-size:13.5px;line-height:1.9">Theme: <b>{esc(d["theme"] or chr(8212))}</b><br>'
               f'Suggested department: <b>{esc(d["suggested"] or chr(8212))}</b></div>')
            md(conf_bar(d["confidence"]))
            if d["reason"]:
                st.caption(f"Reason: {d['reason']}")
        with st.container(border=True):
            md('<div class="ct">Approve and move</div>')
            with st.form(f"ap_{d['id']}"):
                idx = DEPARTMENTS.index(d["suggested"]) if d["suggested"] in DEPARTMENTS else 0
                dept = st.selectbox("Department", DEPARTMENTS, index=idx)
                if st.form_submit_button("Approve and move", type="primary"):
                    try:
                        call(find("approve_and_move_document"), d["id"], department=dept,
                             reviewer=USER, theme=d["theme"], notes="Approved in human review")
                        st.session_state["flash"] = ("success", f"{d['filename']} was moved to {dept}.")
                        st.rerun()
                    except Exception as e:  # noqa: BLE001
                        if type(e).__name__ in ("RerunException", "StopException"):
                            raise
                        st.error(f"Could not approve this document: {clean_err(e)}")
        with st.container(border=True):
            md('<div class="ct">Reject</div>')
            with st.form(f"rj_{d['id']}"):
                why = st.text_area("Reason", placeholder="Why is this document being rejected?")
                if st.form_submit_button("Reject document"):
                    if not why.strip():
                        st.error("Enter a reason before rejecting.")
                    else:
                        try:
                            reject_document(d["id"], why.strip())
                            st.session_state["flash"] = ("success", f"{d['filename']} was rejected.")
                            st.rerun()
                        except Exception as e:  # noqa: BLE001
                            if type(e).__name__ in ("RerunException", "StopException"):
                                raise
                            st.error(f"Could not reject this document: {clean_err(e)}")


def reject_document(doc_id, reason: str) -> None:
    fn = find("reject_document", "reject_and_archive_document", "reject_pending_document", "mark_document_rejected")
    if fn:
        call(fn, doc_id, notes=reason, reason=reason, reviewer=USER)
        return
    upd = find("update_document_status", "set_document_status")
    if not upd:
        raise RuntimeError("No reject function was found in document_manager or database.")
    call(upd, doc_id, doc_id=doc_id, status="rejected", notes=reason, reason=reason, reviewer=USER)
    log = find("add_audit_log", "log_audit", "create_audit_log", "log_audit_event", "insert_audit_log",
               "add_audit_entry", "record_audit", "log_action")
    if log:
        call(log, doc_id=doc_id, action="document_rejected", old="pending", new="rejected",
             reviewer=USER, notes=reason)


def page_departments(docs):
    header("Departments", "The 24 departments documents can be routed to.", "building")
    rmap = routing_map()
    by_dept = {}
    for t, dp in rmap.items():
        by_dept.setdefault(canon_dept(dp), []).append(t)
    cnt = {}
    for d in docs:
        if d["cls"] in ("auto", "approved") and d["department"]:
            cnt[d["department"]] = cnt.get(d["department"], 0) + 1
    if not rmap:
        md('<div class="note">The theme-to-department mapping could not be read from the project modules, so themes are not listed.</div>')
    cards = []
    for dp in DEPARTMENTS:
        themes = sorted(by_dept.get(dp, []))
        chips = "".join(f'<span class="chip">{esc(t)}</span>' for t in themes[:6])
        if len(themes) > 6:
            chips += f'<span class="chip">+{len(themes) - 6} more</span>'
        cards.append(f'<div class="dcard"><div class="dh"><span class="dn">{esc(dp)}</span><span class="dc">{cnt.get(dp, 0)}</span></div>'
                     f'<div class="dl">documents routed</div><div class="chips">{chips or "<span class=chip>No mapped themes</span>"}</div></div>')
    md('<div class="dgrid">' + "".join(cards) + "</div>")


def page_analytics(docs):
    header("Analytics", "How documents are classified, routed and reviewed.", "chart")
    if not docs:
        empty("No data to analyze", "Charts appear after you upload documents.", "chart")
        return
    a, b = st.columns(2)
    with a.container(border=True):
        md('<div class="ct">Documents by department</div>')
        df = counts(docs, "dept_view")
        show(hbar(df) if not df.empty else donut(["None"], [1]))
    with b.container(border=True):
        md('<div class="ct">Documents by theme</div>')
        df = counts(docs, "theme")
        show(hbar(df, "#3B82F6") if not df.empty else donut(["None"], [1]))
    c, d = st.columns(2)
    n = {k: sum(1 for x in docs if x["cls"] == k) for k in LABELS}
    with c.container(border=True):
        md('<div class="ct">Routing status distribution</div>')
        show(donut([LABELS[k] for k in LABELS if n[k]], [n[k] for k in LABELS if n[k]]))
    with d.container(border=True):
        md('<div class="ct">Auto-routing versus human review</div>')
        human = n["approved"] + n["rejected"]
        lab = ["Auto-routed", "Human reviewed", "Awaiting review"]
        val = [n["auto"], human, n["pending"]]
        fig = go.Figure(go.Pie(labels=lab, values=val, hole=0.62, sort=False, textinfo="percent",
                               marker=dict(colors=["#2563EB", "#059669", "#D97706"])))
        show(style(fig, 300))
    with st.container(border=True):
        md('<div class="ct">Activity over time</div><div class="cs">Uploads per day by status</div>')
        df = pd.DataFrame([{"date": pd.Timestamp(x["uploaded_at"]).normalize(), "Status": x["status"]}
                           for x in docs if not pd.isna(x["uploaded_at"])])
        if df.empty:
            empty("No dated activity", "Upload dates are not available yet.", "clock")
        else:
            g = df.groupby(["date", "Status"]).size().reset_index(name="Documents")
            fig = px.bar(g, x="date", y="Documents", color="Status", color_discrete_map=COLORS)
            fig.update_xaxes(title=None)
            show(style(fig, 320))


def page_audit(docs):
    header("Audit log", "Every routing decision, in order.", "shield")
    try:
        rows = get_audit(docs)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the audit log: {clean_err(e)}")
        return
    if not rows:
        empty("No audit entries", "Approvals, rejections and routing events will be recorded here.", "shield")
        return
    q = st.text_input("Search", placeholder="Search by action, document or user", key="a_q")
    if q:
        rows = [r for r in rows if q.lower() in " ".join(str(v) for v in r.values()).lower()]
    st.caption(f"{len(rows)} entries")
    table(rows[:500], [("Action", "action", ""), ("Document", "document", ""), ("Previous value", "old", ""),
                       ("New value", "new", ""), ("User", "user", ""), ("Timestamp", "ts", "date"), ("Notes", "notes", "")])


PAGE_FUNCS = {"Overview": page_overview, "Upload Documents": page_upload, "Document History": page_history,
              "Human Review": page_review, "Departments": page_departments, "Analytics": page_analytics,
              "Audit Log": page_audit}


def main():
    md(f"<style>{CSS}</style>")
    md(dark_css)
    missing = [m for m in ("database", "document_manager", "inference", "text_extractor") if m not in MODS]
    if missing:
        st.error("These project modules could not be imported: " + "; ".join(BOOT_ERRORS))
        st.info("Place app.py in the project root next to database.py, document_manager.py, inference.py and text_extractor.py.")
        st.stop()
    docs, err = load_docs()
    pending = sum(1 for d in docs if d["cls"] == "pending")
    with st.sidebar:
        md(f'<div class="brand"><div class="logo">{icon("route", 18).replace("currentColor", "#fff")}</div>'
           '<div><b>DocRouter</b><small>Document routing</small></div></div>')
        page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
                        format_func=lambda p: f"{p} ({pending})" if p == "Human Review" and pending else p)
        th = find_threshold()
        md(f'<div class="side-foot"><b>{len(docs)}</b> documents<br><b>{pending}</b> awaiting review'
           + (f'<br>Auto-route threshold <b>{th * 100 if th <= 1 else th:.0f}%</b>' if th else "")
           + "<br>Local demo, single user</div>")
    if err:
        st.error(err)
    PAGE_FUNCS[page](docs)


main()
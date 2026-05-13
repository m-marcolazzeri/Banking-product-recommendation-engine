"""
main.py — YourMoney Bank · Advisor Platform
============================================
Unified Streamlit dashboard integrating all four recommendation modules:
  - New Client Assessment (M1: cold-start, demographic-only scoring)
  - Portfolio Opportunities (M2: cross-sell for existing clients)
  - Securities Pipeline   (M3: investment propensity + RM priority list)
  - Commercial Proposals  (M4: archetype-based pitch generator)

Run:
    streamlit run app/main.py
"""

from __future__ import annotations

import json
import sys
import warnings
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import PROCESSED_M2, PROCESSED_M3, PROCESSED_M4, M3B_GLOBAL_AVG_PROPENSITY

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YourMoney Bank · Advisor Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared CSS — professional banking theme (light / cream)
# Sharp corners, warm off-white background, navy text, blue accent.
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
/* ── Base ── */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif !important;
}
.stApp { background-color: #F7F5F2 !important; color: #1A202C !important; }
.block-container { padding: 0 1.8rem 2rem 1.8rem !important; max-width: none !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #EDEAE4 !important;
    border-right: 1px solid rgba(0,0,0,0.09) !important;
}
[data-testid="stSidebar"] * { color: #1A202C !important; }
[data-testid="stSidebar"] .stRadio > label { color: rgba(26,32,44,0.50) !important; font-size: 10px !important; letter-spacing: 1.2px !important; text-transform: uppercase !important; }

/* ── Streamlit widget overrides ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: #FFFFFF !important;
    border: 1px solid rgba(0,0,0,0.14) !important;
    border-radius: 3px !important;
    color: #1A202C !important;
}
.stTextArea textarea {
    background: #FFFFFF !important;
    border: 1px solid rgba(0,0,0,0.14) !important;
    color: #2D3748 !important;
    border-radius: 3px !important;
    font-size: 0.78rem !important;
}
.stButton > button {
    background: #FFFFFF !important;
    border: 1px solid #2563EB !important;
    color: #2563EB !important;
    border-radius: 3px !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.8px !important;
    padding: 0.38rem 0.9rem !important;
}
.stButton > button:hover { background: rgba(37,99,235,0.07) !important; }
.stDownloadButton > button {
    background: #FFFFFF !important;
    border: 1px solid rgba(0,0,0,0.18) !important;
    color: rgba(26,32,44,0.70) !important;
    border-radius: 3px !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.5px !important;
}
.stRadio > div { gap: 0.2rem !important; }
.stRadio > div > label { padding: 0.35rem 0.6rem !important; background: #FFFFFF !important; border: 1px solid rgba(0,0,0,0.10) !important; border-radius: 3px !important; margin-bottom: 2px !important; font-size: 0.82rem !important; }
hr { border: none !important; border-top: 1px solid rgba(0,0,0,0.09) !important; margin: 12px 0 !important; }
.stAlert { border-radius: 3px !important; }
[data-testid="stExpander"] { border-radius: 3px !important; border-color: rgba(0,0,0,0.10) !important; }

/* ── Page header ── */
.page-header {
    border-bottom: 1px solid rgba(0,0,0,0.09);
    padding: 16px 0 14px;
    margin-bottom: 20px;
}
.page-title {
    font-size: 18px;
    font-weight: 700;
    color: #1A202C;
    letter-spacing: -0.3px;
}
.page-sub {
    font-size: 12px;
    color: rgba(26,32,44,0.50);
    margin-top: 3px;
}

/* ── Section label ── */
.slbl {
    font-size: 9px;
    font-weight: 700;
    color: rgba(26,32,44,0.40);
    letter-spacing: 1.8px;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(0,0,0,0.09);
    padding-bottom: 6px;
    margin: 14px 0 10px 0;
}

/* ── Panels / cards ── */
.panel {
    background: #FFFFFF;
    border: 1px solid rgba(0,0,0,0.09);
    padding: 14px 16px;
    margin-bottom: 8px;
}

/* ── KPI strip ── */
.kpi-strip { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.kpi-cell {
    flex: 1; min-width: 60px;
    background: #FFFFFF;
    border: 1px solid rgba(0,0,0,0.09);
    padding: 8px 10px;
    text-align: center;
}
.kpi-lbl { font-size: 8px; color: rgba(26,32,44,0.42); letter-spacing: 1.5px; text-transform: uppercase; display: block; }
.kpi-val { font-size: 15px; font-weight: 700; color: #1A202C; display: block; margin-top: 2px; }

/* ── Detail table ── */
.dt { width: 100%; border-collapse: collapse; margin-bottom: 8px; }
.dt td { padding: 5px 0; font-size: 12px; border-bottom: 1px solid rgba(0,0,0,0.07); }
.dt .dl { color: rgba(26,32,44,0.45); width: 46%; }
.dt .dv { color: #1A202C; font-weight: 600; }

/* ── Product ownership tags ── */
.pt { display: inline-block; padding: 2px 8px; font-size: 10px; font-weight: 600; margin: 2px; letter-spacing: 0.3px; }
.owned   { background: rgba(16,185,129,0.10); color: #059669; border: 1px solid rgba(16,185,129,0.30); }
.missing { background: rgba(239,68,68,0.07); color: #DC2626; border: 1px solid rgba(239,68,68,0.22); }

/* ── Score rows ── */
.score-row {
    display: flex; align-items: center; gap: 8px;
    padding: 5px 0; border-bottom: 1px solid rgba(0,0,0,0.07); font-size: 11px;
}
.score-prod { color: #1A202C; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.score-bar-wrap { width: 80px; background: rgba(0,0,0,0.10); height: 4px; flex-shrink: 0; }
.score-bar-fill { height: 4px; }
.score-val { font-size: 10px; color: rgba(26,32,44,0.55); width: 36px; text-align: right; flex-shrink: 0; }

/* ── Recommendation cards (M1, M2) ── */
.rec-card {
    background: #FFFFFF;
    border: 1px solid rgba(0,0,0,0.09);
    border-left: 3px solid rgba(0,0,0,0.14);
    padding: 14px 16px;
    margin-bottom: 8px;
}
.rec-card-top { border-left-color: #2563EB; }
.rec-card-high { border-left-color: #059669; }
.rec-card-mid  { border-left-color: #D97706; }
.rec-card-low  { border-left-color: rgba(220,38,38,0.55); }

.rec-rank  { font-size: 9px; color: rgba(26,32,44,0.40); font-weight: 700; letter-spacing: 1px; display: block; margin-bottom: 2px; }
.rec-name  { font-size: 14px; font-weight: 700; color: #1A202C; }
.rec-desc  { font-size: 11px; color: rgba(26,32,44,0.50); margin-top: 2px; }

/* Primary metric = relative prob (delta) */
.metric-primary { font-size: 28px; font-weight: 800; line-height: 1; }
.metric-secondary { font-size: 11px; color: rgba(26,32,44,0.45); margin-top: 3px; }

.bar-track { background: rgba(0,0,0,0.10); height: 4px; margin-top: 10px; }
.bar-fill  { height: 4px; }

/* ── Bundle rows ── */
.bundle-row {
    background: #F0EDE8;
    border: 1px solid rgba(0,0,0,0.08);
    padding: 10px 14px;
    margin-bottom: 6px;
}
.bundle-prod { font-size: 13px; font-weight: 700; color: #1A202C; }
.bundle-detail { font-size: 11px; color: rgba(26,32,44,0.50); margin-top: 2px; }
.badge { display: inline-block; font-size: 9px; font-weight: 700; border-radius: 2px; padding: 1px 6px; margin-left: 6px; letter-spacing: 0.5px; }
.badge-lift { background: rgba(37,99,235,0.08); color: #2563EB; border: 1px solid rgba(37,99,235,0.22); }
.badge-conf { background: rgba(217,119,6,0.08); color: #D97706; border: 1px solid rgba(217,119,6,0.22); }

/* ── Priority badge ── */
.priority-badge {
    display: inline-block; padding: 4px 12px;
    font-size: 10px; font-weight: 700; letter-spacing: 1px;
    border: 1px solid; text-align: center;
}

/* ── M3 benchmark cards ── */
.bcrd { background: #FFFFFF; border: 1px solid rgba(0,0,0,0.09); padding: 12px 14px; text-align: center; }

/* ── M4 pitch card ── */
.pitch-card {
    background: #F0EDE8;
    border: 1px solid rgba(0,0,0,0.09);
    border-left: 3px solid #2563EB;
    padding: 14px 16px; margin-bottom: 10px;
}
.prod-primary { font-size: 20px; font-weight: 800; color: #2563EB; margin-bottom: 2px; }
.prod-desc    { font-size: 11px; color: rgba(26,32,44,0.50); }
.prod-sec-tag { display: inline-block; padding: 2px 8px; background: rgba(37,99,235,0.07); color: rgba(26,32,44,0.70); border: 1px solid rgba(37,99,235,0.20); font-size: 10px; font-weight: 600; margin: 2px; }

/* ── Stat rows ── */
.stat-row { display: flex; justify-content: space-between; align-items: center; padding: 5px 0; border-bottom: 1px solid rgba(0,0,0,0.07); font-size: 11px; }
.stat-label { color: rgba(26,32,44,0.45); }
.stat-value { color: #1A202C; font-weight: 600; }

/* ── Investor KPI strip (M3a) ── */
.inv-kpi-strip { display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0; }
.inv-kpi-cell {
    flex: 1; min-width: 80px;
    background: rgba(37,99,235,0.06);
    border: 1px solid rgba(37,99,235,0.20);
    padding: 8px 10px; text-align: center;
}
.inv-kpi-lbl { font-size: 8px; color: rgba(26,32,44,0.45); letter-spacing: 1.5px; text-transform: uppercase; display: block; }
.inv-kpi-val { font-size: 15px; font-weight: 700; color: #2563EB; display: block; margin-top: 2px; }

/* Chip (product ownership) */
.chip { display: inline-block; padding: 4px 10px; margin: 2px; font-size: 11px; border: 1px solid; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

ALL_PRODUCTS = [
    "Conto Corrente", "Conto Deposito", "Titoli",
    "Veicoli", "Rischi Finanziari e Tutela", "Salute e Previdenza", "Assicurazioni",
]

PRODUCT_DESC = {
    "Conto Corrente":             "Zero-fee current account with debit card, SEPA and mobile banking.",
    "Conto Deposito":             "Fixed-term savings at 3.5% / flexible at 2.0%. FITD protected up to €100K.",
    "Titoli":                     "Direct access to government bonds, equities, mutual funds and ETFs.",
    "Veicoli":                    "Third-party+ with optional comprehensive cover, 24/7 roadside assistance.",
    "Rischi Finanziari e Tutela": "Credit protection, mortgage insurance, home cover and legal assistance.",
    "Salute e Previdenza":        "Health insurance, long-term care, pension plan (tax-deductible up to €5,164/yr).",
    "Assicurazioni":              "Full insurance product suite — modular and tailored coverage.",
    "Retention":                  "Client holds all products — focus on loyalty and service quality.",
}


def fmt_euro(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if abs(v) >= 1_000_000:
        return f"€{v/1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"€{v/1_000:.0f}K"
    return f"€{v:.0f}"


def score_color(s: float) -> str:
    if s >= 0.60:
        return "#059669"
    if s >= 0.35:
        return "#D97706"
    return "#DC2626"


def delta_color(d: float) -> str:
    """Color for a relative-probability delta value."""
    if d >= 10:
        return "#059669"
    if d >= 0:
        return "#2563EB"
    return "#DC2626"


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-header'>"
        f"<div class='page-title'>{title}</div>"
        f"<div class='page-sub'>{subtitle}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def section(label: str) -> None:
    st.markdown(f"<div class='slbl'>{label}</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        "<div style='padding: 16px 0 12px; border-bottom: 1px solid rgba(0,0,0,0.09); margin-bottom: 14px;'>"
        "<span style='font-size:15px;font-weight:800;color:#1A202C;letter-spacing:1px'>YourMoney Bank</span><br>"
        "<span style='font-size:9px;color:rgba(26,32,44,0.45);letter-spacing:1.5px;text-transform:uppercase'>Advisor Platform</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    nav = st.radio(
        "Navigation",
        [
            "New Client Assessment",
            "Portfolio Opportunities",
            "Securities Pipeline",
            "Commercial Proposals",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:9px;color:rgba(26,32,44,0.30);text-align:center;margin-top:8px'>"
        "YourMoney Bank · Recommendation Engine</p>",
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# M1 — NEW CLIENT ASSESSMENT
# ═════════════════════════════════════════════════════════════════════════════

def _m1_reddito_map() -> dict:
    return {"lt15": "<15K", "15_28": "15K-28K", "28_55": "28K-55K", "55_75": "55K-75K", "gt75": ">75K", "": None}


def _m1_field_map() -> dict:
    return {
        "eta": "Eta", "genere": "Genere",
        "areaNascita": "Area Nascita", "areaResidenza": "Area Residenza",
        "patLiquido": "Patrimonio Liquido", "patPartecipazioni": "Patrimonio Partecipazioni",
        "patImmobili": "Patrimonio Immobili", "numImmobili": "Num Immobili",
        "professione": "Professione", "statoCivile": "Stato Civile",
        "classeEventi": "Classe Eventi Negativi", "scoreRischio": "Score rischio",
        "redditoVal": "Reddito",
    }


@st.cache_resource(show_spinner=False)
def _m1_load_models():
    models_dir = ROOT / "models" / "m1"
    artifacts = {}
    for key in ("cc", "cd", "tit", "ass"):
        path = models_dir / f"{key}.joblib"
        if path.exists():
            artifacts[key] = joblib.load(path)
    return artifacts


def _m1_predict(artifacts: dict, payload: dict) -> dict:
    """Run M1 inference for a single client profile."""
    reddito_map = _m1_reddito_map()
    field_map   = _m1_field_map()

    raw = {}
    for jk, col in field_map.items():
        val = payload.get(jk)
        if jk == "redditoVal":
            val = reddito_map.get(str(val or ""), val)
        if val in ("", "null", None):
            val = None
        raw[col] = val

    results = {}
    for key, art in artifacts.items():
        df = pd.DataFrame([raw])
        for col in art["num_cols"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        cat_present = [c for c in art["cat_cols"] if c in df.columns]
        if art["no_mancante"]:
            df_enc = pd.get_dummies(df, columns=cat_present, dummy_na=False)
            df_enc = df_enc.drop(columns=[c for c in df_enc.columns if "Mancante" in str(c)])
        else:
            df[cat_present] = df[cat_present].fillna("Mancante")
            df_enc = pd.get_dummies(df, columns=cat_present)
        df_aln = df_enc.reindex(columns=art["feature_cols"], fill_value=0)
        prob = float(art["model"].predict_proba(df_aln)[0][1] * 100)
        results[key] = round(prob, 1)
    return results


# Global averages for M1 products (training set adoption rates, used for delta)
M1_GLOBAL_AVG = {"cc": 72.0, "cd": 22.0, "tit": 15.0, "ass": 36.0}

M1_PRODUCTS = {
    "cc":  {"name": "Conto Corrente", "desc": "Zero-fee current account, debit card, SEPA, mobile banking."},
    "cd":  {"name": "Conto Deposito", "desc": "Fixed savings at 3.5% / flexible at 2.0%. FITD €100K protected."},
    "tit": {"name": "Titoli",         "desc": "Direct market access: bonds, equities, mutual funds, ETFs."},
    "ass": {"name": "Assicurazioni",  "desc": "Full insurance suite — modular coverage for every need."},
}

PROFESSIONS = [
    "", "AGENTI ASSICURAZIONE", "AGENTI RAPPRESENTANTI DI COMMERCIO",
    "ALTRO LAV. IN PROPRIO", "AMBULANTI", "ARTIGIANO (BARBIERE, SARTO …)",
    "ARTISTI SPORTIVI PROFESSIONISTI", "AUTISTI", "AUTOTRASPORTATORE (PROPRIETARIO DITTA TRASPORTI)",
    "AVVOCATI NOTAI MEDICI INGEGNERI ARCHITETTI", "CASALINGHE", "COLDIRETTI E SIMILI",
    "COLLABORATRICE DOMESTICA", "COMMERCIALISTI", "COMMERCIANTE PUBBLICO ESERCENTE",
    "CONSULENTI AZIENDALI", "DIRIGENTI FUNZIONARI SUPERIORI",
    "DISOCCUP. STUDENTI MILIT. DI LEVA LAVORISALTUARI", "DOCENTI UNIVERSITARI MAGISTRATI",
    "GEOMETRI RAGIONIERI PERITI CONSULENTI FINANZIARI", "IMPIEGATO/A", "IMPRENDITORI",
    "INSEGNANTI DI RUOLO", "INSEGNANTI NO RUOLO", "LAVORAT. A DOMICILIO",
    "MEDICI OSPEDALIERI", "MILITARI NON GRADUATI", "MILITARI SOTTUFFICIALI", "MILITARI UFFICIALI",
    "OPERAI COMUNI GUARDIE BIDELLI PORTIRI CAMIONISTI",
    "OPERAI SPECIALIZZATI PARAMEDICI CUOCO COMMESSA", "PENSIONATI", "POLITICI", "QUADRI",
    "REDDITIERI", "RELIGIOSI", "SOCIO SOCIETA'",
    "TEMPO DETERMINATO FORMAZIONE LAVORO APPRENDISTI", "VIGILI DEL FUOCO VIGILI URBANI",
]

CIVIL_STATUS = [
    "", "Coniugato comunione beni", "Coniugato separazione beni", "Coniugato_a",
    "Non coniugato_a", "Divorziato_a", "Separato_a", "Vedovo_a",
    "Cessata", "defunto/a", "irreperibile",
]

M1_PRESETS = {
    "342974": {"eta": 56, "genere": "M", "areaNascita": "Sud",    "areaResidenza": "Centro", "patLiquido": 33970,   "patPart": 0,       "patImmobili": 150190,  "numImmobili": 2,  "professione": "MILITARI SOTTUFFICIALI",                "statoCivile": "",                       "classeEventi": 0, "scoreRischio": -3300607888, "reddito": "28_55"},
    "263993": {"eta": 65, "genere": "F", "areaNascita": "Centro", "areaResidenza": "Centro", "patLiquido": 56970,   "patPart": 0,       "patImmobili": 196230,  "numImmobili": 8,  "professione": "CASALINGHE",                             "statoCivile": "",                       "classeEventi": 0, "scoreRischio": -3620887396, "reddito": "lt15"},
    "112266": {"eta": 83, "genere": "F", "areaNascita": "Nord",   "areaResidenza": "Nord",   "patLiquido": 252080,  "patPart": 0,       "patImmobili": 450750,  "numImmobili": 10, "professione": "PENSIONATI",                             "statoCivile": "",                       "classeEventi": 0, "scoreRischio": -3929089457, "reddito": "lt15"},
    "36920":  {"eta": 60, "genere": "M", "areaNascita": "Nord",   "areaResidenza": "Nord",   "patLiquido": 844070,  "patPart": 0,       "patImmobili": 1327540, "numImmobili": 7,  "professione": "ARTIGIANO (BARBIERE, SARTO …)",          "statoCivile": "",                       "classeEventi": 0, "scoreRischio": -3228566448, "reddito": "15_28"},
    "144881": {"eta": 52, "genere": "F", "areaNascita": "Centro", "areaResidenza": "Centro", "patLiquido": 20240,   "patPart": 0,       "patImmobili": 106720,  "numImmobili": 2,  "professione": "IMPIEGATO/A",                            "statoCivile": "Coniugato comunione beni", "classeEventi": 0, "scoreRischio": -3318107399, "reddito": ""},
    "241974": {"eta": 66, "genere": "M", "areaNascita": "Nord",   "areaResidenza": "Nord",   "patLiquido": 43990,   "patPart": 0,       "patImmobili": 174260,  "numImmobili": 2,  "professione": "PENSIONATI",                             "statoCivile": "",                       "classeEventi": 0, "scoreRischio": -3500478365, "reddito": "28_55"},
    "522556": {"eta": 89, "genere": "F", "areaNascita": "Centro", "areaResidenza": "Centro", "patLiquido": 4148110, "patPart": 2552050, "patImmobili": 3722420, "numImmobili": 62, "professione": "IMPRENDITORI",                           "statoCivile": "",                       "classeEventi": 0, "scoreRischio": -3549025591, "reddito": "gt75"},
}


def render_new_client() -> None:
    page_header("New Client Assessment", "Demographic-based product scoring for clients without behavioural history.")

    artifacts = _m1_load_models()
    if not artifacts:
        st.error("M1 models not found. Run `python src/m1/train.py` first.")
        return

    col_form, col_out = st.columns([1, 1.5], gap="large")

    with col_form:
        # Preset selector
        section("Load example profile")
        preset_options = {"— enter manually —": None} | {k: k for k in M1_PRESETS}
        preset_key = st.selectbox("Preset", list(preset_options.keys()), label_visibility="collapsed")
        preset = M1_PRESETS.get(preset_key or "")

        def pv(field, default):
            return preset.get(field, default) if preset else default

        section("Demographics")
        c1, c2 = st.columns(2)
        with c1:
            eta = st.number_input("Age", min_value=18, max_value=110, value=int(pv("eta", 40)), label_visibility="visible")
            genere = st.selectbox("Gender", ["M", "F"], index=0 if pv("genere", "M") == "M" else 1)
        with c2:
            area_nasc = st.selectbox("Birth area", ["", "Nord", "Centro", "Sud"], index=["", "Nord", "Centro", "Sud"].index(pv("areaNascita", "")) if pv("areaNascita", "") in ["", "Nord", "Centro", "Sud"] else 0)
            area_res  = st.selectbox("Residence area", ["", "Nord", "Centro", "Sud"], index=["", "Nord", "Centro", "Sud"].index(pv("areaResidenza", "")) if pv("areaResidenza", "") in ["", "Nord", "Centro", "Sud"] else 0)

        prof_idx = PROFESSIONS.index(pv("professione", "")) if pv("professione", "") in PROFESSIONS else 0
        professione = st.selectbox("Profession", PROFESSIONS, index=prof_idx)

        civil_idx = CIVIL_STATUS.index(pv("statoCivile", "")) if pv("statoCivile", "") in CIVIL_STATUS else 0
        stato_civ = st.selectbox("Marital status", CIVIL_STATUS, index=civil_idx)

        reddito_opts = {"": "Select income range", "lt15": "< €15K", "15_28": "€15K – €28K", "28_55": "€28K – €55K", "55_75": "€55K – €75K", "gt75": "> €75K"}
        reddito_key  = pv("reddito", "")
        reddito_val  = st.selectbox("Income range", list(reddito_opts.keys()), format_func=lambda x: reddito_opts[x], index=list(reddito_opts.keys()).index(reddito_key) if reddito_key in reddito_opts else 0)

        section("Wealth")
        c3, c4 = st.columns(2)
        with c3:
            pat_liq  = st.number_input("Liquid assets (€)", min_value=0, value=int(pv("patLiquido", 0)))
            pat_part = st.number_input("Equity holdings (€)", min_value=0, value=int(pv("patPart", 0)))
        with c4:
            pat_imm  = st.number_input("Real estate (€)", min_value=0, value=int(pv("patImmobili", 0)))
            num_imm  = st.number_input("Number of properties", min_value=0, max_value=99, value=int(pv("numImmobili", 0)))

        section("Risk profile")
        c5, c6 = st.columns(2)
        with c5:
            classe_ev = st.selectbox("Negative events class", [0,1,2,3,4,5,6], index=int(pv("classeEventi", 0)))
        with c6:
            score_r = st.number_input("Risk score", value=float(pv("scoreRischio", 0.0)), format="%.0f")

        run = st.button("Run Assessment", use_container_width=True)

    with col_out:
        section("Product recommendations")
        if run:
            payload = {
                "eta": eta, "genere": genere,
                "areaNascita": area_nasc, "areaResidenza": area_res,
                "patLiquido": pat_liq, "patPartecipazioni": pat_part,
                "patImmobili": pat_imm, "numImmobili": num_imm,
                "professione": professione, "statoCivile": stato_civ,
                "classeEventi": classe_ev, "scoreRischio": score_r,
                "redditoVal": reddito_val,
            }
            with st.spinner("Running models..."):
                scores = _m1_predict(artifacts, payload)

            # Sort by probability
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

            # Summary strip
            pat_tot = pat_liq + pat_part + pat_imm
            reddito_lbl = {"lt15": "<€15K", "15_28": "€15K–€28K", "28_55": "€28K–€55K", "55_75": "€55K–€75K", "gt75": ">€75K"}.get(reddito_val, "—")
            st.markdown(f"""
            <div class="kpi-strip">
              <div class="kpi-cell"><span class="kpi-lbl">Age</span><span class="kpi-val">{eta} yrs</span></div>
              <div class="kpi-cell"><span class="kpi-lbl">Income</span><span class="kpi-val">{reddito_lbl}</span></div>
              <div class="kpi-cell"><span class="kpi-lbl">Total wealth</span><span class="kpi-val">{fmt_euro(pat_tot)}</span></div>
            </div>""", unsafe_allow_html=True)

            section("Ranked recommendations")
            st.markdown(
                "<p style='font-size:11px;color:rgba(26,32,44,0.45);margin:-4px 0 10px'>"
                "Primary metric: delta vs. global adoption average. Absolute probability shown in secondary.</p>",
                unsafe_allow_html=True,
            )

            for i, (key, prob) in enumerate(ranked, 1):
                prod   = M1_PRODUCTS[key]
                avg    = M1_GLOBAL_AVG[key]
                delta  = prob - avg
                dcol   = delta_color(delta)
                sign   = "+" if delta >= 0 else ""
                tier   = "top" if i == 1 else "high" if prob >= 60 else "mid" if prob >= 35 else "low"
                bar_w  = min(int(prob), 100)
                bar_col= score_color(prob / 100)

                st.markdown(f"""
                <div class="rec-card rec-card-{tier}">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start">
                    <div>
                      <span class="rec-rank">RANK #{i}</span>
                      <span class="rec-name">{prod['name']}</span>
                      <div class="rec-desc">{prod['desc']}</div>
                    </div>
                    <div style="text-align:right;padding-left:12px;flex-shrink:0">
                      <div class="metric-primary" style="color:{dcol}">{sign}{delta:.1f}%</div>
                      <div class="metric-secondary">{prob:.1f}% adoption prob.</div>
                    </div>
                  </div>
                  <div class="bar-track"><div class="bar-fill" style="width:{bar_w}%;background:{bar_col}"></div></div>
                  <div style="font-size:10px;color:rgba(26,32,44,0.40);margin-top:6px">
                    Global avg: {avg:.0f}% &nbsp;·&nbsp;
                    <span style="color:{dcol};font-weight:700">{sign}{delta:.1f}% vs average</span>
                  </div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div style='color:rgba(26,32,44,0.35);font-size:13px;padding:30px 0;text-align:center'>"
                "Fill in the client profile and click <b>Run Assessment</b>.</div>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# M2 — PORTFOLIO OPPORTUNITIES (CROSS-SELL)
# ═════════════════════════════════════════════════════════════════════════════

CAT_COLS_M2 = ["Genere", "Area Nascita", "Area Residenza", "Professione", "Stato Civile", "Reddito", "Patrimonio", "score_rischio_bin", "eta_fascia"]


@st.cache_resource(show_spinner=False)
def _m2_load():
    m2_dir = ROOT / "models" / "m2"
    errors = []

    demo_path = m2_dir / "demo_index.parquet"
    if not demo_path.exists():
        errors.append(f"Demo index not found: {demo_path}\nRun: python src/m2/train.py")
        return None, {}, [], [], errors

    df = pd.read_parquet(demo_path)
    id_index = df.set_index("Id Cliente")

    models = {}
    for prod in ALL_PRODUCTS:
        safe = prod.replace(" ", "_").replace("/", "_")
        path = m2_dir / f"{safe}.joblib"
        if path.exists():
            models[prod] = joblib.load(str(path))
        else:
            errors.append(f"Missing model: {path}")

    rules = []
    rp = m2_dir / "association_rules.json"
    if rp.exists():
        rules = json.loads(rp.read_text())
    else:
        errors.append(f"Association rules not found: {rp}")

    dummy_cols = []
    dc_path = m2_dir / "dummy_cols.joblib"
    if dc_path.exists():
        dummy_cols = joblib.load(str(dc_path))

    return id_index, models, rules, dummy_cols, errors


def _m2_predict(row, models, owned):
    owned_set = set(owned)
    base = row.to_dict()
    for col in CAT_COLS_M2:
        val = str(base.pop(col, None) or "N/D")
        base[f"{col}_{val}"] = 1

    recs = []
    for prod, art in models.items():
        if prod in owned_set:
            continue
        record = dict(base)
        for p in ALL_PRODUCTS:
            record[p] = 1 if p in owned_set else 0
        X = (pd.DataFrame([record]).reindex(columns=art["feature_cols"], fill_value=0)
             .apply(pd.to_numeric, errors="coerce").fillna(0))
        prob = float(art["model"].predict_proba(X)[0, 1] * 100)
        recs.append({"prodotto": prod, "prob": round(prob, 1), "adozione_media": round(art["adoption_rate"] * 100, 1)})

    recs.sort(key=lambda x: x["prob"], reverse=True)
    return recs


def _m2_bundles(owned_set, not_owned, rules, top_k=3):
    seen, out = set(), []
    for rule in rules:
        ante = set(rule["antecedent"])
        cons = rule["consequent"]
        if not ante.issubset(owned_set) or cons not in not_owned or cons in seen:
            continue
        seen.add(cons)
        out.append({"consequent": cons, "antecedent": rule["antecedent"], "confidence": rule["confidence"], "lift": rule["lift"]})
        if len(out) >= top_k:
            break
    return out


def render_cross_sell() -> None:
    page_header("Portfolio Opportunities", "Cross-sell recommendations for existing clients based on profile and current holdings.")

    id_index, models, rules, dummy_cols, errors = _m2_load()
    if errors:
        for e in errors:
            st.error(e)
        return

    col_sel, col_prof, col_rec = st.columns([0.9, 1.1, 1.4], gap="large")

    with col_sel:
        section("Select client")
        all_ids = id_index.index.tolist()
        selected_id = st.selectbox("Client ID", all_ids, label_visibility="collapsed")

        section("Dataset stats")
        st.markdown(f"""
        <div class='stat-row'><span class='stat-label'>Total clients</span><span class='stat-value'>{len(id_index):,}</span></div>
        <div class='stat-row'><span class='stat-label'>Active models</span><span class='stat-value'>{len(models)}</span></div>
        <div class='stat-row'><span class='stat-label'>Association rules</span><span class='stat-value'>{len(rules):,}</span></div>
        """, unsafe_allow_html=True)

    row = id_index.loc[selected_id]

    with col_prof:
        eta       = int(row.get("Eta", 0))
        genere    = str(row.get("Genere", "—"))
        area_res  = str(row.get("Area Residenza", "—"))
        prof      = str(row.get("Professione", "—"))
        reddito   = str(row.get("Reddito", "—"))
        stato     = str(row.get("Stato Civile", "—"))
        mesi      = int(row.get("Mesi Rapporto", 0) or 0)
        pat_liq   = float(row.get("Patrimonio Liquido", 0) or 0)
        raccolta  = float(row.get("Raccolta Totale", 0) or 0)
        saldo     = float(row.get("Saldo CC", 0) or 0)
        spese     = float(row.get("Spese Medie Mensili", 0) or 0)

        section("Client profile")
        st.markdown(f"""
        <div class="panel">
          <div style="font-size:16px;font-weight:800;color:#1A202C">{selected_id}</div>
          <div style="font-size:11px;color:rgba(26,32,44,0.50);margin-top:2px">{genere} · {area_res}</div>
        </div>
        <div class="kpi-strip">
          <div class="kpi-cell"><span class="kpi-lbl">Age</span><span class="kpi-val">{eta}</span></div>
          <div class="kpi-cell"><span class="kpi-lbl">Liquid</span><span class="kpi-val">{fmt_euro(pat_liq)}</span></div>
          <div class="kpi-cell"><span class="kpi-lbl">AUM</span><span class="kpi-val">{fmt_euro(raccolta)}</span></div>
          <div class="kpi-cell"><span class="kpi-lbl">Current acct</span><span class="kpi-val">{fmt_euro(saldo)}</span></div>
        </div>""", unsafe_allow_html=True)

        section("Details")
        st.markdown(f"""
        <table class="dt">
          <tr><td class="dl">Profession</td><td class="dv">{prof}</td></tr>
          <tr><td class="dl">Income</td><td class="dv">{reddito}</td></tr>
          <tr><td class="dl">Marital status</td><td class="dv">{stato}</td></tr>
          <tr><td class="dl">Relationship</td><td class="dv">{round(mesi/12, 0):.0f} years</td></tr>
          <tr><td class="dl">Monthly spend</td><td class="dv">{fmt_euro(spese)}/mo</td></tr>
        </table>""", unsafe_allow_html=True)

        section("Current portfolio")
        owned   = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 1]
        missing = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 0]
        owned_html   = "".join(f"<span class='pt owned'>{p}</span>" for p in owned)
        missing_html = "".join(f"<span class='pt missing'>{p}</span>" for p in missing)
        st.markdown(
            f"<div style='margin-bottom:4px'><small style='font-size:9px;color:rgba(26,32,44,0.35);letter-spacing:1px'>ACTIVE &nbsp;</small>{owned_html or '<i style=color:rgba(26,32,44,0.25);font-size:11px>none</i>'}</div>"
            f"<div><small style='font-size:9px;color:rgba(26,32,44,0.35);letter-spacing:1px'>MISSING &nbsp;</small>{missing_html or '<i style=color:rgba(26,32,44,0.25);font-size:11px>all active</i>'}</div>",
            unsafe_allow_html=True,
        )

    with col_rec:
        section("Next-best product ranking")
        st.markdown(
            "<p style='font-size:11px;color:rgba(26,32,44,0.45);margin:-4px 0 10px'>"
            "Primary: uplift vs. global average. Absolute probability shown below.</p>",
            unsafe_allow_html=True,
        )

        owned_set   = set(owned)
        missing_set = set(missing)

        if not missing_set:
            st.success("Client holds all available products.")
        elif not models:
            st.error("Models not loaded. Run: python src/m2/train.py")
        else:
            recs = _m2_predict(row, models, list(owned_set))
            for i, rec in enumerate(recs, 1):
                prod  = rec["prodotto"]
                prob  = rec["prob"]
                avg   = rec["adozione_media"]
                delta = prob - avg
                sign  = "+" if delta >= 0 else ""
                dcol  = delta_color(delta)
                bar_w = min(int(prob), 100)
                tier  = "high" if prob >= 60 else "mid" if prob >= 35 else "low"

                st.markdown(f"""
                <div class="rec-card rec-card-{tier}">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start">
                    <div>
                      <span class="rec-rank">#{i}</span>
                      <span class="rec-name">{prod}</span>
                      <div class="rec-desc">{PRODUCT_DESC.get(prod, '')}</div>
                    </div>
                    <div style="text-align:right;padding-left:12px;flex-shrink:0">
                      <div class="metric-primary" style="color:{dcol}">{sign}{delta:.1f}%</div>
                      <div class="metric-secondary">{prob:.1f}% adoption prob.</div>
                    </div>
                  </div>
                  <div class="bar-track"><div class="bar-fill" style="width:{bar_w}%;background:{dcol}"></div></div>
                  <div style="font-size:10px;color:rgba(26,32,44,0.38);margin-top:6px">
                    Portfolio avg: {avg:.1f}% &nbsp;·&nbsp;
                    <span style="color:{dcol};font-weight:700">{sign}{delta:.1f}% uplift</span>
                  </div>
                </div>""", unsafe_allow_html=True)

            section("Frequently co-adopted (association rules)")
            bundles = _m2_bundles(owned_set, missing_set, rules)
            if not bundles:
                st.markdown("<small style='color:rgba(26,32,44,0.32)'>No relevant bundles for this portfolio.</small>", unsafe_allow_html=True)
            else:
                for b in bundles:
                    ante_str = " + ".join(b["antecedent"])
                    st.markdown(f"""
                    <div class="bundle-row">
                      <div class="bundle-prod">{b['consequent']}
                        <span class="badge badge-lift">lift {b['lift']:.1f}×</span>
                        <span class="badge badge-conf">{b['confidence']:.0%} of similar clients</span>
                      </div>
                      <div class="bundle-detail">Clients with <b style="color:#8BAEC8">{ante_str}</b> frequently adopt this product.</div>
                    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# M3 — SECURITIES PIPELINE (INVESTMENT PROPENSITY)
# ═════════════════════════════════════════════════════════════════════════════

try:
    from m3.pipeline import assign_segment, SEG_CONFIG as _SEG_CONFIG
    _M3_IMPORTS_OK = True
except Exception:
    _M3_IMPORTS_OK = False

PRIORITY_CFG = {
    "VIP":            {"label": "VIP",              "color": "#D4A843", "order": 0},
    "Alta":           {"label": "High Priority",    "color": "#EF4444", "order": 1},
    "Media":          {"label": "Medium Priority",  "color": "#F59E0B", "order": 2},
    "Bassa":          {"label": "Low Priority",     "color": "rgba(26,32,44,0.38)", "order": 3},
    "In portafoglio": {"label": "In Portfolio",     "color": "#10B981", "order": 4},
}

PRODOTTI_LABEL = {
    "Conto Corrente": "Current Acct", "Conto Deposito": "Savings Acct",
    "Titoli": "Securities", "Veicoli": "Vehicle Ins.",
    "Rischi Finanziari e Tutela": "Financial Risk", "Salute e Previdenza": "Health & Pension",
    "Assicurazioni": "Insurance",
}

KEY_DIMS = ["Eta", "Professione", "Patrimonio Liquido", "Raccolta Totale", "Stato Civile", "Genere"]


@st.cache_data(show_spinner=False)
def _m3_load():
    clients = pd.read_parquet(PROCESSED_M2 / "df_m2.parquet")
    scores  = pd.read_parquet(PROCESSED_M3 / "m3_scores.parquet")
    profile = pd.read_parquet(PROCESSED_M3 / "profile_table.parquet")

    # Load investor KPIs (M3a) — may not exist if not generated
    inv_kpi = pd.DataFrame()
    inv_path = PROCESSED_M3 / "titoli_aggregato_m3.parquet"
    if inv_path.exists():
        inv_kpi = pd.read_parquet(inv_path)[["Id Cliente", "cv_totale", "comm_totale", "kpi_high_value"]].copy()

    return clients, scores, profile, inv_kpi


def _m3_assign_priority(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_rank"] = 0.0
    ni = df["flag_investitore"] == 0
    if ni.any():
        df.loc[ni, "_rank"] = df.loc[ni, "score_propensione"].rank(pct=True)

    def _p(r):
        if r["flag_vip"]:           return "VIP"
        if not r["flag_investitore"]:
            rk = r["_rank"]
            if rk >= 0.80:          return "Alta"
            if rk >= 0.40:          return "Media"
            return "Bassa"
        return "In portafoglio"

    df["_priority"] = df.apply(_p, axis=1)
    df["_order"]    = df["_priority"].map(lambda p: PRIORITY_CFG.get(p, {"order": 9})["order"])
    return df


def _m3_social_proof(client, profile):
    if not _M3_IMPORTS_OK:
        return []
    results = []
    for col in KEY_DIMS:
        if col not in client.index or col not in _SEG_CONFIG:
            continue
        try:
            seg = assign_segment(pd.Series([client[col]]), _SEG_CONFIG[col]).iloc[0]
        except Exception:
            continue
        if str(seg) in ("N/D", "nan", "None"):
            continue
        sub = profile[(profile["source_col"] == col) & (profile["segment_value"].astype(str) == str(seg))]
        if sub.empty:
            continue
        r = sub.iloc[0]
        results.append({"dim": col, "seg": seg, "pen": float(r["penetration_rate"]), "n_tot": int(r["n_totale"]), "n_inv": int(r["n_investitori"])})
    return sorted(results, key=lambda x: x["pen"], reverse=True)


def render_securities_pipeline() -> None:
    page_header("Securities Pipeline", "Investment propensity scoring across the full client base. M3a high-value analysis for active investors.")

    try:
        clients, scores, profile, inv_kpi = _m3_load()
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}\n\nRun: `python src/m3/pipeline.py --step all`")
        return

    df = clients.merge(scores, on="Id Cliente", how="left")
    df["score_propensione"] = df["score_propensione"].fillna(0)
    df["flag_investitore"]  = df["flag_investitore"].fillna(0).astype(int)
    df["flag_vip"]          = df["flag_vip"].fillna(0).astype(int)
    df = _m3_assign_priority(df)

    # Merge investor KPI if available
    if not inv_kpi.empty:
        df = df.merge(inv_kpi, on="Id Cliente", how="left")

    counts = df["_priority"].value_counts()

    # ── Sidebar filters ────────────────────────────────────────────────────
    # (rendered here because we're inside the main nav, not a sidebar-only app)
    with st.sidebar:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<p style='font-size:9px;letter-spacing:1.4px;text-transform:uppercase;color:rgba(26,32,44,0.40);margin-bottom:8px'>Securities Filters</p>", unsafe_allow_html=True)

        for pkey in ["VIP", "Alta", "Media", "Bassa", "In portafoglio"]:
            if pkey in counts:
                cfg = PRIORITY_CFG[pkey]
                st.markdown(f"<p style='font-size:10px;color:rgba(26,32,44,0.45);margin:1px 0'><span style='color:{cfg['color']};font-weight:700'>{counts[pkey]:,}</span> {cfg['label']}</p>", unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        vista = st.radio("View", ["All", "Non-investors", "Active investors", "VIP only"], index=0, key="m3_vista")
        prio_opts = ["High Priority", "Medium Priority", "Low Priority", "In Portfolio", "VIP"]
        prio_sel  = st.multiselect("Filter by priority", prio_opts, default=[], placeholder="All", key="m3_prio")
        prio_map  = {"High Priority": "Alta", "Medium Priority": "Media", "Low Priority": "Bassa", "In Portfolio": "In portafoglio", "VIP": "VIP"}

    filtered = df.copy()
    if vista == "Non-investors":
        filtered = filtered[filtered["flag_investitore"] == 0]
    elif vista == "Active investors":
        filtered = filtered[filtered["flag_investitore"] == 1]
    elif vista == "VIP only":
        filtered = filtered[filtered["flag_vip"] == 1]
    if prio_sel:
        keys = [prio_map[p] for p in prio_sel]
        filtered = filtered[filtered["_priority"].isin(keys)]

    filtered = filtered.sort_values(["_order", "score_propensione"], ascending=[True, False])
    n_total  = len(filtered)
    MAX_LIST = 500
    show_all = filtered.head(MAX_LIST)

    if filtered.empty:
        st.warning("No clients match the selected filters.")
        return

    col_list, col_detail = st.columns([0.8, 2], gap="large")

    with col_list:
        section("Client list")
        ICONS = {"VIP": "★", "Alta": "●", "Media": "◆", "Bassa": "○", "In portafoglio": "◎"}
        label_map = {
            int(r["Id Cliente"]): f"{ICONS.get(r['_priority'],'○')} #{int(r['Id Cliente'])}  —  {PRIORITY_CFG.get(r['_priority'],{}).get('label', r['_priority'])}"
            for _, r in show_all.iterrows()
        }
        if n_total > MAX_LIST:
            st.caption(f"Showing first {MAX_LIST} of {n_total:,} clients — refine filters to narrow down.")
        else:
            st.caption(f"{n_total:,} client{'s' if n_total != 1 else ''}")

        selected_id = st.selectbox("Client", show_all["Id Cliente"].tolist(), format_func=lambda c: label_map.get(int(c), f"#{c}"), label_visibility="collapsed")

    # ── Client detail ───────────────────────────────────────────────────────
    row      = df[df["Id Cliente"] == selected_id].iloc[0]
    flag_inv = int(row["flag_investitore"])
    flag_vip = int(row["flag_vip"])
    priority = str(row["_priority"])
    proof    = _m3_social_proof(row, profile)
    cfg      = PRIORITY_CFG.get(priority, {"color": "#2563EB", "label": priority})

    with col_detail:
        # Header
        h1, h2 = st.columns([3, 1])
        with h1:
            status = "Active investor" if flag_inv else "Non-investor"
            vip_tag = " · VIP" if flag_vip else ""
            st.markdown(
                f"<div style='border-bottom:1px solid rgba(0,0,0,0.08);padding-bottom:14px;margin-bottom:16px'>"
                f"<span style='font-size:20px;font-weight:800'>Client #{selected_id}</span><br>"
                f"<span style='font-size:12px;color:rgba(26,32,44,0.50)'>{status}{vip_tag}</span></div>",
                unsafe_allow_html=True,
            )
        with h2:
            c = cfg["color"]
            st.markdown(
                f"<div style='background:{c}14;border:1px solid {c};padding:8px 12px;text-align:center;margin-top:8px'>"
                f"<span style='color:{c};font-weight:700;font-size:11px;letter-spacing:1px'>{cfg['label'].upper()}</span></div>",
                unsafe_allow_html=True,
            )

        cl, cr = st.columns(2, gap="large")

        with cl:
            # Demographic profile
            section("Client profile")
            eta   = float(row.get("Eta", 0) or 0)
            area  = str(row.get("Area Residenza", "—"))
            gen   = str(row.get("Genere", "—"))
            prof  = str(row.get("Professione", "—"))
            mesi  = float(row.get("Mesi Rapporto", 0) or 0)
            sc    = str(row.get("Stato Civile", "—"))
            pliq  = float(row.get("Patrimonio Liquido", 0) or 0)
            racc  = float(row.get("Raccolta Totale", 0) or 0)
            sal   = float(row.get("Saldo CC", 0) or 0)
            stip  = float(row.get("Stipendio Medio Mensile", 0) or 0)

            st.markdown(f"""
            <table class="dt">
              <tr><td class="dl">Age</td><td class="dv">{int(eta)} yrs</td></tr>
              <tr><td class="dl">Gender</td><td class="dv">{gen}</td></tr>
              <tr><td class="dl">Area</td><td class="dv">{area}</td></tr>
              <tr><td class="dl">Profession</td><td class="dv">{prof}</td></tr>
              <tr><td class="dl">Marital status</td><td class="dv">{sc}</td></tr>
              <tr><td class="dl">Relationship</td><td class="dv">{round(mesi/12):.0f} yrs</td></tr>
            </table>""", unsafe_allow_html=True)

            section("Financials")
            st.markdown(f"""
            <table class="dt">
              <tr><td class="dl">Liquid assets</td><td class="dv">{fmt_euro(pliq)}</td></tr>
              <tr><td class="dl">Total AUM</td><td class="dv">{fmt_euro(racc)}</td></tr>
              <tr><td class="dl">Current account</td><td class="dv">{fmt_euro(sal)}</td></tr>
              <tr><td class="dl">Monthly income est.</td><td class="dv">{fmt_euro(stip)}/mo</td></tr>
            </table>""", unsafe_allow_html=True)

            section("Active products")
            chips = []
            for prod, label in PRODOTTI_LABEL.items():
                if prod not in row.index:
                    continue
                has  = int(row.get(prod, 0)) == 1
                col  = "#059669" if has else "rgba(26,32,44,0.22)"
                bg   = "rgba(16,185,129,0.09)" if has else "rgba(0,0,0,0.03)"
                sym  = "✓" if has else "–"
                chips.append(f"<span class='chip' style='color:{col};border-color:{col};background:{bg}'>{sym} {label}</span>")
            st.markdown("".join(chips), unsafe_allow_html=True)

        with cr:
            # M3a KPIs — only for active investors
            if flag_inv:
                section("Investor profile (M3a)")
                prob_hv = float(row.get("prob_high_value", 0) or 0)
                cv_tot  = float(row.get("cv_totale", 0) or 0)
                comm_t  = float(row.get("comm_totale", 0) or 0)
                kpi_hv  = int(row.get("kpi_high_value", 0) or 0)

                hv_label = "High-value investor" if kpi_hv else "Standard investor"
                hv_col   = "#2563EB" if kpi_hv else "rgba(26,32,44,0.45)"

                st.markdown(f"""
                <div class="inv-kpi-strip">
                  <div class="inv-kpi-cell">
                    <span class="inv-kpi-lbl">M3a Score</span>
                    <span class="inv-kpi-val">{prob_hv:.0%}</span>
                  </div>
                  <div class="inv-kpi-cell">
                    <span class="inv-kpi-lbl">Portfolio value</span>
                    <span class="inv-kpi-val">{fmt_euro(cv_tot)}</span>
                  </div>
                  <div class="inv-kpi-cell">
                    <span class="inv-kpi-lbl">Total commissions</span>
                    <span class="inv-kpi-val">{fmt_euro(comm_t)}</span>
                  </div>
                </div>
                <div style="font-size:11px;color:{hv_col};margin-bottom:10px">
                  {hv_label} — M3a high-value probability: <b>{prob_hv:.1%}</b>
                </div>""", unsafe_allow_html=True)

            # Propensity score
            m3_score = float(row.get("score_propensione", 0) or 0)
            section("Investment propensity (M3b)")

            # Global average propensity for context
            glob_avg_prop = M3B_GLOBAL_AVG_PROPENSITY
            delta_prop    = m3_score - glob_avg_prop
            sign_p = "+" if delta_prop >= 0 else ""
            dcol_p = delta_color(delta_prop * 100)

            st.markdown(
                f"<div style='display:flex;align-items:baseline;gap:12px;padding:8px 0 4px'>"
                f"<span style='font-size:32px;font-weight:800;color:{dcol_p}'>{sign_p}{delta_prop*100:.1f}%</span>"
                f"<span style='font-size:13px;color:rgba(26,32,44,0.50)'>vs. global avg ({glob_avg_prop:.0%})</span>"
                f"</div>"
                f"<div style='font-size:12px;color:rgba(26,32,44,0.45);margin-bottom:10px'>Absolute score: {m3_score:.1%}</div>",
                unsafe_allow_html=True,
            )

            bar_w = min(int(m3_score * 100), 100)
            st.markdown(
                f"<div class='bar-track' style='margin-bottom:14px'>"
                f"<div class='bar-fill' style='width:{bar_w}%;background:{dcol_p}'></div></div>",
                unsafe_allow_html=True,
            )

            # Segment benchmarks
            if proof:
                section("Segment benchmark")
                st.markdown(
                    "<p style='font-size:11px;color:rgba(26,32,44,0.40);margin:-4px 0 10px'>"
                    "Securities adoption rate among clients with similar profiles.</p>",
                    unsafe_allow_html=True,
                )
                bcols = st.columns(min(len(proof), 3))
                for bc, d in zip(bcols, proof[:3]):
                    bc.markdown(
                        f"<div class='bcrd'>"
                        f"<div style='font-size:9px;color:rgba(26,32,44,0.40);text-transform:uppercase;letter-spacing:.8px;margin-bottom:6px'>{d['dim']}</div>"
                        f"<div style='font-size:24px;font-weight:800;color:#2563EB'>{d['pen']:.0%}</div>"
                        f"<div style='font-size:10px;color:rgba(26,32,44,0.40);margin-top:4px'>{d['n_inv']:,} / {d['n_tot']:,} clients</div>"
                        f"<div style='font-size:9px;color:rgba(26,32,44,0.30);margin-top:2px'>{d['seg']}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            # RM recommendation
            section("Recommended action")
            if priority == "VIP":
                action = "Contact Senior RM for a bespoke wealth management proposal. Priority: within 24h."
                channel = "Branch meeting or dedicated visit"
            elif flag_inv:
                action = "Cross-sell: propose Savings Account (3.5% fixed 12m) or Health & Pension plan (tax-deductible up to €5,164/yr)."
                channel = "Courtesy call"
            elif priority == "Alta":
                action = "Propose opening a Securities account in the next client interaction."
                channel = "Direct phone call — within 2 weeks"
            elif priority == "Media":
                action = "Include in the next contact cycle for a Securities proposal."
                channel = "Email + phone follow-up — next month"
            else:
                action = "Send informational material on investment products."
                channel = "Email / app notification — next campaign"

            st.markdown(
                f"<div style='background:#FFFFFF;border:1px solid rgba(0,0,0,0.09);border-left:3px solid {cfg['color']};padding:14px 16px'>"
                f"<p style='font-size:13px;color:#1A202C;margin:0 0 8px'>{action}</p>"
                f"<p style='font-size:11px;color:rgba(26,32,44,0.50);margin:0'>Channel: {channel}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# M4 — COMMERCIAL PROPOSALS (PITCH GENERATOR)
# ═════════════════════════════════════════════════════════════════════════════

ARCHETYPE_META = {
    "Risparmiatore Prudente":   {"icon": "🛡", "keywords": ["security", "guarantee", "certainty"]},
    "Investitore Attivo":       {"icon": "📈", "keywords": ["returns", "diversification", "performance"]},
    "Professionista Benestante":{"icon": "💼", "keywords": ["exclusive", "tax optimisation", "bespoke"]},
    "Cliente Inerte":           {"icon": "💤", "keywords": ["simple", "hassle-free", "immediate benefit"]},
    "Giovane Digitale":         {"icon": "📱", "keywords": ["future", "goals", "in a few taps"]},
    "Pensionato Benestante":    {"icon": "🌿", "keywords": ["peace of mind", "serenity", "we take care of it"]},
    "Famiglia Consolidata":     {"icon": "🏠", "keywords": ["family", "protection", "family plan"]},
    "Imprenditore":             {"icon": "⚡", "keywords": ["ROI", "liquidity", "optimisation"]},
}

TIMING_MAP = {
    "Risparmiatore Prudente": "Next cycle", "Investitore Attivo": "Immediate",
    "Professionista Benestante": "Next cycle", "Cliente Inerte": "Email campaign",
    "Giovane Digitale": "Immediate", "Pensionato Benestante": "Next cycle",
    "Famiglia Consolidata": "Next cycle", "Imprenditore": "Immediate",
}

M4_M2_COLS = {
    p: "m2_" + p.lower().replace(" ", "_").replace("/", "_")
    for p in ALL_PRODUCTS
}


@st.cache_resource(show_spinner=False)
def _m2_global_avgs() -> dict[str, float]:
    """Load per-product global adoption rates from M2 joblib artifacts."""
    avgs: dict[str, float] = {}
    m2_dir = ROOT / "models" / "m2"
    for prod in ALL_PRODUCTS:
        safe = prod.replace(" ", "_").replace("/", "_")
        path = m2_dir / f"{safe}.joblib"
        if path.exists():
            artifact = joblib.load(str(path))
            avgs[prod] = float(artifact.get("adoption_rate", 0.35)) * 100
        else:
            avgs[prod] = 35.0  # fallback if model not found
    return avgs


@st.cache_resource(show_spinner=False)
def _m4_load():
    path = PROCESSED_M4 / "pitch_table.parquet"
    if not path.exists():
        return pd.DataFrame(), []
    df = pd.read_parquet(path)
    for jcol, listcol in [("prodotti_secondari_json", "prodotti_secondari"), ("scores_secondari_json", "scores_secondari")]:
        if jcol in df.columns:
            df[listcol] = df[jcol].apply(lambda x: json.loads(x) if isinstance(x, str) else [])
    return df.set_index("Id Cliente"), df["Id Cliente"].astype(str).tolist()


def _m4_generate_word(pitch_text: str, row: pd.Series, client_id: str) -> bytes:
    try:
        from docx import Document
        from docx.shared import Pt, RGBColor, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        doc = Document()
        for section in doc.sections:
            section.top_margin = section.bottom_margin = Inches(1)
            section.left_margin = section.right_margin = Inches(1.2)

        hp = doc.add_paragraph()
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run("YourMoney Bank — Confidential commercial document")
        r.font.size = Pt(8); r.font.color.rgb = RGBColor(0x6B, 0x8C, 0xAE)

        doc.add_paragraph()
        tp = doc.add_paragraph()
        tr = tp.add_run(f"Commercial Proposal — Client {client_id}")
        tr.bold = True; tr.font.size = Pt(14)

        doc.add_paragraph()
        ih = doc.add_paragraph()
        ir = ih.add_run("Client profile")
        ir.bold = True; ir.font.size = Pt(11)

        prod_sec = row.get("prodotti_secondari") or []
        for label, value in [
            ("Archetype",          str(row.get("archetipo", "—"))),
            ("Primary product",    str(row.get("prodotto_primario", "—"))),
            ("Secondary products", ", ".join(prod_sec) if prod_sec else "—"),
            ("Contact channel",    str(row.get("canale_contatto", "—"))),
        ]:
            p = doc.add_paragraph(style="List Bullet")
            rl = p.add_run(f"{label}: "); rl.bold = True; rl.font.size = Pt(10)
            rv = p.add_run(value); rv.font.size = Pt(10)

        doc.add_paragraph()
        ph = doc.add_paragraph()
        pr = ph.add_run("Pitch letter")
        pr.bold = True; pr.font.size = Pt(11)

        for para in pitch_text.split("\n\n"):
            p = doc.add_paragraph(para.strip())
            for run in p.runs:
                run.font.size = Pt(10.5)

        doc.add_paragraph()
        np_ = doc.add_paragraph()
        np_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        nr = np_.add_run("Auto-generated draft — review before sending.")
        nr.font.size = Pt(8); nr.font.color.rgb = RGBColor(0x6B, 0x8C, 0xAE); nr.italic = True

        buf = BytesIO()
        doc.save(buf)
        return buf.getvalue()
    except ImportError:
        html = f"<html><body><h1>Client {client_id}</h1><pre>{pitch_text}</pre></body></html>"
        return html.encode("utf-8")


def render_commercial_proposals() -> None:
    page_header("Commercial Proposals", "Archetype-based pitch generator. Review and download the draft letter for each client.")

    df_index, all_ids = _m4_load()
    if df_index.empty:
        st.error("pitch_table.parquet not found.\n\nRun: `python src/m4/pipeline.py`")
        return

    if "pitch_text_main" not in st.session_state:
        st.session_state.pitch_text_main = ""
    if "last_client_main" not in st.session_state:
        st.session_state.last_client_main = None

    # ── Sidebar: filters + client selector ──────────────────────────────────
    with st.sidebar:
        st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)
        section("Filters")
        archs_avail = sorted(df_index["archetipo"].dropna().unique())
        sel_arch = st.multiselect("Archetype", archs_avail, default=list(archs_avail), label_visibility="collapsed", key="m4_arch")
        areas_avail = sorted(df_index["Area Residenza"].dropna().unique())
        sel_area = st.multiselect("Area", areas_avail, default=list(areas_avail), label_visibility="collapsed", key="m4_area")
        prods_avail = sorted(df_index["prodotto_primario"].dropna().unique())
        sel_prod = st.multiselect("Primary product", prods_avail, default=list(prods_avail), label_visibility="collapsed", key="m4_prod")

        mask = (df_index["archetipo"].isin(sel_arch) & df_index["Area Residenza"].isin(sel_area) & df_index["prodotto_primario"].isin(sel_prod))
        filtered = df_index[mask]
        total_f  = len(filtered)

        if total_f == 0:
            st.warning("No clients match the selected filters.")
            return

        section("Select client")
        MAX_C = 500
        show_df = filtered.head(MAX_C)
        label_map = {str(cid): f"#{cid}  ·  {str(r.get('prodotto_primario',''))}" for cid, r in show_df.iterrows()}
        show_ids = [str(c) for c in show_df.index]
        selected_id = st.selectbox("Client", show_ids, format_func=lambda c: label_map.get(c, f"#{c}"), label_visibility="collapsed")

        if st.session_state.last_client_main != selected_id:
            st.session_state.last_client_main = selected_id
            st.session_state.pitch_text_main  = ""

        if total_f > MAX_C:
            st.caption(f"Showing first {MAX_C} of {total_f:,} clients.")

        section("Dataset")
        n_vip = int(filtered.get("flag_vip", pd.Series(dtype=int)).sum()) if "flag_vip" in filtered else 0
        n_inv = int(filtered.get("flag_investitore", pd.Series(dtype=int)).sum()) if "flag_investitore" in filtered else 0
        st.markdown(f"""
        <div class='stat-row'><span class='stat-label'>Filtered clients</span><span class='stat-value'>{total_f:,}</span></div>
        <div class='stat-row'><span class='stat-label'>VIP</span><span class='stat-value'>{n_vip:,}</span></div>
        <div class='stat-row'><span class='stat-label'>Investors</span><span class='stat-value'>{n_inv:,}</span></div>
        """, unsafe_allow_html=True)

        section("Archetype legend")
        for arch_name in ARCHETYPE_META:
            cnt = int((filtered["archetipo"] == arch_name).sum())
            if cnt == 0:
                continue
            st.markdown(f"<div class='stat-row'><span class='stat-label'>{arch_name}</span><span class='stat-value'>{cnt:,}</span></div>", unsafe_allow_html=True)

    # ── Two-column layout ────────────────────────────────────────────────────
    col_mid, col_right = st.columns([1.2, 1.6], gap="large")

    # ── Load client row ──────────────────────────────────────────────────────
    row = df_index.loc[int(selected_id)]

    eta        = int(row.get("Eta", 0) or 0)
    genere     = str(row.get("Genere", "—"))
    area_res   = str(row.get("Area Residenza", "—"))
    prof       = str(row.get("Professione", "—"))
    reddito    = str(row.get("Reddito", "—"))
    stato_civ  = str(row.get("Stato Civile", "—"))
    mesi       = float(row.get("Mesi Rapporto", 0) or 0)
    pat_liq    = float(row.get("Patrimonio Liquido", 0) or 0)
    raccolta   = float(row.get("Raccolta Totale", 0) or 0)
    saldo      = float(row.get("Saldo CC", 0) or 0)
    archetipo  = str(row.get("archetipo", "—"))
    meta       = ARCHETYPE_META.get(archetipo, {})
    prodotto_p = str(row.get("prodotto_primario", "—"))
    prod_sec   = list(row.get("prodotti_secondari") or [])
    canale     = str(row.get("canale_contatto", "branch"))
    flag_vip   = int(row.get("flag_vip", 0) or 0)
    flag_inv   = int(row.get("flag_investitore", 0) or 0)
    m3_score   = float(row.get("score_propensione", 0) or 0)
    pitch_tmpl = str(row.get("pitch_template", ""))
    missing_p  = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 0]
    owned_p    = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 1]

    if not st.session_state.pitch_text_main:
        st.session_state.pitch_text_main = pitch_tmpl

    # ── Middle: profile + scores ─────────────────────────────────────────────
    with col_mid:
        section("Client profile")
        vip_tag = "  <span style='color:#D4A843;font-size:11px;font-weight:800'>★ VIP</span>" if flag_vip else ""
        st.markdown(f"""
        <div class="panel">
          <div style="font-size:16px;font-weight:800;color:#1A202C">{selected_id}{vip_tag}</div>
          <div style="font-size:11px;color:rgba(26,32,44,0.50);margin-top:2px">{genere} · {area_res} · <span style="background:rgba(37,99,235,0.07);color:#2563EB;border:1px solid rgba(37,99,235,0.22);padding:2px 8px;font-size:10px;font-weight:700">{archetipo}</span></div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="kpi-strip">
          <div class="kpi-cell"><span class="kpi-lbl">Age</span><span class="kpi-val">{eta} yrs</span></div>
          <div class="kpi-cell"><span class="kpi-lbl">Liquid</span><span class="kpi-val">{fmt_euro(pat_liq)}</span></div>
          <div class="kpi-cell"><span class="kpi-lbl">AUM</span><span class="kpi-val">{fmt_euro(raccolta)}</span></div>
          <div class="kpi-cell"><span class="kpi-lbl">Balance</span><span class="kpi-val">{fmt_euro(saldo)}</span></div>
        </div>""", unsafe_allow_html=True)

        section("Details")
        st.markdown(f"""
        <table class="dt">
          <tr><td class="dl">Profession</td><td class="dv">{prof}</td></tr>
          <tr><td class="dl">Income</td><td class="dv">{reddito}</td></tr>
          <tr><td class="dl">Marital status</td><td class="dv">{stato_civ}</td></tr>
          <tr><td class="dl">Relationship</td><td class="dv">{round(mesi/12):.0f} yrs</td></tr>
        </table>""", unsafe_allow_html=True)

        section("Portfolio")
        owned_h   = "".join(f"<span class='pt owned'>{p}</span>" for p in owned_p)
        missing_h = "".join(f"<span class='pt missing'>{p}</span>" for p in missing_p)
        st.markdown(
            f"<div style='margin-bottom:4px'><small style='font-size:9px;color:rgba(26,32,44,0.35);letter-spacing:1px'>ACTIVE &nbsp;</small>{owned_h or '<i style=color:rgba(26,32,44,0.25);font-size:11px>none</i>'}</div>"
            f"<div><small style='font-size:9px;color:rgba(26,32,44,0.35);letter-spacing:1px'>MISSING &nbsp;</small>{missing_h or '<i style=color:rgba(26,32,44,0.25);font-size:11px>all active</i>'}</div>",
            unsafe_allow_html=True,
        )

        section("Product scores (M2)")
        st.markdown(
            "<p style='font-size:10px;color:rgba(26,32,44,0.40);margin:-4px 0 8px'>"
            "Primary: delta vs. global adoption average.</p>",
            unsafe_allow_html=True,
        )

        global_avgs = _m2_global_avgs()
        for prod in missing_p:
            m2_col  = M4_M2_COLS.get(prod, "")
            s_raw   = float(row.get(m2_col, 0) or 0)
            s_pct   = s_raw * 100
            glob_av = global_avgs.get(prod, 35.0)
            delta   = s_pct - glob_av
            sign    = "+" if delta >= 0 else ""
            dcol    = delta_color(delta)
            is_pri  = prod == prodotto_p

            st.markdown(
                f"<div class='score-row'>"
                f"<span class='score-prod' style='{'font-weight:700;color:#2563EB' if is_pri else ''}'>{prod}</span>"
                f"<div class='score-bar-wrap'><div class='score-bar-fill' style='width:{min(int(s_pct),100)}%;background:{dcol}'></div></div>"
                f"<span class='score-val' style='color:{dcol}'>{sign}{delta:.0f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if not flag_inv:
            glob_avg_m3 = M3B_GLOBAL_AVG_PROPENSITY
            delta_m3    = m3_score - glob_avg_m3
            sign_m3     = "+" if delta_m3 >= 0 else ""
            dcol_m3     = delta_color(delta_m3 * 100)
            st.markdown(
                f"<div class='score-row' style='margin-top:4px;border-top:1px solid rgba(0,0,0,0.08)'>"
                f"<span class='score-prod' style='color:rgba(26,32,44,0.52);font-style:italic'>Securities propensity (M3)</span>"
                f"<div class='score-bar-wrap'><div class='score-bar-fill' style='width:{min(int(m3_score*100),100)}%;background:{dcol_m3}'></div></div>"
                f"<span class='score-val' style='color:{dcol_m3}'>{sign_m3}{delta_m3*100:.0f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Right: pitch ─────────────────────────────────────────────────────────
    with col_right:
        section("Primary recommendation")
        sec_tags = "".join(f"<span class='prod-sec-tag'>{p}</span>" for p in prod_sec)
        st.markdown(f"""
        <div class="pitch-card">
          <div class="prod-primary">{prodotto_p}</div>
          <div class="prod-desc">{PRODUCT_DESC.get(prodotto_p, '')}</div>
          <div style="margin-top:8px;font-size:9px;color:rgba(26,32,44,0.40);letter-spacing:1.2px;text-transform:uppercase">Secondary products</div>
          <div style="margin-top:4px">{sec_tags if sec_tags else '<span style=color:rgba(26,32,44,0.30);font-size:11px>—</span>'}</div>
        </div>""", unsafe_allow_html=True)

        section("Contact strategy")
        kw_html = "".join(f"<span style='display:inline-block;padding:2px 8px;background:rgba(37,99,235,0.06);color:rgba(26,32,44,0.65);border:1px solid rgba(37,99,235,0.18);font-size:10px;margin:2px'>{kw}</span>" for kw in meta.get("keywords", []))
        st.markdown(f"""
        <table class="dt">
          <tr><td class="dl">Channel</td><td class="dv">{canale.capitalize()}</td></tr>
          <tr><td class="dl">Timing</td><td class="dv">{TIMING_MAP.get(archetipo, 'Next cycle')}</td></tr>
          <tr><td class="dl">Archetype</td><td class="dv">{archetipo}</td></tr>
          <tr><td class="dl">Style</td><td class="dv">{kw_html}</td></tr>
        </table>""", unsafe_allow_html=True)

        section("Draft letter")
        st.markdown("<small style='color:rgba(26,32,44,0.45);font-size:10px'>Replace [DATA] and [NOME_RM] before sending.</small>", unsafe_allow_html=True)

        edited_pitch = st.text_area(
            "Pitch text",
            value=st.session_state.pitch_text_main,
            height=300,
            label_visibility="collapsed",
            key=f"pitch_main_{selected_id}",
        )
        st.session_state.pitch_text_main = edited_pitch

        section("Export")
        c_save, c_dl = st.columns(2, gap="small")

        with c_save:
            if st.button("Save to outputs/", use_container_width=True):
                text_to_save = edited_pitch if edited_pitch.strip() else pitch_tmpl
                folder = ROOT / "outputs" / "m4" / "pitches" / str(selected_id)
                folder.mkdir(parents=True, exist_ok=True)
                summary = {
                    "id_cliente": str(selected_id), "archetipo": archetipo,
                    "prodotto_primario": prodotto_p, "prodotti_secondari": prod_sec,
                    "canale_contatto": canale, "pitch_text": text_to_save,
                }
                (folder / f"summary_{selected_id}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                st.success(f"Saved: outputs/m4/pitches/{selected_id}/")

        with c_dl:
            text_to_dl = edited_pitch if edited_pitch.strip() else pitch_tmpl
            file_bytes = _m4_generate_word(text_to_dl, row, selected_id)
            try:
                from docx import Document  # noqa: F401
                ext, mime = "docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            except ImportError:
                ext, mime = "html", "text/html"
            st.download_button(
                label="Download Word",
                data=file_bytes,
                file_name=f"pitch_{selected_id}.{ext}",
                mime=mime,
                use_container_width=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────────────────────

if nav == "New Client Assessment":
    render_new_client()
elif nav == "Portfolio Opportunities":
    render_cross_sell()
elif nav == "Securities Pipeline":
    render_securities_pipeline()
elif nav == "Commercial Proposals":
    render_commercial_proposals()

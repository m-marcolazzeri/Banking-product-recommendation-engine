"""
dashboard.py — YourMoney Bank · Commercial Proposals (M4)
=========================================================
Standalone RM dashboard: Customer 360 view, archetype-based pitch generator,
and Word document export.

Prerequisites:
    python src/m4/pipeline.py   ← generates data/processed/m4/pitch_table.parquet

Run (from project root):
    streamlit run app/m4/dashboard.py
"""

import json
import sys
import warnings
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

PROCESSED_M4 = PROJECT_ROOT / "data" / "processed" / "m4"
MODELS_M2_DIR = PROJECT_ROOT / "models" / "m2"
PITCHES_DIR   = PROJECT_ROOT / "outputs" / "m4" / "pitches"

st.set_page_config(
    page_title="YourMoney Bank · Commercial Proposals",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared CSS — professional banking theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif !important;
}
.stApp { background-color: #0B1220 !important; color: #E2E8F0 !important; }
.block-container { padding: 0 1.8rem 2rem 1.8rem !important; max-width: none !important; }

/* ── Widgets ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: #111D2E !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 3px !important;
    color: #E2E8F0 !important;
}
.stTextArea textarea {
    background: #111D2E !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    color: #C8D8E8 !important;
    border-radius: 3px !important;
    font-size: 0.78rem !important;
}
.stButton > button {
    background: #111D2E !important;
    border: 1px solid #3B82F6 !important;
    color: #3B82F6 !important;
    border-radius: 3px !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.8px !important;
    padding: 0.38rem 0.9rem !important;
}
.stButton > button:hover { background: rgba(59,130,246,0.12) !important; }
.stDownloadButton > button {
    background: #111D2E !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    color: rgba(226,232,240,0.7) !important;
    border-radius: 3px !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.5px !important;
}
hr { border: none !important; border-top: 1px solid rgba(255,255,255,0.07) !important; margin: 12px 0 !important; }
.stAlert { border-radius: 3px !important; }

/* ── Page header ── */
.page-header {
    border-bottom: 1px solid rgba(255,255,255,0.07);
    padding: 16px 0 14px; margin-bottom: 20px;
    display: flex; align-items: baseline; justify-content: space-between;
}
.page-title  { font-size: 18px; font-weight: 700; color: #E2E8F0; letter-spacing: -0.3px; }
.page-module { font-size: 11px; color: rgba(226,232,240,0.35); letter-spacing: 1.5px; text-transform: uppercase; }
.page-badge  {
    font-size: 10px; font-weight: 700; color: #3B82F6;
    border: 1px solid rgba(59,130,246,0.4); padding: 3px 10px; letter-spacing: 1px;
}

/* ── Section label ── */
.slbl {
    font-size: 9px; font-weight: 700; color: rgba(226,232,240,0.35);
    letter-spacing: 1.8px; text-transform: uppercase;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding-bottom: 6px; margin: 14px 0 10px 0;
}

/* ── Panel ── */
.panel {
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.08);
    padding: 14px 16px; margin-bottom: 8px;
}

/* ── Client header ── */
.cid  { font-size: 1.15rem; font-weight: 800; color: #E2E8F0; letter-spacing: 0.5px; }
.csub { font-size: 0.70rem; color: rgba(226,232,240,0.40); margin-top: 3px; }

/* ── Archetype badge ── */
.arch-badge {
    display: inline-block; padding: 2px 9px;
    background: rgba(59,130,246,0.10); color: #3B82F6;
    border: 1px solid rgba(59,130,246,0.30);
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.5px;
}

/* ── KPI strip ── */
.kpi-strip { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.kpi-cell {
    flex: 1; min-width: 60px;
    background: #111D2E; border: 1px solid rgba(255,255,255,0.07);
    padding: 8px 10px; text-align: center;
}
.kpi-label { font-size: 9px; color: rgba(226,232,240,0.35); letter-spacing: 1.5px; text-transform: uppercase; display: block; }
.kpi-value { font-size: 0.95rem; font-weight: 700; color: #E2E8F0; display: block; margin-top: 4px; }

/* ── Detail table ── */
.dt { width: 100%; border-collapse: collapse; margin-bottom: 6px; }
.dt td { padding: 5px 0; font-size: 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.05); }
.dt .dl { color: rgba(226,232,240,0.40); width: 46%; }
.dt .dv { color: #E2E8F0; font-weight: 600; }

/* ── Product tags ── */
.ptag { display: inline-block; padding: 2px 8px; font-size: 0.65rem; font-weight: 600;
        margin: 2px 3px 2px 0; letter-spacing: 0.3px; }
.owned   { background: rgba(34,197,94,0.08);  color: #22C55E; border: 1px solid rgba(34,197,94,0.25); }
.missing { background: rgba(239,68,68,0.08);  color: #EF4444; border: 1px solid rgba(239,68,68,0.25); }

/* ── Score breakdown rows ── */
.score-row {
    display: flex; align-items: center; gap: 8px;
    padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.72rem;
}
.score-prod { color: #E2E8F0; flex: 1; min-width: 0; overflow: hidden;
              text-overflow: ellipsis; white-space: nowrap; }
.score-bar-wrap { width: 80px; background: rgba(255,255,255,0.06); height: 3px; flex-shrink: 0; }
.score-bar-fill { height: 3px; }

/* ── Delta (primary metric) ── */
.delta-pos { font-size: 1.1rem; font-weight: 800; color: #22C55E; }
.delta-neg { font-size: 1.1rem; font-weight: 800; color: #EF4444; }
.delta-neu { font-size: 1.1rem; font-weight: 800; color: #F59E0B; }
.score-secondary { font-size: 0.62rem; color: rgba(226,232,240,0.35); }

/* ── Pitch / proposal card ── */
.pitch-card {
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.08);
    border-left: 3px solid #3B82F6;
    padding: 14px 16px; margin-bottom: 8px;
}
.prod-primary { font-size: 1.15rem; font-weight: 800; color: #3B82F6; margin-bottom: 4px; }
.prod-desc    { font-size: 0.70rem; color: rgba(226,232,240,0.40); margin-bottom: 8px; }
.prod-sec-lbl { font-size: 9px; color: rgba(226,232,240,0.35); letter-spacing: 1.5px;
                text-transform: uppercase; margin-bottom: 4px; }
.prod-sec-tag {
    display: inline-block; padding: 2px 8px;
    background: rgba(255,255,255,0.04); color: rgba(226,232,240,0.60);
    border: 1px solid rgba(255,255,255,0.10); font-size: 0.68rem;
    font-weight: 600; margin: 2px 2px 2px 0;
}

/* ── Contact strategy / stat rows ── */
.cs-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.74rem;
}
.cs-label { color: rgba(226,232,240,0.40); }
.cs-val   { color: #E2E8F0; font-weight: 600; }

/* ── Communication style keywords ── */
.style-card {
    background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.07);
    padding: 10px 12px; margin-bottom: 8px;
}
.style-kw {
    display: inline-block; padding: 2px 8px;
    background: rgba(59,130,246,0.08); color: #3B82F6;
    border: 1px solid rgba(59,130,246,0.25); font-size: 10px;
    margin: 3px 3px 3px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
ALL_PRODUCTS = [
    "Conto Corrente", "Conto Deposito", "Titoli",
    "Veicoli", "Rischi Finanziari e Tutela", "Salute e Previdenza",
    "Assicurazioni",
]

PRODUCT_DESC = {
    "Conto Corrente":             "Zero-fee first year, debit card, SEPA, mobile banking.",
    "Conto Deposito":             "Term savings 3.5% / flexible 2.0%. FITD €100K guarantee.",
    "Titoli":                     "Self-directed: bonds, equities, mutual funds, ETFs.",
    "Veicoli":                    "TPL+, comprehensive, 24/7 assistance, telematics discount.",
    "Rischi Finanziari e Tutela": "CPI, PPI, home protection and legal assistance.",
    "Salute e Previdenza":        "Supplementary health, LTC, PIP (tax-deductible up to €5,164/yr).",
    "Assicurazioni":              "Full YourMoney Bank insurance portfolio.",
    "Retention":                  "Full portfolio — focus on loyalty and relationship deepening.",
}

ARCHETYPE_META = {
    "Risparmiatore Prudente":    {"icon": "🛡", "keywords": ["security", "guarantee", "certainty"]},
    "Investitore Attivo":        {"icon": "📈", "keywords": ["returns", "diversification", "performance"]},
    "Professionista Benestante": {"icon": "💼", "keywords": ["exclusive", "tax optimisation", "tailored"]},
    "Cliente Inerte":            {"icon": "💤", "keywords": ["simple", "effortless", "immediate benefit"]},
    "Giovane Digitale":          {"icon": "🚀", "keywords": ["future", "goals", "in a few taps"]},
    "Pensionato Benestante":     {"icon": "🌿", "keywords": ["peace of mind", "serenity", "we handle it"]},
    "Famiglia Consolidata":      {"icon": "🏡", "keywords": ["family", "protection", "family plan"]},
    "Imprenditore":              {"icon": "⚡", "keywords": ["ROI", "liquidity", "optimisation"]},
}

TIMING_MAP = {
    "Risparmiatore Prudente":    "Next cycle",
    "Investitore Attivo":        "Immediate",
    "Professionista Benestante": "Next cycle",
    "Cliente Inerte":            "Email campaign",
    "Giovane Digitale":          "Immediate",
    "Pensionato Benestante":     "Next cycle",
    "Famiglia Consolidata":      "Next cycle",
    "Imprenditore":              "Immediate",
}

M2_COLS = {
    "Conto Corrente":             "m2_conto_corrente",
    "Conto Deposito":             "m2_conto_deposito",
    "Titoli":                     "m2_titoli",
    "Veicoli":                    "m2_veicoli",
    "Rischi Finanziari e Tutela": "m2_rischi_finanziari_e_tutela",
    "Salute e Previdenza":        "m2_salute_e_previdenza",
    "Assicurazioni":              "m2_assicurazioni",
}

MAX_CLIENTS = 500


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pitch_table() -> tuple[pd.DataFrame, list[str]]:
    path = PROCESSED_M4 / "pitch_table.parquet"
    if not path.exists():
        return pd.DataFrame(), []

    df = pd.read_parquet(path)

    for jcol, listcol in [
        ("prodotti_secondari_json", "prodotti_secondari"),
        ("scores_secondari_json",   "scores_secondari"),
    ]:
        if jcol in df.columns:
            df[listcol] = df[jcol].apply(
                lambda x: json.loads(x) if isinstance(x, str) else []
            )

    ids = df["Id Cliente"].astype(str).tolist()
    return df.set_index("Id Cliente"), ids


@st.cache_resource(show_spinner=False)
def load_global_avgs() -> dict[str, float]:
    """Load per-product global adoption rates from M2 artifacts (for delta display)."""
    avgs = {}
    for prod in ALL_PRODUCTS:
        safe = prod.replace(" ", "_").replace("/", "_")
        path = MODELS_M2_DIR / f"{safe}.joblib"
        if path.exists():
            try:
                artifact = joblib.load(str(path))
                avgs[prod] = float(artifact.get("adoption_rate", 0.25))
            except Exception:
                avgs[prod] = 0.25
        else:
            avgs[prod] = 0.25
    return avgs


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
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
        return "#22C55E"
    if s >= 0.35:
        return "#F59E0B"
    return "#EF4444"


def delta_cls(delta: float) -> str:
    if delta >= 0.08:
        return "delta-pos"
    if delta >= 0:
        return "delta-neu"
    return "delta-neg"


def generate_word(pitch_text: str, row: pd.Series, client_id: str) -> bytes:
    """Generate a .docx pitch document. Falls back to HTML if python-docx is unavailable."""
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Inches, Pt, RGBColor

        doc = Document()
        for section in doc.sections:
            section.top_margin    = Inches(1)
            section.bottom_margin = Inches(1)
            section.left_margin   = Inches(1.2)
            section.right_margin  = Inches(1.2)

        header_p = doc.add_paragraph()
        header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run_h = header_p.add_run("YourMoney Bank — Confidential commercial document")
        run_h.font.size      = Pt(8)
        run_h.font.color.rgb = RGBColor(0x6B, 0x8C, 0xAE)

        doc.add_paragraph()

        title = doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run_t = title.add_run(f"Commercial Proposal — Client {client_id}")
        run_t.bold           = True
        run_t.font.size      = Pt(14)
        run_t.font.color.rgb = RGBColor(0x0B, 0x12, 0x20)

        doc.add_paragraph()

        archetype   = str(row.get("archetipo", "—"))
        eta         = int(row.get("Eta", 0) or 0)
        area        = str(row.get("Area Residenza", "—"))
        professione = str(row.get("Professione", "—"))
        prodotto_p  = str(row.get("prodotto_primario", "—"))
        prod_sec    = row.get("prodotti_secondari") or []
        canale      = str(row.get("canale_contatto", "—"))
        pat_liq     = float(row.get("Patrimonio Liquido", 0) or 0)
        raccolta    = float(row.get("Raccolta Totale", 0) or 0)
        mesi        = float(row.get("Mesi Rapporto", 0) or 0)
        anni_cl     = round(mesi / 12, 1)

        info_h = doc.add_paragraph()
        run_ih = info_h.add_run("Client Profile")
        run_ih.bold = True
        run_ih.font.size = Pt(11)

        info_data = [
            ("Archetype",           archetype),
            ("Age",                 f"{eta} yrs"),
            ("Region",              area),
            ("Occupation",          professione),
            ("Liquid assets",       fmt_euro(pat_liq)),
            ("AUM",                 fmt_euro(raccolta)),
            ("Relationship tenure", f"{anni_cl:.0f} yrs"),
            ("Primary product",     prodotto_p),
            ("Secondary products",  ", ".join(prod_sec) if prod_sec else "—"),
            ("Suggested channel",   canale),
        ]
        for label, value in info_data:
            p       = doc.add_paragraph(style="List Bullet")
            run_lbl = p.add_run(f"{label}: ")
            run_lbl.bold = True
            run_lbl.font.size = Pt(10)
            run_val = p.add_run(value)
            run_val.font.size = Pt(10)

        doc.add_paragraph()

        pitch_h = doc.add_paragraph()
        run_ph  = pitch_h.add_run("Pitch text")
        run_ph.bold = True
        run_ph.font.size = Pt(11)

        for para in pitch_text.split("\n\n"):
            p = doc.add_paragraph(para.strip())
            for run in p.runs:
                run.font.size = Pt(10.5)

        doc.add_paragraph()

        note = doc.add_paragraph()
        note.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_n = note.add_run(
            "Auto-generated draft by YourMoney Recommendation Engine — "
            "review before sending."
        )
        run_n.font.size      = Pt(8)
        run_n.font.color.rgb = RGBColor(0x6B, 0x8C, 0xAE)
        run_n.italic         = True

        buf = BytesIO()
        doc.save(buf)
        return buf.getvalue()

    except ImportError:
        html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<style>
  body {{ font-family: Arial, sans-serif; font-size: 11pt; margin: 2.5cm; color: #111; }}
  h1 {{ font-size: 14pt; color: #0B1220; border-bottom: 2px solid #3B82F6; padding-bottom: 4px; }}
  h2 {{ font-size: 11pt; color: #1A3A6B; margin-top: 1.2em; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 1em; }}
  td {{ padding: 4px 8px; border-bottom: 1px solid #DDD; font-size: 10pt; }}
  td:first-child {{ font-weight: bold; color: #444; width: 35%; }}
  .pitch {{ background: #F8FBFF; border-left: 4px solid #3B82F6; padding: 0.8em 1em;
            white-space: pre-wrap; font-size: 10.5pt; line-height: 1.6; }}
  .footer {{ font-size: 8pt; color: #888; text-align: center; margin-top: 2em; font-style: italic; }}
</style></head><body>
<h1>Commercial Proposal — Client {client_id}</h1>
<h2>Client Profile</h2>
<table>
  <tr><td>Archetype</td><td>{row.get('archetipo','—')}</td></tr>
  <tr><td>Age</td><td>{int(row.get('Eta',0) or 0)} yrs</td></tr>
  <tr><td>Region</td><td>{row.get('Area Residenza','—')}</td></tr>
  <tr><td>Occupation</td><td>{row.get('Professione','—')}</td></tr>
  <tr><td>Liquid assets</td><td>{fmt_euro(row.get('Patrimonio Liquido',0))}</td></tr>
  <tr><td>AUM</td><td>{fmt_euro(row.get('Raccolta Totale',0))}</td></tr>
  <tr><td>Primary product</td><td>{row.get('prodotto_primario','—')}</td></tr>
  <tr><td>Secondary products</td><td>{', '.join(row.get('prodotti_secondari') or [])}</td></tr>
  <tr><td>Suggested channel</td><td>{row.get('canale_contatto','—')}</td></tr>
</table>
<h2>Pitch text</h2>
<div class="pitch">{pitch_text}</div>
<p class="footer">Auto-generated draft — YourMoney Recommendation Engine — review before sending.</p>
</body></html>"""
        return html.encode("utf-8")


def get_file_extension() -> str:
    try:
        from docx import Document  # noqa: F401
        return "docx"
    except ImportError:
        return "html"


def save_client_outputs(client_id: str, row: pd.Series, pitch_text: str) -> None:
    """Save a JSON summary and pitch file to outputs/m4/pitches/<client_id>/."""
    folder = PITCHES_DIR / str(client_id)
    folder.mkdir(parents=True, exist_ok=True)

    summary = {
        "client_id":        str(client_id),
        "archetype":        str(row.get("archetipo", "")),
        "age":              int(row.get("Eta", 0) or 0),
        "region":           str(row.get("Area Residenza", "")),
        "occupation":       str(row.get("Professione", "")),
        "channel":          str(row.get("canale_contatto", "")),
        "primary_product":  str(row.get("prodotto_primario", "")),
        "secondary_products": list(row.get("prodotti_secondari") or []),
        "primary_score":    float(row.get("score_primario", 0) or 0),
        "m3_propensity":    float(row.get("score_propensione", 0) or 0),
        "flag_vip":         int(row.get("flag_vip", 0) or 0),
        "liquid_assets":    float(row.get("Patrimonio Liquido", 0) or 0),
        "aum":              float(row.get("Raccolta Totale", 0) or 0),
        "pitch_text":       pitch_text,
    }
    with open(folder / f"summary_{client_id}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Page header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div>
        <div class="page-title">Commercial Proposals</div>
        <div class="page-module">YourMoney Bank &nbsp;·&nbsp; M4 Customer 360 &amp; Pitch Generator</div>
    </div>
    <span class="page-badge">PITCH GENERATOR</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Loading pitch table…"):
    df_index, all_ids = load_pitch_table()
    global_avgs       = load_global_avgs()

if df_index.empty:
    st.error(
        "**pitch_table.parquet not found.**\n\n"
        "Run first: `python src/m4/pipeline.py`"
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "pitch_text"   not in st.session_state: st.session_state.pitch_text   = ""
if "last_client"  not in st.session_state: st.session_state.last_client  = None

# ─────────────────────────────────────────────────────────────────────────────
# Layout: 3 columns
# ─────────────────────────────────────────────────────────────────────────────
col_left, col_mid, col_right = st.columns([1.1, 1.3, 1.6], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
# LEFT: Filters + client selector + stats
# ─────────────────────────────────────────────────────────────────────────────
with col_left:
    st.markdown("<div class='slbl'>Filters</div>", unsafe_allow_html=True)

    archetypes_avail = sorted(df_index["archetipo"].dropna().unique().tolist())
    sel_arch = st.multiselect(
        "Archetype", options=archetypes_avail, default=archetypes_avail,
        label_visibility="collapsed",
    )

    areas_avail = sorted(df_index["Area Residenza"].dropna().unique().tolist())
    sel_area = st.multiselect(
        "Region", options=areas_avail, default=areas_avail,
        label_visibility="collapsed",
    )

    prod_avail = sorted(df_index["prodotto_primario"].dropna().unique().tolist())
    sel_prod = st.multiselect(
        "Primary product", options=prod_avail, default=prod_avail,
        label_visibility="collapsed",
    )

    mask = (
        df_index["archetipo"].isin(sel_arch) &
        df_index["Area Residenza"].isin(sel_area) &
        df_index["prodotto_primario"].isin(sel_prod)
    )
    filtered       = df_index[mask]
    total_filtered = len(filtered)

    st.markdown("<div class='slbl'>Select Client</div>", unsafe_allow_html=True)

    if total_filtered == 0:
        st.warning("No clients match the current filters.")
        st.stop()

    show_df   = filtered.head(MAX_CLIENTS)
    label_map = {
        str(cid): (
            f"{ARCHETYPE_META.get(str(row_l.get('archetipo','')),{}).get('icon','○')} "
            f"#{cid}  ·  {row_l.get('prodotto_primario','')}"
        )
        for cid, row_l in show_df.iterrows()
    }
    show_ids    = [str(cid) for cid in show_df.index]
    selected_id = st.selectbox(
        "Client", options=show_ids,
        format_func=lambda cid: label_map.get(cid, f"#{cid}"),
        label_visibility="collapsed",
    )

    if total_filtered > MAX_CLIENTS:
        st.caption(f"Showing first {MAX_CLIENTS} of {total_filtered:,} clients.")

    if st.session_state.last_client != selected_id:
        st.session_state.last_client = selected_id
        st.session_state.pitch_text  = ""

    st.markdown("<div class='slbl'>Dataset</div>", unsafe_allow_html=True)
    n_vip = int(filtered["flag_vip"].sum())         if "flag_vip"         in filtered else 0
    n_inv = int(filtered["flag_investitore"].sum())  if "flag_investitore" in filtered else 0
    st.markdown(f"""
    <div class='cs-row'><span class='cs-label'>Clients (filtered)</span>
    <span class='cs-val'>{total_filtered:,}</span></div>
    <div class='cs-row'><span class='cs-label'>VIP</span>
    <span class='cs-val'>{n_vip:,}</span></div>
    <div class='cs-row'><span class='cs-label'>Active investors</span>
    <span class='cs-val'>{n_inv:,}</span></div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Archetypes</div>", unsafe_allow_html=True)
    for arch_name, meta in ARCHETYPE_META.items():
        cnt = int((filtered["archetipo"] == arch_name).sum())
        if cnt == 0:
            continue
        st.markdown(
            f"<div class='cs-row'>"
            f"<span class='cs-label'>{meta['icon']} {arch_name}</span>"
            f"<span class='cs-val'>{cnt:,}</span></div>",
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# Load selected client
# ─────────────────────────────────────────────────────────────────────────────
row         = df_index.loc[selected_id]
eta         = int(row.get("Eta", 0) or 0)
genere      = str(row.get("Genere", "—"))
area_res    = str(row.get("Area Residenza", "—"))
professione = str(row.get("Professione", "—"))
reddito     = str(row.get("Reddito", "—"))
stato_civ   = str(row.get("Stato Civile", "—"))
mesi        = float(row.get("Mesi Rapporto", 0) or 0)
anni_cl     = round(mesi / 12, 1)
pat_liq     = float(row.get("Patrimonio Liquido", 0) or 0)
raccolta    = float(row.get("Raccolta Totale", 0) or 0)
saldo       = float(row.get("Saldo CC", 0) or 0)
spese       = float(row.get("Spese Medie Mensili", 0) or 0)
archetipo   = str(row.get("archetipo", "Risparmiatore Prudente"))
arch_meta   = ARCHETYPE_META.get(archetipo, {})
arch_icon   = arch_meta.get("icon", "○")
prodotto_p  = str(row.get("prodotto_primario", "—"))
prod_sec    = list(row.get("prodotti_secondari") or [])
score_p     = float(row.get("score_primario", 0) or 0)
canale      = str(row.get("canale_contatto", "branch"))
flag_vip    = int(row.get("flag_vip", 0) or 0)
flag_inv    = int(row.get("flag_investitore", 0) or 0)
m3_score    = float(row.get("score_propensione", 0) or 0)
pitch_tmpl  = str(row.get("pitch_template", ""))

if not st.session_state.pitch_text:
    st.session_state.pitch_text = pitch_tmpl

owned_prods   = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 1]
missing_prods = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 0]

# ─────────────────────────────────────────────────────────────────────────────
# CENTRE: Client profile + score breakdown
# ─────────────────────────────────────────────────────────────────────────────
with col_mid:
    st.markdown("<div class='slbl'>Client Profile</div>", unsafe_allow_html=True)
    vip_tag = "  <span style='color:#D4A843;font-size:0.68rem;font-weight:800'>★ VIP</span>" if flag_vip else ""
    st.markdown(f"""
<div class="panel">
  <div class="cid">{selected_id}{vip_tag}</div>
  <div class="csub">
    {genere} &nbsp;·&nbsp; {area_res} &nbsp;·&nbsp;
    <span class="arch-badge">{arch_icon} {archetipo}</span>
  </div>
</div>""", unsafe_allow_html=True)

    st.markdown(f"""
<div class="kpi-strip">
  <div class="kpi-cell"><span class="kpi-label">Age</span>
    <span class="kpi-value">{eta} yrs</span></div>
  <div class="kpi-cell"><span class="kpi-label">Liquid assets</span>
    <span class="kpi-value">{fmt_euro(pat_liq)}</span></div>
  <div class="kpi-cell"><span class="kpi-label">AUM</span>
    <span class="kpi-value">{fmt_euro(raccolta)}</span></div>
  <div class="kpi-cell"><span class="kpi-label">Current a/c</span>
    <span class="kpi-value">{fmt_euro(saldo)}</span></div>
  <div class="kpi-cell"><span class="kpi-label">Avg spend/mo</span>
    <span class="kpi-value">{fmt_euro(spese)}</span></div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Details</div>", unsafe_allow_html=True)
    st.markdown(f"""
<table class="dt">
  <tr><td class="dl">Occupation</td><td class="dv">{professione}</td></tr>
  <tr><td class="dl">Income band</td><td class="dv">{reddito}</td></tr>
  <tr><td class="dl">Marital status</td><td class="dv">{stato_civ}</td></tr>
  <tr><td class="dl">Relationship tenure</td><td class="dv">{anni_cl:.0f} yrs</td></tr>
</table>""", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Current Portfolio</div>", unsafe_allow_html=True)
    owned_html   = "".join(f"<span class='ptag owned'>{p}</span>"   for p in owned_prods)
    missing_html = "".join(f"<span class='ptag missing'>{p}</span>" for p in missing_prods)
    st.markdown(
        f"<div style='margin-bottom:6px'>"
        f"<small style='color:rgba(34,197,94,0.50);font-size:0.62rem'>ACTIVE &nbsp;</small>"
        f"{owned_html or '<i style=color:rgba(226,232,240,0.15);font-size:0.72rem>none</i>'}</div>"
        f"<div><small style='color:rgba(239,68,68,0.50);font-size:0.62rem'>MISSING &nbsp;</small>"
        f"{missing_html or '<i style=color:rgba(226,232,240,0.15);font-size:0.72rem>all active</i>'}</div>",
        unsafe_allow_html=True,
    )

    # ── Score breakdown with delta as primary metric ──────────────────────────
    st.markdown("<div class='slbl'>Score by Product — Delta vs. Average</div>", unsafe_allow_html=True)

    score_rows_html = []
    for prod in missing_prods:
        m2col = M2_COLS.get(prod)
        s     = float(row.get(m2col, 0) or 0) if m2col else 0.0
        avg   = global_avgs.get(prod, 0.25)
        delta = s - avg
        sign  = "+" if delta >= 0 else ""
        cls   = delta_cls(delta)
        bar_c = score_color(s)
        is_primary = prod == prodotto_p

        name_style = "font-weight:700;color:#3B82F6" if is_primary else ""
        score_rows_html.append(
            f"<div class='score-row'>"
            f"<span class='score-prod' style='{name_style}'>{prod}</span>"
            f"<div class='score-bar-wrap'>"
            f"<div class='score-bar-fill' style='width:{min(int(s*100),100)}%;background:{bar_c}'></div>"
            f"</div>"
            f"<span class='{cls}' style='font-size:0.78rem;min-width:48px;text-align:right'>"
            f"{sign}{delta*100:.0f}%</span>"
            f"<span class='score-secondary' style='min-width:42px;text-align:right'>"
            f"{s*100:.0f}%</span>"
            f"</div>"
        )

    if score_rows_html:
        st.markdown("".join(score_rows_html), unsafe_allow_html=True)
    else:
        st.markdown(
            "<small style='color:rgba(226,232,240,0.20)'>No missing products — retention pitch.</small>",
            unsafe_allow_html=True,
        )

    # M3 propensity row
    if not flag_inv:
        m3_avg   = 0.15
        m3_delta = m3_score - m3_avg
        m3_sign  = "+" if m3_delta >= 0 else ""
        m3_cls   = delta_cls(m3_delta)
        m3_bar_c = score_color(m3_score)
        st.markdown(
            f"<div class='score-row' style='margin-top:4px;border-top:1px solid rgba(255,255,255,0.07)'>"
            f"<span class='score-prod' style='color:rgba(226,232,240,0.45);font-style:italic'>"
            f"Securities propensity (M3)</span>"
            f"<div class='score-bar-wrap'>"
            f"<div class='score-bar-fill' style='width:{min(int(m3_score*100),100)}%;background:{m3_bar_c}'></div>"
            f"</div>"
            f"<span class='{m3_cls}' style='font-size:0.78rem;min-width:48px;text-align:right'>"
            f"{m3_sign}{m3_delta*100:.0f}%</span>"
            f"<span class='score-secondary' style='min-width:42px;text-align:right'>"
            f"{m3_score*100:.0f}%</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT: Pitch card + contact strategy + editable pitch + export
# ─────────────────────────────────────────────────────────────────────────────
with col_right:
    st.markdown("<div class='slbl'>Recommendation</div>", unsafe_allow_html=True)

    sec_tags = "".join(f"<span class='prod-sec-tag'>{p}</span>" for p in prod_sec)
    desc_p   = PRODUCT_DESC.get(prodotto_p, "")
    st.markdown(f"""
<div class="pitch-card">
  <div class="prod-primary">{prodotto_p}</div>
  <div class="prod-desc">{desc_p}</div>
  <div class="prod-sec-lbl">Secondary products</div>
  {sec_tags if sec_tags else "<span style='color:rgba(226,232,240,0.20);font-size:0.70rem'>—</span>"}
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Contact Strategy</div>", unsafe_allow_html=True)
    timing = TIMING_MAP.get(archetipo, "Next cycle")
    st.markdown(f"""
<div class="cs-row"><span class="cs-label">Channel</span>
  <span class="cs-val">{canale.capitalize()}</span></div>
<div class="cs-row"><span class="cs-label">Timing</span>
  <span class="cs-val">{timing}</span></div>
<div class="cs-row"><span class="cs-label">Archetype</span>
  <span class="cs-val">{arch_icon} {archetipo}</span></div>
""", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Communication Style</div>", unsafe_allow_html=True)
    kw_html = "".join(f"<span class='style-kw'>{kw}</span>" for kw in arch_meta.get("keywords", []))
    st.markdown(f"<div class='style-card'>{kw_html}</div>", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Commercial Letter Draft</div>", unsafe_allow_html=True)
    st.markdown(
        "<small style='color:rgba(226,232,240,0.30);font-size:0.65rem'>"
        "Replace [DATE] and [RM_NAME] before sending.</small>",
        unsafe_allow_html=True,
    )

    edited_pitch = st.text_area(
        "Pitch text (editable)",
        value=st.session_state.pitch_text,
        height=300,
        label_visibility="collapsed",
        key=f"pitch_{selected_id}",
    )
    st.session_state.pitch_text = edited_pitch

    st.markdown("<div class='slbl'>Export</div>", unsafe_allow_html=True)
    col_save, col_dl = st.columns(2, gap="small")

    with col_save:
        if st.button("Save to outputs/", use_container_width=True):
            pitch_to_save = edited_pitch.strip() or pitch_tmpl
            save_client_outputs(selected_id, row, pitch_to_save)
            st.success(f"Saved → outputs/m4/pitches/{selected_id}/")

    with col_dl:
        pitch_to_dl = edited_pitch.strip() or pitch_tmpl
        file_bytes  = generate_word(pitch_to_dl, row, selected_id)
        ext         = get_file_extension()
        mime        = (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if ext == "docx" else "text/html"
        )
        st.download_button(
            label="Download Word",
            data=file_bytes,
            file_name=f"pitch_{selected_id}.{ext}",
            mime=mime,
            use_container_width=True,
        )

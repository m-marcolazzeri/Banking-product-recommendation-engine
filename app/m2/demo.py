"""
demo.py — YourMoney Bank · Cross-Sell Module (M2)
==================================================
Standalone Streamlit dashboard for the Relationship Manager.

Prerequisites:
    python src/m2/train.py

Run (from project root):
    streamlit run app/m2/demo.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODELS_M2_DIR = PROJECT_ROOT / "models" / "m2"

st.set_page_config(
    page_title="YourMoney Bank · Portfolio Opportunities",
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

/* ── Streamlit widget overrides ── */
.stSelectbox > div > div {
    background: #111D2E !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 3px !important;
    color: #E2E8F0 !important;
}
hr { border: none !important; border-top: 1px solid rgba(255,255,255,0.07) !important; margin: 12px 0 !important; }

/* ── Page header ── */
.page-header {
    border-bottom: 1px solid rgba(255,255,255,0.07);
    padding: 16px 0 14px;
    margin-bottom: 20px;
    display: flex;
    align-items: baseline;
    justify-content: space-between;
}
.page-title { font-size: 18px; font-weight: 700; color: #E2E8F0; letter-spacing: -0.3px; }
.page-module { font-size: 11px; color: rgba(226,232,240,0.35); letter-spacing: 1.5px; text-transform: uppercase; }
.page-status {
    font-size: 10px; font-weight: 700; color: #3B82F6;
    border: 1px solid rgba(59,130,246,0.4); padding: 3px 10px;
    letter-spacing: 1px;
}

/* ── Section label ── */
.slbl {
    font-size: 9px; font-weight: 700; color: rgba(226,232,240,0.35);
    letter-spacing: 1.8px; text-transform: uppercase;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding-bottom: 6px; margin: 14px 0 10px 0;
}

/* ── Panel / card ── */
.panel {
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.08);
    padding: 14px 16px;
    margin-bottom: 8px;
}

/* ── Client header ── */
.client-id { font-size: 1.2rem; font-weight: 800; color: #E2E8F0; letter-spacing: 0.5px; }
.client-sub { font-size: 0.72rem; color: rgba(226,232,240,0.40); margin-top: 3px; }

/* ── KPI strip ── */
.kpi-strip { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.kpi-cell {
    flex: 1; min-width: 60px;
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.07);
    padding: 8px 10px; text-align: center;
}
.kpi-label { font-size: 9px; color: rgba(226,232,240,0.35); letter-spacing: 1.5px; text-transform: uppercase; display: block; }
.kpi-value { font-size: 1.0rem; font-weight: 700; color: #E2E8F0; display: block; margin-top: 4px; }

/* ── Detail table ── */
.detail-table { width: 100%; border-collapse: collapse; margin-bottom: 6px; }
.detail-table td { padding: 5px 0; font-size: 0.76rem; border-bottom: 1px solid rgba(255,255,255,0.05); }
.detail-label { color: rgba(226,232,240,0.40); width: 45%; }
.detail-value { color: #E2E8F0; font-weight: 600; }

/* ── Product tags ── */
.prod-tag {
    display: inline-block; padding: 2px 8px;
    font-size: 0.66rem; font-weight: 600; margin: 2px 3px 2px 0;
    letter-spacing: 0.3px;
}
.prod-owned  { background: rgba(34,197,94,0.08);  color: #22C55E; border: 1px solid rgba(34,197,94,0.25); }
.prod-missing{ background: rgba(239,68,68,0.08);  color: #EF4444; border: 1px solid rgba(239,68,68,0.25); }

/* ── Stat row ── */
.stat-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.75rem;
}
.stat-label { color: rgba(226,232,240,0.40); }
.stat-value  { color: #E2E8F0; font-weight: 600; }

/* ── Recommendation row ── */
.rec-row {
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.08);
    border-left: 3px solid rgba(255,255,255,0.10);
    padding: 12px 14px; margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: flex-start;
}
.rec-row-high   { border-left-color: #22C55E; }
.rec-row-medium { border-left-color: #F59E0B; }
.rec-row-low    { border-left-color: #EF4444; }

.rec-rank { font-size: 9px; color: rgba(226,232,240,0.35); font-weight: 700;
    letter-spacing: 1px; display: block; margin-bottom: 2px; }
.rec-name { font-size: 0.92rem; font-weight: 700; color: #E2E8F0; }
.rec-desc { font-size: 0.70rem; color: rgba(226,232,240,0.40); margin-top: 3px; }

/* ── Delta (primary metric) ── */
.delta-pos { font-size: 1.55rem; font-weight: 800; color: #22C55E; }
.delta-neg { font-size: 1.55rem; font-weight: 800; color: #EF4444; }
.delta-neu { font-size: 1.55rem; font-weight: 800; color: #F59E0B; }
.prob-secondary { font-size: 0.65rem; color: rgba(226,232,240,0.40); margin-top: 2px; }

/* ── Progress bar ── */
.bar-track { background: rgba(255,255,255,0.06); height: 3px; margin-top: 8px; }
.bar-fill  { height: 3px; }

/* ── Bundle rows ── */
.bundle-row {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    padding: 10px 14px; margin-bottom: 6px;
}
.bundle-product { font-size: 0.86rem; font-weight: 700; color: #E2E8F0; }
.bundle-detail  { font-size: 0.70rem; color: rgba(226,232,240,0.40); margin-top: 4px; }
.badge {
    display: inline-block; font-size: 9px; font-weight: 700;
    padding: 1px 7px; margin-left: 6px; letter-spacing: 0.5px;
}
.badge-lift { background: rgba(59,130,246,0.10); color: #3B82F6; border: 1px solid rgba(59,130,246,0.25); }
.badge-conf { background: rgba(245,158,11,0.10); color: #F59E0B; border: 1px solid rgba(245,158,11,0.25); }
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
    "Conto Corrente":             "Daily management: SEPA, debit card, mobile banking.",
    "Conto Deposito":             "Term savings at 3.5% or flexible at 2.0%. FITD €100K guarantee.",
    "Titoli":                     "Self-directed access to bonds, equities, mutual funds, ETFs.",
    "Veicoli":                    "TPL+, comprehensive, 24/7 assistance, telematics discount.",
    "Rischi Finanziari e Tutela": "CPI, PPI, home protection and legal assistance.",
    "Salute e Previdenza":        "Supplementary health, long-term care, PIP (tax deductible).",
    "Assicurazioni":              "Full access to the YourMoney Bank insurance portfolio.",
}

CAT_COLS = [
    "Genere", "Area Nascita", "Area Residenza",
    "Professione", "Stato Civile",
    "Reddito", "Patrimonio",
    "score_rischio_bin", "eta_fascia",
]


# ─────────────────────────────────────────────────────────────────────────────
# Resource loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_resources():
    errors = []

    demo_path = MODELS_M2_DIR / "demo_index.parquet"
    if not demo_path.exists():
        errors.append(
            f"Demo index not found: {demo_path}\n"
            "Run: python src/m2/train.py"
        )
        return None, {}, [], [], errors

    df       = pd.read_parquet(demo_path)
    id_index = df.set_index("Id Cliente")

    models = {}
    for prod in ALL_PRODUCTS:
        safe = prod.replace(" ", "_").replace("/", "_")
        path = MODELS_M2_DIR / f"{safe}.joblib"
        if path.exists():
            models[prod] = joblib.load(str(path))
        else:
            errors.append(f"Missing model: {path}")

    rules      = []
    rules_path = MODELS_M2_DIR / "association_rules.json"
    if rules_path.exists():
        with open(rules_path) as f:
            rules = json.load(f)
    else:
        errors.append(f"Association rules not found: {rules_path}")

    dummy_cols = []
    dc_path    = MODELS_M2_DIR / "dummy_cols.joblib"
    if dc_path.exists():
        dummy_cols = joblib.load(str(dc_path))

    return id_index, models, rules, dummy_cols, errors


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────
def predict_products(row: pd.Series, models: dict, owned_products: list[str]) -> list[dict]:
    """Estimate adoption probability for each product the client does not yet hold.

    The current portfolio is included as a feature — the key M2 differentiator
    over M1: P(adopt X | profile, behaviour, current portfolio).
    """
    owned_set = set(owned_products)
    base      = row.to_dict()

    for col in CAT_COLS:
        val = str(base.pop(col, None) or "N/D")
        base[f"{col}_{val}"] = 1

    recs = []
    for prod, artifact in models.items():
        if prod in owned_set:
            continue
        record = dict(base)
        for p in ALL_PRODUCTS:
            record[p] = 1 if p in owned_set else 0

        X = (
            pd.DataFrame([record])
            .reindex(columns=artifact["feature_cols"], fill_value=0)
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
        )
        prob = float(artifact["model"].predict_proba(X)[0, 1] * 100)
        recs.append({
            "product":        prod,
            "prob":           round(prob, 1),
            "adoption_mean":  round(artifact["adoption_rate"] * 100, 1),
        })

    recs.sort(key=lambda x: x["prob"], reverse=True)
    return recs


def get_bundle_suggestions(
    owned: set, not_owned: set, rules: list[dict], top_k: int = 3
) -> list[dict]:
    """Return association rules where the antecedent is fully owned and the
    consequent is a missing product."""
    seen, suggestions = set(), []
    for rule in rules:
        ante = set(rule["antecedent"])
        cons = rule["consequent"]
        if not ante.issubset(owned) or cons not in not_owned or cons in seen:
            continue
        seen.add(cons)
        suggestions.append({
            "consequent": cons,
            "antecedent": rule["antecedent"],
            "confidence": rule["confidence"],
            "lift":       rule["lift"],
        })
        if len(suggestions) >= top_k:
            break
    return suggestions


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def fmt_euro(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"€{v/1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"€{v/1_000:.0f}K"
    return f"€{v:.0f}"


def delta_color(delta: float) -> str:
    if delta >= 10:
        return "#22C55E"
    if delta >= 0:
        return "#F59E0B"
    return "#EF4444"


def delta_cls(delta: float) -> str:
    if delta >= 10:
        return "delta-pos"
    if delta >= 0:
        return "delta-neu"
    return "delta-neg"


# ─────────────────────────────────────────────────────────────────────────────
# Page header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div>
        <div class="page-title">Portfolio Opportunities</div>
        <div class="page-module">YourMoney Bank &nbsp;·&nbsp; M2 Cross-Sell</div>
    </div>
    <span class="page-status">MODEL ACTIVE</span>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading models and dataset…"):
    id_index, models, rules, dummy_cols, load_errors = load_resources()

if load_errors:
    for err in load_errors:
        st.error(err)
    st.stop()

col_search, col_mid, col_rec = st.columns([1, 1.1, 1.4], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
# LEFT: Client selection
# ─────────────────────────────────────────────────────────────────────────────
with col_search:
    st.markdown("<div class='slbl'>Select Client</div>", unsafe_allow_html=True)
    st.markdown(
        "<small style='color:rgba(226,232,240,0.25);font-size:0.68rem'>"
        "Type the first digits to filter</small>",
        unsafe_allow_html=True,
    )

    all_ids     = id_index.index.tolist()
    selected_id = st.selectbox("Client ID", options=all_ids, index=0, label_visibility="collapsed")

    st.markdown("<div class='slbl' style='margin-top:1.4rem'>Dataset</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='stat-row'><span class='stat-label'>Total clients</span>
    <span class='stat-value'>{len(id_index):,}</span></div>
    <div class='stat-row'><span class='stat-label'>Active models</span>
    <span class='stat-value'>{len(models)}</span></div>
    <div class='stat-row'><span class='stat-label'>Association rules</span>
    <span class='stat-value'>{len(rules):,}</span></div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load selected client row
# ─────────────────────────────────────────────────────────────────────────────
row = id_index.loc[selected_id]
cid = selected_id

# ─────────────────────────────────────────────────────────────────────────────
# CENTRE: Client profile
# ─────────────────────────────────────────────────────────────────────────────
with col_mid:
    eta        = int(row.get("Eta", 0))
    genere     = str(row.get("Genere", "—"))
    area_res   = str(row.get("Area Residenza", "—"))
    professione= str(row.get("Professione", "—"))
    reddito    = str(row.get("Reddito", "—"))
    stato      = str(row.get("Stato Civile", "—"))
    mesi       = int(row.get("Mesi Rapporto", 0) or 0)
    anni_cl    = round(mesi / 12, 1)
    pat_liq    = float(row.get("Patrimonio Liquido", 0) or 0)
    raccolta   = float(row.get("Raccolta Totale", 0) or 0)
    saldo      = float(row.get("Saldo CC", 0) or 0)
    spese      = float(row.get("Spese Medie Mensili", 0) or 0)

    st.markdown("<div class='slbl'>Client Profile</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="panel">
        <div class="client-id">{cid}</div>
        <div class="client-sub">{genere} &nbsp;·&nbsp; {area_res}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-strip">
        <div class="kpi-cell">
            <span class="kpi-label">Age</span>
            <span class="kpi-value">{eta} yrs</span>
        </div>
        <div class="kpi-cell">
            <span class="kpi-label">Liquid assets</span>
            <span class="kpi-value">{fmt_euro(pat_liq)}</span>
        </div>
        <div class="kpi-cell">
            <span class="kpi-label">AUM</span>
            <span class="kpi-value">{fmt_euro(raccolta)}</span>
        </div>
        <div class="kpi-cell">
            <span class="kpi-label">Current a/c</span>
            <span class="kpi-value">{fmt_euro(saldo)}</span>
        </div>
        <div class="kpi-cell">
            <span class="kpi-label">Avg spend/mo</span>
            <span class="kpi-value">{fmt_euro(spese)}</span>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Details</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <table class="detail-table">
        <tr><td class="detail-label">Occupation</td><td class="detail-value">{professione}</td></tr>
        <tr><td class="detail-label">Income band</td><td class="detail-value">{reddito}</td></tr>
        <tr><td class="detail-label">Marital status</td><td class="detail-value">{stato}</td></tr>
        <tr><td class="detail-label">Relationship tenure</td><td class="detail-value">{anni_cl:.0f} yrs</td></tr>
    </table>""", unsafe_allow_html=True)

    st.markdown("<div class='slbl'>Current Portfolio</div>", unsafe_allow_html=True)
    current_owned   = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 1]
    current_missing = [p for p in ALL_PRODUCTS if int(row.get(p, 0) or 0) == 0]

    owned_tags   = "".join(f"<span class='prod-tag prod-owned'>{p}</span>"   for p in current_owned)
    missing_tags = "".join(f"<span class='prod-tag prod-missing'>{p}</span>" for p in current_missing)

    st.markdown(
        f"<div style='margin-bottom:6px'>"
        f"<small style='color:rgba(226,232,240,0.25);font-size:0.65rem'>ACTIVE &nbsp;</small>"
        f"{owned_tags or '<i style=color:rgba(226,232,240,0.15);font-size:0.75rem>none</i>'}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div><small style='color:rgba(226,232,240,0.25);font-size:0.65rem'>MISSING &nbsp;</small>"
        f"{missing_tags or '<i style=color:rgba(226,232,240,0.15);font-size:0.75rem>all active</i>'}</div>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT: Recommendations
# ─────────────────────────────────────────────────────────────────────────────
with col_rec:
    owned_set   = set(current_owned)
    missing_set = set(current_missing)

    st.markdown("<div class='slbl'>Next Best Product — Ranking</div>", unsafe_allow_html=True)
    st.markdown(
        "<small style='color:rgba(226,232,240,0.30);font-size:0.68rem'>"
        "Adoption probability estimated from demographic profile, banking behaviour "
        "and current product portfolio. Delta = client score minus category average.</small>",
        unsafe_allow_html=True,
    )

    if not missing_set:
        st.success("Client already holds every available product.")
    elif not models:
        st.error("Models not loaded. Run: python src/m2/train.py")
    else:
        recs = predict_products(row, models, list(owned_set))

        for i, rec in enumerate(recs, 1):
            prod  = rec["product"]
            prob  = rec["prob"]
            avg   = rec["adoption_mean"]
            desc  = PRODUCT_DESC.get(prod, "")
            delta = prob - avg

            tier        = "high" if prob >= 60 else "medium" if prob >= 35 else "low"
            bar_color   = {"high": "#22C55E", "medium": "#F59E0B", "low": "#EF4444"}[tier]
            sign        = "+" if delta >= 0 else ""
            d_cls       = delta_cls(delta)
            d_col       = delta_color(delta)

            st.markdown(f"""
            <div class="rec-row rec-row-{tier}">
                <div style="flex:1">
                    <span class="rec-rank">#{i}</span>
                    <span class="rec-name">{prod}</span>
                    <div class="rec-desc">{desc}</div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{min(int(prob),100)}%;background:{bar_color}"></div>
                    </div>
                    <small style="color:rgba(226,232,240,0.30);font-size:0.62rem">
                        Category avg: {avg}%
                    </small>
                </div>
                <div style="text-align:right;padding-left:14px;min-width:72px">
                    <span class="{d_cls}">{sign}{delta:.1f}%</span>
                    <div class="prob-secondary">{prob:.1f}% adoption prob.</div>
                </div>
            </div>""", unsafe_allow_html=True)

        # ── Bundle suggestions ─────────────────────────────────────────────
        st.markdown(
            "<div class='slbl' style='margin-top:1.2rem'>"
            "Bundles — Clients with Similar Portfolio</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<small style='color:rgba(226,232,240,0.30);font-size:0.68rem'>"
            "Products frequently adopted by clients sharing the same base portfolio "
            "(association rules, lift &gt; 1).</small>",
            unsafe_allow_html=True,
        )

        bundles = get_bundle_suggestions(owned_set, missing_set, rules, top_k=3)

        if not bundles:
            st.markdown(
                "<small style='color:rgba(226,232,240,0.20)'>"
                "No relevant bundles for the current portfolio.</small>",
                unsafe_allow_html=True,
            )
        else:
            for b in bundles:
                cons     = b["consequent"]
                ante     = b["antecedent"]
                conf     = b["confidence"]
                lift     = b["lift"]
                ante_str = " + ".join(ante)

                st.markdown(f"""
                <div class="bundle-row">
                    <div class="bundle-product">
                        {cons}
                        <span class="badge badge-lift">lift {lift:.1f}×</span>
                        <span class="badge badge-conf">{conf:.0%} similar clients</span>
                    </div>
                    <div class="bundle-detail">
                        Clients holding <b style="color:#8BA8C8">{ante_str}</b>
                        frequently adopt this product.
                    </div>
                </div>""", unsafe_allow_html=True)

    st.markdown(
        "<br><small style='color:rgba(226,232,240,0.12);font-size:0.65rem'>"
        "M2 Cross-Sell &nbsp;·&nbsp; YourMoney Bank</small>",
        unsafe_allow_html=True,
    )

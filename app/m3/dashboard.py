"""
app/m3/dashboard.py — YourMoney Bank · Securities Pipeline (M3)
===============================================================
Standalone RM dashboard: investment propensity scoring, priority segmentation,
and M3a high-value investor KPIs.

Run (from project root):
    streamlit run app/m3/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from config import PROCESSED_M2, PROCESSED_M3, M3B_GLOBAL_AVG_PROPENSITY
from m3.pipeline import assign_segment, SEG_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
GLOBAL_AVG_PROPENSITY = M3B_GLOBAL_AVG_PROPENSITY

PRIORITY = {
    "VIP":            {"label": "VIP",           "color": "#D4A843", "order": 0},
    "Alta":           {"label": "High priority",  "color": "#EF4444", "order": 1},
    "Media":          {"label": "Medium priority","color": "#F59E0B", "order": 2},
    "Bassa":          {"label": "Low priority",   "color": "rgba(226,232,240,0.30)", "order": 3},
    "In portafoglio": {"label": "In portfolio",   "color": "#22C55E", "order": 4},
}

PRODOTTI_LABEL = {
    "Conto Corrente":             "Current Account",
    "Conto Deposito":             "Deposit Account",
    "Titoli":                     "Securities",
    "Veicoli":                    "Vehicle Insurance",
    "Rischi Finanziari e Tutela": "Financial Risk & Protection",
    "Salute e Previdenza":        "Health & Pension",
    "Assicurazioni":              "Insurance",
}

KEY_DIMS = [
    "Eta", "Professione", "Patrimonio Liquido",
    "Raccolta Totale", "Stato Civile", "Genere",
]


# ─────────────────────────────────────────────────────────────────────────────
# CSS — shared banking theme
# ─────────────────────────────────────────────────────────────────────────────
def inject_css() -> None:
    st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif !important;
}
.stApp { background-color: #0B1220 !important; color: #E2E8F0 !important; }
.block-container { padding: 0 1.8rem 2rem 1.8rem !important; max-width: none !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #0E1829 !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
    min-width: 220px !important;
    max-width: 220px !important;
}
[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
[data-testid="stSidebar"] .stRadio > label,
[data-testid="stSidebar"] .stMultiSelect > label {
    color: rgba(226,232,240,0.35) !important;
    font-size: 10px !important;
    letter-spacing: 1.2px !important;
    text-transform: uppercase !important;
}

/* ── Widgets ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: #111D2E !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 3px !important;
    color: #E2E8F0 !important;
}
.stRadio > div { gap: 0.2rem !important; }
.stRadio > div > label {
    padding: 0.32rem 0.6rem !important;
    background: #111D2E !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 3px !important;
    font-size: 0.80rem !important;
    margin-bottom: 2px !important;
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

/* ── Section label ── */
.slbl {
    font-size: 9px; font-weight: 700; color: rgba(226,232,240,0.35);
    letter-spacing: 1.8px; text-transform: uppercase;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding-bottom: 6px; margin: 14px 0 10px 0;
}

/* ── Profile table ── */
.pt { width:100%; border-collapse:collapse; font-size:13px; margin-bottom:8px; }
.pt td { padding: 8px 12px; border: 1px solid rgba(255,255,255,0.06); background: #111D2E; }
.pt .lbl { color: rgba(226,232,240,0.35); font-size: 10px; text-transform: uppercase;
           letter-spacing: 0.8px; white-space: nowrap; width: 1%; }
.pt .val { color: #E2E8F0; font-weight: 600; font-size: 14px; }

/* ── Chips ── */
.chip {
    display: inline-block; padding: 4px 10px; margin: 2px 3px;
    font-size: 11px; border: 1px solid;
}

/* ── Propensity / delta display ── */
.score-delta-pos { font-size: 2.0rem; font-weight: 800; color: #22C55E; }
.score-delta-neg { font-size: 2.0rem; font-weight: 800; color: #EF4444; }
.score-delta-neu { font-size: 2.0rem; font-weight: 800; color: #F59E0B; }
.score-secondary { font-size: 0.70rem; color: rgba(226,232,240,0.40); margin-top: 2px; }

/* ── Recommendation card ── */
.rcrd {
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.08);
    padding: 20px 22px; margin-bottom: 10px;
}

/* ── Benchmark card ── */
.bcrd {
    background: #111D2E;
    border: 1px solid rgba(255,255,255,0.07);
    padding: 12px 14px; text-align: center;
}

/* ── M3a investor KPI strip ── */
.inv-kpi-strip {
    display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0;
}
.inv-kpi-cell {
    flex: 1; min-width: 80px;
    background: rgba(59,130,246,0.06);
    border: 1px solid rgba(59,130,246,0.20);
    padding: 10px 12px; text-align: center;
}
.inv-kpi-lbl {
    font-size: 9px; color: rgba(59,130,246,0.7);
    letter-spacing: 1.4px; text-transform: uppercase; display: block;
}
.inv-kpi-val {
    font-size: 1.05rem; font-weight: 700; color: #E2E8F0; display: block; margin-top: 5px;
}
.inv-kpi-badge-hv {
    display: inline-block; margin-top: 6px;
    background: rgba(212,168,67,0.15); color: #D4A843;
    border: 1px solid rgba(212,168,67,0.35); font-size: 9px; font-weight: 700;
    letter-spacing: 1px; padding: 2px 8px;
}
.inv-kpi-badge-std {
    display: inline-block; margin-top: 6px;
    background: rgba(255,255,255,0.05); color: rgba(226,232,240,0.40);
    border: 1px solid rgba(255,255,255,0.10); font-size: 9px; font-weight: 700;
    letter-spacing: 1px; padding: 2px 8px;
}

/* ── Sidebar counts ── */
.scount { font-size: 11px; color: rgba(226,232,240,0.35); margin: 2px 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clients = pd.read_parquet(PROCESSED_M2 / "df_m2.parquet")
    scores  = pd.read_parquet(PROCESSED_M3 / "m3_scores.parquet")
    profile = pd.read_parquet(PROCESSED_M3 / "profile_table.parquet")

    inv_kpi  = pd.DataFrame()
    inv_path = PROCESSED_M3 / "titoli_aggregato_m3.parquet"
    if inv_path.exists():
        inv_kpi = pd.read_parquet(inv_path)[
            ["Id Cliente", "cv_totale", "comm_totale", "kpi_high_value"]
        ].copy()

    return clients, scores, profile, inv_kpi


# ─────────────────────────────────────────────────────────────────────────────
# Priority assignment (percentile rank within non-investors)
# ─────────────────────────────────────────────────────────────────────────────
def assign_priority(df: pd.DataFrame) -> pd.DataFrame:
    """
    Priority is assigned via intra-segment percentile rank (non-investors only),
    which avoids LightGBM score compression artefacts.

      VIP (any segment):          always VIP
      Non-investor, rank ≥ 80%:  High priority
      Non-investor, rank 40-80%: Medium priority
      Non-investor, rank < 40%:  Low priority
      Active investor:            In portfolio
    """
    df = df.copy()
    df["_rank"] = 0.0

    ni = df["flag_investitore"] == 0
    if ni.any():
        df.loc[ni, "_rank"] = df.loc[ni, "score_propensione"].rank(pct=True)

    def _p(r: pd.Series) -> str:
        if r["flag_vip"]:
            return "VIP"
        if not r["flag_investitore"]:
            rk = r["_rank"]
            if rk >= 0.80:
                return "Alta"
            if rk >= 0.40:
                return "Media"
            return "Bassa"
        return "In portafoglio"

    df["_priority"] = df.apply(_p, axis=1)
    df["_order"]    = df["_priority"].map(
        lambda p: PRIORITY.get(p, {"order": 9})["order"]
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Social proof benchmarks
# ─────────────────────────────────────────────────────────────────────────────
def get_social_proof(client: pd.Series, profile: pd.DataFrame) -> list[dict]:
    results = []
    for col in KEY_DIMS:
        if col not in client.index or col not in SEG_CONFIG:
            continue
        try:
            seg = assign_segment(pd.Series([client[col]]), SEG_CONFIG[col]).iloc[0]
        except Exception:
            continue
        if str(seg) in ("N/D", "nan", "None"):
            continue
        sub = profile[
            (profile["source_col"] == col) &
            (profile["segment_value"].astype(str) == str(seg))
        ]
        if sub.empty:
            continue
        r = sub.iloc[0]
        results.append({
            "dim":   col,
            "seg":   seg,
            "pen":   float(r["penetration_rate"]),
            "n_tot": int(r["n_totale"]),
            "n_inv": int(r["n_investitori"]),
        })
    return sorted(results, key=lambda x: x["pen"], reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# Recommendation text
# ─────────────────────────────────────────────────────────────────────────────
def build_rec(priority: str, flag_inv: int, proof: list[dict]) -> dict:
    proof_str = ""
    if proof:
        b = proof[0]
        proof_str = (
            f"{b['pen']:.0%} of clients with {b['dim'].lower()}: "
            f"{b['seg']} ({b['n_tot']:,} similar profiles) already hold Securities."
        )

    if priority == "VIP":
        return {
            "product":  "Wealth Management — priority contact",
            "context":  proof_str or "VIP client — handled by Senior RM.",
            "action":   "Contact the Senior RM to prepare a tailored proposal.",
            "channel":  "In-branch meeting or dedicated visit",
            "timing":   "Within 24 h",
        }

    if not flag_inv:
        if priority == "Alta":
            return {
                "product": "Securities proposal",
                "context": proof_str or "Client profile aligns closely with active investors.",
                "action":  "Propose opening a Securities portfolio at the next interaction.",
                "channel": "Direct call",
                "timing":  "Within 2 weeks",
            }
        if priority == "Media":
            return {
                "product": "Securities proposal",
                "context": proof_str or "Client shows latent interest in investment products.",
                "action":  "Include in the next contact cycle for a Securities proposal.",
                "channel": "Email + phone follow-up",
                "timing":  "Next month",
            }
        return {
            "product": "Securities awareness",
            "context": proof_str or "Lower propensity — educational approach before a direct proposal.",
            "action":  "Send informational material on investment products.",
            "channel": "Email / app notification",
            "timing":  "Next campaign",
        }

    return {
        "product": "Portfolio expansion",
        "context": "Active investor. Evaluate cross-sell opportunities.",
        "action":  "Propose Deposit Account (3.5% gross, 12 m) or Health & Pension (tax-deductible up to €5,164/yr).",
        "channel": "Courtesy call",
        "timing":  "Next contact cycle",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _val(v: object, prefix: str = "", suffix: str = "") -> str:
    try:
        return f"{prefix}{float(v):,.0f}{suffix}"
    except (TypeError, ValueError):
        return str(v) if v else "—"


def fmt_euro(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"€{v/1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"€{v/1_000:.0f}K"
    return f"€{v:.0f}"


def delta_cls(delta: float) -> str:
    if delta >= 0.08:
        return "score-delta-pos"
    if delta >= 0:
        return "score-delta-neu"
    return "score-delta-neg"


# ─────────────────────────────────────────────────────────────────────────────
# Render: client profile
# ─────────────────────────────────────────────────────────────────────────────
def render_profile(client: pd.Series) -> None:
    st.markdown("<div class='slbl'>Client Profile</div>", unsafe_allow_html=True)

    anag = [
        ("Age",              _val(client.get("Eta"), suffix=" yrs")),
        ("Gender",           str(client.get("Genere", "—"))),
        ("Region",           str(client.get("Area Residenza", "—"))),
        ("Relationship",     _val((client.get("Mesi Rapporto") or 0) / 12, suffix=" yrs")),
        ("Occupation",       str(client.get("Professione", "—"))),
        ("Marital status",   str(client.get("Stato Civile", "—"))),
    ]
    fin = [
        ("Liquid assets",    _val(client.get("Patrimonio Liquido"),     prefix="€")),
        ("AUM",              _val(client.get("Raccolta Totale"),         prefix="€")),
        ("Current a/c",      _val(client.get("Saldo CC"),                prefix="€")),
        ("Monthly income",   _val(client.get("Stipendio Medio Mensile"), prefix="€", suffix="/mo")),
    ]

    def _tbl(rows: list) -> str:
        tds = "".join(
            f"<tr><td class='lbl'>{l}</td><td class='val'>{v}</td></tr>"
            for l, v in rows
        )
        return f"<table class='pt'>{tds}</table>"

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(_tbl(anag), unsafe_allow_html=True)
    with c2:
        st.markdown(_tbl(fin), unsafe_allow_html=True)

    st.markdown("<div class='slbl' style='margin-top:14px'>Active Products</div>", unsafe_allow_html=True)
    chips = []
    for prod, label in PRODOTTI_LABEL.items():
        if prod not in client.index:
            continue
        has = int(client.get(prod, 0)) == 1
        col = "#22C55E" if has else "rgba(226,232,240,0.20)"
        bg  = "rgba(34,197,94,0.08)" if has else "rgba(255,255,255,0.02)"
        sym = "✓" if has else "–"
        chips.append(
            f"<span class='chip' style='color:{col};border-color:{col};background:{bg}'>"
            f"{sym} {label}</span>"
        )
    st.markdown("".join(chips), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Render: M3a investor KPIs (shown only for active investors)
# ─────────────────────────────────────────────────────────────────────────────
def render_investor_kpis(client: pd.Series) -> None:
    prob_hv = float(client.get("prob_high_value", 0) or 0)
    cv_tot  = float(client.get("cv_totale", 0) or 0)
    comm_t  = float(client.get("comm_totale", 0) or 0)
    kpi_hv  = int(client.get("kpi_high_value", 0) or 0)

    badge = (
        "<span class='inv-kpi-badge-hv'>HIGH VALUE</span>"
        if kpi_hv else
        "<span class='inv-kpi-badge-std'>STANDARD</span>"
    )

    st.markdown("<div class='slbl'>Investor Profile (M3a)</div>", unsafe_allow_html=True)
    st.markdown(f"""
<div class="inv-kpi-strip">
  <div class="inv-kpi-cell">
    <span class="inv-kpi-lbl">M3a Score</span>
    <span class="inv-kpi-val">{prob_hv:.0%}</span>
    {badge}
  </div>
  <div class="inv-kpi-cell">
    <span class="inv-kpi-lbl">Portfolio value</span>
    <span class="inv-kpi-val">{fmt_euro(cv_tot)}</span>
  </div>
  <div class="inv-kpi-cell">
    <span class="inv-kpi-lbl">Total commissions</span>
    <span class="inv-kpi-val">{fmt_euro(comm_t)}</span>
  </div>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Render: propensity score with delta
# ─────────────────────────────────────────────────────────────────────────────
def render_score(client: pd.Series, flag_inv: int) -> None:
    st.markdown("<div class='slbl'>Propensity Score</div>", unsafe_allow_html=True)

    score = float(client.get("score_propensione", 0) or 0)
    delta = score - GLOBAL_AVG_PROPENSITY
    sign  = "+" if delta >= 0 else ""
    cls   = delta_cls(delta)

    if flag_inv:
        note = "Client is an active investor."
    else:
        note = f"Global average: {GLOBAL_AVG_PROPENSITY:.0%}"

    st.markdown(f"""
<div style="margin-bottom:14px">
    <span class="{cls}">{sign}{delta*100:.1f}%</span>
    <div class="score-secondary">{score*100:.1f}% absolute propensity &nbsp;·&nbsp; {note}</div>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Render: commercial recommendation
# ─────────────────────────────────────────────────────────────────────────────
def render_rec(rec: dict, priority: str) -> None:
    st.markdown("<div class='slbl'>Recommendation</div>", unsafe_allow_html=True)

    cfg   = PRIORITY.get(priority, {"color": "#3B82F6", "label": priority})
    color = cfg["color"]
    badge = (
        f"<span style='background:{color}22;color:{color};border:1px solid {color};"
        f"padding:3px 11px;font-size:10px;font-weight:700;letter-spacing:.8px'>"
        f"{cfg['label'].upper()}</span>"
    )

    st.markdown(f"""
<div class='rcrd' style='border-left:3px solid {color}'>
  <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:10px'>
    <span style='font-size:16px;font-weight:700;color:#E2E8F0'>{rec['product']}</span>
    {badge}
  </div>
  <p style='font-size:13px;color:rgba(226,232,240,0.60);margin:0 0 14px'>{rec['context']}</p>
  <div style='border-top:1px solid rgba(255,255,255,0.06);padding-top:12px'>
    <p style='font-size:13px;color:#E2E8F0;margin:0 0 8px'><b>Action:</b> {rec['action']}</p>
    <p style='font-size:12px;color:rgba(226,232,240,0.40);margin:0'>
      <b style='color:rgba(226,232,240,0.60)'>Channel:</b> {rec['channel']}
      &nbsp;·&nbsp;
      <b style='color:rgba(226,232,240,0.60)'>Timing:</b> {rec['timing']}
    </p>
  </div>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Render: segment benchmarks
# ─────────────────────────────────────────────────────────────────────────────
def render_benchmark(proof: list[dict]) -> None:
    if not proof:
        return
    st.markdown("<div class='slbl'>Segment Benchmarks</div>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:12px;color:rgba(226,232,240,0.30);margin:-4px 0 12px'>"
        "Share of clients with a similar profile already holding Securities</p>",
        unsafe_allow_html=True,
    )
    cols = st.columns(min(len(proof), 4))
    for col_ui, d in zip(cols, proof[:4]):
        col_ui.markdown(
            f"<div class='bcrd'>"
            f"<div style='font-size:10px;color:rgba(226,232,240,0.35);text-transform:uppercase;"
            f"letter-spacing:.8px;margin-bottom:6px'>{d['dim']}</div>"
            f"<div style='font-size:24px;font-weight:700;color:#3B82F6'>{d['pen']:.0%}</div>"
            f"<div style='font-size:11px;color:rgba(226,232,240,0.35);margin-top:4px'>"
            f"{d['n_inv']:,} / {d['n_tot']:,} profiles</div>"
            f"<div style='font-size:10px;color:rgba(226,232,240,0.22);margin-top:3px'>{d['seg']}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    st.set_page_config(
        page_title="YourMoney Bank — Securities Pipeline",
        page_icon="◈",
        layout="wide",
    )
    inject_css()

    st.markdown("""
<div class="page-header">
    <div>
        <div class="page-title">Securities Pipeline</div>
        <div class="page-module">YourMoney Bank &nbsp;·&nbsp; M3 Investment Propensity</div>
    </div>
</div>""", unsafe_allow_html=True)

    try:
        clients, scores, profile, inv_kpi = load_all()
    except FileNotFoundError as e:
        st.error(
            f"File not found: {e}\n\n"
            "Run first: `python src/m3/pipeline.py --step all`"
        )
        st.stop()

    df = clients.merge(scores, on="Id Cliente", how="left")
    df["score_propensione"] = df["score_propensione"].fillna(0)
    df["flag_investitore"]  = df["flag_investitore"].fillna(0).astype(int)
    df["flag_vip"]          = df["flag_vip"].fillna(0).astype(int)

    if not inv_kpi.empty:
        df = df.merge(inv_kpi, on="Id Cliente", how="left")

    df = assign_priority(df)

    counts = df["_priority"].value_counts()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            "<p style='font-size:10px;letter-spacing:1.4px;text-transform:uppercase;"
            "color:rgba(226,232,240,0.30);border-bottom:1px solid rgba(255,255,255,0.06);"
            "padding-bottom:8px;margin-bottom:12px'>Filters</p>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<p style='font-size:10px;text-transform:uppercase;letter-spacing:1px;"
            "color:rgba(226,232,240,0.28);margin-bottom:6px'>Portfolio overview</p>",
            unsafe_allow_html=True,
        )
        for pkey in ["VIP", "Alta", "Media", "Bassa", "In portafoglio"]:
            if pkey in counts:
                cfg = PRIORITY[pkey]
                st.markdown(
                    f"<p class='scount'>"
                    f"<span style='color:{cfg['color']};font-weight:600'>"
                    f"{counts[pkey]:,}</span> {cfg['label']}</p>",
                    unsafe_allow_html=True,
                )

        st.markdown("<hr>", unsafe_allow_html=True)

        vista = st.radio(
            "Show",
            ["All", "Non-investors", "Active investors", "VIP only"],
            index=0,
        )

        prio_options = [
            "High priority", "Medium priority", "Low priority",
            "In portfolio", "VIP",
        ]
        prio_map_rev = {
            "High priority":   "Alta",
            "Medium priority": "Media",
            "Low priority":    "Bassa",
            "In portfolio":    "In portafoglio",
            "VIP":             "VIP",
        }
        prio_sel = st.multiselect(
            "Filter by priority", prio_options, default=[], placeholder="All"
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        filtered = df.copy()
        if vista == "Non-investors":
            filtered = filtered[filtered["flag_investitore"] == 0]
        elif vista == "Active investors":
            filtered = filtered[filtered["flag_investitore"] == 1]
        elif vista == "VIP only":
            filtered = filtered[filtered["flag_vip"] == 1]
        if prio_sel:
            keys = [prio_map_rev[p] for p in prio_sel]
            filtered = filtered[filtered["_priority"].isin(keys)]

        filtered = filtered.sort_values(
            ["_order", "score_propensione"], ascending=[True, False]
        )

        n_total   = len(filtered)
        MAX_LIST  = 500
        show_all  = filtered.head(MAX_LIST)

        if filtered.empty:
            st.warning("No clients match the current filters.")
            st.stop()

        if n_total > MAX_LIST:
            st.markdown(
                f"<p style='font-size:11px;color:rgba(226,232,240,0.35);margin:0 0 4px'>"
                f"{n_total:,} clients found</p>"
                f"<p style='font-size:11px;color:#F59E0B;margin:0 0 8px'>"
                f"⚠ List capped at {MAX_LIST} — add filters to narrow down.</p>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<p style='font-size:11px;color:rgba(226,232,240,0.35);margin:0 0 8px'>"
                f"{n_total:,} client{'s' if n_total != 1 else ''}</p>",
                unsafe_allow_html=True,
            )

        ICONS_P = {
            "VIP": "★", "Alta": "●", "Media": "◆",
            "Bassa": "○", "In portafoglio": "◎",
        }
        label_map: dict[int, str] = {
            int(r["Id Cliente"]): (
                f"{ICONS_P.get(r['_priority'], '○')} #{int(r['Id Cliente'])}"
                f"  —  {PRIORITY.get(r['_priority'], {}).get('label', r['_priority'])}"
            )
            for _, r in show_all.iterrows()
        }

        selected_id = st.selectbox(
            "Select client",
            show_all["Id Cliente"].tolist(),
            format_func=lambda cid: label_map.get(int(cid), f"#{cid}"),
        )

        st.markdown(
            "<p style='font-size:10px;color:rgba(226,232,240,0.15);text-align:center;"
            "border-top:1px solid rgba(255,255,255,0.05);padding-top:10px;margin-top:16px'>"
            "YourMoney Bank · M3 Securities Pipeline</p>",
            unsafe_allow_html=True,
        )

    # ── Selected client ───────────────────────────────────────────────────────
    row      = df[df["Id Cliente"] == selected_id].iloc[0]
    flag_inv = int(row["flag_investitore"])
    flag_vip = int(row["flag_vip"])
    priority = str(row["_priority"])
    proof    = get_social_proof(row, profile)
    rec      = build_rec(priority, flag_inv, proof)
    cfg      = PRIORITY.get(priority, {"color": "#3B82F6", "label": priority})

    # ── Client header ─────────────────────────────────────────────────────────
    h1, h2 = st.columns([3, 1])
    with h1:
        status = "Active investor" if flag_inv else "Non-investor"
        vip    = " · VIP" if flag_vip else ""
        st.markdown(
            f"<h2 style='margin:0;font-size:20px;font-weight:700;color:#E2E8F0'>"
            f"Client <code style='font-size:18px'>#{selected_id}</code></h2>"
            f"<p style='color:rgba(226,232,240,0.40);font-size:12px;margin-top:4px'>"
            f"{status}{vip}</p>",
            unsafe_allow_html=True,
        )
    with h2:
        c = cfg["color"]
        st.markdown(
            f"<div style='background:{c}18;border:1px solid {c};padding:10px 16px;"
            f"text-align:center;margin-top:8px'>"
            f"<span style='color:{c};font-weight:700;font-size:11px;letter-spacing:.8px'>"
            f"{cfg['label'].upper()}</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 1], gap="large")
    with col_l:
        render_profile(row)
        # M3a KPI block — visible only for active investors
        if flag_inv and not inv_kpi.empty:
            render_investor_kpis(row)

    with col_r:
        render_score(row, flag_inv)
        render_rec(rec, priority)
        render_benchmark(proof)


if __name__ == "__main__":
    main()

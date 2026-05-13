"""
generate_demo_data.py — YourMoney Bank · Demo Data Generator
=============================================================
Generates 500 synthetic clients with realistic distributions, scores them
through the trained M2 models, and saves all parquet files needed by the
dashboards. No real client data is used at any point.

Run (from project root):
    python generate_demo_data.py

Output files:
    models/m2/demo_index.parquet              ← M2 standalone dashboard
    data/processed/m2/df_m2.parquet           ← M3 / M4 client base
    data/processed/m3/m3_scores.parquet
    data/processed/m3/profile_table.parquet
    data/processed/m3/titoli_aggregato_m3.parquet
    data/processed/m4/pitch_table.parquet

After running, launch the unified dashboard:
    streamlit run app/main.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

# Suppress sklearn parallel warnings in subprocesses (must be set before any sklearn import)
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.*", category=UserWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

SEED = 42
N    = 500
rng  = np.random.default_rng(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
MODELS_M1 = ROOT / "models" / "m1"
MODELS_M2 = ROOT / "models" / "m2"
PROC_M2   = ROOT / "data" / "processed" / "m2"
PROC_M3   = ROOT / "data" / "processed" / "m3"
PROC_M4   = ROOT / "data" / "processed" / "m4"

for p in [MODELS_M2, PROC_M2, PROC_M3, PROC_M4]:
    p.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants — must match training schema exactly
# ─────────────────────────────────────────────────────────────────────────────
ALL_PRODUCTS = [
    "Conto Corrente", "Conto Deposito", "Titoli",
    "Veicoli", "Rischi Finanziari e Tutela", "Salute e Previdenza",
    "Assicurazioni",
]

CAT_COLS = [
    "Genere", "Area Nascita", "Area Residenza",
    "Professione", "Stato Civile",
    "Reddito", "Patrimonio",
    "score_rischio_bin", "eta_fascia",
]

# Adoption base rates (calibrated to be realistic)
BASE_RATES: dict[str, float] = {
    "Conto Corrente":             0.88,
    "Conto Deposito":             0.38,
    "Titoli":                     0.16,
    "Veicoli":                    0.31,
    "Rischi Finanziari e Tutela": 0.24,
    "Salute e Previdenza":        0.19,
    "Assicurazioni":              0.33,
}

# M2 column names in pitch_table
M2_COLS: dict[str, str] = {
    prod: f"m2_{prod.lower().replace(' ', '_').replace('/', '_')}"
    for prod in ALL_PRODUCTS
}

# Archetype pitch templates (Italian — letter content stays in the client's language)
PITCH_TEMPLATES: dict[str, str] = {
    "Risparmiatore Prudente": (
        "Gentile Cliente,\n\n"
        "in qualità di suo Relationship Manager, desidero presentarle un'opportunità "
        "pensata per chi, come lei, tiene alla solidità e alla sicurezza del proprio patrimonio.\n\n"
        "Il nostro {prodotto} le offre rendimenti garantiti con la massima tutela del capitale. "
        "Con il Fondo Interbancario di Tutela dei Depositi, il suo risparmio è protetto fino a €100.000.\n\n"
        "Sarei lieto di illustrarle i dettagli in una breve chiamata o direttamente in filiale.\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
    "Investitore Attivo": (
        "Gentile Cliente,\n\n"
        "visti i suoi ottimi risultati di portafoglio, ho individuato per lei un'opportunità "
        "per rafforzare ulteriormente la diversificazione e ottimizzare il rendimento atteso.\n\n"
        "Il {prodotto} si integra perfettamente con il suo profilo di rischio e gli obiettivi "
        "di lungo periodo che abbiamo condiviso.\n\n"
        "La contatto nei prossimi giorni per un approfondimento.\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
    "Professionista Benestante": (
        "Gentile Cliente,\n\n"
        "le scrivo per presentarle una soluzione esclusiva, riservata ai professionisti "
        "che cercano efficienza fiscale e rendimenti su misura.\n\n"
        "Il {prodotto} combina ottimizzazione del patrimonio e deducibilità fiscale, "
        "con un servizio dedicato e totale riservatezza.\n\n"
        "Possiamo fissare un incontro riservato quando preferisce.\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
    "Cliente Inerte": (
        "Gentile Cliente,\n\n"
        "desidero aggiornarla su un'opportunità semplice e immediata disponibile per lei.\n\n"
        "Il {prodotto} non richiede alcuna gestione da parte sua: attivazione rapida, "
        "zero pensieri e un vantaggio concreto fin dal primo giorno.\n\n"
        "Se desidera maggiori informazioni, sono a sua completa disposizione.\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
    "Giovane Digitale": (
        "Ciao,\n\n"
        "ho pensato a una soluzione perfetta per i tuoi obiettivi futuri.\n\n"
        "Il {prodotto} ti permette di iniziare in pochi minuti direttamente dall'app, "
        "con flessibilità totale e rendimenti che crescono insieme ai tuoi risparmi.\n\n"
        "Scrivimi quando vuoi — sono qui per aiutarti.\n\n"
        "A presto,\n[NOME_RM]\n[DATA]"
    ),
    "Pensionato Benestante": (
        "Gentile Cliente,\n\n"
        "desidero presentarle una soluzione pensata per garantire serenità e sicurezza "
        "nel lungo periodo, senza alcuna preoccupazione gestionale.\n\n"
        "Il {prodotto} è pensato per chi, come lei, desidera che il proprio patrimonio "
        "lavori in modo tranquillo e affidabile, con la certezza di averci come punto di riferimento.\n\n"
        "Sono a sua disposizione per un incontro in filiale quando preferisce.\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
    "Famiglia Consolidata": (
        "Gentile Cliente,\n\n"
        "pensando alla sua famiglia e al futuro che state costruendo insieme, "
        "ho individuato una soluzione che unisce protezione e rendimento.\n\n"
        "Il {prodotto} offre una copertura completa per i momenti che contano, "
        "con un piano flessibile adatto alle esigenze di tutta la famiglia.\n\n"
        "Sarò lieto di presentarle le opzioni disponibili.\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
    "Imprenditore": (
        "Gentile Cliente,\n\n"
        "le propongo una soluzione ad alto impatto per ottimizzare la liquidità aziendale "
        "e massimizzare il ritorno sul capitale disponibile.\n\n"
        "Il {prodotto} è progettato per chi, come lei, ha bisogno di flessibilità operativa "
        "e rendimenti concreti, senza rinunciare alla liquidità quando serve.\n\n"
        "Possiamo vederci questa settimana per un'analisi rapida?\n\n"
        "Cordiali saluti,\n[NOME_RM]\n[DATA]"
    ),
}

CHANNEL_MAP: dict[str, str] = {
    "Risparmiatore Prudente":    "filiale",
    "Investitore Attivo":        "chiamata",
    "Professionista Benestante": "filiale",
    "Cliente Inerte":            "email",
    "Giovane Digitale":          "app",
    "Pensionato Benestante":     "filiale",
    "Famiglia Consolidata":      "filiale",
    "Imprenditore":              "chiamata",
}


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Generate base demographics
# ─────────────────────────────────────────────────────────────────────────────
print("Step 1/6 — Generating synthetic client demographics…")

ids = list(range(10_001, 10_001 + N))

eta    = rng.integers(22, 79, size=N)
genere = rng.choice(["M", "F"], size=N, p=[0.54, 0.46])

aree           = ["NORD", "CENTRO", "SUD", "ISOLE"]
area_nascita   = rng.choice(aree, size=N, p=[0.44, 0.22, 0.26, 0.08])
area_residenza = rng.choice(aree, size=N, p=[0.46, 0.22, 0.24, 0.08])

professioni = [
    "IMPIEGATO/A", "PENSIONATO/A", "OPERAIO/A",
    "LIBERO PROFESSIONISTA", "IMPRENDITORE/A",
    "CASALINGA/O", "STUDENTE", "DIRIGENTE",
]
prof_w      = [0.32, 0.20, 0.14, 0.11, 0.08, 0.06, 0.05, 0.04]
professione = rng.choice(professioni, size=N, p=prof_w)

# Age-consistent overrides
professione = np.where(eta < 25, "STUDENTE", professione)
professione = np.where(
    (eta >= 65) & ~np.isin(professione, ["IMPRENDITORE/A", "LIBERO PROFESSIONISTA"]),
    "PENSIONATO/A",
    professione,
)

stati        = ["CONIUGATO_A", "CELIBE/NUBILE", "DIVORZIATO_A", "VEDOVO_A"]
stato_civile = rng.choice(stati, size=N, p=[0.48, 0.31, 0.13, 0.08])
stato_civile = np.where(eta < 25, "CELIBE/NUBILE", stato_civile)
stato_civile = np.where(eta >= 70, rng.choice(["CONIUGATO_A", "VEDOVO_A"], size=N, p=[0.55, 0.45]), stato_civile)

redditi       = ["<15K", "15K-28K", "28K-55K", "55K-75K", ">75K"]
reddito_probs = [0.10, 0.25, 0.36, 0.19, 0.10]
reddito       = rng.choice(redditi, size=N, p=reddito_probs)

# Increase income for high-status professions
reddito = np.where(
    np.isin(professione, ["DIRIGENTE", "IMPRENDITORE/A"]) & np.isin(reddito, ["<15K", "15K-28K"]),
    rng.choice(["28K-55K", "55K-75K", ">75K"], size=N, p=[0.4, 0.35, 0.25]),
    reddito,
)

# Reddito index for numeric mapping
reddito_mid = np.array([10_000, 21_500, 41_500, 65_000, 100_000])
reddito_idx = np.array([redditi.index(r) for r in reddito])

# Financial variables
pat_liq            = np.maximum(0, reddito_mid[reddito_idx] * 2.5 * rng.lognormal(0, 0.7, N))
pat_liq            = np.round(pat_liq, -2)
pat_partecipazioni = np.where(rng.random(N) < 0.15, pat_liq * rng.uniform(0.1, 0.5, N), 0.0)
pat_immobili       = np.where(rng.random(N) < 0.55, rng.lognormal(11.5, 0.6, N), 0.0)
num_immobili       = np.where(pat_immobili > 0, rng.integers(1, 4, N), 0)
classe_eventi      = rng.choice([0, 1, 2], size=N, p=[0.80, 0.15, 0.05])
score_rischio_vals = ["A", "B", "C", "D", "E", "F", ""]
score_rischio      = rng.choice(score_rischio_vals, size=N, p=[0.12, 0.22, 0.28, 0.20, 0.10, 0.05, 0.03])
mesi_rapporto      = rng.integers(1, 241, size=N)
raccolta           = pat_liq * rng.uniform(0.8, 1.4, N)
saldo_cc           = raccolta * rng.uniform(0.05, 0.30, N)
spese_mensili      = (reddito_mid[reddito_idx] / 12) * rng.uniform(0.3, 0.8, N)
stipendio_medio    = (reddito_mid[reddito_idx] / 12) * rng.uniform(0.7, 1.3, N)

# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Derived features (must match pipeline conventions)
# ─────────────────────────────────────────────────────────────────────────────
# NOTE: These binning functions use simplified boundaries to produce plausible
# segment labels for synthetic clients. They are intentionally coarser than the
# boundaries in src/m3/pipeline.py's SEG_CONFIG (which uses real training data).
# Demo segment labels are for display only and will not match real pipeline output.
def _eta_fascia(e: int) -> str:
    if e <= 30: return "18-30"
    if e <= 45: return "31-45"
    if e <= 60: return "46-60"
    return "61+"

def _score_bin(s: str) -> str:
    return {"A": "A-B", "B": "A-B", "C": "C-D", "D": "C-D",
            "E": "E-F", "F": "E-F", "": "N/D"}.get(s, "N/D")

def _pat_bin(p: float) -> str:
    if p < 20_000:  return "BASSO"
    if p < 100_000: return "MEDIO"
    return "ALTO"

eta_fascia        = np.array([_eta_fascia(e)    for e in eta])
score_rischio_bin = np.array([_score_bin(s)     for s in score_rischio])
patrimonio_bin    = np.array([_pat_bin(p)        for p in pat_liq])

# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Product ownership (correlated with demographics)
# ─────────────────────────────────────────────────────────────────────────────
high_income = np.isin(reddito, ["55K-75K", ">75K"])
high_pat    = pat_liq > 80_000

prod_flags: dict[str, np.ndarray] = {}
for prod, base_rate in BASE_RATES.items():
    p = np.full(N, base_rate, dtype=float)
    if prod in ("Titoli", "Conto Deposito"):
        p = np.where(high_income | high_pat, p + 0.15, p)
    if prod == "Salute e Previdenza":
        p = np.where(eta > 50, p + 0.10, p)
    if prod == "Veicoli":
        p = np.where(eta < 28, p - 0.12, p)
    if prod == "Conto Corrente":
        p = np.where(mesi_rapporto > 12, p + 0.05, p)
    p = np.clip(p, 0.02, 0.96)
    prod_flags[prod] = (rng.random(N) < p).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# Build base DataFrame
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "Id Cliente":               ids,
    "Eta":                      eta,
    "Genere":                   genere,
    "Area Nascita":             area_nascita,
    "Area Residenza":           area_residenza,
    "Professione":              professione,
    "Stato Civile":             stato_civile,
    "Reddito":                  reddito,
    "Patrimonio Liquido":       pat_liq,
    "Patrimonio Partecipazioni":pat_partecipazioni,
    "Patrimonio Immobili":      pat_immobili,
    "Num Immobili":             num_immobili,
    "Classe Eventi Negativi":   classe_eventi,
    "Score rischio":            score_rischio,
    "Mesi Rapporto":            mesi_rapporto,
    "Raccolta Totale":          np.round(raccolta, 2),
    "Saldo CC":                 np.round(saldo_cc, 2),
    "Spese Medie Mensili":      np.round(spese_mensili, 2),
    "Stipendio Medio Mensile":  np.round(stipendio_medio, 2),
    "eta_fascia":               eta_fascia,
    "score_rischio_bin":        score_rischio_bin,
    "Patrimonio":               patrimonio_bin,
    **prod_flags,
})

# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — M2 scoring (use trained models; synthetic fallback if missing)
# ─────────────────────────────────────────────────────────────────────────────
print("Step 2/6 — Scoring clients through M2 models…")

m2_models: dict[str, dict] = {}
for prod in ALL_PRODUCTS:
    safe = prod.replace(" ", "_").replace("/", "_")
    path = MODELS_M2 / f"{safe}.joblib"
    if path.exists():
        m2_models[prod] = joblib.load(str(path))

if m2_models:
    print(f"  Loaded {len(m2_models)} M2 model(s). Running inference on {N} clients…")
else:
    print("  WARNING: no M2 models found in models/m2/ — using synthetic scores.")
    print("  Run `python src/m2/train.py` to generate real models.")

# Initialise score arrays
m2_score_arrays: dict[str, np.ndarray] = {
    col: np.zeros(N) for col in M2_COLS.values()
}

if m2_models:
    for i, row in df.iterrows():
        owned_set = {p for p in ALL_PRODUCTS if int(row.get(p, 0)) == 1}

        # Manual one-hot encode CAT_COLS (mirrors predict_products in demo.py)
        base = row.to_dict()
        for col in CAT_COLS:
            val = str(base.pop(col, None) or "N/D")
            base[f"{col}_{val}"] = 1

        for prod, artifact in m2_models.items():
            out_col = M2_COLS[prod]
            if prod in owned_set:
                m2_score_arrays[out_col][i] = 0.0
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
            prob = float(artifact["model"].predict_proba(X)[0, 1])
            m2_score_arrays[out_col][i] = round(prob, 4)

    if (i + 1) % 100 == 0 or i == N - 1:
        print(f"  {i + 1}/{N} clients scored", end="\r")
    print()

else:
    # Synthetic fallback: plausible scores correlated with demographics
    for prod in ALL_PRODUCTS:
        col        = M2_COLS[prod]
        base_score = BASE_RATES[prod] * rng.lognormal(0, 0.5, N)
        base_score = np.where(prod_flags[prod] == 1, 0.0, base_score)
        m2_score_arrays[col] = np.clip(base_score, 0.0, 0.99)

for col, vals in m2_score_arrays.items():
    df[col] = vals

# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Save M2 parquets
# ─────────────────────────────────────────────────────────────────────────────
print("Step 3/6 — Saving M2 parquets…")
df.to_parquet(PROC_M2 / "df_m2.parquet",         index=False)
df.to_parquet(MODELS_M2 / "demo_index.parquet",   index=False)
print(f"  ✓ data/processed/m2/df_m2.parquet")
print(f"  ✓ models/m2/demo_index.parquet")

# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — M3: propensity scores + investor flags
# ─────────────────────────────────────────────────────────────────────────────
print("Step 4/6 — Generating M3 scores and investor KPIs…")

flag_investitore = df["Titoli"].values.copy().astype(int)
total_wealth     = pat_liq + pat_immobili
flag_vip         = (total_wealth >= 1_000_000).astype(int)  # matches apply_vip_threshold in src/m3/pipeline.py

# Propensity score: multi-factor synthetic signal correlated with real drivers
income_score = reddito_idx / 4.0
age_score    = 1.0 - np.abs(eta - 45) / 45.0
pat_score    = np.clip(np.log1p(pat_liq) / np.log1p(pat_liq.max() + 1), 0, 1)
prof_bonus   = np.where(
    np.isin(professione, ["IMPRENDITORE/A", "DIRIGENTE", "LIBERO PROFESSIONISTA"]),
    0.15, 0.0,
)
score_raw        = 0.35 * income_score + 0.25 * age_score + 0.30 * pat_score + 0.10 * prof_bonus
score_raw       += rng.normal(0, 0.04, N)
score_propensione = np.clip(score_raw, 0.02, 0.98)

# M3a: high-value investor score (only meaningful for investors)
prob_high_value = np.where(
    flag_investitore == 1,
    np.clip(pat_score * rng.lognormal(0, 0.35, N), 0.02, 0.98),
    0.0,
)

m3_scores = pd.DataFrame({
    "Id Cliente":        df["Id Cliente"],
    "score_propensione": np.round(score_propensione, 4),
    "flag_investitore":  flag_investitore,
    "flag_vip":          flag_vip,
    "prob_high_value":   np.round(prob_high_value, 4),
})

# Profile table: investment penetration rate by segment
KEY_DIMS_MAP: dict[str, np.ndarray] = {
    "Eta":               eta_fascia,
    "Professione":       professione,
    "Patrimonio Liquido": patrimonio_bin,
    "Raccolta Totale":   patrimonio_bin,
    "Stato Civile":      stato_civile,
    "Genere":            genere,
}
profile_rows = []
for dim_name, dim_vals in KEY_DIMS_MAP.items():
    for seg in np.unique(dim_vals):
        mask  = dim_vals == seg
        n_tot = int(mask.sum())
        n_inv = int(flag_investitore[mask].sum())
        profile_rows.append({
            "source_col":      dim_name,
            "segment_value":   seg,
            "n_totale":        n_tot,
            "n_investitori":   n_inv,
            "penetration_rate": round(n_inv / n_tot, 4) if n_tot else 0.0,
        })
profile_table = pd.DataFrame(profile_rows)

# Investor KPIs (titoli_aggregato)
inv_mask    = flag_investitore == 1
inv_ids     = df.loc[inv_mask, "Id Cliente"].values
n_inv_total = inv_ids.shape[0]
cv_totale   = pat_liq[inv_mask] * rng.uniform(0.8, 1.6, n_inv_total)
comm_totale = cv_totale * rng.uniform(0.004, 0.025, n_inv_total)
kpi_hv      = (prob_high_value[inv_mask] >= 0.50).astype(int)

titoli_agg = pd.DataFrame({
    "Id Cliente":     inv_ids,
    "cv_totale":      np.round(cv_totale, 2),
    "comm_totale":    np.round(comm_totale, 2),
    "kpi_high_value": kpi_hv,
})

m3_scores.to_parquet(   PROC_M3 / "m3_scores.parquet",              index=False)
profile_table.to_parquet(PROC_M3 / "profile_table.parquet",         index=False)
titoli_agg.to_parquet(  PROC_M3 / "titoli_aggregato_m3.parquet",    index=False)
print(f"  ✓ data/processed/m3/m3_scores.parquet           ({len(m3_scores)} rows)")
print(f"  ✓ data/processed/m3/profile_table.parquet        ({len(profile_table)} rows)")
print(f"  ✓ data/processed/m3/titoli_aggregato_m3.parquet  ({len(titoli_agg)} investors)")

# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — M4: archetype assignment, product selection, pitch generation
# ─────────────────────────────────────────────────────────────────────────────
print("Step 5/6 — Building M4 pitch table…")

df4 = df.copy()
df4["flag_investitore"]  = flag_investitore
df4["flag_vip"]          = flag_vip
df4["score_propensione"] = score_propensione


def _assign_archetype(
    eta_v: int, prof_v: str, stato_v: str, flag_i: int,
    reddito_v: str, pat_v: float, mesi_v: int,
) -> str:
    if prof_v == "PENSIONATO/A" and pat_v > 50_000:
        return "Pensionato Benestante"
    if prof_v == "STUDENTE" or eta_v < 28:
        return "Giovane Digitale"
    if prof_v == "IMPRENDITORE/A":
        return "Imprenditore"
    if flag_i == 1:
        return "Investitore Attivo"
    if prof_v in ("LIBERO PROFESSIONISTA", "DIRIGENTE") and reddito_v in ("55K-75K", ">75K"):
        return "Professionista Benestante"
    if stato_v == "CONIUGATO_A" and 35 <= eta_v <= 58:
        return "Famiglia Consolidata"
    if reddito_v in ("<15K", "15K-28K") and mesi_v < 24:
        return "Cliente Inerte"
    return "Risparmiatore Prudente"


archetypes = [
    _assign_archetype(
        int(r["Eta"]), str(r["Professione"]), str(r["Stato Civile"]),
        int(r["flag_investitore"]), str(r["Reddito"]),
        float(r["Patrimonio Liquido"]), int(r["Mesi Rapporto"]),
    )
    for _, r in df4.iterrows()
]
df4["archetipo"] = archetypes


def _primary_product(row: pd.Series) -> tuple[str, float]:
    owned_set = {p for p in ALL_PRODUCTS if int(row.get(p, 0)) == 1}
    best_prod, best_score = "Retention", 0.0
    for prod in ALL_PRODUCTS:
        if prod in owned_set:
            continue
        s = float(row.get(M2_COLS[prod], 0))
        if s > best_score:
            best_score, best_prod = s, prod
    return best_prod, round(best_score, 4)


def _secondary_products(row: pd.Series, primary: str) -> tuple[list, list]:
    owned_set = {p for p in ALL_PRODUCTS if int(row.get(p, 0)) == 1}
    candidates = [
        (prod, float(row.get(M2_COLS[prod], 0)))
        for prod in ALL_PRODUCTS
        if prod not in owned_set and prod != primary
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    top2 = candidates[:2]
    return [p for p, _ in top2], [round(s, 4) for _, s in top2]


primary_prods, primary_scores_list     = [], []
secondary_prods, secondary_scores_list = [], []

for _, row in df4.iterrows():
    pp, ps = _primary_product(row)
    sp, ss = _secondary_products(row, pp)
    primary_prods.append(pp)
    primary_scores_list.append(ps)
    secondary_prods.append(sp)
    secondary_scores_list.append(ss)

df4["prodotto_primario"]  = primary_prods
df4["score_primario"]     = primary_scores_list
df4["prodotti_secondari"] = secondary_prods
df4["scores_secondari"]   = secondary_scores_list
df4["prodotti_secondari_json"]= [json.dumps(x) for x in secondary_prods]
df4["scores_secondari_json"]  = [json.dumps(x) for x in secondary_scores_list]

# Contact channel (override digital channels for clients > 60)
df4["canale_contatto"] = [
    ("telefono" if int(e) > 60 and CHANNEL_MAP.get(a, "filiale") in ("app", "email")
     else CHANNEL_MAP.get(a, "filiale"))
    for a, e in zip(df4["archetipo"], df4["Eta"])
]

# Pitch template
df4["pitch_template"] = [
    PITCH_TEMPLATES.get(arch, PITCH_TEMPLATES["Risparmiatore Prudente"]).format(
        prodotto=prod
    )
    for arch, prod in zip(df4["archetipo"], df4["prodotto_primario"])
]

# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Save M4 parquet
# ─────────────────────────────────────────────────────────────────────────────
print("Step 6/6 — Saving M4 pitch table…")
df4.to_parquet(PROC_M4 / "pitch_table.parquet", index=False)
print(f"  ✓ data/processed/m4/pitch_table.parquet  ({len(df4)} rows)")

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("  Demo data generated successfully")
print("─" * 55)
print(f"  Synthetic clients : {N}")
print(f"  Active investors  : {flag_investitore.sum()}")
print(f"  VIP clients       : {flag_vip.sum()}")
print(f"  M2 models used    : {len(m2_models)} / {len(ALL_PRODUCTS)}")
print()
print("  Output files:")
print("    models/m2/demo_index.parquet")
print("    data/processed/m2/df_m2.parquet")
print("    data/processed/m3/m3_scores.parquet")
print("    data/processed/m3/profile_table.parquet")
print("    data/processed/m3/titoli_aggregato_m3.parquet")
print("    data/processed/m4/pitch_table.parquet")
print()
print("  Launch the dashboard:")
print("    streamlit run app/main.py")
print("─" * 55)

"""
m3/pipeline.py (ex m3_titoli.py)
=================================
Pipeline M3 — Securities KPI Prediction & Investment Recommendation.

Contiene tutta la logica di trasformazione, feature engineering e modelling
estratta dai notebook 04_m3_eda.ipynb e 05_m3_model.ipynb.

I notebook rimangono come layer di visualizzazione: importano da qui e
mostrano i grafici inline. La pipeline puo anche girare senza Jupyter:

    python src/m3/pipeline.py --step eda    # solo EDA -> parquet
    python src/m3/pipeline.py --step model  # solo modello -> scores
    python src/m3/pipeline.py --step all    # pipeline completa

Dipendenze: pandas, numpy, scikit-learn, lightgbm, shap, pyarrow
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── path bootstrap ──────────────────────────────────────────────────────────
_SRC_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _SRC_DIR.parent
sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    CSV_TITOLI, CSV_INPUT, CSV_BEHAVIOUR, CSV_UTILIZZO,
    PROCESSED_M3 as PROCESSED_DIR, FIGURES_M3, RANDOM_SEED,
    M3_HIGH_VALUE_PERCENTILE, M3_VIP_THRESHOLD,
)
from utils import set_seed, carica_titoli, carica_input, carica_behaviour, carica_utilizzo

set_seed(RANDOM_SEED)

# ════════════════════════════════════════════════════════════════════════════
# SEZIONE 1 — EDA & FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════════════

def load_and_clean_titoli() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carica df_titoli, rimuove duplicati esatti e storni (Controvalore <= 0).

    Returns
    -------
    df_clean : DataFrame pulito
    df_storni : DataFrame degli storni rimossi (per audit)
    """
    log.info("Caricamento df_titoli...")
    df = carica_titoli()
    log.info(f" Raw: {len(df):,} righe")

    df = df.drop_duplicates()
    log.info(f" Dopo drop_duplicates: {len(df):,} righe")

    mask_storni = df["Controvalore Lordo"] <= 0
    df_storni = df[mask_storni].copy()
    df = df[~mask_storni].copy()
    log.info(f" Storni rimossi: {len(df_storni):,} — Dataset pulito: {len(df):,} righe")

    df["anno"] = df["Data Operazione"].dt.year
    df["mese"] = df["Data Operazione"].dt.month
    df["gap_giorni"] = (
        df.sort_values(["Id Cliente", "Data Operazione"])
        .groupby("Id Cliente")["Data Operazione"]
        .diff()
        .dt.days
    )

    df["flag_quantita_elevata"] = (df["Quantita"] > 500_000_000).astype(int)

    return df, df_storni


def build_annual_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggrega df_titoli a granularita [Id Cliente x Anno].

    Returns
    -------
    annual : DataFrame [Id Cliente x Anno] con ~22 metriche per anno
    """
    log.info("Costruzione snapshot annuali [Id Cliente x Anno]...")
    df_s = df.sort_values(["Id Cliente", "Data Operazione"]).copy()

    annual = df_s.groupby(["Id Cliente", "anno"]).agg(
        n_op_ann=("Id Cliente", "count"),
        cv_ann=("Controvalore Lordo", "sum"),
        cv_medio_ann=("Controvalore Lordo", "mean"),
        comm_ann=("Commissioni Effettive", "sum"),
        comm_media_ann=("Commissioni Effettive", "mean"),
        spese_ann=("Spese Effettive", "sum"),
        n_acquisti_ann=("Segno", lambda x: (x == "Acquisto").sum()),
        n_vendite_ann=("Segno", lambda x: (x == "Vendita").sum()),
        quota_azioni_ann=("Categoria", lambda x: (x == "Azioni").mean()),
        quota_obb_ann=("Categoria", lambda x: (x == "Obbligazioni").mean()),
        quota_fondi_ann=("Categoria", lambda x: (x.str.lower().str.contains("fond", na=False)).mean()),
        n_tipo_ann=("Tipo Titolo", "nunique"),
        n_categorie_ann=("Categoria", "nunique"),
        n_divise_ann=("Divisa", "nunique"),
        avg_gap_ann=("gap_giorni", "mean"),
        std_gap_ann=("gap_giorni", "std"),
        max_gap_ann=("gap_giorni", "max"),
        quota_nonesperti_ann=("Esperienza Finanziaria", lambda x: (x != "Esperto").mean()),
    ).reset_index()

    annual["ratio_acquisti_ann"] = annual["n_acquisti_ann"] / annual["n_op_ann"].replace(0, np.nan)
    annual["tasso_commissione_ann"] = annual["comm_ann"] / annual["cv_ann"].replace(0, np.nan)

    log.info(f" Snapshot annuali: {len(annual):,} righe ({annual['Id Cliente'].nunique():,} clienti)")
    return annual


def _extract_evolution_single(grp: pd.DataFrame) -> pd.Series:
    """Feature di evoluzione temporale per un singolo cliente."""
    grp = grp.sort_values("anno")
    n = len(grp)
    t = np.arange(n)
    feat: dict[str, Any] = {}

    feat["n_anni_attivi"] = n
    feat["primo_anno"] = int(grp["anno"].iloc[0])
    feat["ultimo_anno"] = int(grp["anno"].iloc[-1])

    cv_vals = grp["cv_ann"].values.astype(float)
    comm_vals = grp["comm_ann"].values.astype(float)

    feat["cv_totale"] = float(cv_vals.sum())
    feat["cv_medio_storia"] = float(cv_vals.mean())
    feat["comm_totale"] = float(comm_vals.sum())

    if n >= 2:
        n_years = grp["anno"].iloc[-1] - grp["anno"].iloc[0]
        cv0, cvn = max(cv_vals[0], 1), max(cv_vals[-1], 1)
        feat["cagr_controvalore"] = (cvn / cv0) ** (1 / max(n_years, 1)) - 1
        feat["trend_cv"] = float(np.polyfit(t, cv_vals, 1)[0])
        feat["trend_comm"] = float(np.polyfit(t, comm_vals, 1)[0])
        feat["trend_n_op"] = float(np.polyfit(t, grp["n_op_ann"].values, 1)[0])
        feat["cv_coeff_variation"] = float(grp["cv_ann"].std() / max(grp["cv_ann"].mean(), 1))
        mid = max(n // 2, 1)
        feat["ratio_seconda_prima_meta_cv"] = float(grp["cv_ann"].iloc[mid:].mean() / max(grp["cv_ann"].iloc[:mid].mean(), 1))
        feat["ratio_seconda_prima_meta_op"] = float(grp["n_op_ann"].iloc[mid:].mean() / max(grp["n_op_ann"].iloc[:mid].mean(), 1))
        feat["delta_quota_azioni"] = float(grp["quota_azioni_ann"].iloc[-1] - grp["quota_azioni_ann"].iloc[0])
        feat["delta_quota_obb"] = float(grp["quota_obb_ann"].iloc[-1] - grp["quota_obb_ann"].iloc[0])
    else:
        for k in ["cagr_controvalore", "trend_cv", "trend_comm", "trend_n_op",
                  "cv_coeff_variation", "ratio_seconda_prima_meta_cv",
                  "ratio_seconda_prima_meta_op", "delta_quota_azioni", "delta_quota_obb"]:
            feat[k] = 0.0

    feat["quota_azioni_attuale"] = float(grp["quota_azioni_ann"].iloc[-1])
    feat["quota_obb_attuale"] = float(grp["quota_obb_ann"].iloc[-1])
    feat["quota_fondi_attuale"] = float(grp["quota_fondi_ann"].iloc[-1])
    feat["n_op_totali"] = int(grp["n_op_ann"].sum())
    feat["n_op_ultimo_anno"] = int(grp["n_op_ann"].iloc[-1])
    feat["avg_gap_globale"] = float(grp["avg_gap_ann"].mean())
    feat["max_gap_globale"] = float(grp["max_gap_ann"].max())
    feat["anno_picco_cv"] = int(grp.loc[grp["cv_ann"].idxmax(), "anno"])
    feat["anni_da_picco"] = int(grp["anno"].iloc[-1] - feat["anno_picco_cv"])
    feat["n_tipo_attuale"] = int(grp["n_tipo_ann"].iloc[-1])
    feat["n_categorie_attuale"] = int(grp["n_categorie_ann"].iloc[-1])
    feat["n_divise_attuale"] = int(grp["n_divise_ann"].iloc[-1])
    feat["ratio_acquisti_attuale"] = (float(grp["ratio_acquisti_ann"].iloc[-1])
                                      if pd.notna(grp["ratio_acquisti_ann"].iloc[-1])
                                      else 0.0)

    return pd.Series(feat)


def extract_evolution_features(annual: pd.DataFrame) -> pd.DataFrame:
    """
    Dagli snapshot annuali estrae feature di traiettoria per cliente.

    Returns
    -------
    evol : DataFrame [Id Cliente] con ~25 feature di evoluzione
    """
    log.info("Estrazione feature di evoluzione temporale...")
    evol = annual.groupby("Id Cliente").apply(_extract_evolution_single).reset_index()
    log.info(f" Feature di evoluzione: {len(evol):,} clienti x {evol.shape[1]} colonne")
    return evol


def define_kpis(evol: pd.DataFrame, df_raw: pd.DataFrame,
                high_value_pct: float = M3_HIGH_VALUE_PERCENTILE) -> pd.DataFrame:
    """
    Aggiunge KPI target e descrittivi al dataset di evoluzione.

    KPI target : kpi_high_value (binario P75 commissioni), kpi_comm_log
    KPI descrittivi: trading_frequency, diversification_score, risk_appetite,
                     portfolio_stability, recency_giorni
    """
    log.info("Definizione KPI...")
    soglia = evol["comm_totale"].quantile(high_value_pct)
    evol["kpi_high_value"] = (evol["comm_totale"] > soglia).astype(int)
    evol["kpi_comm_log"] = np.log1p(evol["comm_totale"])

    log.info(f" kpi_high_value: soglia P{high_value_pct*100:.0f} = {soglia:,.2f} — "
             f"{evol['kpi_high_value'].sum():,} clienti high-value ({evol['kpi_high_value'].mean()*100:.1f}%)")

    data_ref = df_raw["Data Operazione"].max()
    span_map = df_raw.groupby("Id Cliente")["Data Operazione"].agg(lambda x: (x.max() - x.min()).days)
    ultima_op = df_raw.groupby("Id Cliente")["Data Operazione"].max()

    evol["span_giorni"] = evol["Id Cliente"].map(span_map)
    evol["trading_frequency"] = evol["n_op_totali"] / evol["span_giorni"].replace(0, np.nan)
    evol["recency_giorni"] = evol["Id Cliente"].map(
        lambda x: (data_ref - ultima_op[x]).days if x in ultima_op else np.nan
    )
    evol["diversification_score"] = evol["n_tipo_attuale"] * evol["n_categorie_attuale"]
    evol["risk_appetite"] = evol["quota_azioni_attuale"] / (
        evol["quota_azioni_attuale"] + evol["quota_obb_attuale"] + 1e-6
    )
    evol["portfolio_stability"] = (
        1 / (evol["cv_coeff_variation"] + 1e-6)
    ).clip(upper=evol["cv_coeff_variation"].quantile(0.99) if len(evol) > 1 else None)

    return evol


def apply_vip_threshold(evol: pd.DataFrame, vip_soglia: float = M3_VIP_THRESHOLD) -> pd.DataFrame:
    """Flag clients as VIP if cv_totale exceeds the absolute threshold defined in config."""
    evol["flag_vip"] = (evol["cv_totale"] > vip_soglia).astype(int)
    n_vip = evol["flag_vip"].sum()
    log.info(f" VIP (cv_totale > €{vip_soglia:,}): {n_vip} clients ({n_vip/len(evol)*100:.2f}%)")
    return evol


def join_demographics(evol: pd.DataFrame) -> pd.DataFrame:
    """
    Aggiunge demografici (df_input) e comportamentali (df_behaviour) al dataset
    di evoluzione via left join su Id Cliente.
    """
    log.info("Join con df_input e df_behaviour...")
    df_inp = carica_input()
    df_beh = carica_behaviour()

    df_m3 = evol.merge(df_inp, on="Id Cliente", how="left")
    log.info(f" Dopo join df_input: {df_m3.shape} — match: {df_m3['Eta'].notna().sum():,}/{len(evol):,}")
    df_m3 = df_m3.merge(df_beh, on="Id Cliente", how="left")
    log.info(f" Dopo join df_behaviour: {df_m3.shape}")

    miss = df_m3.isnull().mean() * 100
    miss_top = miss[miss > 0].sort_values(ascending=False).head(5)
    if not miss_top.empty:
        log.info(f" Missing post-join (top 5): {miss_top.round(1).to_dict()}")

    return df_m3


def run_eda_pipeline(vip_soglia: float = 1_000_000) -> dict[str, pd.DataFrame]:
    """
    Esegue la pipeline EDA completa:
    1. Carica e pulisce df_titoli
    2. Costruisce snapshot annuali
    3. Estrae feature di evoluzione
    4. Definisce KPI
    5. Applica soglia VIP
    6. Join con demografici e comportamentali
    7. Salva i parquet in data/processed/m3/

    Returns
    -------
    dict con chiavi: 'df_clean', 'annual', 'evol', 'df_m3', 'df_storni'
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== PIPELINE EDA M3 ===")

    df_clean, df_storni = load_and_clean_titoli()
    annual = build_annual_snapshots(df_clean)
    evol = extract_evolution_features(annual)
    evol = define_kpis(evol, df_clean)
    evol = apply_vip_threshold(evol, vip_soglia)
    df_m3 = join_demographics(evol)

    log.info("Salvataggio parquet...")
    df_m3.to_parquet(PROCESSED_DIR / "df_m3_completo.parquet", index=False)
    annual.to_parquet(PROCESSED_DIR / "titoli_snapshot_annuali.parquet", index=False)
    evol.to_parquet(PROCESSED_DIR / "titoli_aggregato_m3.parquet", index=False)
    df_storni.to_parquet(PROCESSED_DIR / "titoli_anomalie_controvalore.parquet", index=False)

    log.info(f" df_m3_completo.parquet: {df_m3.shape}")
    log.info(f" titoli_snapshot_annuali.parquet: {annual.shape}")
    log.info(f" titoli_aggregato_m3.parquet: {evol.shape}")
    log.info("=== EDA COMPLETATA ===")

    return {"df_clean": df_clean, "annual": annual, "evol": evol,
            "df_m3": df_m3, "df_storni": df_storni}


# ════════════════════════════════════════════════════════════════════════════
# SEZIONE 2 — MODELLO
# ════════════════════════════════════════════════════════════════════════════

def preprocess_m3a(df: pd.DataFrame,
                   cutoff_year: int = 2024) -> tuple[pd.DataFrame, pd.DataFrame,
                                                     pd.Series, pd.Series,
                                                     list[str], dict]:
    """
    Preprocessing per M3a:
    - Rimozione VIP
    - Tukey outer fence su log1p(cv_medio_storia)
    - Split temporale train/test (primo_anno < cutoff_year)
    - Label encoding categoriali
    - Imputation con mediana/moda del train

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_cols, impute_vals
    """
    log.info("Preprocessing M3a...")

    if "flag_vip" not in df.columns:
        df = df.copy()
        df["flag_vip"] = (df["cv_totale"] > 1_000_000).astype(int)
        log.warning(" flag_vip non trovato nel parquet — calcolato con soglia 1M. "
                    "Riesegui run_eda_pipeline() per allinearlo.")

    df_model = df[df["flag_vip"] == 0].copy()
    log.info(f" Dopo rimozione VIP: {len(df_model):,} clienti")

    cv_log = np.log1p(df_model["cv_medio_storia"].clip(lower=0))
    q1, q3 = cv_log.quantile(0.25), cv_log.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    mask_ok = cv_log.between(lo, hi)
    n_out = (~mask_ok).sum()
    df_model = df_model[mask_ok].copy()
    log.info(f" Tukey fence: [{np.expm1(lo):,.0f}, {np.expm1(hi):,.0f}] — rimossi: {n_out:,}")

    train_mask = df_model["primo_anno"] < cutoff_year
    df_train, df_test = df_model[train_mask].copy(), df_model[~train_mask].copy()
    log.info(f" Train: {len(df_train):,} | Test: {len(df_test):,}")

    EXCLUDE = {
        "Id Cliente", "kpi_high_value", "kpi_comm_log",
        "cv_totale", "comm_totale",
        "flag_vip", "primo_anno", "ultimo_anno", "anno_picco_cv",
        "span_giorni", "recency_giorni",
    }
    feature_cols = [c for c in df_train.columns if c not in EXCLUDE]
    cat_cols = df_train[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in feature_cols if c not in cat_cols]

    le_map: dict[str, LabelEncoder] = {}
    for col in cat_cols:
        le = LabelEncoder()
        all_vals = pd.concat([df_train[col], df_test[col]]).astype(str).fillna("__NaN__")
        le.fit(all_vals)
        df_train[col] = le.transform(df_train[col].astype(str).fillna("__NaN__"))
        df_test[col] = le.transform(df_test[col].astype(str).fillna("__NaN__"))
        le_map[col] = le

    impute_vals: dict[str, Any] = {}
    for col in num_cols:
        impute_vals[col] = df_train[col].median()
    for col in cat_cols:
        m = df_train[col].mode()
        impute_vals[col] = m.iloc[0] if len(m) > 0 else 0

    df_train[feature_cols] = df_train[feature_cols].fillna(impute_vals)
    df_test[feature_cols] = df_test[feature_cols].fillna(impute_vals)

    X_train = df_train[feature_cols]
    y_train = df_train["kpi_high_value"]
    X_test = df_test[feature_cols]
    y_test = df_test["kpi_high_value"]

    log.info(f" Feature: {len(feature_cols)} ({len(num_cols)} num, {len(cat_cols)} cat)")
    return X_train, X_test, y_train, y_test, feature_cols, impute_vals


def train_m3a(X_train: pd.DataFrame, y_train: pd.Series,
              params: dict | None = None, n_splits: int = 5) -> tuple[list, np.ndarray]:
    """
    Addestra M3a (KPI Classifier) con StratifiedKFold cross-validation.

    Returns
    -------
    models : lista di LGBMClassifier (uno per fold)
    oof_preds : array di out-of-fold predictions sul train set
    """
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm non installato. Esegui: pip install lightgbm")

    log.info("Training M3a (LightGBM KPI Classifier)...")

    default_params = {
        "objective": "binary", "metric": "auc", "n_estimators": 500,
        "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 1.0,
        "class_weight": "balanced", "random_state": RANDOM_SEED, "verbose": -1,
    }
    p = {**default_params, **(params or {})}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(X_train))
    models = []

    for fold, (idx_tr, idx_val) in enumerate(cv.split(X_train, y_train)):
        Xtr, Xval = X_train.iloc[idx_tr], X_train.iloc[idx_val]
        ytr, yval = y_train.iloc[idx_tr], y_train.iloc[idx_val]
        m = lgb.LGBMClassifier(**p)
        m.fit(Xtr, ytr, eval_set=[(Xval, yval)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        oof_preds[idx_val] = m.predict_proba(Xval)[:, 1]
        models.append(m)
        auc = roc_auc_score(yval, oof_preds[idx_val])
        log.info(f" Fold {fold+1}/{n_splits}: AUC = {auc:.4f}")

    oof_auc = roc_auc_score(y_train, oof_preds)
    log.info(f" OOF AUC: {oof_auc:.4f}")
    return models, oof_preds


def evaluate_m3a(models: list, X_test: pd.DataFrame,
                 y_test: pd.Series) -> tuple[np.ndarray, dict]:
    """
    Valuta M3a sul test set.

    Returns
    -------
    test_preds : array di probabilita sul test set
    metrics : dict con auc, ap, classification_report
    """
    test_preds = np.mean([m.predict_proba(X_test)[:, 1] for m in models], axis=0)
    metrics = {
        "auc": roc_auc_score(y_test, test_preds),
        "ap": average_precision_score(y_test, test_preds),
        "report": classification_report(
            y_test, (test_preds >= 0.5).astype(int),
            target_names=["Standard", "High-Value"],
        ),
    }
    log.info(f" Test AUC: {metrics['auc']:.4f} | AP: {metrics['ap']:.4f} "
             f"(baseline: {y_test.mean():.4f})")
    log.info("\n" + metrics["report"])
    return test_preds, metrics


# ── Segment Profiling ───────────────────────────────────────────────────────

PROFESSIONE_MAP: dict[str, str] = {
    "Dipendente": "Dipendente", "Impiegato": "Dipendente", "Dirigente": "Dipendente",
    "Operaio": "Dipendente", "Insegnante": "Dipendente", "Funzionario": "Dipendente",
    "Libero Professionista": "Libero Prof./Autonomo", "Artigiano": "Libero Prof./Autonomo",
    "Lavoratore Autonomo": "Libero Prof./Autonomo", "Commerciante": "Libero Prof./Autonomo",
    "Agricoltore": "Libero Prof./Autonomo",
    "Imprenditore": "Imprenditore", "Socio": "Imprenditore",
    "Pensionato": "Pensionato", "Pensionato/Rentier": "Pensionato",
    "Casalinga": "Casalinga/N.D.", "Non Definito": "Casalinga/N.D.",
    "Non Occupato": "Casalinga/N.D.", "Disoccupato": "Casalinga/N.D.",
    "Studente": "Studente",
}

SEG_CONFIG: dict[str, dict] = {
    "Eta": {"type": "cut", "bins": [0, 25, 35, 45, 55, 65, 75, 999], "labels": ["18-25", "26-35", "36-45", "46-55", "56-65", "66-75", "76+"]},
    "Genere": {"type": "cat"},
    "Area Residenza": {"type": "cat"},
    "Stato Civile": {"type": "cat"},
    "Professione": {"type": "cat"},
    "Patrimonio Liquido": {"type": "cut", "bins": [-1, 0, 10_000, 50_000, 200_000, 1_000_000, np.inf], "labels": ["0", "1-10k", "10-50k", "50-200k", "200k-1M", "1M+"]},
    "Patrimonio Partecipazioni": {"type": "cut", "bins": [-1, 0, 50_000, 200_000, 1_000_000, np.inf], "labels": ["0", "1-50k", "50-200k", "200k-1M", "1M+"]},
    "Patrimonio Immobili": {"type": "cut", "bins": [-1, 0, 100_000, 300_000, 1_000_000, np.inf], "labels": ["0", "1-100k", "100-300k", "300k-1M", "1M+"]},
    "Num Immobili": {"type": "cut", "bins": [-1, 0, 1, 2, 999], "labels": ["0", "1", "2", "3+"]},
    "Classe Eventi Negativi": {"type": "cat"},
    "Score rischio": {"type": "qcut", "n": 4},
    "Score Cella censuaria": {"type": "qcut", "n": 4},
    "Mesi Rapporto": {"type": "cut", "bins": [0, 12, 36, 60, 120, 9999], "labels": ["0-12m", "13-36m", "37-60m", "61-120m", "120m+"]},
    "Patrimonio": {"type": "qcut", "n": 4},
    "Reddito": {"type": "cut", "bins": [-1, 0, 15_000, 30_000, 50_000, 100_000, np.inf], "labels": ["0", "1-15k", "15-30k", "30-50k", "50-100k", "100k+"]},
    "Num CC": {"type": "cut", "bins": [0, 1, 2, 999], "labels": ["1", "2", "3+"]},
    "Num Bancomat": {"type": "cut", "bins": [-1, 0, 1, 999], "labels": ["0", "1", "2+"]},
    "Num Servizi Telematici": {"type": "cut", "bins": [-1, 0, 1, 999], "labels": ["0", "1", "2+"]},
    "Saldo CC": {"type": "qcut", "n": 4},
    "Raccolta Totale": {"type": "qcut", "n": 4},
    "Op Sportello Totali": {"type": "cut", "bins": [-1, 0, 5, 20, 999999], "labels": ["0", "1-5", "6-20", "20+"]},
    "Num Bonifici Ricevuti": {"type": "cut", "bins": [-1, 0, 5, 20, 999999], "labels": ["0", "1-5", "6-20", "20+"]},
    "Importo Bonifici Ext Ricevuti": {"type": "cut", "bins": [-1, 0, 5_000, 20_000, np.inf], "labels": ["0", "1-5k", "5-20k", "20k+"]},
    "Num Bonifici Eseguiti": {"type": "cut", "bins": [-1, 0, 5, 20, 999999], "labels": ["0", "1-5", "6-20", "20+"]},
    "Importo Bonifici Ext Eseguiti": {"type": "cut", "bins": [-1, 0, 5_000, 20_000, np.inf], "labels": ["0", "1-5k", "5-20k", "20k+"]},
    "Spese Totali": {"type": "qcut", "n": 4},
    "Spese Medie Mensili": {"type": "cut", "bins": [0, 500, 1_500, 3_000, np.inf], "labels": ["<500", "500-1.5k", "1.5-3k", "3k+"]},
    "Stipendio Medio Mensile": {"type": "cut", "bins": [-1, 0, 1_500, 2_500, 4_000, np.inf], "labels": ["0", "1-1.5k", "1.5-2.5k", "2.5-4k", "4k+"]},
    "cointestato": {"type": "cat"},
    "Debito flag": {"type": "cat"},
    "Conto Deposito": {"type": "cat"},
    "Veicoli": {"type": "cat"},
    "Rischi Finanziari e Tutela": {"type": "cat"},
    "Salute e Previdenza": {"type": "cat"},
    "Assicurazioni": {"type": "cat"},
}


def seg_col_name(col: str) -> str:
    return "seg__" + col.replace(" ", "_").replace("/", "_").replace(".", "_")


def assign_segment(series: pd.Series, cfg: dict,
                   ref: pd.Series | None = None) -> pd.Series:
    """
    Assegna label di segmento a una Series secondo la configurazione.
    """
    t = cfg["type"]
    if t == "cat":
        return series.astype(str).fillna("N/D")
    if t == "map":
        mapping = cfg["mapping"]
        result = series.map(mapping).fillna("Altro")
        altro_rate = (result == "Altro").mean()

        if altro_rate > 0.70:
            mapping_lower = {k.lower().strip(): v for k, v in mapping.items()}
            result_ci = series.astype(str).str.lower().str.strip().map(mapping_lower).fillna("Altro")
            altro_rate_ci = (result_ci == "Altro").mean()
            log.info(f" 'map' fallback case-insensitive: Altro {altro_rate*100:.0f}% -> {altro_rate_ci*100:.0f}%")

            if altro_rate_ci < altro_rate:
                result = result_ci

        if (result == "Altro").mean() > 0.70:
            log.warning(
                f" 'map' fallback a raw cat: {(result=='Altro').mean()*100:.0f}% non mappato. "
                "Aggiorna PROFESSIONE_MAP con i valori reali del dataset."
            )
            result = series.astype(str).fillna("N/D")

        return result
    if t == "cut":
        out = pd.cut(pd.to_numeric(series, errors="coerce"),
                     bins=cfg["bins"], labels=cfg["labels"], include_lowest=True)
        return out.astype(str).fillna("N/D")
    if t == "qcut":
        numeric_series = pd.to_numeric(series, errors="coerce")
        r = (ref if ref is not None else numeric_series).dropna()
        try:
            _, edges = pd.qcut(pd.to_numeric(r, errors="coerce").dropna(),
                               q=cfg["n"], retbins=True, duplicates="drop")
            edges[0] = -np.inf
            edges[-1] = np.inf
            n = len(edges) - 1
            out = pd.cut(numeric_series, bins=edges,
                         labels=[f"Q{i+1}/{n}" for i in range(n)], include_lowest=True)
            return out.astype(str).fillna("N/D")
        except Exception:
            return series.astype(str).fillna("N/D")
    return series.astype(str).fillna("N/D")


def build_full_dataset() -> pd.DataFrame:
    """
    Carica e unisce df_input + df_behaviour + df_utilizzo per tutti i 222k clienti.
    Aggiunge i KPI degli investitori via left join con df_m3_completo.
    """
    log.info("Caricamento dataset completo (222k clienti)...")
    df_inp = carica_input()
    df_beh = carica_behaviour()
    df_util = carica_utilizzo()

    UTIL_COLS = ["Id Cliente", "Titoli", "Conto Deposito", "Veicoli",
                 "Rischi Finanziari e Tutela", "Salute e Previdenza", "Assicurazioni"]
    util_keep = [c for c in UTIL_COLS if c in df_util.columns]

    df_all = (df_inp
              .merge(df_beh, on="Id Cliente", how="inner")
              .merge(df_util[util_keep], on="Id Cliente", how="inner"))
    df_all["Titoli"] = df_all["Titoli"].fillna(0).astype(int)

    log.info(f" Dataset completo: {len(df_all):,} clienti")
    log.info(f" Investitori: {df_all['Titoli'].sum():,} ({df_all['Titoli'].mean()*100:.1f}%)")

    KPI_INV = ["cv_totale", "comm_totale", "kpi_high_value",
               "risk_appetite", "trading_frequency", "diversification_score"]
    try:
        df_m3 = pd.read_parquet(PROCESSED_DIR / "df_m3_completo.parquet")
        kpi_presenti = [k for k in KPI_INV if k in df_m3.columns]
        df_all = df_all.merge(df_m3[["Id Cliente"] + kpi_presenti],
                              on="Id Cliente", how="left")
        log.info(f" KPI investitori aggiunti: {kpi_presenti}")
    except FileNotFoundError:
        log.warning(" df_m3_completo.parquet non trovato — KPI investitori non aggiunti. "
                    "Esegui prima run_eda_pipeline().")

    return df_all


def run_segment_profiling(df_all: pd.DataFrame,
                          seg_config: dict | None = None) -> tuple[pd.DataFrame, list[tuple]]:
    """
    M3c: per ogni colonna in seg_config, segmenta i 222k clienti e calcola
    penetration_rate + KPI medi degli investitori per ogni segmento.

    Returns
    -------
    profile_table : DataFrame long
    seg_pairs : list of (col_originale, seg_col_name)
    """
    cfg = seg_config or SEG_CONFIG
    log.info(f"Segment profiling su {len(cfg)} colonne...")

    KPI_PROFILE = ["cv_totale", "comm_totale", "kpi_high_value",
                   "risk_appetite", "trading_frequency", "diversification_score"]
    kpi_cols = [k for k in KPI_PROFILE if k in df_all.columns]

    seg_pairs: list[tuple] = []
    for col, c in cfg.items():
        if col not in df_all.columns:
            continue
        sc = seg_col_name(col)
        df_all[sc] = assign_segment(df_all[col], c)
        seg_pairs.append((col, sc))

    log.info(f" Segmenti assegnati per {len(seg_pairs)} colonne")

    all_profiles = []
    for col, sc in seg_pairs:
        grp = (df_all.groupby(sc)
               .agg(n_totale=("Id Cliente", "count"), n_investitori=("Titoli", "sum"))
               .reset_index())
        grp["penetration_rate"] = (grp["n_investitori"] / grp["n_totale"]).round(4)

        inv = df_all[df_all["Titoli"] == 1]
        agg: dict[str, Any] = {}
        for k in kpi_cols:
            if k in inv.columns:
                agg[f"avg_{k}"] = (k, "mean")
                agg[f"med_{k}"] = (k, "median")
        if agg:
            stats = inv.groupby(sc).agg(**agg).reset_index()
            grp = grp.merge(stats, on=sc, how="left")

        grp.insert(0, "source_col", col)
        grp.rename(columns={sc: "segment_value"}, inplace=True)
        all_profiles.append(grp)

    profile_table = pd.concat(all_profiles, ignore_index=True)
    log.info(f" Profile table: {len(profile_table):,} righe")
    return profile_table, seg_pairs


def build_m3b_dataset(df_all: pd.DataFrame, profile_table: pd.DataFrame,
                      seg_pairs: list[tuple]) -> tuple[pd.DataFrame, pd.Series,
                                                       list[str], dict]:
    """
    M3b: costruisce la feature matrix per il modello di propensione Titoli.
    Aggiunge penetration_rate per ogni colonna come feature di contesto sociale.

    Returns
    -------
    X, y, feat_cols, impute_vals
    """
    log.info("Costruzione feature set M3b...")
    global_pen = df_all["Titoli"].mean()

    pen_added: list[str] = []
    for col, sc in seg_pairs:
        fn = "pen__" + col.replace(" ", "_").replace("/", "_")
        lookup = (profile_table[profile_table["source_col"] == col]
                  .set_index("segment_value")["penetration_rate"].to_dict())
        df_all[fn] = df_all[sc].map(lookup)
        pen_added.append(fn)

    log.info(f" Penetration features aggiunte: {len(pen_added)}")

    KPI_PROFILE = ["cv_totale", "comm_totale", "kpi_high_value",
                   "risk_appetite", "trading_frequency", "diversification_score"]
    seg_set = {sc for _, sc in seg_pairs}
    EXCLUDE = {"Id Cliente", "Titoli"} | seg_set | set(KPI_PROFILE)
    feat_cols = [c for c in df_all.columns if c not in EXCLUDE]

    cat_cols = df_all[feat_cols].select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in feat_cols if c not in cat_cols]

    le_map: dict[str, LabelEncoder] = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(df_all[col].astype(str).fillna("__NaN__"))
        df_all[col] = le.transform(df_all[col].astype(str).fillna("__NaN__"))
        le_map[col] = le

    X, y = df_all[feat_cols], df_all["Titoli"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2,
                                         random_state=RANDOM_SEED, stratify=y)
    impute_vals: dict[str, Any] = {c: X_tr[c].median() for c in num_cols}
    impute_vals.update({c: (X_tr[c].mode().iloc[0] if len(X_tr[c].mode()) > 0 else 0)
                        for c in cat_cols})

    log.info(f" Feature M3b: {len(feat_cols)} ({len(num_cols)} num, {len(cat_cols)} cat)")
    return X, y, feat_cols, impute_vals


def train_m3b(X: pd.DataFrame, y: pd.Series, impute_vals: dict,
              params: dict | None = None,
              n_splits: int = 5) -> tuple[list, np.ndarray, pd.DataFrame, pd.Series]:
    """
    Addestra M3b (Propensione Titoli) su tutti i 222k clienti.

    Returns
    -------
    models, oof_preds, X_te, y_te
    """
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm non installato. Esegui: pip install lightgbm")

    log.info("Training M3b (Propensione Titoli)...")

    X = X.fillna(impute_vals)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=RANDOM_SEED, stratify=y)
    X_tr = X_tr.fillna(impute_vals)
    X_te = X_te.fillna(impute_vals)

    default_params = {
        "objective": "binary", "metric": "auc", "n_estimators": 400,
        "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 30,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 1.0,
        "class_weight": "balanced", "random_state": RANDOM_SEED, "verbose": -1,
    }
    p = {**default_params, **(params or {})}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(X_tr))
    models = []

    for fold, (idx_tr, idx_val) in enumerate(cv.split(X_tr, y_tr)):
        Xf, Xv = X_tr.iloc[idx_tr], X_tr.iloc[idx_val]
        yf, yv = y_tr.iloc[idx_tr], y_tr.iloc[idx_val]
        m = lgb.LGBMClassifier(**p)
        m.fit(Xf, yf, eval_set=[(Xv, yv)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        oof_preds[idx_val] = m.predict_proba(Xv)[:, 1]
        models.append(m)
        log.info(f" Fold {fold+1}/{n_splits}: AUC = {roc_auc_score(yv, oof_preds[idx_val]):.4f}")

    oof_auc = roc_auc_score(y_tr, oof_preds)
    preds_te = np.mean([m.predict_proba(X_te)[:, 1] for m in models], axis=0)
    log.info(f" OOF AUC: {oof_auc:.4f} | Test AUC: {roc_auc_score(y_te, preds_te):.4f}")
    return models, oof_preds, X_te, y_te


def build_scores(df_all: pd.DataFrame, df_m3: pd.DataFrame,
                 models_m3b: list, feat_cols_m3b: list, impute_m3b: dict,
                 models_m3a: list, X_test_m3a: pd.DataFrame,
                 test_preds_m3a: np.ndarray,
                 profile_table: pd.DataFrame) -> pd.DataFrame:
    """Calcola gli score finali per tutti i 222k clienti."""
    log.info("Calcolo score finali...")

    X_all = df_all[feat_cols_m3b].fillna(impute_m3b)
    scores_m3b = np.mean([m.predict_proba(X_all)[:, 1] for m in models_m3b], axis=0)

    # Map M3a scores to client IDs using the original df_m3 index.
    # X_test_m3a retains the integer row-index from df_m3 (not client IDs),
    # so we look up "Id Cliente" via df_m3.loc to build a correct id→score dict.
    test_ids = df_m3.loc[X_test_m3a.index, "Id Cliente"]
    scores_m3a_map = dict(zip(test_ids, test_preds_m3a))

    global_pen = df_all["Titoli"].mean()
    pen_cols = [c for c in df_all.columns if c.startswith("pen__")]
    if pen_cols:
        delta = df_all[pen_cols].subtract(global_pen)
        best_dim = delta.idxmax(axis=1)
        best_delta = delta.max(axis=1)
    else:
        best_dim = pd.Series(["N/D"] * len(df_all), index=df_all.index)
        best_delta = pd.Series([np.nan] * len(df_all), index=df_all.index)

    vip_map = df_m3.set_index("Id Cliente")["flag_vip"].to_dict() if "flag_vip" in df_m3.columns else {}

    m3_scores = pd.DataFrame({
        "Id Cliente": df_all["Id Cliente"],
        "score_propensione": scores_m3b.round(4),
        "flag_investitore": df_all["Titoli"],
        "prob_high_value": df_all["Id Cliente"].map(scores_m3a_map),
        "best_seg_dimension": best_dim.values,
        "best_seg_pen_delta": best_delta.round(4).values,
        "flag_vip": df_all["Id Cliente"].map(vip_map).fillna(0).astype(int),
    })

    log.info(f" Scores calcolati: {len(m3_scores):,} clienti")
    return m3_scores


def run_model_pipeline() -> dict:
    """
    Esegue la pipeline modello completa:
    1. Carica df_m3_completo.parquet
    2. Preprocessing + train M3a
    3. Segment profiling M3c
    4. Train M3b con penetration features
    5. Calcola e salva m3_scores.parquet + profile_table.parquet

    Returns
    -------
    dict con chiavi: 'models_m3a', 'models_m3b', 'profile_table', 'm3_scores', 'metrics_m3a'
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== PIPELINE MODELLO M3 ===")

    parquet_path = PROCESSED_DIR / "df_m3_completo.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"{parquet_path} non trovato. Esegui prima run_eda_pipeline() "
            "oppure: python src/m3/pipeline.py --step eda"
        )

    df_m3 = pd.read_parquet(parquet_path)
    log.info(f" df_m3_completo caricato: {df_m3.shape}")

    X_tr, X_te, y_tr, y_te, feat_cols, impute = preprocess_m3a(df_m3)
    models_m3a, _ = train_m3a(X_tr, y_tr)
    preds_m3a, metrics = evaluate_m3a(models_m3a, X_te, y_te)

    df_all = build_full_dataset()
    profile_table, seg_pairs = run_segment_profiling(df_all)
    profile_table.to_parquet(PROCESSED_DIR / "profile_table.parquet", index=False)
    log.info(f" profile_table.parquet salvato: {len(profile_table):,} righe")

    X_m3b, y_m3b, feat_m3b, imp_m3b = build_m3b_dataset(df_all, profile_table, seg_pairs)
    models_m3b, _, X_te_m3b, y_te_m3b = train_m3b(X_m3b, y_m3b, imp_m3b)

    m3_scores = build_scores(df_all, df_m3, models_m3b, feat_m3b, imp_m3b,
                             models_m3a, X_te, preds_m3a, profile_table)
    m3_scores.to_parquet(PROCESSED_DIR / "m3_scores.parquet", index=False)
    log.info(f" m3_scores.parquet salvato: {len(m3_scores):,} clienti")
    log.info("=== PIPELINE MODELLO COMPLETATA ===")

    return {
        "models_m3a": models_m3a,
        "models_m3b": models_m3b,
        "profile_table": profile_table,
        "m3_scores": m3_scores,
        "metrics_m3a": metrics,
        "X_test_m3a": X_te,
        "y_test_m3a": y_te,
        "X_te_m3b": X_te_m3b,
        "y_te_m3b": y_te_m3b,
    }


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline M3 — YourMoney Recommendation Engine")
    p.add_argument(
        "--step",
        choices=["eda", "model", "all"],
        default="all",
        help="Passo da eseguire: 'eda', 'model', 'all'. Default: all",
    )
    p.add_argument(
        "--vip-soglia",
        type=float,
        default=1_000_000,
        help="Soglia assoluta (EUR) per flag_vip. Default: 1000000",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.step in ("eda", "all"):
        run_eda_pipeline(vip_soglia=args.vip_soglia)

    if args.step in ("model", "all"):
        run_model_pipeline()

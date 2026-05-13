"""
src/m1/train.py
===============
Pipeline riproducibile — Fase 1 (M1 Cold-Start).

Flusso:
    CSV grezzi -> pulizia -> one-hot encoding -> 4 DecisionTree -> joblib

Output in models/m1/:
    cc.joblib | cd.joblib | tit.joblib | ass.joblib

Ogni artifact e un dict:
    {
        'model': DecisionTreeClassifier (gia fittato),
        'feature_cols': list[str],
        'cat_cols': list[str],
        'num_cols': list[str],
        'no_mancante': bool,
        'reddito_vals': list[str],
        'product': str,
        'auc_train': float,
    }

Uso:
    python src/m1/train.py
    python src/m1/train.py --data-dir /path/alternativo/ai/csv
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

log = logging.getLogger(__name__)

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ── percorsi progetto ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import CSV_INPUT, CSV_BEHAVIOUR, CSV_UTILIZZO, RANDOM_SEED

MODELS_M1_DIR = PROJECT_ROOT / "models" / "m1"


# ── costanti per ogni modello ─────────────────────────────────────────────────

_PRODUCTS = [
    "Conto Corrente", "Conto Deposito", "Titoli", "Veicoli",
    "Rischi Finanziari e Tutela", "Salute e Previdenza", "Assicurazioni",
]
_ID_COLS = ["Id Cliente", "ID Cliente", "Cliente", "ID", "NDG", "Codice Fiscale"]

MODEL_CONFIGS = {
    "cc": {
        "target": "Conto Corrente",
        "extra_excl": ["Score rischio", "Genere"],
        "max_depth": 3,
        "class_weight": None,
        "no_mancante": False,
    },
    "cd": {
        "target": "Conto Deposito",
        "extra_excl": ["Score rischio"],
        "max_depth": 4,
        "class_weight": None,
        "no_mancante": False,
    },
    "tit": {
        "target": "Titoli",
        "extra_excl": ["Score rischio", "Genere"],
        "max_depth": 4,
        "class_weight": None,
        "no_mancante": False,
    },
    "ass": {
        "target": "Assicurazioni",
        "extra_excl": ["Score rischio", "Genere"],
        "max_depth": 4,
        "class_weight": "balanced",
        "no_mancante": True,
    },
}


# ── step 1: caricamento e merge ───────────────────────────────────────────────

def load_raw(data_dir: Path | None = None) -> pd.DataFrame:
    """Carica i 3 CSV, fa merge su 'Id Cliente', restituisce df_modulo1."""
    def _read(path: Path) -> pd.DataFrame:
        for sep in (";", ",", "\t"):
            try:
                df = pd.read_csv(path, sep=sep, encoding="utf-8", on_bad_lines="skip")
                if df.shape[1] > 1:
                    return df
            except Exception as e:
                log.debug("sep=%r failed on %s: %s", sep, path.name, e)
        return pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")

    if data_dir:
        input_path = data_dir / "df_input.csv"
        behaviour_path = data_dir / "df_behaviour.csv"
        utilizzo_path = data_dir / "df_utilizzo.csv"
    else:
        input_path = CSV_INPUT
        behaviour_path = CSV_BEHAVIOUR
        utilizzo_path = CSV_UTILIZZO

    df_input = _read(input_path)
    df_behaviour = _read(behaviour_path)
    df_utilizzo = _read(utilizzo_path)

    print(f" df_input: {df_input.shape}")
    print(f" df_behaviour:{df_behaviour.shape}")
    print(f" df_utilizzo: {df_utilizzo.shape}")

    def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
        return df

    df_input = _norm_cols(df_input)
    df_behaviour = _norm_cols(df_behaviour)
    df_utilizzo = _norm_cols(df_utilizzo)

    def _find_id_col(df: pd.DataFrame) -> str:
        for candidate in ("Id Cliente", "ID Cliente", "id_cliente", "IdCliente"):
            if candidate in df.columns:
                return candidate
        raise KeyError(f"Colonna ID non trovata. Colonne disponibili: {list(df.columns[:5])}")

    id_input = _find_id_col(df_input)
    id_beh = _find_id_col(df_behaviour)
    id_ut = _find_id_col(df_utilizzo)

    df_input = df_input.rename(columns={id_input: "Id Cliente"})
    df_behaviour = df_behaviour.rename(columns={id_beh: "Id Cliente"})
    df_utilizzo = df_utilizzo.rename(columns={id_ut: "Id Cliente"})

    df = (
        df_input
        .merge(df_behaviour, on="Id Cliente", how="inner")
        .merge(df_utilizzo, on="Id Cliente", how="inner")
    )
    print(f" merged: {df.shape}")
    return df


# ── step 2: pulizia ───────────────────────────────────────────────────────────

COLUMNS_TO_KEEP = [
    "Id Cliente",
    "Eta",
    "Genere",
    "Area Nascita",
    "Area Residenza",
    "Patrimonio Liquido",
    "Patrimonio Partecipazioni",
    "Patrimonio Immobili",
    "Num Immobili",
    "Professione",
    "Stato Civile",
    "Classe Eventi Negativi",
    "Score rischio",
    "Reddito",
    "Conto Corrente",
    "Conto Deposito",
    "Titoli",
    "Veicoli",
    "Rischi Finanziari e Tutela",
    "Salute e Previdenza",
    "Assicurazioni",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra colonne, pulisce numerici, rimuove outlier patrimonio."""
    keep = [c for c in COLUMNS_TO_KEEP if c in df.columns]
    df = df[keep].copy()

    for col in ["Patrimonio Liquido", "Patrimonio Partecipazioni", "Patrimonio Immobili"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )

    if "Score rischio" in df.columns:
        df["Score rischio"] = pd.to_numeric(
            df["Score rischio"].astype(str).str.replace(".", "", regex=False),
            errors="coerce",
        )

    before = len(df)
    df = df[df["Patrimonio Liquido"].fillna(0) <= 300_000_000]
    print(f" outlier rimossi (pat.liq. > 300M): {before - len(df)}")

    return df


# ── step 3: training di un singolo modello ────────────────────────────────────

def train_one(df: pd.DataFrame, key: str) -> dict:
    """Allena un DecisionTree per il prodotto specificato.

    Returns un artifact dict pronto per joblib.dump.
    """
    cfg = MODEL_CONFIGS[key]
    target = cfg["target"]

    excl = set(_ID_COLS + _PRODUCTS + cfg["extra_excl"])
    feature_cols_raw = [c for c in df.columns if c not in excl]

    X_raw = df[feature_cols_raw].copy()
    y = df[target].astype(int)

    num_candidates = ["Patrimonio Liquido", "Patrimonio Partecipazioni",
                      "Patrimonio Immobili", "Score rischio"]
    num_cols = [c for c in num_candidates if c in X_raw.columns]
    for col in num_cols:
        if X_raw[col].dtype == object:
            X_raw[col] = pd.to_numeric(
                X_raw[col].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )

    cat_cols = list(X_raw.select_dtypes(include=["object", "category"]).columns)

    if cfg["no_mancante"]:
        X_enc = pd.get_dummies(X_raw, columns=cat_cols, dummy_na=False)
        mancante = [c for c in X_enc.columns if "Mancante" in str(c)]
        X_enc = X_enc.drop(columns=mancante)
    else:
        X_raw[cat_cols] = X_raw[cat_cols].fillna("Mancante")
        X_enc = pd.get_dummies(X_raw, columns=cat_cols)

    feature_columns = list(X_enc.columns)

    model = DecisionTreeClassifier(
        max_depth=cfg["max_depth"],
        min_samples_leaf=100,
        class_weight=cfg["class_weight"],
        random_state=RANDOM_SEED,
    )
    model.fit(X_enc, y)

    y_prob = model.predict_proba(X_enc)[:, 1]
    auc_tr = roc_auc_score(y, y_prob)
    n_leaves = model.get_n_leaves()

    print(f" [{key}] target={target} | depth={cfg['max_depth']} | "
          f"leaves={n_leaves} | AUC_train={auc_tr:.3f}")

    reddito_vals = []
    if "Reddito" in df.columns:
        reddito_vals = sorted(df["Reddito"].dropna().unique().tolist())

    return {
        "model": model,
        "feature_cols": feature_columns,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "no_mancante": cfg["no_mancante"],
        "reddito_vals": reddito_vals,
        "product": target,
        "auc_train": round(auc_tr, 4),
    }


# ── step 4: salvataggio ───────────────────────────────────────────────────────

def save_artifact(artifact: dict, key: str) -> Path:
    """Salva il dict con joblib in models/m1/<key>.joblib."""
    MODELS_M1_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_M1_DIR / f"{key}.joblib"
    joblib.dump(artifact, out)
    return out


# ── main ──────────────────────────────────────────────────────────────────────

def run(data_dir: Path | None = None) -> None:
    """Esegue l'intera pipeline M1."""
    print("\n=== TRAIN M1 — COLD-START PIPELINE ===\n")

    print("[1/3] Caricamento e merge CSV...")
    df_raw = load_raw(data_dir)

    print("\n[2/3] Pulizia dataset...")
    df = clean(df_raw)
    print(f" Dataset finale: {df.shape}")

    if "Reddito" in df.columns:
        rv = sorted(df["Reddito"].dropna().unique().tolist())
        print(f"\n Valori unici 'Reddito' nel CSV (usali per REDDITO_MAP in server.py):")
        for v in rv:
            print(f"   {repr(v)}")

    print("\n[3/3] Training modelli...")
    for key in MODEL_CONFIGS:
        artifact = train_one(df, key)
        path = save_artifact(artifact, key)
        print(f" -> salvato: {path}")

    print("\n=== TRAINING COMPLETATO ===")
    print(f" Modelli in: {MODELS_M1_DIR}")
    print(" Prossimo step: python app/m1/server.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train M1 Cold-Start models")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Cartella con i CSV grezzi (default: usa config.py -> DATA_DIR)",
    )
    args = parser.parse_args()
    run(args.data_dir)

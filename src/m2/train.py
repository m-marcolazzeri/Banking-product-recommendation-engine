"""
train_m2.py — YourMoney Bank · Modulo 2: Cross-Selling & Upselling
=============================================================
Pipeline di training per il modello di cross-sell su clienti esistenti.

Differenza fondamentale da M1:
    - Le feature includono il PORTAFOGLIO CORRENTE del cliente (flag binari
      per ogni prodotto escluso il target). Il modello impara:
      "dato questo profilo E questi prodotti gia posseduti, quanto e probabile
      che il cliente adotti il prodotto X?"
    - Association rules calcolate sulla matrice prodotti → bundle recommendations.

Gestione aggregato Assicurazioni:
    - Assicurazioni = OR(Veicoli, RFT, Salute e Previdenza)
    - Per i modelli dei 3 sub-prodotti, Assicurazioni viene ESCLUSA dalle feature
    - Per il modello Assicurazioni, i 3 sub-prodotti vengono esclusi dalle feature
    - Per gli altri prodotti (CC, CD, Titoli), Assicurazioni e inclusa come feature

Uso:
    python src/train_m2.py
    python src/train_m2.py --from-csv  # forza rilettura dai CSV grezzi
"""

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from config import CSV_INPUT, CSV_BEHAVIOUR, CSV_UTILIZZO, RANDOM_SEED

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "m2"
MODELS_M2_DIR = PROJECT_ROOT / "models" / "m2"
RESULTS_PATH = PROJECT_ROOT / "outputs" / "module2_results.csv"
RULES_PATH = MODELS_M2_DIR / "association_rules.json"

SEED = RANDOM_SEED

# ── prodotti target ───────────────────────────────────────────────────────────
ALL_PRODUCTS = [
    "Conto Corrente", "Conto Deposito", "Titoli",
    "Veicoli", "Rischi Finanziari e Tutela", "Salute e Previdenza",
    "Assicurazioni",
]

# Per ogni prodotto target, quali altri prodotti NON devono entrare come feature
# (il target stesso + gli aggregati/sub-prodotti circolari)
PRODUCT_EXCLUSIONS = {
    "Conto Corrente": ["Conto Corrente"],
    "Conto Deposito": ["Conto Deposito"],
    "Titoli": ["Titoli"],
    "Veicoli": ["Veicoli", "Assicurazioni"],
    "Rischi Finanziari e Tutela": ["Rischi Finanziari e Tutela", "Assicurazioni"],
    "Salute e Previdenza": ["Salute e Previdenza", "Assicurazioni"],
    "Assicurazioni": ["Assicurazioni", "Veicoli",
                      "Rischi Finanziari e Tutela", "Salute e Previdenza"],
}

# Feature base (demografiche + comportamentali) usate da tutti i modelli
BASE_NUMERIC = [
    "Eta",
    "Patrimonio Liquido", "Patrimonio Partecipazioni", "Patrimonio Immobili",
    "Num Immobili",
    "Classe Eventi Negativi", "Score rischio", "Score Cella censuaria",
    "Mesi Rapporto",
    "Num CC", "Num Bancomat", "Num Servizi Telematici",
    "Saldo CC", "Raccolta Totale",
    "Op Sportello Totali",
    "Num Bonifici Ricevuti", "Importo Bonifici Ext Ricevuti",
    "Num Bonifici Eseguiti", "Importo Bonifici Ext Eseguiti",
    "Spese Totali", "Spese Medie Mensili",
    "Stipendio Medio Mensile",
    "cointestato", "Debito Flag",
    "eta_anomalia_flag", "liquidita_estrema_flag", "patrimonio_zero_flag",
    "stipendio_presente_flag", "raccolta_missing_flag",
    "ratio_spese_stipendio", "saldo_negativo_flag",
]
CAT_COLS = [
    "Genere", "Area Nascita", "Area Residenza",
    "Professione", "Stato Civile",
    "Reddito", "Patrimonio",
    "score_rischio_bin", "eta_fascia",
]


# ── caricamento ───────────────────────────────────────────────────────────────

def load_processed(from_csv: bool = False) -> pd.DataFrame:
    """Carica df_m2.parquet (gia pulito dal pipeline M1/M2).

    Se from_csv=True o il parquet non esiste, rilegge dai CSV grezzi.
    """
    parquet_path = PROCESSED_DIR / "df_m2.parquet"

    if not from_csv and parquet_path.exists():
        print(f" Carico da parquet: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        print(f" Shape: {df.shape}")
        return df

    print(" Parquet non trovato o --from-csv attivo. Rileggo dai CSV...")
    return _load_from_csv()


def _load_from_csv() -> pd.DataFrame:
    """Fallback: carica e merge dai CSV grezzi con auto-detect separatore."""
    def _read(path: Path) -> pd.DataFrame:
        for sep in (";", ",", "\t"):
            try:
                df = pd.read_csv(path, sep=sep, encoding="utf-8", on_bad_lines="skip")
                if df.shape[1] > 1:
                    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
                    return df
            except Exception:
                pass
        return pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")

    di = _read(CSV_INPUT)
    db = _read(CSV_BEHAVIOUR)
    du = _read(CSV_UTILIZZO)

    df = di.merge(db, on="Id Cliente", how="inner").merge(du, on="Id Cliente", how="inner")

    for col in ["Patrimonio Liquido", "Patrimonio Partecipazioni", "Patrimonio Immobili"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "."), errors="coerce"
            ).fillna(0)
    df = df[df["Patrimonio Liquido"].fillna(0) <= 300_000_000]
    for col in ALL_PRODUCTS + ["Score rischio", "Mesi Rapporto", "Eta",
                                "Num Immobili", "Classe Eventi Negativi"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    print(f" Shape dopo merge: {df.shape}")
    return df


# ── encoding ─────────────────────────────────────────────────────────────────

def encode(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encoding delle colonne categoriali.

    Restituisce df arricchito e la lista delle colonne generate.
    """
    df = df.copy()
    existing_cats = [c for c in CAT_COLS if c in df.columns]
    df[existing_cats] = df[existing_cats].fillna("N/D")

    dummies = pd.get_dummies(df[existing_cats], prefix=existing_cats, dtype=int)
    df = pd.concat([df.drop(columns=existing_cats), dummies], axis=1)

    dummy_cols = list(dummies.columns)
    return df, dummy_cols


# ── association rules ─────────────────────────────────────────────────────────

def compute_association_rules(
    product_df: pd.DataFrame,
    min_support: float = 0.005,
    min_confidence: float = 0.05,
) -> list[dict]:
    """Calcola association rules sui 6 prodotti atomici (escluso Assicurazioni).

    Restituisce lista di dict:
        {antecedent: [str], consequent: str,
         support: float, confidence: float, lift: float}
    ordinata per lift decrescente.
    """
    RULE_PRODUCTS = [
        "Conto Corrente", "Conto Deposito", "Titoli",
        "Veicoli", "Rischi Finanziari e Tutela", "Salute e Previdenza",
    ]
    prods = [p for p in RULE_PRODUCTS if p in product_df.columns]
    mat = product_df[prods].astype(int)

    freq = {p: mat[p].mean() for p in prods}
    rules = []

    for size in range(1, 4):
        for ante_combo in itertools.combinations(prods, size):
            ante_mask = mat[list(ante_combo)].all(axis=1)
            sup_ante = ante_mask.mean()
            if sup_ante < min_support:
                continue

            for cons in prods:
                if cons in ante_combo:
                    continue

                sup_joint = (ante_mask & mat[cons].astype(bool)).mean()
                if sup_joint < min_support:
                    continue

                conf = sup_joint / sup_ante if sup_ante > 0 else 0
                if conf < min_confidence:
                    continue

                lift = conf / freq[cons] if freq[cons] > 0 else 0

                rules.append({
                    "antecedent": list(ante_combo),
                    "consequent": cons,
                    "support": round(float(sup_joint), 5),
                    "confidence": round(float(conf), 4),
                    "lift": round(float(lift), 4),
                })

    rules.sort(key=lambda x: x["lift"], reverse=True)
    return rules


# ── training ──────────────────────────────────────────────────────────────────

def train_all(df: pd.DataFrame, dummy_cols: list[str]) -> list[dict]:
    """Allena un RandomForestClassifier per ogni prodotto.

    Per ogni modello:
        X = feature_base + product_flags (escluso target e circolari)
        y = flag del prodotto target
    """
    num_available = [c for c in BASE_NUMERIC if c in df.columns]
    base_features = num_available + dummy_cols

    results = []
    for target in ALL_PRODUCTS:
        if target not in df.columns:
            print(f" {target} non trovato nel dataset, salto.")
            continue

        excl = PRODUCT_EXCLUSIONS.get(target, [target])
        portfolio_flags = [p for p in ALL_PRODUCTS if p not in excl and p in df.columns]
        feature_cols = [c for c in base_features + portfolio_flags if c in df.columns]

        X = df[feature_cols].fillna(0)
        bool_cols = X.select_dtypes("bool").columns
        X[bool_cols] = X[bool_cols].astype(int)

        y = df[target].astype(int)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)

        proba_te = model.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, proba_te)
        ap = average_precision_score(y_te, proba_te)

        adoption_rate = y.mean()
        print(
            f" {target:<38} "
            f"adozione={adoption_rate*100:5.1f}% "
            f"AUC={auc:.4f} AP={ap:.4f} "
            f"n_features={len(feature_cols)}"
        )

        artifact = {
            "model": model,
            "feature_cols": feature_cols,
            "product": target,
            "auc": round(auc, 4),
            "ap": round(ap, 4),
            "adoption_rate": round(float(adoption_rate), 4),
        }
        safe = target.replace(" ", "_").replace("/", "_")
        joblib.dump(artifact, MODELS_M2_DIR / f"{safe}.joblib")

        results.append({
            "Prodotto": target,
            "Adozione_%": round(adoption_rate * 100, 2),
            "AUC": round(auc, 4),
            "AP": round(ap, 4),
            "N_features": len(feature_cols),
        })

    return results


# ── salvataggio dati demo ─────────────────────────────────────────────────────

def save_demo_index(df: pd.DataFrame, dummy_cols: list[str]) -> None:
    """Salva il dataset completo come parquet ottimizzato per lookup per ID nella demo.

    IMPORTANTE: df deve essere il DataFrame ORIGINALE (prima dell'encoding),
    in modo da preservare Professione/Reddito/Stato Civile come stringhe leggibili.
    """
    id_col = "Id Cliente"

    display_cols = [
        id_col, "Eta", "Genere", "Area Nascita", "Area Residenza",
        "Patrimonio Liquido", "Patrimonio Partecipazioni", "Patrimonio Immobili",
        "Num Immobili", "Professione", "Stato Civile", "Mesi Rapporto",
        "Reddito", "Patrimonio", "Saldo CC", "Raccolta Totale",
        "Spese Medie Mensili", "Stipendio Medio Mensile",
        "Num Servizi Telematici", "Debito Flag", "cointestato",
        "Importo Bonifici Ext Ricevuti", "Importo Bonifici Ext Eseguiti",
    ] + ALL_PRODUCTS + ["n_prodotti"]

    display_cols = [c for c in display_cols if c in df.columns]
    df[display_cols].to_parquet(MODELS_M2_DIR / "demo_index.parquet", index=False)

    joblib.dump(dummy_cols, MODELS_M2_DIR / "dummy_cols.joblib")
    print(f" Demo index: {MODELS_M2_DIR / 'demo_index.parquet'} ({len(df):,} clienti)")


# ── main ──────────────────────────────────────────────────────────────────────

def run(from_csv: bool = False) -> None:
    print("\n=== TRAIN M2 — CROSS-SELL PIPELINE ===\n")
    MODELS_M2_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "outputs").mkdir(parents=True, exist_ok=True)

    print("[1/4] Caricamento dataset...")
    df = load_processed(from_csv)

    print("\n[2/4] Encoding categoriali...")
    df_enc, dummy_cols = encode(df)
    print(f" Colonne dummy generate: {len(dummy_cols)}")

    print("\n[3/4] Training modelli...")
    results = train_all(df_enc, dummy_cols)
    pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)

    print("\n[4/4] Association rules + demo index...")
    rules = compute_association_rules(df[ALL_PRODUCTS])
    with open(RULES_PATH, "w") as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)
    print(f" Rules calcolate: {len(rules)}")
    print(f" Top 5 per lift:")
    for r in rules[:5]:
        print(f"   {r['antecedent']} -> {r['consequent']} "
              f"lift={r['lift']:.2f} conf={r['confidence']:.1%}")

    save_demo_index(df, dummy_cols)  # df originale: mantiene Professione/Reddito/Stato Civile

    print("\n=== TRAINING M2 COMPLETATO ===")
    print(pd.DataFrame(results)[["Prodotto", "Adozione_%", "AUC"]].to_string(index=False))
    print(f"\n Modelli -> {MODELS_M2_DIR}")
    print(" Prossimo step: streamlit run app/m2/demo.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-csv", action="store_true",
                        help="Rileggi dai CSV grezzi invece del parquet")
    args = parser.parse_args()
    run(from_csv=args.from_csv)

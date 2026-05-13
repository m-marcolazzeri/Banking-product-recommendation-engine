"""
m1_cold_start.py (pipeline.py)
================================
Modulo M1 — Cold Start Recommender per YourMoney Bank Recommendation Engine.

OBIETTIVO:
    Raccomandare prodotti bancari a clienti nuovi o senza storico comportamentale,
    usando esclusivamente dati demografici (eta, professione, patrimonio, ecc.).

APPROCCIO:
    - Un classificatore LightGBM binario per ogni prodotto (7 modelli)
    - Feature: solo demografiche (df_input_clean) — nessun dato comportamentale
    - Target: flag di possesso prodotto da df_utilizzo_clean
    - Gestione sbilanciamento classi: scale_pos_weight = n_neg / n_pos
    - Interpretabilita: SHAP TreeExplainer

OUTPUT:
    - outputs/m1_predictions.parquet
    - outputs/m1_recommendations.parquet
    - outputs/m1_metrics.json
    - outputs/plots/m1_shap_*.png
    - models/m1_*.lgb
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, classification_report,
)

# Path bootstrap: src/m1/pipeline.py -> src/ -> project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from config import RANDOM_SEED, PRODOTTI, PROCESSED_DIR

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAZIONE M1
# ─────────────────────────────────────────────────────────────────────────────

FEATURES_M1 = [
    "Eta",
    "Genere",
    "Area Nascita",
    "Area Residenza",
    "Stato Civile",
    "Professione",
    "Patrimonio Liquido",
    "Patrimonio Partecipazioni",
    "Patrimonio Immobili",
    "Num Immobili",
    "Classe Eventi Negativi",
    "Score rischio",
    "Score Cella censuaria",
    "Mesi Rapporto",
    "patrimonio_zero_flag",
    "liquidita_estrema_flag",
    "eta_anomalia_flag",
    "eta_fascia",
    "score_rischio_bin",
]

CATEGORICHE_M1 = [
    "Genere", "Area Nascita", "Area Residenza",
    "Stato Civile", "Professione", "eta_fascia", "score_rischio_bin",
]

PREREQUISITI = {
    "Titoli": "Conto Corrente",
    "Conto Deposito": "Conto Corrente",
    "Rischi Finanziari e Tutela": "Conto Corrente",
    "Salute e Previdenza": "Conto Corrente",
}

PARAMS_LGBM = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. PREPARAZIONE FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def prepara_features_m1(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Estrae e prepara le feature demografiche per M1.

    Returns:
        X : DataFrame con le feature pronte per LightGBM
        y : DataFrame con i 7 target binari (uno per prodotto)
        feat_names : lista dei nomi delle feature usate
    """
    feat_disponibili = [f for f in FEATURES_M1 if f in df.columns]
    feat_mancanti = [f for f in FEATURES_M1 if f not in df.columns]
    if feat_mancanti:
        print(f" Feature non trovate nel dataset (skippate): {feat_mancanti}")

    X = df[feat_disponibili].copy()

    for col in CATEGORICHE_M1:
        if col in X.columns:
            X[col] = X[col].astype("category")

    target_disponibili = [p for p in PRODOTTI if p in df.columns]
    y = df[target_disponibili].copy()
    for col in y.columns:
        y[col] = y[col].fillna(0).astype(int)

    return X, y, feat_disponibili


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAINING SINGOLO PRODOTTO
# ─────────────────────────────────────────────────────────────────────────────

def addestra_modello(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    prodotto: str,
    early_stopping_rounds: int = 50,
    verbose_eval: int = 100,
) -> lgb.LGBMClassifier:
    """
    Addestra un classificatore LightGBM per un singolo prodotto.
    Gestisce automaticamente lo sbilanciamento delle classi tramite scale_pos_weight.
    """
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    spw = round(n_neg / n_pos, 2) if n_pos > 0 else 1.0

    print(f" Positivi: {n_pos:,} ({n_pos/len(y_train)*100:.1f}%) | "
          f"Negativi: {n_neg:,} | scale_pos_weight: {spw}")

    params = PARAMS_LGBM.copy()
    params["scale_pos_weight"] = spw

    model = lgb.LGBMClassifier(**params)

    cat_features = [c for c in CATEGORICHE_M1 if c in X_train.columns]

    model.fit(
        X_train, y_train,
        categorical_feature=cat_features,
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(verbose_eval),
        ],
        eval_set=[(X_train, y_train)],
    )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# 3. VALUTAZIONE
# ─────────────────────────────────────────────────────────────────────────────

def valuta_modello(
    model: lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    prodotto: str,
    soglia: float = 0.5,
) -> dict:
    """
    Valuta le performance del modello su test set.

    Returns:
        dict con AUC-ROC, Average Precision, F1, e best_threshold
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= soglia).astype(int)

    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    from sklearn.metrics import precision_recall_curve
    precisions, recalls, soglie_pr = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores)
    best_thr = float(soglie_pr[best_idx]) if best_idx < len(soglie_pr) else soglia
    best_f1 = float(f1_scores[best_idx])

    metriche = {
        "prodotto": prodotto,
        "auc_roc": round(float(auc), 4),
        "avg_precision": round(float(ap), 4),
        "f1_soglia_05": round(float(f1), 4),
        "f1_ottimale": round(best_f1, 4),
        "soglia_ottimale": round(best_thr, 4),
        "n_test": int(len(y_test)),
        "n_positivi_test": int(y_test.sum()),
    }

    print(f" AUC-ROC: {auc:.4f} | Avg Precision: {ap:.4f} | "
          f"F1@0.5: {f1:.4f} | Best F1: {best_f1:.4f} (soglia: {best_thr:.3f})")

    return metriche


# ─────────────────────────────────────────────────────────────────────────────
# 4. SHAP — INTERPRETABILITA
# ─────────────────────────────────────────────────────────────────────────────

def genera_shap_plot(
    model: lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    prodotto: str,
    output_dir: Path,
    max_display: int = 15,
    n_sample: int = 2000,
) -> None:
    """
    Genera e salva il SHAP summary plot per un prodotto.

    Args:
        model: modello LightGBM addestrato
        X_test: feature del test set
        prodotto: nome del prodotto (usato nel titolo e filename)
        output_dir: cartella dove salvare il PNG
        max_display: numero di feature da mostrare
        n_sample: righe campionate per calcolo SHAP
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(X_test) > n_sample:
        X_sample = X_test.sample(n=n_sample, random_state=RANDOM_SEED)
    else:
        X_sample = X_test.copy()

    X_num = X_sample.copy()
    for col in X_num.select_dtypes(include="category").columns:
        X_num[col] = X_num[col].cat.codes.astype(float)
    X_num = X_num.astype(float)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_num)

    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        sv, X_num,
        max_display=max_display,
        show=False,
        plot_type="dot",
    )
    prodotto_clean = prodotto.replace(" ", "_").replace("/", "-")
    plt.title(f"SHAP — M1 Cold Start — {prodotto}", fontsize=13, pad=12)
    plt.tight_layout()
    plot_path = output_dir / f"m1_shap_{prodotto_clean}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f" SHAP plot salvato: {plot_path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GENERAZIONE RACCOMANDAZIYourMoney
# ─────────────────────────────────────────────────────────────────────────────

def genera_raccomandazioni(
    df: pd.DataFrame,
    probas: pd.DataFrame,
    n_top: int = 3,
    applica_prerequisiti: bool = True,
) -> pd.DataFrame:
    """
    Genera le top-N raccomandazioni per ogni cliente.

    Logica:
        1. Per ogni cliente, ordina i prodotti per probabilita predetta (desc)
        2. Escludi prodotti gia posseduti
        3. Applica prerequisiti di business
        4. Prendi i top-N prodotti rimanenti
    """
    raccomandazioni = []

    for idx, row in probas.iterrows():
        id_cliente = idx

        prodotti_posseduti = set()
        for prod in PRODOTTI:
            if prod in df.columns and prod in probas.columns:
                val = df.loc[idx, prod] if idx in df.index else 0
                if pd.notna(val) and int(val) == 1:
                    prodotti_posseduti.add(prod)

        candidati = (
            row[PRODOTTI]
            .dropna()
            .sort_values(ascending=False)
        )
        candidati = candidati[~candidati.index.isin(prodotti_posseduti)]

        if applica_prerequisiti:
            da_rimuovere = set()
            for prod, prereq in PREREQUISITI.items():
                if prod in candidati.index and prereq not in prodotti_posseduti:
                    da_rimuovere.add(prod)
            candidati = candidati[~candidati.index.isin(da_rimuovere)]

        top = candidati.head(n_top)

        rec = {"Id Cliente": id_cliente}
        for i, (prod, prob) in enumerate(top.items(), 1):
            rec[f"Raccomandazione_{i}"] = prod
            rec[f"Probabilita_{i}"] = round(float(prob), 4)
        for i in range(len(top) + 1, n_top + 1):
            rec[f"Raccomandazione_{i}"] = None
            rec[f"Probabilita_{i}"] = None

        raccomandazioni.append(rec)

    return pd.DataFrame(raccomandazioni).set_index("Id Cliente")


# ─────────────────────────────────────────────────────────────────────────────
# 6. PIPELINE COMPLETA M1
# ─────────────────────────────────────────────────────────────────────────────

def esegui_m1(
    df_m1: pd.DataFrame,
    output_dir: Path,
    models_dir: Path,
    plots_dir: Path,
    test_size: float = 0.2,
    n_top_raccomandazioni: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Pipeline completa M1: training, valutazione, SHAP, raccomandazioni.

    Args:
        df_m1: dataset M1 (input_clean ∩ utilizzo_clean)
        output_dir: cartella output per Parquet e JSON
        models_dir: cartella per salvare i modelli .lgb
        plots_dir: cartella per salvare i SHAP plot PNG
        test_size: proporzione test set (default 20%)
        n_top_raccomandazioni: top-N prodotti da raccomandare

    Returns:
        probas_df, raccomandazioni, metriche_tutte
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(" M1 — COLD START RECOMMENDER")
    print("=" * 70)

    print("\n Preparazione feature e target...")
    X, y, feat_names = prepara_features_m1(df_m1)
    print(f" Feature usate: {len(feat_names)}")
    print(f" Campioni totali: {len(X):,}")
    print(f" Prodotti target: {list(y.columns)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, shuffle=True
    )
    print(f"\n Train: {len(X_train):,} | Test: {len(X_test):,}")

    metriche_tutte = {}
    modelli = {}
    probas_train = pd.DataFrame(index=X_train.index)
    probas_test = pd.DataFrame(index=X_test.index)

    for prodotto in y.columns:
        print(f"\n{'─'*60}")
        print(f" Prodotto: {prodotto}")
        print(f"{'─'*60}")

        y_tr = y_train[prodotto]
        y_te = y_test[prodotto]

        if y_tr.sum() < 10:
            print(f" Troppi pochi positivi ({y_tr.sum()}) — prodotto skippato")
            continue

        model = addestra_modello(X_train, y_tr, prodotto)

        metriche = valuta_modello(model, X_test, y_te, prodotto)
        metriche_tutte[prodotto] = metriche

        probas_train[prodotto] = model.predict_proba(X_train)[:, 1]
        probas_test[prodotto] = model.predict_proba(X_test)[:, 1]

        print(f" Calcolo SHAP...")
        genera_shap_plot(model, X_test, prodotto, plots_dir)

        prod_clean = prodotto.replace(" ", "_").replace("/", "-")
        model_path = models_dir / f"m1_{prod_clean}.lgb"
        model.booster_.save_model(str(model_path))
        modelli[prodotto] = model
        print(f" Modello salvato: {model_path.name}")

    print(f"\n\n{'='*70}")
    print(" Predizione su dataset completo...")
    probas_full = pd.DataFrame(index=X.index)
    for prodotto, model in modelli.items():
        probas_full[prodotto] = model.predict_proba(X)[:, 1]

    print(f"\n Generazione raccomandazioni (top {n_top_raccomandazioni})...")
    raccomandazioni = genera_raccomandazioni(
        df_m1.set_index("Id Cliente") if "Id Cliente" in df_m1.columns else df_m1,
        probas_full,
        n_top=n_top_raccomandazioni,
    )

    for i in range(1, n_top_raccomandazioni + 1):
        col = f"Raccomandazione_{i}"
        if col in raccomandazioni.columns:
            dist = raccomandazioni[col].value_counts()
            print(f"\n Distribuzione Raccomandazione #{i}:")
            for prod, cnt in dist.items():
                print(f"   {prod:<35}: {cnt:>7,} ({cnt/len(raccomandazioni)*100:.1f}%)")

    print(f"\n\n Salvataggio output...")

    prob_path = output_dir / "m1_predictions.parquet"
    probas_full.reset_index().to_parquet(prob_path, index=False)
    print(f" Probabilita salvate: {prob_path.name} ({len(probas_full):,} clienti)")

    rec_path = output_dir / "m1_recommendations.parquet"
    raccomandazioni.reset_index().to_parquet(rec_path, index=False)
    print(f" Raccomandazioni salvate: {rec_path.name}")

    met_path = output_dir / "m1_metrics.json"
    with open(met_path, "w", encoding="utf-8") as f:
        json.dump(metriche_tutte, f, indent=2, ensure_ascii=False)
    print(f" Metriche salvate: {met_path.name}")

    print(f"\n\n{'='*70}")
    print(" RIEPILOGO METRICHE M1")
    print(f"{'='*70}")
    print(f" {'Prodotto':<35} {'AUC-ROC':>8} {'Avg Prec':>9} {'F1 Best':>8}")
    print(f" {'-'*35} {'-'*8} {'-'*9} {'-'*8}")
    for prod, m in metriche_tutte.items():
        print(f" {prod:<35} {m['auc_roc']:>8.4f} {m['avg_precision']:>9.4f} {m['f1_ottimale']:>8.4f}")

    return probas_full, raccomandazioni, metriche_tutte

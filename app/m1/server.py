"""
server.py — YourMoney Bank Recommendation Engine (M1: Cold-Start)
=================================================================
Loads the 4 serialised models from models/m1/ and serves predictions via Flask.

Prerequisites:
    python src/m1/train.py

Run:
    python app/m1/server.py

Endpoint:
    POST http://localhost:5000/predict
    Content-Type: application/json

    Payload:
    {
        "eta": 45,
        "genere": "M",
        "areaNascita": "NORD",
        "areaResidenza": "CENTRO",
        "patLiquido": 50000,
        "patPartecipazioni": 0,
        "patImmobili": 120000,
        "numImmobili": 1,
        "professione": "IMPIEGATO/A",
        "statoCivile": "CONIUGATO_A",
        "classeEventi": 0,
        "scoreRischio": "",
        "redditoVal": "28_55"
    }

    Response:
    {
        "cc": {"cluster": 3, "prob": 85.5},
        "cd": {"cluster": 7, "prob": 28.1},
        "tit": {"cluster": 2, "prob": 12.3},
        "ass": {"cluster": 5, "prob": 41.6}
    }

Note: if REDDITO_MAP values differ from your df_behaviour.csv, update the mapping below.
Run `python src/m1/train.py` to print unique income values from the training set.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

APP_DIR      = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent.parent
MODELS_DIR   = PROJECT_ROOT / "models" / "m1"

app = Flask(__name__)
CORS(app)

# Frontend shortcode → CSV column value
REDDITO_MAP: dict[str, str] = {
    "lt15":  "<15K",
    "15_28": "15K-28K",
    "28_55": "28K-55K",
    "55_75": "55K-75K",
    "gt75":  ">75K",
    "":      None,
}

# JSON key → training column name
FIELD_MAP: dict[str, str] = {
    "eta":              "Eta",
    "genere":           "Genere",
    "areaNascita":      "Area Nascita",
    "areaResidenza":    "Area Residenza",
    "patLiquido":       "Patrimonio Liquido",
    "patPartecipazioni":"Patrimonio Partecipazioni",
    "patImmobili":      "Patrimonio Immobili",
    "numImmobili":      "Num Immobili",
    "professione":      "Professione",
    "statoCivile":      "Stato Civile",
    "classeEventi":     "Classe Eventi Negativi",
    "scoreRischio":     "Score rischio",
    "redditoVal":       "Reddito",
}

ARTIFACTS: dict[str, dict] = {}


def load_models() -> None:
    """Load the 4 joblib artifacts into memory at server startup."""
    for key in ("cc", "cd", "tit", "ass"):
        path = MODELS_DIR / f"{key}.joblib"
        if path.exists():
            ARTIFACTS[key] = joblib.load(path)
            n_leaves = ARTIFACTS[key]["model"].get_n_leaves()
            print(f"  [{key}] loaded — {n_leaves} leaves | "
                  f"AUC_train={ARTIFACTS[key].get('auc_train', 'N/A')}")
        else:
            print(f"  [{key}] model not found at {path}")
            print(f"  Run: python src/m1/train.py")

    if not ARTIFACTS:
        print("\n  No models found. Run `python src/m1/train.py` before starting the server.")


def build_raw_row(payload: dict) -> dict:
    """Map JSON payload keys to training column names."""
    row = {}
    for json_key, col_name in FIELD_MAP.items():
        val = payload.get(json_key, None)
        if json_key == "redditoVal":
            val = REDDITO_MAP.get(str(val or ""), val)
        if val == "" or val == "null":
            val = None
        row[col_name] = val
    return row


def predict_for_product(artifact: dict, raw_row: dict) -> dict:
    """Run inference for a single product. Aligns features to training columns via reindex."""
    df = pd.DataFrame([raw_row])

    for col in artifact["num_cols"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )

    cat_cols         = artifact["cat_cols"]
    cat_cols_present = [c for c in cat_cols if c in df.columns]

    if artifact["no_mancante"]:
        df_enc    = pd.get_dummies(df, columns=cat_cols_present, dummy_na=False)
        mancante  = [c for c in df_enc.columns if "Mancante" in str(c)]
        df_enc    = df_enc.drop(columns=mancante)
    else:
        df[cat_cols_present] = df[cat_cols_present].fillna("Mancante")
        df_enc               = pd.get_dummies(df, columns=cat_cols_present)

    df_aligned = df_enc.reindex(columns=artifact["feature_cols"], fill_value=0)
    prob_pct   = float(artifact["model"].predict_proba(df_aligned)[0][1] * 100)
    leaf_id    = int(artifact["model"].apply(df_aligned)[0])

    return {"cluster": leaf_id, "prob": round(prob_pct, 1)}


@app.route("/predict", methods=["POST"])
def predict():
    """Return adoption probability for the 4 cold-start products."""
    if not ARTIFACTS:
        return jsonify({"error": "Models not loaded. Run python src/m1/train.py"}), 503

    payload = request.get_json(force=True)
    if not payload:
        return jsonify({"error": "Missing JSON payload"}), 400

    raw_row = build_raw_row(payload)
    result  = {}
    for key, artifact in ARTIFACTS.items():
        try:
            result[key] = predict_for_product(artifact, raw_row)
        except Exception as e:
            result[key] = {"error": str(e), "cluster": None, "prob": None}

    return jsonify(result)


@app.route("/health", methods=["GET"])
def health():
    """Healthcheck endpoint."""
    return jsonify({
        "status":           "ok",
        "models_loaded":    list(ARTIFACTS.keys()),
        "models_missing":   [k for k in ("cc", "cd", "tit", "ass") if k not in ARTIFACTS],
    })


if __name__ == "__main__":
    print("\n=== YourMoney Bank — Cold-Start Server (M1) ===")
    print(f"  Loading models from: {MODELS_DIR}\n")
    load_models()
    print(f"\n  Server listening on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)

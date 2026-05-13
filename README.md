# YourMoney Bank — Recommendation Engine

An end-to-end banking product recommendation system covering the full client lifecycle: cold-start scoring for new clients, cross-sell for existing ones, investment propensity scoring, and archetype-based pitch generation. Four independent modules, each with an interactive Streamlit dashboard and a unified entry point.

---

## Requirements

Python 3.10+. Install all dependencies once:

```bash
pip install -r requirements.txt
```

---

## Data setup

Place the four raw CSV files in `data/raw/` before running any pipeline:

```
data/raw/
├── df_input.csv       ← client demographics and product flags
├── df_utilizzo.csv    ← product ownership and behavioural aggregates
├── df_behaviour.csv   ← transaction and relationship KPIs
└── df_titoli.csv      ← securities transaction history (M3 only)
```

No other path configuration is needed — the entire project uses relative paths via `src/config.py`.

---

## Quick start — Unified Dashboard (recommended)

The primary entry point integrates all four modules in a single interface:

```bash
streamlit run app/main.py
```

Opens automatically at `http://localhost:8501`. The sidebar lets you switch between:

| Section | Module | Description |
|---------|--------|-------------|
| **New Client Assessment** | M1 | Cold-start scoring for prospective clients (demographics only) |
| **Portfolio Opportunities** | M2 | Next-best-product ranking for existing clients |
| **Securities Pipeline** | M3 | Investment propensity scoring and RM priority list |
| **Commercial Proposals** | M4 | Archetype-based pitch generator and Word export |

> **Prerequisites:** run the module pipelines before launching the dashboard (see below). If the pre-computed `.joblib` files are already present in the repo, only the parquet files need to be generated — either by running the pipelines on real data or via `generate_demo_data.py`.

---

## Quick start without real data

If you don't have the original CSV files, run the demo data generator first. It synthesises 500 clients, scores them through all trained models, and writes the parquet files the dashboards need — no real client data involved:

```bash
python generate_demo_data.py
streamlit run app/main.py
```

---

## Module pipelines

Run these once to train models and generate processed data:

```bash
# M1 — train cold-start decision trees (outputs to models/m1/)
python src/m1/train.py

# M2 — train cross-sell models and association rules (outputs to models/m2/)
python src/m2/train.py

# M3 — securities EDA then propensity scoring (outputs to data/processed/m3/)
python src/m3/pipeline.py --step eda
python src/m3/pipeline.py --step model

# M4 — build pitch table from M1+M2+M3 outputs (outputs to data/processed/m4/)
python src/m4/pipeline.py
```

---

## Standalone dashboards

Each module also has an independent dashboard:

```bash
# M1 — Cold-Start (Flask API + HTML frontend)
python app/m1/server.py          # starts API on localhost:5000
# then open app/m1/frontend.html in the browser

# M2 — Portfolio Opportunities
streamlit run app/m2/demo.py

# M3 — Securities Pipeline
streamlit run app/m3/dashboard.py

# M4 — Commercial Proposals
streamlit run app/m4/dashboard.py
```

M2, M3 and M4 use Streamlit on port 8501 — run them one at a time or specify a port with `--server.port`.

---

## Module overview

### M1 — Cold-Start Scoring

**Problem:** no transaction history available (new or prospective client).

**Approach:** four shallow `DecisionTreeClassifier` models (max depth 3–4, min 100 samples/leaf), one each for *Conto Corrente*, *Conto Deposito*, *Titoli*, and *Assicurazioni* (aggregate). Features are purely demographic: age, gender, area, wealth components, income bracket, profession, civil status, and credit risk class. No portfolio ownership data is used, by design.

*Veicoli*, *Rischi Finanziari e Tutela*, and *Salute e Previdenza* are not modelled individually in M1 — they are covered by the Assicurazioni aggregate and by M2 once the client is onboarded.

---

### M2 — Cross-Sell & Upselling

**Problem:** rank the products a client does not yet own by adoption likelihood.

**Approach:** seven `RandomForestClassifier` models (one per product), trained on demographics + behavioural aggregates + current product portfolio. Including the client's existing products as binary features lets the model capture ownership patterns (e.g. clients with *Titoli* are more likely to hold *Conto Deposito*).

*Assicurazioni* is treated as an aggregate: it equals `OR(Veicoli, Rischi Finanziari e Tutela, Salute e Previdenza)`. To avoid circular features, sub-products are excluded from each other's feature sets.

Association rules (Apriori, min support 5%, confidence 60%) provide bundle recommendations as a complement to the probabilistic scores. Each model artifact also stores the product's training-set adoption rate, used as the baseline for the relative probability metric.

---

### M3 — Securities Propensity Scoring

**Problem:** among all clients, identify who is most likely to invest in securities and which existing investors are highest-value.

**Two sub-models:**

- **M3a (investor quality):** binary `LightGBM` classifier trained on existing *Titoli* clients, separating High-Value investors from Standard ones. Features are securities-specific KPIs derived from `df_titoli`: total portfolio value (`cv_totale`), annualised commission rate, annualised return gap, and transaction frequency. High-Value flag is set at `cv_totale ≥ €1M`.

- **M3b (investment propensity):** binary `LightGBM` classifier trained on all clients (existing Titoli holders as positive class), predicting likelihood of holding or acquiring securities. Features combine demographics and behavioural aggregates from M2.

Priority tiers (High / Medium / Low) for the RM list are assigned via intra-segment percentile rank rather than absolute score thresholds, to avoid calibration compression artefacts and ensure a stable tier distribution regardless of overall score scale.

---

### M4 — Commercial Proposals

**Problem:** translate scores into actionable, personalised RM recommendations.

**Approach:** M4 runs batch inference over all clients using the M1 and M2 model artifacts, then joins results with the M3 scores. Each client is assigned one of eight archetypes (e.g. *Conservative Saver*, *Growth Investor*, *Insurance-Focused*) based on their portfolio composition and score profile. From the archetype and scores, M4 selects one primary product and up to two secondary products, and fills a pitch template with client-specific figures. Pitches can be exported as Word documents.

---

## Project structure

```
YourMoney-recommendation-system/
├── data/
│   ├── raw/                ← place the 4 CSV files here (gitignored)
│   └── processed/
│       ├── m1/             df_m1.parquet
│       ├── m2/             df_m2.parquet, demo_index.parquet
│       ├── m3/             m3_scores.parquet, profile_table.parquet, titoli_aggregato_m3.parquet
│       └── m4/             pitch_table.parquet
├── src/
│   ├── config.py           Global paths, random seed, thresholds
│   ├── utils.py            Shared data loaders and utilities
│   ├── m1/train.py         M1: CSV → 4 DecisionTree → joblib
│   ├── m2/train.py         M2: parquet → 7 RandomForest + association rules → joblib
│   ├── m3/pipeline.py      M3: securities KPIs → LightGBM (M3a + M3b) → scores parquet
│   └── m4/pipeline.py      M4: M1+M2+M3 scores → archetype → pitch table
├── notebooks/
│   ├── eda/                01_eda.ipynb
│   ├── m1/                 02_m1_cold_start.ipynb
│   ├── m2/                 03_m2_cross_sell.ipynb
│   ├── m3/                 04_m3_eda.ipynb, 05_m3_model.ipynb
│   └── m4/                 06_m4_pitch.ipynb
├── models/
│   ├── m1/                 cc.joblib, cd.joblib, tit.joblib, ass.joblib
│   └── m2/                 *.joblib (7 models), association_rules.json, dummy_cols.joblib
├── app/
│   ├── main.py             ← Unified Streamlit dashboard (primary entry point)
│   ├── m1/                 server.py (Flask API), frontend.html
│   ├── m2/                 demo.py (standalone Streamlit)
│   ├── m3/                 dashboard.py (standalone Streamlit)
│   └── m4/                 dashboard.py (standalone Streamlit)
├── outputs/
│   ├── m1/                 training figures
│   ├── m2/                 results.csv, SHAP plots
│   ├── m3/                 ROC curves, penetration rate charts
│   └── m4/pitches/         <client_id>/summary_*.json + pitch_*.docx
├── docs/                   Technical documentation, project slides
├── generate_demo_data.py   Synthetic data generator (500 clients, no real data)
└── requirements.txt
```

---

## Design notes

**Relative probability as primary metric.** All dashboards display the delta between the client's predicted adoption probability and the global category average (e.g. +12.3 pp). The absolute score is always shown as secondary context. This makes it immediately clear which clients are genuinely above-average opportunities, regardless of product-level base rates.

**M1/M2 feature separation.** M1 intentionally uses only demographic features — it is designed for clients with no transaction history. M2 adds the full behavioural profile and current portfolio, so the two models answer different questions and are not interchangeable.

**Reproducibility.** All random seeds are fixed to 42 across every module via `src/config.py`.

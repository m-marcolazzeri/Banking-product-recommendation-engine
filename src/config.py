"""
config.py
=========
Central configuration for the YourMoney Bank Recommendation Engine.
All modules read paths and constants from here — no other path configuration needed.
"""

from pathlib import Path

# Raw CSV directory — place the 4 original CSV files here before running any pipeline.
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Project root (parent of /src)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Processed data paths — organised by module
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_M1  = PROCESSED_DIR / "m1"
PROCESSED_M2  = PROCESSED_DIR / "m2"
PROCESSED_M3  = PROCESSED_DIR / "m3"
PROCESSED_M4  = PROCESSED_DIR / "m4"

# Output paths
MODELS_DIR  = PROJECT_ROOT / "outputs" / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
FIGURES_EDA = PROJECT_ROOT / "outputs" / "eda"
FIGURES_M1  = PROJECT_ROOT / "outputs" / "m1"
FIGURES_M2  = PROJECT_ROOT / "outputs" / "m2"
FIGURES_M3  = PROJECT_ROOT / "outputs" / "m3"
FIGURES_M4  = PROJECT_ROOT / "outputs" / "m4"

# M3 model thresholds
M3_HIGH_VALUE_PERCENTILE   = 0.75  # P75 commissions — high-value investor cutoff
M3_OUTLIER_LOW_PERCENTILE  = 0.01  # bottom 1% trade value excluded as outlier
M3_OUTLIER_HIGH_PERCENTILE = 0.99  # top 1% trade value excluded as outlier
M3_VIP_THRESHOLD           = 1_000_000  # VIP flag: total portfolio value > €1M (cv_totale)
M3B_GLOBAL_AVG_PROPENSITY = 0.15       # M3b global securities adoption rate (training set)

# Raw CSV paths
CSV_INPUT    = DATA_DIR / "df_input.csv"
CSV_UTILIZZO = DATA_DIR / "df_utilizzo.csv"
CSV_BEHAVIOUR= DATA_DIR / "df_behaviour.csv"
CSV_TITOLI   = DATA_DIR / "df_titoli.csv"

# Global random seed for reproducibility
RANDOM_SEED = 42

# Product names (target columns in df_utilizzo)
PRODOTTI = [
    "Conto Corrente",
    "Conto Deposito",
    "Titoli",
    "Veicoli",
    "Rischi Finanziari e Tutela",
    "Salute e Previdenza",
    "Assicurazioni",
]

# Numeric columns in df_titoli that arrive as strings and need type conversion
TITOLI_NUMERIC_COLS = [
    "Quantita",
    "Controvalore Lordo",
    "Prezzo Unitario",
    "Spese Effettive",
    "Commissioni Effettive",
]

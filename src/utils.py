"""
utils.py
========
Shared utility functions used across all project modules.
Handles: data loading, memory optimisation, encoding, global seed, and plotting helpers.
"""

import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    RANDOM_SEED,
    CSV_INPUT, CSV_UTILIZZO, CSV_BEHAVIOUR, CSV_TITOLI,
    TITOLI_NUMERIC_COLS, PRODOTTI,
    PROCESSED_DIR,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# RIPRODUCIBILITÀ
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix the random seed for Python, NumPy, and scikit-learn to ensure reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


# ─────────────────────────────────────────────────────────────────────────────
# OTTIMIZZAZIONE MEMORIA
# ─────────────────────────────────────────────────────────────────────────────

def ottimizza_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Riduce l'utilizzo di memoria downcastando interi e float.
    Converte automaticamente colonne con bassa cardinalità in categoria.
    """
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].nunique() < 50:
            df[col] = df[col].astype("category")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# CARICAMENTO DATASET
# ─────────────────────────────────────────────────────────────────────────────

def carica_input(path: Path = CSV_INPUT) -> pd.DataFrame:
    """
    Carica df_input.csv (222.295 righe x 15 colonne).
    Contiene dati demografici e profilo base del cliente.
    """
    dtypes = {
        "Id Cliente": "string",
        "Eta": "Int16",
        "Genere": "category",
        "Area Nascita": "category",
        "Area Residenza": "category",
        "Patrimonio Liquido": "float32",
        "Patrimonio Partecipazioni": "float32",
        "Patrimonio Immobili": "float32",
        "Num Immobili": "Int16",
        "Classe Eventi Negativi": "float32",
        "Score rischio": "float32",
        "Score Cella censuaria": "float32",
        "Professione": "category",
        "Mesi Rapporto": "Int16",
        "Stato Civile": "category",
    }
    df = pd.read_csv(path, dtype=dtypes, low_memory=False)
    print(f" df_input caricato: {df.shape[0]:,} righe x {df.shape[1]} colonne")
    return df


def carica_utilizzo(path: Path = CSV_UTILIZZO) -> pd.DataFrame:
    """
    Carica df_utilizzo.csv (222.295 righe x 8 colonne).
    Contiene i flag binari di possesso prodotto — variabili target per M1 e M2.
    """
    dtypes = {
        "Id Cliente": "string",
        "Conto Corrente": "Int8",
        "Conto Deposito": "Int8",
        "Titoli": "Int8",
        "Veicoli": "Int8",
        "Rischi Finanziari e Tutela": "Int8",
        "Salute e Previdenza": "Int8",
        "Assicurazioni": "Int8",
    }
    df = pd.read_csv(path, dtype=dtypes, low_memory=False)
    print(f" df_utilizzo caricato: {df.shape[0]:,} righe x {df.shape[1]} colonne")
    return df


def carica_behaviour(path: Path = CSV_BEHAVIOUR) -> pd.DataFrame:
    """
    Carica df_behaviour.csv (222.295 righe x 18 colonne).
    Contiene dati comportamentali e transazionali.
    """
    dtypes = {
        "Id Cliente": "string",
        "Patrimonio": "category",
        "Reddito": "category",
        "Num CC": "float32",
        "Num Bancomat": "float32",
        "Num Servizi Telematici": "float32",
        "Saldo CC": "float32",
        "Raccolta Totale": "float32",
        "Op Sportello Totali": "Int32",
        "Num Bonifici Ricevuti": "Int32",
        "Importo Bonifici Ext Ricevuti": "float32",
        "Num Bonifici Eseguiti": "Int32",
        "Importo Bonifici Ext Eseguiti": "float32",
        "Spese Totali": "float32",
        "Spese Medie Mensili": "float32",
        "Stipendio Medio Mensile": "float32",
        "cointestato": "Int8",
        "Debito Flag": "Int8",
    }
    df = pd.read_csv(path, dtype=dtypes, low_memory=False)
    print(f" df_behaviour caricato: {df.shape[0]:,} righe x {df.shape[1]} colonne")
    return df


def carica_titoli(
    path: Path = CSV_TITOLI,
    chunksize: int = 300_000,
) -> pd.DataFrame:
    """
    Carica df_titoli.csv in chunk per gestire i 1.65 milioni di righe.
    Esegue il cast delle colonne numeriche durante il caricamento.
    """
    parse_dates = ["Data Operazione"]
    chunks = []

    print(f" Caricamento df_titoli in chunk da {chunksize:,} righe...")
    for i, chunk in enumerate(
        pd.read_csv(path, chunksize=chunksize, low_memory=False,
                    parse_dates=parse_dates, dtype={"Id Cliente": "string"})
    ):
        for col in TITOLI_NUMERIC_COLS:
            if col in chunk.columns:
                chunk[col] = (
                    chunk[col]
                    .astype(str)
                    .str.replace(",", ".", regex=False)
                    .str.replace(r"\s", "", regex=True)
                    .pipe(pd.to_numeric, errors="coerce")
                    .astype("float32")
                )
        for col in ["Segno", "Categoria", "Tipo Titolo", "Divisa", "Esperienza Finanziaria"]:
            if col in chunk.columns:
                chunk[col] = chunk[col].astype("category")
        chunks.append(chunk)
        print(f" chunk {i+1} caricato ({len(chunk):,} righe)")

    df = pd.concat(chunks, ignore_index=True)
    df = ottimizza_dtypes(df)
    print(f" df_titoli caricato: {df.shape[0]:,} righe x {df.shape[1]} colonne")
    return df


def carica_tutti(verbose: bool = True) -> dict[str, pd.DataFrame]:
    """
    Carica tutti e quattro i dataset in un unico dict.
    Uso: dati = carica_tutti() -> dati['input'], dati['utilizzo'], ...
    """
    if verbose:
        print(" Caricamento dataset in corso...\n")
    return {
        "input": carica_input(),
        "utilizzo": carica_utilizzo(),
        "behaviour": carica_behaviour(),
        "titoli": carica_titoli(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# VERIFICA INTEGRITA JOIN
# ─────────────────────────────────────────────────────────────────────────────

def verifica_join(
    df_input: pd.DataFrame,
    df_utilizzo: pd.DataFrame,
    df_behaviour: pd.DataFrame,
    df_titoli: pd.DataFrame,
) -> None:
    """Stampa le dimensioni dei join attesi tra i dataset."""
    id_input = set(df_input["Id Cliente"])
    id_utilizzo = set(df_utilizzo["Id Cliente"])
    id_behaviour = set(df_behaviour["Id Cliente"])
    id_titoli = set(df_titoli["Id Cliente"])

    overlap_principale = id_input & id_utilizzo & id_behaviour
    overlap_titoli = id_input & id_titoli

    print("\n VERIFICA JOIN")
    print(f" df_input ∩ df_utilizzo ∩ df_behaviour = {len(overlap_principale):,} (atteso: 222.295)")
    print(f" df_input ∩ df_titoli = {len(overlap_titoli):,} (atteso: ~25.386)")

    if len(overlap_principale) != 222_295:
        print(" ATTENZIONE: dimensione join principale diversa dall'atteso!")
    if len(overlap_titoli) < 20_000:
        print(" ATTENZIONE: pochi clienti in comune con df_titoli — verifica l'Id Cliente")


# ─────────────────────────────────────────────────────────────────────────────
# COSTRUZIONE DATASET AGGREGATO (M1 / M2)
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset_m1(
    df_input: pd.DataFrame,
    df_utilizzo: pd.DataFrame,
) -> pd.DataFrame:
    """Unisce df_input con i target di df_utilizzo. Usato per M1."""
    return df_input.merge(df_utilizzo, on="Id Cliente", how="inner")


def build_dataset_m2(
    df_input: pd.DataFrame,
    df_utilizzo: pd.DataFrame,
    df_behaviour: pd.DataFrame,
) -> pd.DataFrame:
    """Unisce tutte e tre le tabelle principali. Usato per M2."""
    df = df_input.merge(df_behaviour, on="Id Cliente", how="inner")
    df = df.merge(df_utilizzo, on="Id Cliente", how="inner")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: TASSI DI ADOZIONE PRODOTTI
# ─────────────────────────────────────────────────────────────────────────────

def adozione_prodotti(df_utilizzo: pd.DataFrame) -> pd.DataFrame:
    """Calcola tasso di adozione (%) per ogni prodotto nel df_utilizzo."""
    prodotti_presenti = [p for p in PRODOTTI if p in df_utilizzo.columns]
    tassi = (
        df_utilizzo[prodotti_presenti]
        .mean()
        .mul(100)
        .reset_index()
        .rename(columns={"index": "Prodotto", 0: "Tasso Adozione (%)"})
    )
    tassi = tassi.sort_values("Tasso Adozione (%)", ascending=False)
    return tassi


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: REPORT VALORI MANCANTI
# ─────────────────────────────────────────────────────────────────────────────

def report_missing(df: pd.DataFrame, nome: str = "") -> pd.DataFrame:
    """Restituisce un DataFrame con conteggio e percentuale di valori mancanti per colonna."""
    totale = df.isnull().sum()
    percento = totale / len(df) * 100
    report = pd.DataFrame({"Valori Mancanti": totale, "Percentuale (%)": percento})
    report = report[report["Valori Mancanti"] > 0].sort_values("Percentuale (%)", ascending=False)

    if nome:
        print(f"\n Valori mancanti — {nome}: {len(report)} colonne affette")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: RILEVAMENTO OUTLIER (IQR)
# ─────────────────────────────────────────────────────────────────────────────

def rileva_outlier_iqr(
    df: pd.DataFrame,
    cols: list[str],
    soglia: float = 3.0,
) -> pd.DataFrame:
    """
    Identifica outlier estremi usando il metodo IQR modificato.

    Args:
        df: DataFrame di input
        cols: lista di colonne numeriche da analizzare
        soglia: moltiplicatore IQR (default 3.0)

    Returns:
        DataFrame con: nome_colonna, n_outlier, percentuale, min_outlier, max_outlier
    """
    risultati = []
    for col in cols:
        serie = df[col].dropna()
        q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - soglia * iqr
        upper = q3 + soglia * iqr
        mask_out = (serie < lower) | (serie > upper)
        n_out = mask_out.sum()
        risultati.append({
            "Colonna": col,
            "N Outlier": n_out,
            "Percentuale (%)": round(n_out / len(serie) * 100, 2),
            "Limite Inferiore": round(lower, 2),
            "Limite Superiore": round(upper, 2),
            "Min Outlier": round(serie[mask_out].min(), 2) if n_out else None,
            "Max Outlier": round(serie[mask_out].max(), 2) if n_out else None,
        })
    return pd.DataFrame(risultati).sort_values("N Outlier", ascending=False)

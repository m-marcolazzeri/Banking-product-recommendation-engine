"""
pipeline.py — YourMoney Bank · Modulo 4: Pitch Generator + Contact Strategy
======================================================================
Traduce gli output di M1–M3 in azioni commerciali personalizzate per il
Relationship Manager: prodotto prioritario, prodotti secondari, archetipo
cliente, canale di contatto e testo pitch (template o LLM).

Flusso:
    1. build_m1_scores()   — inferenza batch con i 4 joblib M1 su df_m1.parquet
    2. build_m2_scores()   — inferenza batch con i 7 joblib M2 su df_m2.parquet
    3. merge_all_scores()  — join M1 + M2 + m3_scores.parquet su Id Cliente
    4. assign_archetype()  — assegna 1 dei 8 archetipi per cliente
    5. select_products()   — sceglie prodotto primario + secondari per ogni cliente
    6. build_pitch_table() — assembla pitch_table.parquet con tutti i campi M4
    7. run_m4_pipeline()   — orchestratore

Uso:
    python src/m4/pipeline.py
"""

import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import RANDOM_SEED, PROCESSED_M1, PROCESSED_M2, PROCESSED_M3

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

MODELS_M1_DIR = PROJECT_ROOT / "models" / "m1"
MODELS_M2_DIR = PROJECT_ROOT / "models" / "m2"
PROCESSED_M4  = PROJECT_ROOT / "data" / "processed" / "m4"
PITCHES_DIR   = PROJECT_ROOT / "outputs" / "m4" / "pitches"

ALL_PRODUCTS = [
    "Conto Corrente", "Conto Deposito", "Titoli",
    "Veicoli", "Rischi Finanziari e Tutela", "Salute e Previdenza",
    "Assicurazioni",
]

# Prodotti atomici (esclude Assicurazioni che è aggregato)
ATOMIC_PRODUCTS = [p for p in ALL_PRODUCTS if p != "Assicurazioni"]

# Slug → nome colonna nei parquet di score
M1_SLUG = {"cc": "Conto Corrente", "cd": "Conto Deposito",
            "tit": "Titoli", "ass": "Assicurazioni"}
M2_SLUG = {p.replace(" ", "_").replace("/", "_"): p for p in ALL_PRODUCTS}

# Benefit commerciale sintetico per prodotto (1 frase, usato nelle lettere)
BENEFIT_CHIAVE: dict[str, str] = {
    "Conto Corrente":             "Conto a canone zero il primo anno, con bancomat incluso e accesso completo ai servizi digitali YourMoney Bank.",
    "Conto Deposito":             "Rendimento al 3,5% lordo con vincolo annuale, capitale protetto dal Fondo Interbancario di Tutela dei Depositi fino a €100.000.",
    "Titoli":                     "Accesso diretto e autonomo a BOT, azioni, fondi comuni, ETF e obbligazioni dalla piattaforma YourMoney Bank.",
    "Veicoli":                    "Copertura TPL+ con opzione Kasko, assistenza stradale 24/7 e sconti dedicati con il servizio telematics.",
    "Rischi Finanziari e Tutela": "Protezione su credito, mutuo, abitazione e tutela legale in un'unica polizza flessibile.",
    "Salute e Previdenza":        "Copertura sanitaria integrativa, long-term care e piano individuale pensionistico con deducibilità fiscale fino a €5.164 l'anno.",
    "Assicurazioni":              "Accesso all'intera gamma assicurativa YourMoney Bank, con soluzioni personalizzabili per ogni esigenza di protezione.",
}

# Template lettera per archetipo — placeholder: {prodotto}, {benefit}
_LETTER_TEMPLATES: dict[str, str] = {
    "Risparmiatore Prudente": (
        "Milano, [DATA]\n\n"
        "Oggetto: Una proposta per lei — {prodotto}\n\n"
        "Gentile Cliente,\n\n"
        "Le scriviamo per presentarle {prodotto}, una soluzione che riteniamo particolarmente in linea con le sue esigenze.\n\n"
        "{benefit}\n\n"
        "Si tratta di una proposta solida e trasparente: ogni condizione è definita in anticipo e il suo capitale è tutelato "
        "nel rispetto delle garanzie previste dalla normativa vigente.\n\n"
        "Il suo Relationship Manager è a sua disposizione per un incontro in filiale, senza alcun impegno, "
        "per illustrarle ogni dettaglio.\n\n"
        "La ringraziamo per la fiducia che ripone in YourMoney Bank.\n\n"
        "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
    "Investitore Attivo": (
        "Milano, [DATA]\n\n"
        "Oggetto: {prodotto} — vale la pena considerarlo\n\n"
        "Gentile Cliente,\n\n"
        "Vogliamo portare alla sua attenzione {prodotto}.\n\n"
        "{benefit}\n\n"
        "Uno strumento coerente con una strategia di portafoglio diversificata, con condizioni competitive "
        "e accesso diretto dalla piattaforma YourMoney Bank.\n\n"
        "Se vuole approfondire, è disponibile nell'area riservata oppure può contattarci direttamente.\n\n"
        "A presto,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
    "Professionista Benestante": (
        "Milano, [DATA]\n\n"
        "Oggetto: Una proposta su misura — {prodotto}\n\n"
        "Gentile Cliente,\n\n"
        "In qualità di Relationship Manager dedicato, desidero presentarle {prodotto}, "
        "una soluzione selezionata specificamente per il suo profilo.\n\n"
        "{benefit}\n\n"
        "Questa proposta si inserisce in una strategia di ottimizzazione complessiva, "
        "con la possibilità di personalizzare le condizioni in base alle sue priorità.\n\n"
        "La contatterò nei prossimi giorni per un confronto diretto. "
        "Se preferisce fissare un appuntamento in anticipo, sono a sua piena disposizione.\n\n"
        "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
    "Cliente Inerte": (
        "Milano, [DATA]\n\n"
        "Oggetto: Un'opportunità per lei da YourMoney Bank\n\n"
        "Gentile Cliente,\n\n"
        "Le segnaliamo {prodotto}: {benefit}\n\n"
        "L'attivazione è semplice e non richiede nessun appuntamento. "
        "Per qualsiasi informazione, siamo a disposizione via email o al numero verde YourMoney Bank.\n\n"
        "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
    "Giovane Digitale": (
        "[DATA]\n\n"
        "Oggetto: Hai già pensato a {prodotto}?\n\n"
        "Ciao,\n\n"
        "Abbiamo qualcosa che potrebbe interessarti: {prodotto}.\n\n"
        "{benefit}\n\n"
        "Puoi attivarlo direttamente dall'app YourMoney Bank in pochi minuti. "
        "Se hai domande, siamo a un messaggio di distanza.\n\n"
        "A presto,\n[NOME_RM] — YourMoney Bank"
    ),
    "Pensionato Benestante": (
        "Milano, [DATA]\n\n"
        "Oggetto: Una proposta pensata per lei — {prodotto}\n\n"
        "Gentile Cliente,\n\n"
        "Le scrivo personalmente per presentarle {prodotto}, una soluzione che ho ritenuto potesse fare al caso suo.\n\n"
        "{benefit}\n\n"
        "È una proposta semplice e senza complicazioni. "
        "Se le fa piacere, sarò lieto di incontrarla in filiale per parlarne con calma.\n\n"
        "La aspettiamo quando preferisce.\n\n"
        "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
    "Famiglia Consolidata": (
        "Milano, [DATA]\n\n"
        "Oggetto: {prodotto} — una soluzione concreta\n\n"
        "Gentile Cliente,\n\n"
        "Le proponiamo {prodotto}: {benefit}\n\n"
        "Una soluzione pensata per chi gestisce responsabilità concrete e vuole affrontarle con strumenti affidabili.\n\n"
        "Il suo Relationship Manager la contatterà nei prossimi giorni per illustrarle i dettagli. "
        "Se preferisce, può scriverci direttamente.\n\n"
        "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
    "Imprenditore": (
        "Milano, [DATA]\n\n"
        "Oggetto: {prodotto} — una proposta diretta\n\n"
        "Gentile Cliente,\n\n"
        "Le propongo {prodotto}: {benefit}\n\n"
        "Condizioni trasparenti, attivazione rapida. "
        "La contatterò direttamente per un confronto senza impegno.\n\n"
        "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
    ),
}

_RETENTION_LETTER = (
    "Milano, [DATA]\n\n"
    "Oggetto: YourMoney Bank — sempre al suo fianco\n\n"
    "Gentile Cliente,\n\n"
    "Il suo rapporto con YourMoney Bank è completo e consolidato. "
    "Siamo a sua disposizione per qualsiasi esigenza di aggiornamento, revisione del portafoglio "
    "o nuove opportunità che dovessero emergere.\n\n"
    "Il suo Relationship Manager è disponibile per un incontro dedicato, quando lo ritiene opportuno.\n\n"
    "La ringraziamo per la fiducia che ripone in YourMoney Bank.\n\n"
    "Cordiali saluti,\n[NOME_RM]\nRelationship Manager — YourMoney Bank"
)


# ─────────────────────────────────────────────────────────────────────────────
# 8 ARCHETIPI — definizione segnali e stile comunicativo
# ─────────────────────────────────────────────────────────────────────────────

ARCHETYPES: dict[str, dict] = {
    "Risparmiatore Prudente": {
        "desc": "Cliente con liquidità disponibile, avverso al rischio, non ancora investitore.",
        "canale": "filiale",
        "tono": "formale e rassicurante",
        "keywords": ["sicurezza", "garanzia", "capitale protetto", "rendimento certo"],
        "pitch_style": (
            "Usa un registro formale e rassicurante. Enfatizza protezione del capitale, "
            "garanzie istituzionali (FITD, solidità YourMoney Bank) e rendimenti certi. "
            "Evita tecnicismi finanziari. Messaggio di lunghezza media, strutturato."
        ),
    },
    "Investitore Attivo": {
        "desc": "Cliente già investitore, alta frequenza di trading, diversificato.",
        "canale": "digitale",
        "tono": "diretto e paritetico",
        "keywords": ["rendimento", "diversificazione", "opportunità di mercato", "performance"],
        "pitch_style": (
            "Tono diretto, paritetico, ricco di dati e numeri. Dai per scontata "
            "la competenza finanziaria. Enfatizza opportunità concrete, strumenti "
            "specifici (ETF, obbligazioni, fondi), vantaggio di timing. Breve."
        ),
    },
    "Professionista Benestante": {
        "desc": "Patrimonio elevato, reddito alto, lunga relazione con la banca.",
        "canale": "telefono",
        "tono": "premium ed esclusivo",
        "keywords": ["su misura", "ottimizzazione fiscale", "gestione patrimoniale", "consulenza dedicata"],
        "pitch_style": (
            "Registro premium, rispetta il tempo del cliente. Enfatizza la proposta "
            "personalizzata, l'ottimizzazione fiscale e il servizio dedicato. "
            "Sintetico ma sostanziale. Evita genericità."
        ),
    },
    "Cliente Inerte": {
        "desc": "Basso engagement, pochi prodotti, attività bancaria minima.",
        "canale": "email",
        "tono": "minimalista e diretto",
        "keywords": ["semplice", "bastano 5 minuti", "zero pensieri", "vantaggio immediato"],
        "pitch_style": (
            "Brevissimo, un solo messaggio chiaro. Beneficio immediato in apertura. "
            "Zero complessità, zero gergo. CTA esplicita e semplice. "
            "Tono amichevole ma non invadente."
        ),
    },
    "Giovane Digitale": {
        "desc": "Età < 35, alta digitalizzazione, stipendio in crescita, focus sul futuro.",
        "canale": "app",
        "tono": "informale e orientato agli obiettivi",
        "keywords": ["futuro", "inizia oggi", "in pochi tap", "obiettivi", "pensione anticipata"],
        "pitch_style": (
            "Tono informale, diretto, orientato agli obiettivi di vita (casa, "
            "pensione, viaggi). Linguaggio da app: conciso, concreto. "
            "Evita toni paternalistici. Breve."
        ),
    },
    "Pensionato Benestante": {
        "desc": "Età > 65, patrimonio elevato, attività bancaria tradizionale (sportello).",
        "canale": "filiale",
        "tono": "caldo e relazionale",
        "keywords": ["tranquillità", "serenità", "per lei", "ci siamo noi", "affidabilità"],
        "pitch_style": (
            "Tono caldo, personale, relazionale. Evita qualsiasi gergo tecnico. "
            "Enfatizza continuità, semplicità, presenza fisica della banca. "
            "Colloquiale, lunghezza medio-lunga."
        ),
    },
    "Famiglia Consolidata": {
        "desc": "Conto cointestato, proprietà immobiliari, spese familiari elevate.",
        "canale": "telefono",
        "tono": "pragmatico e orientato alla famiglia",
        "keywords": ["per la sua famiglia", "futuro dei suoi cari", "protezione", "piano familiare"],
        "pitch_style": (
            "Pragmatico, orientato ai benefici per la famiglia nel suo insieme. "
            "Enfatizza protezione, pianificazione, vantaggio fiscale per il nucleo. "
            "Lunghezza media, struttura benefici chiara."
        ),
    },
    "Imprenditore": {
        "desc": "Attività autonoma o imprenditoriale, patrimonio in partecipazioni.",
        "canale": "telefono",
        "tono": "efficiente e ROI-first",
        "keywords": ["liquidità", "ottimizzazione", "rendimento sul capitale", "risk management"],
        "pitch_style": (
            "Efficiente, business-language, ROI in primo piano. Rispetta il tempo "
            "dell'imprenditore: vai al punto in 3 righe. Enfatizza liquidità, "
            "gestione del rischio, vantaggio fiscale per la partita IVA. Breve."
        ),
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Inferenza batch M1
# ─────────────────────────────────────────────────────────────────────────────

def _encode_for_m1(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Applica la stessa codifica usata durante il training M1.

    Ricrea il one-hot encoding con cat_cols e no_mancante dal artifact,
    poi allinea le colonne a feature_cols.
    """
    X = df.copy()
    cat_cols = [c for c in artifact["cat_cols"] if c in X.columns]

    if artifact.get("no_mancante"):
        X_enc = pd.get_dummies(X, columns=cat_cols, dummy_na=False)
        mancante = [c for c in X_enc.columns if "Mancante" in str(c)]
        X_enc = X_enc.drop(columns=mancante, errors="ignore")
    else:
        X[cat_cols] = X[cat_cols].fillna("Mancante")
        X_enc = pd.get_dummies(X, columns=cat_cols)

    return X_enc.reindex(columns=artifact["feature_cols"], fill_value=0)


def build_m1_scores(df_m1: pd.DataFrame) -> pd.DataFrame:
    """Applica i modelli M1 già addestrati a tutto il dataset.

    Carica i 4 joblib da models/m1/, esegue predict_proba su df_m1
    e restituisce un DataFrame [Id Cliente, m1_<prodotto>].
    """
    log.info("Inferenza batch M1...")
    scores = df_m1[["Id Cliente"]].copy()

    for slug, product in M1_SLUG.items():
        path = MODELS_M1_DIR / f"{slug}.joblib"
        if not path.exists():
            log.warning(f"  Modello M1 non trovato: {path} — salto {product}")
            scores[f"m1_{slug}"] = np.nan
            continue

        artifact = joblib.load(path)
        X = _encode_for_m1(df_m1, artifact)
        proba = artifact["model"].predict_proba(X)[:, 1]
        scores[f"m1_{slug}"] = proba.round(4)
        log.info(f"  M1 [{slug}] {product}: media={proba.mean():.3f}")

    return scores


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Inferenza batch M2
# ─────────────────────────────────────────────────────────────────────────────

def _encode_for_m2(df: pd.DataFrame, artifact: dict, dummy_cols: list[str]) -> pd.DataFrame:
    """Riproduce l'encoding M2: one-hot su CAT_COLS + allineamento a feature_cols.

    Il portafoglio corrente (flag prodotti) è già in df come colonne 0/1.
    """
    CAT_COLS = [
        "Genere", "Area Nascita", "Area Residenza",
        "Professione", "Stato Civile",
        "Reddito", "Patrimonio",
        "score_rischio_bin", "eta_fascia",
    ]
    existing_cats = [c for c in CAT_COLS if c in df.columns]
    X = df.copy()
    X[existing_cats] = X[existing_cats].fillna("N/D")

    dummies = pd.get_dummies(X[existing_cats], prefix=existing_cats, dtype=int)
    X = pd.concat([X.drop(columns=existing_cats, errors="ignore"), dummies], axis=1)

    return X.reindex(columns=artifact["feature_cols"], fill_value=0)


def build_m2_scores(df_m2: pd.DataFrame) -> pd.DataFrame:
    """Applica i 7 modelli M2 già addestrati a tutto il dataset.

    Carica i joblib da models/m2/, esegue predict_proba con il portafoglio
    corrente come feature, restituisce [Id Cliente, m2_<prodotto>].
    """
    log.info("Inferenza batch M2...")

    dummy_cols_path = MODELS_M2_DIR / "dummy_cols.joblib"
    dummy_cols: list[str] = joblib.load(dummy_cols_path) if dummy_cols_path.exists() else []

    scores = df_m2[["Id Cliente"]].copy()

    for safe_name, product in M2_SLUG.items():
        path = MODELS_M2_DIR / f"{safe_name}.joblib"
        if not path.exists():
            log.warning(f"  Modello M2 non trovato: {path} — salto {product}")
            col = "m2_" + safe_name.lower()
            scores[col] = np.nan
            continue

        artifact = joblib.load(path)
        X = _encode_for_m2(df_m2, artifact, dummy_cols)
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        bool_cols = X.select_dtypes("bool").columns
        if len(bool_cols):
            X[bool_cols] = X[bool_cols].astype(int)

        proba = artifact["model"].predict_proba(X)[:, 1]
        col = "m2_" + safe_name.lower()
        scores[col] = proba.round(4)
        log.info(f"  M2 [{safe_name}] {product}: media={proba.mean():.3f}")

    return scores


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Join unificato
# ─────────────────────────────────────────────────────────────────────────────

def merge_all_scores(m1_scores: pd.DataFrame, m2_scores: pd.DataFrame,
                     df_m2: pd.DataFrame, m3_scores: pd.DataFrame) -> pd.DataFrame:
    """Unisce M1 + M2 + M3 in un unico DataFrame per cliente.

    df_m2 viene usato per portare il portafoglio corrente (flag prodotti)
    e le feature demografiche nel dataset unificato.
    """
    log.info("Merge score unificati...")

    PROFILE_COLS = [
        "Id Cliente", "Eta", "Genere", "Area Residenza", "Professione",
        "Stato Civile", "Reddito", "Patrimonio",
        "Patrimonio Liquido", "Patrimonio Partecipazioni", "Patrimonio Immobili",
        "Saldo CC", "Raccolta Totale", "Spese Medie Mensili",
        "Stipendio Medio Mensile", "Mesi Rapporto",
        "Num Servizi Telematici", "Op Sportello Totali",
        "cointestato", "Debito Flag", "Num Immobili",
    ] + ALL_PRODUCTS

    profile_cols = [c for c in PROFILE_COLS if c in df_m2.columns]
    unified = (
        df_m2[profile_cols]
        .merge(m1_scores, on="Id Cliente", how="left")
        .merge(m2_scores, on="Id Cliente", how="left")
        .merge(m3_scores, on="Id Cliente", how="left")
    )

    # n_prodotti già posseduti
    prod_cols = [p for p in ALL_PRODUCTS if p in unified.columns]
    unified["n_prodotti"] = unified[prod_cols].fillna(0).astype(int).sum(axis=1)

    log.info(f"  Dataset unificato: {unified.shape}")
    return unified


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Archetipo
# ─────────────────────────────────────────────────────────────────────────────

def _get(row: pd.Series, col: str, default: Any = 0) -> Any:
    """Legge un valore da una riga gestendo NaN e liste."""
    v = row.get(col, default)
    if isinstance(v, (list, dict, np.ndarray)):
        return v
    try:
        return default if pd.isna(v) else v
    except (TypeError, ValueError):
        return v


def assign_archetype(unified: pd.DataFrame) -> pd.DataFrame:
    """Assegna un archetipo a ogni cliente in base a segnali demografici e comportamentali.

    Le regole sono mutuamente esclusive e ordinate per specificità decrescente:
    i casi più caratterizzati vengono assegnati prima; il fallback è
    'Risparmiatore Prudente' per i clienti non classificabili.
    """
    def _classify(row: pd.Series) -> str:
        eta         = _get(row, "Eta", 40)
        professione = str(_get(row, "Professione", "")).strip()
        pat_part    = _get(row, "Patrimonio Partecipazioni", 0)
        coint       = int(_get(row, "cointestato", 0))
        num_imm     = _get(row, "Num Immobili", 0)
        spese       = _get(row, "Spese Medie Mensili", 0)
        num_digital = _get(row, "Num Servizi Telematici", 0)
        stipendio   = _get(row, "Stipendio Medio Mensile", 0)
        op_sport    = _get(row, "Op Sportello Totali", 0)
        raccolta    = _get(row, "Raccolta Totale", 0)
        pat_liq     = _get(row, "Patrimonio Liquido", 0)
        flag_inv    = int(_get(row, "flag_investitore", 0))
        mesi        = _get(row, "Mesi Rapporto", 0)
        reddito_str = str(_get(row, "Reddito", "")).lower()

        IMPRENDITORI = {
            "imprenditore", "socio", "artigiano", "commerciante",
            "lavoratore autonomo", "libero professionista",
        }
        PROFESSIONISTI = {
            "dirigente", "funzionario", "libero professionista",
            "medico", "avvocato", "ingegnere",
        }

        # Ordine: più specifico prima
        if professione.lower() in IMPRENDITORI and pat_part > 5_000:
            return "Imprenditore"

        if eta > 65 and op_sport > 5 and stipendio < 500:
            return "Pensionato Benestante"

        if eta < 35 and num_digital >= 2 and stipendio > 0:
            return "Giovane Digitale"

        if coint == 1 and num_imm >= 1 and 38 <= eta <= 62 and spese > 500:
            return "Famiglia Consolidata"

        if flag_inv == 1:
            return "Investitore Attivo"

        reddito_alto = any(k in reddito_str for k in ["50", "100", "oltre", "alto"])
        if (pat_liq > 80_000 or raccolta > 150_000) and (mesi > 24 or reddito_alto):
            if professione.lower() in PROFESSIONISTI or reddito_alto:
                return "Professionista Benestante"

        if raccolta < 5_000 and op_sport < 3 and num_digital == 0:
            return "Cliente Inerte"

        return "Risparmiatore Prudente"

    unified = unified.copy()
    unified["archetipo"] = unified.apply(_classify, axis=1)
    dist = unified["archetipo"].value_counts()
    log.info("  Distribuzione archetipi:\n" + dist.to_string())
    return unified


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Selezione prodotti
# ─────────────────────────────────────────────────────────────────────────────

# Mappa prodotto → colonna M2 score
_PROD_TO_M2: dict[str, str] = {
    "Conto Corrente":             "m2_conto_corrente",
    "Conto Deposito":             "m2_conto_deposito",
    "Titoli":                     "m2_titoli",
    "Veicoli":                    "m2_veicoli",
    "Rischi Finanziari e Tutela": "m2_rischi_finanziari_e_tutela",
    "Salute e Previdenza":        "m2_salute_e_previdenza",
    "Assicurazioni":              "m2_assicurazioni",
}

# Mappa prodotto → colonna M1 score (fallback)
_PROD_TO_M1: dict[str, str] = {
    "Conto Corrente":  "m1_cc",
    "Conto Deposito":  "m1_cd",
    "Titoli":          "m1_tit",
    "Assicurazioni":   "m1_ass",
}


def _product_score(row: pd.Series, product: str) -> float:
    """Restituisce il miglior score disponibile per un prodotto.

    Preferisce M2 (condizionato al portafoglio) su M1 (demografico puro).
    """
    m2_col = _PROD_TO_M2.get(product)
    if m2_col:
        v = _get(row, m2_col, np.nan)
        if not np.isnan(v):
            return float(v)
    m1_col = _PROD_TO_M1.get(product)
    if m1_col:
        v = _get(row, m1_col, np.nan)
        if not np.isnan(v):
            return float(v)
    return 0.0


def select_products(unified: pd.DataFrame, n_secondary: int = 2) -> pd.DataFrame:
    """Seleziona prodotto primario e secondari per ogni cliente.

    Logica:
    - Prodotti non posseduti: candidati al pitch (salvo Assicurazioni se tutti e 3
      i sotto-prodotti sono già attivi)
    - Per non-investitori: se lo score M3 (score_propensione) supera il miglior
      score M2 disponibile, Titoli diventa prodotto primario
    - Prodotto primario = massimo score tra i candidati
    - Prodotti secondari = successivi n_secondary per score
    - Se il cliente ha tutti i prodotti: pitch di retention / upsell qualitativo
    """
    unified = unified.copy()
    result_rows = []

    for _, row in unified.iterrows():
        # --- costruisci lista candidati (non posseduti) ---
        candidates = []
        for prod in ALL_PRODUCTS:
            owned = int(_get(row, prod, 0))
            if owned:
                continue
            # Assicurazioni è ridondante se tutti e 3 i sub sono attivi
            if prod == "Assicurazioni":
                vei = int(_get(row, "Veicoli", 0))
                rft = int(_get(row, "Rischi Finanziari e Tutela", 0))
                sp  = int(_get(row, "Salute e Previdenza", 0))
                if vei and rft and sp:
                    continue
            score = _product_score(row, prod)
            candidates.append((prod, score))

        # --- nessun candidato: retention ---
        if not candidates:
            result_rows.append({
                "prodotto_primario":    "Retention",
                "score_primario":       1.0,
                "prodotti_secondari":   [],
                "scores_secondari":     [],
                "pitch_tipo":           "retention",
            })
            continue

        # --- boost Titoli per non-investitori con M3 alta propensione ---
        flag_inv    = int(_get(row, "flag_investitore", 0))
        m3_score    = float(_get(row, "score_propensione", 0.0))
        m3_priority = str(_get(row, "_priority", "Bassa"))

        if not flag_inv and m3_priority in ("Alta", "VIP"):
            # Sostituisce lo score di Titoli con max(m2_titoli, m3_score)
            candidates = [
                (p, max(s, m3_score) if p == "Titoli" else s)
                for p, s in candidates
            ]

        candidates.sort(key=lambda x: x[1], reverse=True)

        primary      = candidates[0][0]
        primary_score = candidates[0][1]
        secondaries  = candidates[1: 1 + n_secondary]

        result_rows.append({
            "prodotto_primario":  primary,
            "score_primario":     round(primary_score, 4),
            "prodotti_secondari": [p for p, _ in secondaries],
            "scores_secondari":   [round(s, 4) for _, s in secondaries],
            "pitch_tipo":         "cross_sell",
        })

    selection_df = pd.DataFrame(result_rows, index=unified.index)
    return pd.concat([unified, selection_df], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Template pitch (fallback senza LLM)
# ─────────────────────────────────────────────────────────────────────────────

def _get_canale(archetipo: str, eta: float) -> str:
    """Restituisce il canale di contatto con override per clienti over 60.

    Investitori e utenti digitali over 60 vengono reindirizzati al telefono:
    la preferenza per canali digitali (app, online) non è statistically valid
    per quella fascia anagrafica nella clientela bancaria retail italiana.
    """
    canale = ARCHETYPES.get(archetipo, {}).get("canale", "filiale")
    if float(eta) > 60 and canale in ("digitale", "app"):
        return "telefono"
    return canale


def build_template_pitch(row: pd.Series) -> str:
    """Genera la bozza di lettera commerciale per il RM.

    Seleziona il template per archetipo e sostituisce {prodotto} e {benefit}.
    I placeholder [DATA] e [NOME_RM] restano nel testo per compilazione
    manuale prima dell'invio — sono parte del documento, non del sistema.
    """
    archetipo  = str(_get(row, "archetipo", "Risparmiatore Prudente"))
    prodotto   = str(_get(row, "prodotto_primario", ""))
    pitch_tipo = str(_get(row, "pitch_tipo", "cross_sell"))

    if pitch_tipo == "retention":
        return _RETENTION_LETTER

    benefit  = BENEFIT_CHIAVE.get(prodotto, "")
    template = _LETTER_TEMPLATES.get(archetipo, _LETTER_TEMPLATES["Risparmiatore Prudente"])
    return template.format(prodotto=prodotto, benefit=benefit)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Assembla pitch_table
# ─────────────────────────────────────────────────────────────────────────────

def build_pitch_table(unified: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge pitch_template e canale_contatto al dataset unificato.

    pitch_template: bozza di lettera commerciale per archetipo (con placeholder
    [DATA] e [NOME_RM] da compilare prima dell'invio).
    canale_contatto: canale preferito con override età (over 60 → telefono
    se l'archetipo prevedeva digitale o app).
    """
    log.info("Generazione pitch template...")

    unified["pitch_template"] = unified.apply(build_template_pitch, axis=1)

    unified["canale_contatto"] = unified.apply(
        lambda r: _get_canale(
            str(_get(r, "archetipo", "Risparmiatore Prudente")),
            _get(r, "Eta", 40),
        ),
        axis=1,
    )

    log.info(f"  Pitch generati: {len(unified):,}")
    return unified


# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATORE
# ─────────────────────────────────────────────────────────────────────────────

def run_m4_pipeline() -> pd.DataFrame:
    """Esegue la pipeline M4 completa e salva pitch_table.parquet.

    Prerequisiti:
        - models/m1/*.joblib  (da: python src/m1/train.py)
        - models/m2/*.joblib  (da: python src/m2/train.py)
        - data/processed/m1/df_m1.parquet
        - data/processed/m2/df_m2.parquet
        - data/processed/m3/m3_scores.parquet

    Output:
        data/processed/m4/pitch_table.parquet
    """
    PROCESSED_M4.mkdir(parents=True, exist_ok=True)
    log.info("=== PIPELINE M4 — PITCH GENERATOR ===")

    # --- carica dati base ---
    log.info("[1/6] Caricamento dataset...")
    df_m1_path = PROCESSED_M1 / "df_m1.parquet"
    df_m2_path = PROCESSED_M2 / "df_m2.parquet"
    m3_path    = PROCESSED_M3 / "m3_scores.parquet"

    for p in [df_m1_path, df_m2_path, m3_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"{p} non trovato. Esegui prima le pipeline M1/M2/M3."
            )

    df_m1    = pd.read_parquet(df_m1_path)
    df_m2    = pd.read_parquet(df_m2_path)
    m3_scores = pd.read_parquet(m3_path)

    log.info(f"  df_m1: {df_m1.shape}  df_m2: {df_m2.shape}  m3_scores: {m3_scores.shape}")

    # --- inferenza batch ---
    log.info("[2/6] Inferenza M1...")
    m1_scores = build_m1_scores(df_m1)

    log.info("[3/6] Inferenza M2...")
    m2_scores = build_m2_scores(df_m2)

    # --- merge ---
    log.info("[4/6] Merge score unificati...")
    unified = merge_all_scores(m1_scores, m2_scores, df_m2, m3_scores)

    # --- archetipo ---
    log.info("[5/6] Assegnazione archetipi...")
    unified = assign_archetype(unified)

    # --- selezione prodotti ---
    log.info("[5b/6] Selezione prodotti prioritari...")
    unified = select_products(unified)

    # --- pitch ---
    log.info("[6/6] Generazione pitch...")
    unified = build_pitch_table(unified)

    # --- salvataggio ---
    out_path = PROCESSED_M4 / "pitch_table.parquet"
    # prodotti_secondari e scores_secondari sono liste: serializzarle come JSON string
    unified["prodotti_secondari_json"] = unified["prodotti_secondari"].apply(
        lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, list) else "[]"
    )
    unified["scores_secondari_json"] = unified["scores_secondari"].apply(
        lambda x: json.dumps(x) if isinstance(x, list) else "[]"
    )
    save_cols = [c for c in unified.columns
                 if c not in ("prodotti_secondari", "scores_secondari")]
    unified[save_cols].to_parquet(out_path, index=False)

    log.info(f"\n  pitch_table.parquet salvato: {len(unified):,} clienti")
    log.info(f"  -> {out_path}")
    log.info("=== PIPELINE M4 COMPLETATA ===")

    return unified


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_m4_pipeline()

"""
check_professione.py
====================
Estrae i valori reali di Professione da df_input.csv e li salva in
data/processed/professione_values.txt — da leggere per aggiornare PROFESSIONE_MAP.

Eseguire dalla root del progetto:
    python scripts/check_professione.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import CSV_INPUT, PROCESSED_DIR
from utils import carica_input

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = carica_input()

if "Professione" not in df.columns:
    print("ERRORE: colonna 'Professione' non trovata.")
    print(f"Colonne disponibili: {list(df.columns)}")
    sys.exit(1)

vc = df["Professione"].value_counts(dropna=False)

out_path = PROCESSED_DIR / "professione_values.txt"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("=== Professione value_counts ===\n")
    f.write(f"Totale clienti: {len(df):,}\n")
    f.write(f"Valori unici:   {df['Professione'].nunique()}\n")
    f.write(f"Missing:        {df['Professione'].isna().sum():,}\n\n")
    for val, cnt in vc.items():
        f.write(f"{str(val):<40s}  {cnt:>6,}  ({cnt/len(df)*100:.1f}%)\n")

print(f"Salvato in: {out_path}")
print(vc.to_string())

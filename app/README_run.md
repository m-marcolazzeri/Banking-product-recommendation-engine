# Dashboard Quick Reference

Full instructions are in the [main README](../README.md). This file is a quick-start reference for the `app/` folder.

---

## Primary entry point

```bash
streamlit run app/main.py
```

Launches the unified advisor platform integrating all four modules in a single interface.

---

## Standalone dashboards

| File | Module | Launch command |
|------|--------|----------------|
| `m1/server.py` + `m1/frontend.html` | M1 · Cold-Start | `python app/m1/server.py` then open `m1/frontend.html` |
| `m2/demo.py` | M2 · Portfolio Opportunities | `streamlit run app/m2/demo.py` |
| `m3/dashboard.py` | M3 · Securities Pipeline | `streamlit run app/m3/dashboard.py` |
| `m4/dashboard.py` | M4 · Commercial Proposals | `streamlit run app/m4/dashboard.py` |

---

## Prerequisites

**M1** — requires `python src/m1/train.py` to have been run (generates `.joblib` files in `models/m1/`).

**M2** — requires `python src/m2/train.py` to have been run (generates `.joblib` files in `models/m2/`).

**M3** — requires `data/processed/m3/m3_scores.parquet` and `profile_table.parquet`.
If not present: run `python src/m3/pipeline.py --step eda` then `--step model`.

**M4** — requires the processed outputs of M1, M2 and M3. Run `python src/m4/pipeline.py` after all three are complete.

If the pre-computed files are already included in the repo, skip the pipeline steps and launch directly.

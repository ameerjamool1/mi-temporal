"""
e00 – TRAIN / TEST SPLIT of the first cohort. Done BEFORE any case–control comparison.

60% train / 40% test at patient level, stratified by type 1 / type 2 / control, fixed seed.
The split is LOCKED: if data_local/first_cohort/split.csv exists, it is not changed (use --force only if the
cohort itself changed, and say so in the report).

Input : data_local/first_cohort/cohort.csv
Output: data_local/first_cohort/split.csv                       subject_id, split – NEVER share
        reports/1_cohort/e00_split.txt      aggregate – OK to share
Run from the project folder:  python scripts/1_cohort/e00_split.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.report import Report  # noqa: E402

PART = "1_cohort"
SEED = 2026
TRAIN_FRACTION = 0.60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-draw the split even if split.csv exists")
    args = ap.parse_args()
    cfg = load_config()
    loc = cfg["paths"]["data_local"] / "first_cohort"
    out = cfg["paths"]["reports"] / PART
    out.mkdir(parents=True, exist_ok=True)
    rep = Report(out / "e00_split.txt", "e00 – TRAIN / TEST SPLIT (aggregate)", cfg["report"]["min_cell"])

    co = pd.read_csv(loc / "cohort.csv")
    path = loc / "split.csv"
    if path.exists() and not args.force:
        sp = pd.read_csv(path)
        rep.line("split.csv already exists – the split is LOCKED and was NOT changed.")
        if set(sp["subject_id"]) != set(co["subject_id"]):
            rep.line("WARNING: split.csv patients differ from cohort.csv – the cohort changed. "
                     "Re-run with --force and document why.")
    else:
        rng = np.random.default_rng(SEED)
        parts = []
        for _, g in co.groupby("type"):
            ids = g["subject_id"].to_numpy().copy()
            rng.shuffle(ids)
            k = int(round(TRAIN_FRACTION * len(ids)))
            parts.append(pd.DataFrame({"subject_id": ids, "split": ["train"] * k + ["test"] * (len(ids) - k)}))
        sp = pd.concat(parts, ignore_index=True).sort_values("subject_id")
        sp.to_csv(path, index=False)
        rep.line(f"New split drawn (seed {SEED}, {TRAIN_FRACTION:.0%} train, stratified by type)"
                 + (" – FORCED re-draw" if args.force else "") + ".")

    x = co.merge(sp, on="subject_id")
    rep.h("Patients per split")
    rep.line(f"{'':<12}{'train':>18}{'test':>18}{'total':>10}")
    for t in ["type 1", "type 2", "control"]:
        g = x[x["type"] == t]
        rep.line(f"{t:<12}{rep.pct((g['split'] == 'train').sum(), len(g)):>18}"
                 f"{rep.pct((g['split'] == 'test').sum(), len(g)):>18}{rep.n(len(g)):>10}")
    g = x[x["group"] == "case"]
    rep.line(f"{'all cases':<12}{rep.pct((g['split'] == 'train').sum(), len(g)):>18}"
             f"{rep.pct((g['split'] == 'test').sum(), len(g)):>18}{rep.n(len(g)):>10}")

    rep.h("Balance check (train vs test should look alike)")
    for t in ["case", "control"]:
        for s in ["train", "test"]:
            g = x[(x["group"] == t) & (x["split"] == s)]
            rep.line(f"{t:<8} {s:<6} age median {g['age'].median():.0f} | "
                     f"male {rep.pct((g['gender'] == 'M').sum(), len(g))} | "
                     f"in-hospital death {rep.pct(g['hospital_expire_flag'].sum(), len(g))}")
    rep.line("")
    rep.line("Rule: case–control comparisons in EDA and all pattern discovery use TRAIN only; TEST is opened once, at the end.")
    rep.save()


if __name__ == "__main__":
    main()

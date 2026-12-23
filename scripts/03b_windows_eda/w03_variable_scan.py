"""
w03 – VARIABLE SCAN: which measurements are taken at least TWICE inside the primary window?

Goal: choose variables to add (DBP is already decided) by DATA COVERAGE ONLY – no values are
looked at, no case-vs-control value comparison.

Primary window (decision 09.12): [max(ICU admission, t0-9h), t0-3h).
Scans ALL numeric items in icu/chartevents and hosp/labevents for every cohort patient
(cases + controls, TRAIN + TEST pooled – coverage only, as in w01).

For every item: share of cases / controls with >= 1 and >= 2 measurements in the window,
and the median number of measurements per patient who has it.

Input : data_local/cohort.csv; MIMIC-IV icu/chartevents, icu/d_items, hosp/labevents, hosp/d_labitems
Output: reports/03b_windows_eda/w03_variable_scan.txt   aggregate, counts < 10 hidden – OK to share
        reports/03b_windows_eda/w03_variable_scan.csv   same table (aggregate) – OK to share
        data_local/w03_item_counts.parquet               measurements per patient per item – NEVER share

Run from the project folder (reads chartevents: ~20-60 min):
    python scripts/03b_windows_eda/w03_variable_scan.py --selftest   # synthetic only
    python scripts/03b_windows_eda/w03_variable_scan.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PART = "03b_windows_eda"
NAME = "w03_variable_scan"
WIN_FAR_H, WIN_NEAR_H = 9, 3
H = pd.Timedelta(hours=1)

# items already used (w02) + DBP (decided) – marked in the table
IN_USE = {220045: "HR", 220052: "MAP", 220181: "MAP", 220050: "SBP", 220179: "SBP",
          220277: "SpO2", 220210: "RR", 223762: "Temp", 223761: "Temp",
          51222: "Hb", 50811: "Hb", 50813: "Lactate",
          220051: "DBP (decided)", 220180: "DBP (decided)"}
MIN_SHOW = 0.10   # show items with >= 2 measurements in at least 10% of cases or controls
MAX_ROWS = 120


# ------------------------------------------------------------------ core
def windows(co):
    w = co[["subject_id", "stay_id", "group", "intime", "t0"]].copy()
    w["w_start"] = np.maximum(w["intime"], w["t0"] - WIN_FAR_H * H)
    w["w_end"] = w["t0"] - WIN_NEAR_H * H
    return w


def count_chunk(ch, w, key):
    """Measurements per (subject, itemid) inside each patient's window, for one chunk."""
    ch = ch[ch["valuenum"].notna()]
    ch = ch.merge(w[[key, "subject_id", "w_start", "w_end"]] if key != "subject_id"
                  else w[["subject_id", "w_start", "w_end"]], on=key)
    t = pd.to_datetime(ch["charttime"])
    ch = ch[(t >= ch["w_start"]) & (t < ch["w_end"])]
    return ch.groupby(["subject_id", "itemid"]).size().rename("n").reset_index()


def scan(chunks, w, key, label):
    keys = set(w[key])
    parts = []
    for i, ch in enumerate(chunks):
        ch = ch[ch[key].isin(keys)]
        if len(ch):
            parts.append(count_chunk(ch, w, key))
        print(f"  {label} chunk {i + 1} done", flush=True)
    if not parts:
        return pd.DataFrame(columns=["subject_id", "itemid", "n"])
    return pd.concat(parts).groupby(["subject_id", "itemid"], as_index=False)["n"].sum()


def coverage(counts, w, names):
    grp = w.set_index("subject_id")["group"]
    n_case, n_ctrl = int((grp == "case").sum()), int((grp == "control").sum())
    c = counts.assign(group=counts["subject_id"].map(grp))
    rows = []
    for (src, item), g in c.groupby(["source", "itemid"]):
        r = {"source": src, "itemid": item, "label": names.get((src, item), ("?", ""))[0],
             "category": names.get((src, item), ("", "?"))[1], "in_use": IN_USE.get(item, "")}
        for gname, tot in (("case", n_case), ("control", n_ctrl)):
            gg = g[g["group"] == gname]
            r[f"{gname}_ge1"] = int((gg["n"] >= 1).sum())
            r[f"{gname}_ge2"] = int((gg["n"] >= 2).sum())
            r[f"{gname}_pct_ge2"] = r[f"{gname}_ge2"] / tot if tot else 0
            r[f"{gname}_median_n"] = float(gg["n"].median()) if len(gg) else 0
        rows.append(r)
    t = pd.DataFrame(rows)
    t["min_pct_ge2"] = t[["case_pct_ge2", "control_pct_ge2"]].min(axis=1)
    return t.sort_values("min_pct_ge2", ascending=False), n_case, n_ctrl


# ------------------------------------------------------------------ report
def write(t, n_case, n_ctrl, rep, out_csv, mc):
    rep.line(f"Cohort: {n_case:,} cases, {n_ctrl:,} controls (TRAIN + TEST pooled – coverage only).")
    rep.line(f"Window: [max(ICU admission, t0-{WIN_FAR_H}h), t0-{WIN_NEAR_H}h). Numeric values only.")
    rep.line(f"Shown: items with >= 2 measurements in >= {MIN_SHOW:.0%} of cases OR controls "
             f"(max {MAX_ROWS} rows), sorted by the LOWER of the two shares.")
    rep.line("'>=2' = share of patients with at least 2 measurements in their window;"
             " 'med' = median measurements per patient who has the item.")
    rep.line("in use = already extracted (w02) or decided (DBP).")
    show = t[(t["case_pct_ge2"] >= MIN_SHOW) | (t["control_pct_ge2"] >= MIN_SHOW)].head(MAX_ROWS)

    def cell(k, tot):
        return f"<{mc}" if 0 < k < mc else f"{100 * k / tot:5.1f}%"

    rep.line("")
    rep.line(f"{'src':<5} {'itemid':>7}  {'label':<38} {'category':<24} "
             f"{'cases >=2':>9} {'ctrl >=2':>9} {'med':>5} {'in use':<14}")
    for _, r in show.iterrows():
        rep.line(f"{r['source'][:5]:<5} {r['itemid']:>7}  {str(r['label'])[:38]:<38} "
                 f"{str(r['category'])[:24]:<24} {cell(r['case_ge2'], n_case):>9} "
                 f"{cell(r['control_ge2'], n_ctrl):>9} {r['case_median_n']:>5.0f} {r['in_use']:<14}")
    # aggregate CSV with small cells hidden
    out = show.copy()
    for g, tot in (("case", n_case), ("control", n_ctrl)):
        for k in ("ge1", "ge2"):
            out[f"{g}_{k}"] = out[f"{g}_{k}"].map(lambda v: f"<{mc}" if 0 < v < mc else v)
    out.to_csv(out_csv, index=False)
    rep.line("")
    rep.line(f"Table also saved as {out_csv.name}. Next: the team picks variables; w02/q01 are updated.")


# ------------------------------------------------------------------ self-test
def selftest():
    print("Self-test on SYNTHETIC data (no patient data).")
    t0 = pd.Timestamp("2150-01-01 12:00")
    co = pd.DataFrame({"subject_id": [1, 2, 3], "stay_id": [11, 12, 13],
                       "group": ["case", "control", "control"],
                       "intime": [t0 - 20 * H, t0 - 5 * H, t0 - 20 * H], "t0": [t0] * 3})
    w = windows(co)
    # subject 2 entered ICU 5h before t0 -> window [t0-5h, t0-3h)
    assert w.loc[1, "w_start"] == t0 - 5 * H and w.loc[0, "w_start"] == t0 - 9 * H
    ce = pd.DataFrame({
        "stay_id": [11, 11, 11, 11, 12, 12, 12, 13, 99],
        "itemid": [1, 1, 1, 2, 1, 1, 1, 1, 1],
        "charttime": [t0 - 8 * H, t0 - 4 * H, t0 - 2 * H, t0 - 5 * H,     # 2 in window for 11/item1
                      t0 - 6 * H, t0 - 4.5 * H, t0 - 3.5 * H,             # 2 in window (6h is before ICU bound)
                      t0 - 9 * H, t0 - 4 * H],
        "valuenum": [1.0, 2.0, 3.0, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0]})
    counts = scan([ce.iloc[:5], ce.iloc[5:]], w, "stay_id", "test")
    got = {(r.subject_id, r.itemid): r.n for r in counts.itertuples()}
    assert got == {(1, 1): 2, (2, 1): 2, (3, 1): 1}, got          # NaN value and unknown stay dropped
    counts["source"] = "chart"
    t, nc, nk = coverage(counts, w, {("chart", 1): ("item one", "cat")})
    r = t.iloc[0]
    assert (r["case_ge2"], r["control_ge2"], r["control_ge1"]) == (1, 1, 2) and nc == 1 and nk == 2
    print("  [ok] window edges (t0-9h inclusive, t0-3h exclusive, ICU start), chunk sums, coverage counts.")
    print("Self-test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
        return
    from src.config import load_config
    from src.io_mimic import mimic_file, save_local
    from src.report import Report

    cfg = load_config()
    loc, mc, cs = cfg["paths"]["data_local"], cfg["report"]["min_cell"], int(cfg["io"]["chunksize"])
    out_dir = cfg["paths"]["reports"] / PART
    out_dir.mkdir(parents=True, exist_ok=True)
    co = pd.read_csv(loc / "cohort.csv", parse_dates=["intime", "t0"])
    w = windows(co)

    print("Reading item names ...")
    di = pd.read_csv(mimic_file(cfg, "icu", "d_items"), usecols=["itemid", "label", "category"])
    dl = pd.read_csv(mimic_file(cfg, "hosp", "d_labitems"), usecols=["itemid", "label", "fluid", "category"])
    names = {("chart", r.itemid): (r.label, r.category) for r in di.itertuples()}
    names.update({("lab", r.itemid): (r.label, f"{r.fluid} / {r.category}") for r in dl.itertuples()})

    print("Scanning chartevents (long) ...")
    ce = scan(pd.read_csv(mimic_file(cfg, "icu", "chartevents"),
                          usecols=["stay_id", "charttime", "itemid", "valuenum"], chunksize=cs),
              w, "stay_id", "chartevents").assign(source="chart")
    print("Scanning labevents ...")
    le = scan(pd.read_csv(mimic_file(cfg, "hosp", "labevents"),
                          usecols=["subject_id", "charttime", "itemid", "valuenum"], chunksize=cs),
              w, "subject_id", "labevents").assign(source="lab")
    counts = pd.concat([ce, le], ignore_index=True)
    p = save_local(counts, loc / "w03_item_counts")
    print(f"Saved {p.name} (patient-level – NEVER share)")

    # drop alarm limits and similar settings (not physiological measurements)
    t, n_case, n_ctrl = coverage(counts, w, names)
    t = t[~t["label"].astype(str).str.contains("Alarm", case=False)]
    rep = Report(out_dir / f"{NAME}.txt",
                 "w03 – Variable scan: items measured >= 2 times in the primary window (coverage only)", mc)
    write(t, n_case, n_ctrl, rep, out_dir / f"{NAME}.csv", mc)
    rep.save()


if __name__ == "__main__":
    main()

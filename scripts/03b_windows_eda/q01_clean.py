"""
q01 – CLEAN the raw extraction (chat 03b, step 3). Rules approved 08.12.2026.

Input : data_local/raw_window.parquet, data_local/raw_treatments.parquet   (from w02_extract_window.py)
Output: data_local/clean_window.parquet       one row per (patient, variable, time) – NEVER share
        data_local/clean_treatments.parquet   one row per treatment interval/event – NEVER share
        reports/03b_windows_eda/q01_clean.txt  aggregate, all patients pooled – OK to share
Run from the project folder (seconds, no MIMIC reading):
    python scripts/03b_windows_eda/q01_clean.py

MEASUREMENT RULES (in this order)
  1  Empty values are dropped.
  2  Temperature -> Celsius. Fahrenheit item (223761): value < 50 was entered in Celsius -> kept as is;
     otherwise (F - 32) * 5/9. Celsius item (223762): value > 50 was entered in Fahrenheit -> converted.
  3  Plausible ranges (outside -> removed, never replaced):
       HR 20–250 · MAP 20–200 · SBP 40–300 · SpO2 50–100 · RR 1–70 · Temp 25–45 C · Hb 2–25 · Lactate 0.1–30
  4  Arterial MAP >= arterial SBP at the same time -> both removed (physiologically impossible).
  5  MAP / SBP: arterial is used; a cuff value is kept only if there is NO arterial value of the same
     variable within 60 min of it.
  6  Hb: lab (51222) and blood gas (50811) are one variable; same time -> the lab value is kept.
  7  Remaining duplicates (same patient, variable, time) -> the median.
TREATMENT RULES
  8  Vasopressors (norepinephrine, epinephrine, vasopressin, phenylephrine, dopamine) = one concept,
     VASOPRESSOR; rows of any of them are joined into one interval when they overlap or the gap is <= 10 min.
  9  FLUID_BOLUS = one NaCl 0.9% / Lactated Ringer's row with >= 500 mL given in <= 60 min (event at start).
 10  TRANSFUSION (packed red cells) = event at the start of each transfusion (joined rows, as in rule 8).
 11  DOBUTAMINE: kept as an interval, but NOT an analysis variable (too rare).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.io_mimic import save_local, load_local  # noqa: E402
from src.report import Report  # noqa: E402

PART = "03b_windows_eda"
NAME = "q01_clean"
RANGES = {"HR": (20, 250), "MAP": (20, 200), "SBP": (40, 300), "SpO2": (50, 100), "RR": (1, 70),
          "Temp": (25, 45), "Hb": (2, 25), "Lactate": (0.1, 30)}
VARS = list(RANGES)
CUFF_WINDOW = pd.Timedelta(minutes=60)
JOIN_GAP = pd.Timedelta(minutes=10)
QS = [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]


def pct_line(s, mc):
    s = pd.Series(s).dropna()
    if len(s) < mc:
        return "(too few values)"
    return "  ".join(f"{s.quantile(q):.4g}" for q in QS)


# =============================================================================
# measurements
# =============================================================================
def clean_measurements(m, rep):
    n_pat = m["subject_id"].nunique()
    m = m.copy()
    rep.h("A. MEASUREMENTS – what each rule changed")
    rep.line(f"Raw rows: {rep.n(len(m))}")

    # 1 empty
    empty = m["value"].isna()
    rep.line(f"1  empty value dropped:                         {rep.pct(empty.sum(), len(m))}")
    m = m[~empty]

    # 2 temperature
    f_item, c_item = m["itemid"] == 223761, m["itemid"] == 223762
    f_as_c = f_item & (m["value"] < 50)
    c_as_f = c_item & (m["value"] > 50)
    to_c = (f_item & ~f_as_c) | c_as_f
    m.loc[to_c, "value"] = (m.loc[to_c, "value"] - 32) * 5 / 9
    m.loc[m["variable"] == "Temp", "unit"] = "C"
    nt = (f_item | c_item).sum()
    rep.line(f"2  temperature rows converted F -> C:           {rep.pct(to_c.sum(), nt)}")
    rep.line(f"     Fahrenheit item holding a Celsius value:   {rep.n(f_as_c.sum())} (kept as Celsius)")
    rep.line(f"     Celsius item holding a Fahrenheit value:   {rep.n(c_as_f.sum())} (converted)")

    # 3 ranges
    rep.line("3  outside the plausible range (removed):")
    out = pd.Series(False, index=m.index)
    for v, (lo, hi) in RANGES.items():
        s = m["variable"] == v
        bad = s & ((m["value"] < lo) | (m["value"] > hi))
        out |= bad
        extra = ""
        if v in ("MAP", "SBP"):
            extra = (f" | arterial {rep.pct((bad & m['arterial']).sum(), (s & m['arterial']).sum())}"
                     f" | cuff {rep.pct((bad & ~m['arterial']).sum(), (s & ~m['arterial']).sum())}")
        rep.line(f"     {v:<8} {lo}–{hi:<6} {rep.pct(bad.sum(), s.sum())}{extra}")
    m = m[~out]

    # 4 arterial MAP >= SBP
    art = m[m["arterial"] & m["variable"].isin(["MAP", "SBP"])]
    piv = art.pivot_table(index=["subject_id", "charttime"], columns="variable", values="value", aggfunc="median")
    if {"MAP", "SBP"} <= set(piv.columns):
        bad_t = piv[(piv["MAP"] >= piv["SBP"])].index
    else:
        bad_t = pd.MultiIndex.from_tuples([], names=["subject_id", "charttime"])
    key = pd.MultiIndex.from_frame(m[["subject_id", "charttime"]])
    drop4 = m["arterial"] & m["variable"].isin(["MAP", "SBP"]) & key.isin(bad_t)
    rep.line(f"4  arterial MAP >= SBP (both removed):          {rep.n(len(bad_t))} time points, "
             f"{rep.n(drop4.sum())} rows")
    m = m[~drop4]

    # 5 cuff only when no arterial within 60 min
    rep.line("5  cuff values with an arterial value of the same variable within 60 min (dropped):")
    drop5 = pd.Series(False, index=m.index)
    for v in ("MAP", "SBP"):
        cuff = m[(m["variable"] == v) & ~m["arterial"]][["subject_id", "charttime"]].copy()
        a = m[(m["variable"] == v) & m["arterial"]][["subject_id", "charttime"]].copy()
        if cuff.empty or a.empty:
            rep.line(f"     {v}: 0")
            continue
        cuff["idx"] = cuff.index
        a = a.rename(columns={"charttime": "art_time"}).sort_values("art_time")
        j = pd.merge_asof(cuff.sort_values("charttime"), a, left_on="charttime", right_on="art_time",
                          by="subject_id", direction="nearest")
        near = (j["charttime"] - j["art_time"]).abs() <= CUFF_WINDOW
        drop5.loc[j.loc[near, "idx"].values] = True
        rep.line(f"     {v}: {rep.pct(near.sum(), len(cuff))}")
    m = m[~drop5]

    # 6 Hb: lab beats blood gas at the same time
    hb = m[m["variable"] == "Hb"]
    lab_times = pd.MultiIndex.from_frame(hb.loc[hb["itemid"] == 51222, ["subject_id", "charttime"]])
    gas = (m["itemid"] == 50811)
    drop6 = gas & pd.MultiIndex.from_frame(m[["subject_id", "charttime"]]).isin(lab_times)
    rep.line(f"6  Hb blood gas at the same time as a lab Hb:   {rep.pct(drop6.sum(), gas.sum())} (dropped)")
    m = m[~drop6]

    # 7 duplicates -> median
    before = len(m)
    m = (m.groupby(["subject_id", "stay_id", "variable", "charttime"], as_index=False)
         .agg(value=("value", "median"), arterial=("arterial", "max"), itemid=("itemid", "first"),
              hours_before_t0=("hours_before_t0", "first")))
    rep.line(f"7  duplicate rows merged (median):              {rep.n(before - len(m))}")
    rep.line(f"Clean rows: {rep.n(len(m))}")

    # summary
    rep.h("B. CLEAN MEASUREMENTS – values after cleaning (all patients pooled)")
    rep.line("percentiles: " + "  ".join(f"p{q * 100:g}" for q in QS))
    prim = (m["hours_before_t0"] > 0) & (m["hours_before_t0"] <= 6)
    for v in VARS:
        x = m[m["variable"] == v]
        rep.line(f"{v:<8} rows {rep.n(len(x)):>8} | patients {rep.pct(x['subject_id'].nunique(), n_pat):>22}"
                 f" | in primary window [t0-6h, t0) {rep.pct(x.loc[prim, 'subject_id'].nunique(), n_pat):>22}")
        rep.line(f"         {pct_line(x['value'], rep.min_cell)}")
    for v in ("MAP", "SBP"):
        x = m[m["variable"] == v]
        rep.line(f"{v} source after rule 5: arterial {rep.pct(x['arterial'].sum(), len(x))}")
    return m.sort_values(["subject_id", "variable", "charttime"]).reset_index(drop=True)


# =============================================================================
# treatments
# =============================================================================
def join_intervals(df, concept):
    """Join rows of one patient into intervals when they overlap or the gap is <= JOIN_GAP."""
    if df.empty:
        return pd.DataFrame(columns=["subject_id", "concept", "start", "end", "n_rows"])
    df = df.sort_values(["subject_id", "starttime"])
    prev_end = df.groupby("subject_id")["endtime"].transform(lambda s: s.cummax().shift())
    new = prev_end.isna() | (df["starttime"] > prev_end + JOIN_GAP)
    df = df.assign(block=new.cumsum())
    out = df.groupby("block").agg(subject_id=("subject_id", "first"), start=("starttime", "min"),
                                  end=("endtime", "max"), n_rows=("starttime", "size")).reset_index(drop=True)
    out.insert(1, "concept", concept)
    return out


def clean_treatments(tr, n_pat, rep):
    rep.h("C. TREATMENTS – concepts")
    vaso = join_intervals(tr[tr["group"] == "vasopressor"], "VASOPRESSOR")
    dobu = join_intervals(tr[tr["group"] == "inotrope"], "DOBUTAMINE")
    prbc = join_intervals(tr[tr["group"] == "transfusion"], "TRANSFUSION")
    prbc["end"] = prbc["start"]  # event

    fl = tr[tr["group"] == "fluid"].copy()
    unit = fl["amountuom"].fillna("").str.lower()
    ml = np.where(unit == "l", fl["amount"] * 1000, np.where(unit == "ml", fl["amount"], np.nan))
    dur = (fl["endtime"] - fl["starttime"]) / pd.Timedelta(minutes=1)
    is_bolus = (ml >= 500) & (dur <= 60)
    bolus = pd.DataFrame({"subject_id": fl.loc[is_bolus, "subject_id"], "concept": "FLUID_BOLUS",
                          "start": fl.loc[is_bolus, "starttime"], "end": fl.loc[is_bolus, "starttime"],
                          "n_rows": 1})

    out = pd.concat([vaso, dobu, prbc, bolus], ignore_index=True).sort_values(["subject_id", "start"])
    for c, kind in [("VASOPRESSOR", "interval"), ("DOBUTAMINE", "interval – not an analysis variable"),
                    ("TRANSFUSION", "event"), ("FLUID_BOLUS", "event")]:
        x = out[out["concept"] == c]
        rep.line("")
        rep.line(f"{c} ({kind})")
        rep.line(f"   patients {rep.pct(x['subject_id'].nunique(), n_pat)} | items {rep.n(len(x))}"
                 f" | raw rows joined {rep.n(x['n_rows'].sum())}")
        if kind.startswith("interval") and len(x):
            d = (x["end"] - x["start"]) / pd.Timedelta(hours=1)
            rep.line(f"   interval length (h) percentiles: {pct_line(d, rep.min_cell)}")
    rep.line("")
    rep.line(f"Fluid rows that are NOT a bolus (carrier / maintenance, not used): "
             f"{rep.pct((~is_bolus).sum(), len(fl))}")
    return out.reset_index(drop=True)


# =============================================================================
def main():
    cfg = load_config()
    loc = cfg["paths"]["data_local"]
    out_dir = cfg["paths"]["reports"] / PART
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = Report(out_dir / f"{NAME}.txt", "q01 – CLEANING (aggregate, all patients pooled)", cfg["report"]["min_cell"])

    m, tr = load_local(loc / "raw_window"), load_local(loc / "raw_treatments")
    if m is None or tr is None:
        sys.exit("raw_window / raw_treatments not found in data_local/ – run w02_extract_window.py first.")
    n_pat = pd.read_csv(loc / "cohort.csv", usecols=["subject_id"])["subject_id"].nunique()

    mc = clean_measurements(m, rep)
    tc = clean_treatments(tr, n_pat, rep)
    p1 = save_local(mc, loc / "clean_window")
    p2 = save_local(tc, loc / "clean_treatments")
    rep.line("")
    rep.line(f"Saved {p1.name} ({len(mc):,} rows) and {p2.name} ({len(tc):,} rows) in data_local/ – NEVER share.")
    rep.save()


if __name__ == "__main__":
    main()

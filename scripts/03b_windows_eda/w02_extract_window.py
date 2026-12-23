"""
w02 – EXTRACT RAW DATA for every cohort patient (chat 03b, step 2)

Pulls, for each patient, all measurements and treatments in [t0-36h, t0] with their VALUES.
36h is a storage range, not an analysis window: the analysis windows are
  primary      [t0-6h, t0)
  sensitivity  [max(ICU admission, t0-9h), t0-3h)
The extra hours before a window are needed only for values that are still valid when the
window opens (e.g. Hb measured 20h earlier, validity 24h).

NOTHING IS CLEANED HERE. Values are stored as they are in MIMIC; q01_clean.py cleans them.

Input : data_local/cohort.csv; MIMIC-IV icu/chartevents, hosp/labevents, icu/inputevents
Output: data_local/raw_window.parquet       measurements, one row per measurement   – NEVER share
        data_local/raw_treatments.parquet   treatments, one row per MIMIC input row  – NEVER share
        reports/03b_windows_eda/w02_extract_window.txt   aggregate, all patients pooled – OK to share

Run from the project folder:
    python scripts/03b_windows_eda/w02_extract_window.py             (~20–60 min: reads chartevents)
    python scripts/03b_windows_eda/w02_extract_window.py --refresh   (re-read MIMIC even if outputs exist)
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file, save_local, load_local  # noqa: E402
from src.report import Report  # noqa: E402

PART = "03b_windows_eda"
NAME = "w02_extract_window"
STORE_H = 36

CHART_ITEMS = {  # itemid: (variable, label)
    220045: ("HR", "heart rate"),
    220052: ("MAP", "MAP arterial"),
    220181: ("MAP", "MAP non-invasive (cuff)"),
    220050: ("SBP", "SBP arterial"),
    220179: ("SBP", "SBP non-invasive (cuff)"),
    220277: ("SpO2", "SpO2"),
    220210: ("RR", "respiratory rate"),
    223762: ("Temp", "temperature Celsius"),
    223761: ("Temp", "temperature Fahrenheit"),
}
ARTERIAL_ITEMS = {220052, 220050}
LAB_ITEMS = {
    51222: ("Hb", "hemoglobin (blood)"),
    50811: ("Hb", "hemoglobin (blood gas)"),
    50813: ("Lactate", "lactate"),
}
TREAT_ITEMS = {  # itemid: (group, label)
    221906: ("vasopressor", "norepinephrine"),
    221289: ("vasopressor", "epinephrine"),
    222315: ("vasopressor", "vasopressin"),
    221749: ("vasopressor", "phenylephrine"),
    221662: ("vasopressor", "dopamine"),
    221653: ("inotrope", "dobutamine"),
    225168: ("transfusion", "packed red blood cells"),
    225158: ("fluid", "NaCl 0.9%"),
    225828: ("fluid", "Lactated Ringers"),
}
H = pd.Timedelta(hours=1)


# =============================================================================
# reading
# =============================================================================
def read_two_filters(path, usecols, items, key_col, keys, chunksize, label):
    """Read a big csv.gz in chunks; keep rows with a wanted itemid and a wanted key."""
    parts, total, kept = [], 0, 0
    for i, ch in enumerate(pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False)):
        total += len(ch)
        ch = ch[ch["itemid"].isin(items) & ch[key_col].isin(keys)]
        kept += len(ch)
        parts.append(ch)
        print(f"  {label} chunk {i + 1}: {total:,} rows read, {kept:,} kept", flush=True)
    return pd.concat(parts, ignore_index=True), total


def cache_key(co):
    k = co[["subject_id", "stay_id", "t0"]].sort_values("subject_id").to_csv(index=False)
    k += str(sorted(CHART_ITEMS)) + str(sorted(LAB_ITEMS)) + str(sorted(TREAT_ITEMS)) + str(STORE_H)
    return hashlib.md5(k.encode()).hexdigest()


def extract(cfg, co):
    cs = int(cfg["io"]["chunksize"])
    stays, subjects = set(co["stay_id"]), set(co["subject_id"])
    counts = {}

    # --- chartevents (by ICU stay) ---------------------------------------------
    ch, counts["chartevents"] = read_two_filters(
        mimic_file(cfg, "icu", "chartevents"), ["stay_id", "charttime", "itemid", "valuenum", "valueuom"],
        set(CHART_ITEMS), "stay_id", stays, cs, "chartevents")
    ch["charttime"] = pd.to_datetime(ch["charttime"])
    ch = ch.merge(co[["stay_id", "subject_id", "t0"]], on="stay_id")
    ch = ch[(ch["charttime"] >= ch["t0"] - STORE_H * H) & (ch["charttime"] <= ch["t0"])]
    ch["source"] = "chartevents"

    # --- labevents (by patient) ------------------------------------------------
    lb, counts["labevents"] = read_two_filters(
        mimic_file(cfg, "hosp", "labevents"), ["subject_id", "charttime", "itemid", "valuenum", "valueuom"],
        set(LAB_ITEMS), "subject_id", subjects, cs, "labevents")
    lb["charttime"] = pd.to_datetime(lb["charttime"])
    lb = lb.merge(co[["subject_id", "stay_id", "t0"]], on="subject_id")
    lb = lb[(lb["charttime"] >= lb["t0"] - STORE_H * H) & (lb["charttime"] <= lb["t0"])]
    lb["source"] = "labevents"

    items = {**CHART_ITEMS, **LAB_ITEMS}
    m = pd.concat([ch, lb], ignore_index=True)
    m["variable"] = m["itemid"].map(lambda i: items[i][0])
    m["arterial"] = m["itemid"].isin(ARTERIAL_ITEMS)
    m["hours_before_t0"] = (m["t0"] - m["charttime"]) / H
    m = m.rename(columns={"valuenum": "value", "valueuom": "unit"})
    m = m[["subject_id", "stay_id", "variable", "itemid", "charttime", "value", "unit", "arterial",
           "source", "hours_before_t0"]].sort_values(["subject_id", "variable", "charttime"])

    # --- inputevents (by ICU stay; keep intervals that overlap the storage range) ---
    tr, counts["inputevents"] = read_two_filters(
        mimic_file(cfg, "icu", "inputevents"),
        ["stay_id", "starttime", "endtime", "itemid", "amount", "amountuom", "rate", "rateuom",
         "patientweight", "statusdescription", "ordercategorydescription"],
        set(TREAT_ITEMS), "stay_id", stays, cs, "inputevents")
    tr["starttime"] = pd.to_datetime(tr["starttime"])
    tr["endtime"] = pd.to_datetime(tr["endtime"])
    tr = tr.merge(co[["stay_id", "subject_id", "t0"]], on="stay_id")
    tr = tr[(tr["starttime"] <= tr["t0"]) & (tr["endtime"] >= tr["t0"] - STORE_H * H)]
    tr["group"] = tr["itemid"].map(lambda i: TREAT_ITEMS[i][0])
    tr["drug"] = tr["itemid"].map(lambda i: TREAT_ITEMS[i][1])
    tr = tr[["subject_id", "stay_id", "group", "drug", "itemid", "starttime", "endtime", "amount", "amountuom",
             "rate", "rateuom", "patientweight", "statusdescription", "ordercategorydescription", "t0"]]
    tr = tr.sort_values(["subject_id", "starttime"])
    return m.reset_index(drop=True), tr.reset_index(drop=True), counts


# =============================================================================
# report helpers
# =============================================================================
QS = [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]


def pct_line(s, mc):
    s = pd.Series(s).dropna()
    if len(s) < mc:
        return "(too few values)"
    return "  ".join(f"{s.quantile(q):.4g}" for q in QS)


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-read MIMIC even if the outputs exist")
    args = ap.parse_args()

    cfg = load_config()
    loc = cfg["paths"]["data_local"]
    out_dir = cfg["paths"]["reports"] / PART
    out_dir.mkdir(parents=True, exist_ok=True)
    mc = cfg["report"]["min_cell"]
    rep = Report(out_dir / f"{NAME}.txt",
                 f"w02 – RAW EXTRACTION [t0-{STORE_H}h, t0] (aggregate, all patients pooled; nothing cleaned)", mc)

    if not (loc / "cohort.csv").exists():
        sys.exit("data_local/cohort.csv not found – run scripts/01_build_cohort.py first.")
    co = pd.read_csv(loc / "cohort.csv", parse_dates=["intime", "baseline_time", "t0"])
    n_pat = len(co)

    key = cache_key(co)
    key_file = loc / "w02_key.txt"
    m, tr = load_local(loc / "raw_window"), load_local(loc / "raw_treatments")
    if (not args.refresh and m is not None and tr is not None
            and key_file.exists() and key_file.read_text().strip() == key):
        print("Outputs already exist for this cohort – rebuilding the report only (use --refresh to re-read).")
        counts = None
    else:
        m, tr, counts = extract(cfg, co)
        p1 = save_local(m, loc / "raw_window")
        p2 = save_local(tr, loc / "raw_treatments")
        key_file.write_text(key)
        print(f"Saved {p1.name} ({len(m):,} rows) and {p2.name} ({len(tr):,} rows) in data_local/")

    # ------------------------------------------------------------------ A
    rep.h("A. EXTRACTION")
    rep.line(f"Patients in the cohort: {n_pat:,}  |  storage range [t0-{STORE_H}h, t0]")
    if counts:
        for k, v in counts.items():
            rep.line(f"   {k:<12} rows read {v:,}")
    rep.line(f"Measurement rows saved: {len(m):,}  |  treatment rows saved: {len(tr):,}")
    rep.line("Measurement rows by hours before t0:")
    bins = pd.cut(m["hours_before_t0"], [-0.001, 6, 9, 12, 24, STORE_H],
                  labels=["0–6h", "6–9h", "9–12h", "12–24h", f"24–{STORE_H}h"])
    rep.counts(bins.value_counts().sort_index(), total=len(m), top=10, label_width=12)

    # ------------------------------------------------------------------ B
    rep.h("B. MEASUREMENTS – raw values per MIMIC item (to design the cleaning in q01)")
    rep.line("percentiles: " + "  ".join(f"p{q * 100:g}" for q in QS))
    items = {**CHART_ITEMS, **LAB_ITEMS}
    for it, (var, label) in items.items():
        x = m[m["itemid"] == it]
        rep.line("")
        rep.line(f"{var} – {label} (itemid {it})")
        if x.empty:
            rep.line("   no rows")
            continue
        rep.line(f"   rows {rep.n(len(x))} | patients {rep.pct(x['subject_id'].nunique(), n_pat)}"
                 f" | empty value {rep.pct(x['value'].isna().sum(), len(x))}"
                 f" | value <= 0 {rep.pct((x['value'] <= 0).sum(), len(x))}")
        units = x["unit"].fillna("(none)").value_counts()
        rep.line("   units: " + ", ".join(f"{u} {rep.n(k)}" for u, k in units.items()))
        rep.line(f"   percentiles: {pct_line(x['value'], mc)}")
        if var == "Temp":  # values on the other scale show which rows need conversion
            if it == 223762:
                rep.line(f"   values > 50 (look like Fahrenheit): {rep.pct((x['value'] > 50).sum(), len(x))}")
            else:
                rep.line(f"   values < 50 (look like Celsius):    {rep.pct((x['value'] < 50).sum(), len(x))}")

    rep.line("")
    rep.line("Patients with >= 1 value per variable (any item):")
    for var in ["HR", "MAP", "SBP", "SpO2", "RR", "Temp", "Hb", "Lactate"]:
        x = m[(m["variable"] == var) & m["value"].notna()]
        rep.line(f"   {var:<8} {rep.pct(x['subject_id'].nunique(), n_pat)}")
    rep.line(f"   arterial line (arterial MAP/SBP) {rep.pct(m.loc[m['arterial'], 'subject_id'].nunique(), n_pat)}")

    # ------------------------------------------------------------------ C
    rep.h("C. TREATMENTS – raw rows per MIMIC item (intervals overlapping the storage range)")
    for it, (grp, label) in TREAT_ITEMS.items():
        x = tr[tr["itemid"] == it]
        rep.line("")
        rep.line(f"{grp} – {label} (itemid {it})")
        if x.empty:
            rep.line("   no rows")
            continue
        rep.line(f"   rows {rep.n(len(x))} | patients {rep.pct(x['subject_id'].nunique(), n_pat)}")
        rep.line("   status: " + ", ".join(f"{s} {rep.n(k)}"
                                          for s, k in x["statusdescription"].fillna("(none)").value_counts().items()))
        rep.line("   amount unit: " + ", ".join(f"{u} {rep.n(k)}"
                                               for u, k in x["amountuom"].fillna("(none)").value_counts().items()))
        rep.line("   rate unit:   " + ", ".join(f"{u} {rep.n(k)}"
                                               for u, k in x["rateuom"].fillna("(none)").value_counts().items()))
        dur = (x["endtime"] - x["starttime"]) / pd.Timedelta(minutes=1)
        rep.line(f"   amount percentiles: {pct_line(x['amount'], mc)}")
        rep.line(f"   rate percentiles:   {pct_line(x['rate'], mc)}")
        rep.line(f"   duration (min) percentiles: {pct_line(dur, mc)}")
        if grp == "fluid":  # preview of the bolus definition (>= 500 mL within <= 60 min), not applied here
            bolus = (x["amount"] >= 500) & (dur <= 60) & (x["amountuom"].str.lower() == "ml")
            rep.line(f"   rows that look like a bolus (>= 500 mL in <= 60 min): {rep.pct(bolus.sum(), len(x))}"
                     f" | patients {rep.pct(x.loc[bolus, 'subject_id'].nunique(), n_pat)}")
    rep.line("")
    rep.line("Patients with >= 1 row per treatment group:")
    for grp in ["vasopressor", "inotrope", "transfusion", "fluid"]:
        rep.line(f"   {grp:<12} {rep.pct(tr.loc[tr['group'] == grp, 'subject_id'].nunique(), n_pat)}")
    rep.line("")
    rep.line("Next: q01_clean.py uses sections B and C to set plausible ranges, convert units and define a bolus.")
    rep.save()


if __name__ == "__main__":
    main()

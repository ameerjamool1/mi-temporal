"""
x05 - SIMILARITY FEATURES: one row per patient (cases AND controls) with every candidate feature
for finding similar patients (list B), plus treatments given BEFORE the analysis window (list C).

Why: before choosing a matching method we need, for every patient, the values of the features we
may match on, and we need to know how each feature splits the patients (a feature that 97% of
patients share cannot separate them; a feature that is missing for half of them cannot be used).

Analysis window (updated 23.12.2026, 22:07): [max(ICU admission, t0-15h), t0-3h).
Rule for every feature: it must be KNOWN BEFORE the analysis window.
    Static features (age, sex, chronic conditions, ...) are known at admission.
    Treatments are counted only if they started before the window start.

Features (source in MIMIC-IV; item ids are checked against d_items in the report)
    Demographics   age (years), sex, BMI group (omr: last BMI within 2 years before admission),
                   race group (admissions.race - use with care)
    Admission      admission type, admission location, hospital service at ICU admission (services),
                   ICU type (icustays), admission reason (group of the principal diagnosis),
                   surgery before the ICU (transfers: PACU / operating room before ICU admission),
                   hours from hospital admission to ICU, ED triage acuity (MIMIC-IV-ED, if available),
                   hours in ICU at the window start (the "ICU clock")
    Chronic        hypertension, diabetes, CKD, COPD, heart failure (*), atrial fibrillation,
                   liver disease, cancer, previous stroke, number of chronic conditions
                   (*) may partly reflect the injury itself - reported, decision later
    Treatments     before the window (yes/no): vasopressor, dobutamine, invasive ventilation,
                   non-invasive ventilation, CRRT, sedation, IV beta-blocker, transfusion, fluid bolus

Outputs
    data_local/similarity_features.parquet (.pkl without pyarrow)  - patient level, NEVER share
    reports/x_peer_reference/x05_similarity_features.txt + x05_feature_summary.csv - aggregate,
        TRAIN split only (the TEST split is not described)

Run from the project folder (x01_peer_reference.py must be in the same folder):
    python scripts/x_peer_reference/x05_similarity_features.py
Reading inputevents / procedureevents in chunks can take several minutes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x01_peer_reference as x1  # noqa: E402
from src.io_mimic import save_local  # noqa: E402

PART = x1.PART
WINDOW_START_H, WINDOW_END_H = 15, 3     # window = [max(ICU admission, t0-15h), t0-3h)

# ---------------------------------------------------------------- definitions
CHRONIC = {
    "htn": {9: ["401", "402", "403", "404", "405"], 10: ["I10", "I11", "I12", "I13", "I15", "I16"]},
    "diabetes": {9: ["250"], 10: ["E10", "E11", "E12", "E13", "E14"]},
    "ckd": {9: ["585"], 10: ["N18"]},
    "copd": {9: ["491", "492", "496"], 10: ["J43", "J44"]},
    "heart_failure": {9: ["428"], 10: ["I50"]},
    "afib": {9: ["42731"], 10: ["I48"]},
    "liver": {9: ["570", "571", "572", "573"], 10: ["K70", "K71", "K72", "K73", "K74", "K75", "K76"]},
    "cancer": {9: [str(i) for i in range(140, 209)], 10: ["C"]},
    "prior_stroke": {9: ["V1254", "438"], 10: ["Z8673", "I69"]},
}
REASON_GROUPS = [   # principal diagnosis (seq_num = 1) -> group; checked in this order
    ("sepsis/infection", ["038", "99591", "99592", "001", "002", "003", "004", "005", "008", "009",
                          "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13"],
     ["A", "B", "R652"]),
    ("neurological", ["430", "431", "432", "433", "434", "435", "436", "437", "438", "32", "33", "34", "35",
                      "850", "851", "852", "853", "854"],
     ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69", "G", "S06"]),
    ("cardiovascular", ["39", "40", "41", "42", "43", "44", "45"], ["I"]),
    ("respiratory", ["46", "47", "48", "49", "50", "51"], ["J"]),
    ("trauma/injury", ["8", "9"], ["S", "T"]),
    ("GI", ["52", "53", "54", "55", "56", "57"], ["K"]),
]
TREAT_INPUT = {   # inputevents item ids
    "vasopressor": [221906, 221289, 221749, 222315, 221662],
    "dobutamine": [221653],
    "sedation": [222168, 225150, 221668, 221744],
    "beta_blocker_iv": [221429, 225974],
    "transfusion": [225168],
}
TREAT_PROC = {"invasive_vent": [225792], "noninvasive_vent": [225794], "crrt": [225802]}
SURGICAL_UNIT_WORDS = ("pacu", "operating", " or ")


def reason_group(code, ver):
    code = str(code)
    for name, p9, p10 in REASON_GROUPS:
        if (ver == 9 and code.startswith(tuple(p9))) or (ver == 10 and code.startswith(tuple(p10))):
            return name
    return "other"


def adm_type_group(s):
    s = str(s).upper()
    if "OBSERVATION" in s:
        return "observation"
    if "EMER" in s:
        return "emergency"
    if "URGENT" in s:
        return "urgent"
    if "ELECTIVE" in s or "SAME DAY" in s:
        return "elective"
    return "other"


def adm_loc_group(s):
    s = str(s).upper()
    if "EMERGENCY" in s:
        return "ED"
    if "TRANSFER" in s:
        return "transfer"
    if "REFERRAL" in s:
        return "referral"
    if "PACU" in s or "PROCEDURE" in s:
        return "procedure"
    if s in ("NAN", "", "INFORMATION NOT AVAILABLE"):
        return "unknown"
    return "other"


def service_group(s):
    s = str(s).upper()
    if s in ("TSURG",):
        return "trauma"
    if s in ("NSURG", "NMED"):
        return "neuro"
    if s in ("CMED", "CSURG"):
        return "cardiac"
    if s.endswith("SURG") or s in ("ORTHO", "ENT", "GU", "GYN", "OBS", "DENT", "EYE"):
        return "surgical"
    if s in ("MED", "OMED", "HMED"):
        return "medical"
    return "other" if s not in ("NAN", "") else "unknown"


def race_group(s):
    s = str(s).upper()
    if "HISPANIC" in s or "LATINO" in s:
        return "hispanic"
    if "BLACK" in s:
        return "black"
    if "ASIAN" in s:
        return "asian"
    if "WHITE" in s:
        return "white"
    if "UNKNOWN" in s or "UNABLE" in s or "DECLINED" in s or s == "NAN":
        return "unknown"
    return "other"


def bmi_group(b):
    if pd.isna(b):
        return np.nan
    return "<18.5" if b < 18.5 else "18.5-25" if b < 25 else "25-30" if b < 30 else ">=30"


def load_cohort(cfg, args, rep):
    cohort_p, split_p, _ = x1.find_inputs(cfg, args)
    co = x1._read(cohort_p)
    for c in ("t0", "intime"):
        if c in co.columns:
            co[c] = pd.to_datetime(co[c])
    co["is_case"], label_col = x1.case_label(co)
    sp = x1._read(split_p)
    key = next((k for k in ("stay_id", "subject_id", "hadm_id") if k in co.columns and k in sp.columns), None)
    scol = x1.pick(list(sp.columns), ["split", "set", "partition", "fold", "subset"])
    if key is None or scol is None:
        raise x1.InputError("cannot join cohort and split")
    sp = sp[[key, scol]].rename(columns={scol: "split"})
    sp["split"] = sp["split"].astype(str).str.lower().str[:5]
    co = co.merge(sp, on=key, how="left").drop_duplicates(key)
    co = x1.ensure_icu_columns(cfg, co)
    co["intime"] = pd.to_datetime(co["intime"])
    rep.line(f"   cohort {cohort_p.name}: {rep.n(len(co))} patients ({rep.n(co['is_case'].sum())} cases), "
             f"id '{key}', label column '{label_col}'")
    return co.reset_index(drop=True), key


def window_start(d):
    """t0-15h, or ICU admission if the patient entered the ICU later than that."""
    return np.maximum(d["intime"], d["t0"] - pd.Timedelta(hours=WINDOW_START_H))


def interval_flags(ev, co, start_col, end_col, item_col, groups, rep, label):
    """For each group of item ids: any event that started before the window, and any event in it."""
    out = {}
    m = ev.merge(co[["hadm_id", "intime", "t0"]], on="hadm_id")
    m[start_col] = pd.to_datetime(m[start_col])
    m[end_col] = pd.to_datetime(m[end_col]).fillna(m[start_col])
    win_start = window_start(m)
    win_end = m["t0"] - pd.Timedelta(hours=WINDOW_END_H)
    before = (m[end_col] >= m["intime"]) & (m[start_col] < win_start)
    inside = (m[end_col] >= win_start) & (m[start_col] < win_end)
    for g, ids in groups.items():
        sel = m[item_col].isin(ids)
        out[f"{g}_before"] = co["hadm_id"].isin(set(m.loc[sel & before, "hadm_id"]))
        out[f"{g}_in_window"] = co["hadm_id"].isin(set(m.loc[sel & inside, "hadm_id"]))
        rep.line(f"   {label}: {g:<17} rows {rep.n(sel.sum())}")
    return out


def main():
    ap = argparse.ArgumentParser(description="x05 similarity features")
    ap.add_argument("--cohort")
    ap.add_argument("--window")
    ap.add_argument("--split")
    args = ap.parse_args()
    cfg = x1.load_config()
    rep_dir = cfg["paths"]["reports"] / PART
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep = x1.Report(rep_dir / "x05_similarity_features.txt",
                    "x05 - SIMILARITY FEATURES: one row per patient (summary: TRAIN only)",
                    cfg.get("report", {}).get("min_cell", 10))
    rep.line("Design: header of scripts/x_peer_reference/x05_similarity_features.py")
    rep.line(f"Window: [max(ICU admission, t0-{WINDOW_START_H}h), t0-{WINDOW_END_H}h)")
    rep.h("BUILDING THE TABLE")
    try:
        co, key = load_cohort(cfg, args, rep)
    except x1.InputError as e:
        rep.line(f"STOPPED - input not recognised: {e}")
        x1.probe(cfg, rep)
        rep.save()
        sys.exit(1)
    hadms = set(co["hadm_id"].dropna().astype(int))
    subj = set(co["subject_id"].dropna().astype(int))
    chunk = cfg.get("io", {}).get("chunksize", 5_000_000)
    f = pd.DataFrame({key: co[key], "is_case": co["is_case"], "split": co["split"]})

    # ---- demographics
    pat = pd.read_csv(x1.mimic_file(cfg, "hosp", "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    d = co[["subject_id", "intime"]].merge(pat, on="subject_id", how="left")
    f["age"] = (d["anchor_age"] + (d["intime"].dt.year - d["anchor_year"])).clip(upper=91).to_numpy()
    f["sex"] = d["gender"].astype(str).str.upper().str[0].to_numpy()
    adm = pd.read_csv(x1.mimic_file(cfg, "hosp", "admissions"),
                      usecols=["hadm_id", "admittime", "admission_type", "admission_location", "race"],
                      parse_dates=["admittime"])
    a = co[["hadm_id", "intime"]].merge(adm, on="hadm_id", how="left")
    f["race"] = a["race"].map(race_group).to_numpy()
    f["admission_type"] = a["admission_type"].map(adm_type_group).to_numpy()
    f["admission_location"] = a["admission_location"].map(adm_loc_group).to_numpy()
    f["hours_hosp_to_icu"] = ((a["intime"] - a["admittime"]).dt.total_seconds() / 3600).clip(lower=0).to_numpy()
    f["icu_type"] = co["first_careunit"].map(x1.care_group).to_numpy()
    f["icu_hours_at_window_start"] = ((window_start(co) - co["intime"]).dt.total_seconds() / 3600).to_numpy()

    # BMI from omr (last value within 2 years before admission)
    try:
        omr, _ = x1.read_filtered(x1.mimic_file(cfg, "hosp", "omr"),
                                  usecols=["subject_id", "chartdate", "result_name", "result_value"],
                                  filter_col="subject_id", keep=subj, chunksize=chunk, label="omr")
        omr = omr[omr["result_name"].astype(str).str.startswith("BMI")].copy()
        omr["chartdate"] = pd.to_datetime(omr["chartdate"])
        omr["bmi"] = pd.to_numeric(omr["result_value"], errors="coerce")
        o = co[["subject_id", "hadm_id"]].merge(a[["hadm_id", "admittime"]], on="hadm_id").merge(omr, on="subject_id")
        o = o[(o["chartdate"] <= o["admittime"]) & (o["chartdate"] >= o["admittime"] - pd.Timedelta(days=730))]
        o = o[o["bmi"].between(10, 80)].sort_values("chartdate").drop_duplicates("hadm_id", keep="last")
        f["bmi"] = co["hadm_id"].map(o.set_index("hadm_id")["bmi"]).to_numpy()
    except FileNotFoundError:
        f["bmi"] = np.nan
        rep.line("   omr table not found - BMI missing")
    f["bmi_group"] = pd.Series(f["bmi"]).map(bmi_group).to_numpy()

    # service at ICU admission
    srv = pd.read_csv(x1.mimic_file(cfg, "hosp", "services"), usecols=["hadm_id", "transfertime", "curr_service"],
                      parse_dates=["transfertime"])
    s = co[["hadm_id", "intime"]].merge(srv, on="hadm_id")
    s = s[s["transfertime"] <= s["intime"] + pd.Timedelta(hours=1)].sort_values("transfertime").drop_duplicates("hadm_id", keep="last")
    f["service"] = co["hadm_id"].map(s.set_index("hadm_id")["curr_service"]).map(service_group).fillna("unknown").to_numpy()

    # surgery before the ICU (transfers through PACU / OR before ICU admission)
    tr = pd.read_csv(x1.mimic_file(cfg, "hosp", "transfers"), usecols=["hadm_id", "careunit", "intime"],
                     parse_dates=["intime"]).rename(columns={"intime": "t_in"})
    tr = tr[tr["hadm_id"].isin(hadms)]
    t2 = co[["hadm_id", "intime"]].merge(tr, on="hadm_id")
    surg = t2[(t2["t_in"] <= t2["intime"]) &
              t2["careunit"].astype(str).str.lower().apply(lambda u: any(w in f" {u} " for w in SURGICAL_UNIT_WORDS))]
    f["surgery_before_icu"] = co["hadm_id"].isin(set(surg["hadm_id"])).to_numpy()

    # ED triage acuity
    ed_root = cfg["paths"].get("ed")
    f["ed_acuity"] = np.nan
    if ed_root is not None:
        ed_dir = next((p for p in (ed_root / "ed", ed_root) if (p / "triage.csv.gz").exists() or (p / "triage.csv").exists()), None)
        if ed_dir is not None:
            edst = pd.read_csv(next(ed_dir.glob("edstays.csv*")), usecols=["stay_id", "hadm_id"])
            tri = pd.read_csv(next(ed_dir.glob("triage.csv*")), usecols=["stay_id", "acuity"])
            e = edst.merge(tri, on="stay_id").dropna(subset=["hadm_id"])
            e = e[e["hadm_id"].isin(hadms)].sort_values("acuity").drop_duplicates("hadm_id")
            f["ed_acuity"] = co["hadm_id"].map(e.set_index("hadm_id")["acuity"]).to_numpy()
    if np.all(pd.isna(f["ed_acuity"])):
        rep.line("   MIMIC-IV-ED triage not found - ED acuity missing")

    # ---- diagnoses: admission reason + chronic conditions
    dx, _ = x1.read_filtered(x1.mimic_file(cfg, "hosp", "diagnoses_icd"),
                             usecols=["hadm_id", "seq_num", "icd_code", "icd_version"], filter_col="hadm_id",
                             keep=hadms, dtype={"icd_code": str}, chunksize=chunk, label="diagnoses_icd")
    first = dx.sort_values("seq_num").drop_duplicates("hadm_id")
    reason = {h: reason_group(c, v) for h, c, v in zip(first["hadm_id"], first["icd_code"], first["icd_version"])}
    f["admission_reason"] = co["hadm_id"].map(reason).fillna("other").to_numpy()
    for name, codes in CHRONIC.items():
        f[name] = co["hadm_id"].isin(set(dx.loc[x1.has_code(dx, codes), "hadm_id"])).to_numpy()
    f["n_chronic"] = f[list(CHRONIC)].sum(axis=1)

    # ---- treatments before the window
    all_input = sorted({i for ids in TREAT_INPUT.values() for i in ids})
    ie, _ = x1.read_filtered(x1.mimic_file(cfg, "icu", "inputevents"),
                             usecols=["hadm_id", "starttime", "endtime", "itemid"], filter_col="itemid",
                             keep=all_input, chunksize=chunk, label="inputevents")
    ie = ie[ie["hadm_id"].isin(hadms)]
    tf = interval_flags(ie, co, "starttime", "endtime", "itemid", TREAT_INPUT, rep, "inputevents")
    pe, _ = x1.read_filtered(x1.mimic_file(cfg, "icu", "procedureevents"),
                             usecols=["hadm_id", "starttime", "endtime", "itemid"], filter_col="itemid",
                             keep=sorted({i for ids in TREAT_PROC.values() for i in ids}), chunksize=chunk,
                             label="procedureevents")
    pe = pe[pe["hadm_id"].isin(hadms)]
    tf.update(interval_flags(pe, co, "starttime", "endtime", "itemid", TREAT_PROC, rep, "procedureevents"))
    # fluid bolus from the cleaned treatments of q01 (defined there: >= 500 mL in <= 60 min)
    tables = [p for p, _ in x1._local_tables(cfg["paths"]["data_local"]) if "treat" in p.name.lower()]
    if tables:
        t = x1._read(sorted(tables, key=lambda q: (0 if "clean" in q.name else 1))[0])
        nm = x1.pick(list(t.columns), ["treatment", "concept", "variable", "name", "type"])
        st = x1.pick(list(t.columns), ["starttime", "start", "charttime", "time"])
        tk = key if key in t.columns else x1.pick(list(t.columns), ["stay_id", "subject_id", "hadm_id"])
        if nm and st and tk:
            b = t[t[nm].astype(str).str.lower().str.contains("bolus")]
            if tk != key:
                b = b.merge(co[[key, tk]].drop_duplicates(), on=tk)
            b = b.merge(co[[key, "intime", "t0"]], on=key)
            b[st] = pd.to_datetime(b[st])
            ws = window_start(b)
            tf["fluid_bolus_before"] = co[key].isin(set(b.loc[(b[st] >= b["intime"]) & (b[st] < ws), key]))
            tf["fluid_bolus_in_window"] = co[key].isin(set(b.loc[(b[st] >= ws) & (b[st] < b["t0"] - pd.Timedelta(hours=WINDOW_END_H)), key]))
            rep.line(f"   fluid bolus from {tables[0].name}: rows {rep.n(len(b))} "
                     "(note: q01 extraction starts at t0-36h, so earlier boluses are not seen)")
    for k_, v_ in tf.items():
        f[k_] = np.asarray(v_)

    # ---- item id check
    rep.h("ITEM IDS USED (label from d_items - check that each is the intended item)")
    di = pd.read_csv(x1.mimic_file(cfg, "icu", "d_items"), usecols=["itemid", "label"])
    lab = di.set_index("itemid")["label"]
    for g, ids in {**TREAT_INPUT, **TREAT_PROC}.items():
        rep.line(f"   {g:<17} " + " | ".join(f"{i}: {lab.get(i, 'NOT FOUND')}" for i in ids))

    out = save_local(f, cfg["paths"]["data_local"] / "similarity_features")
    rep.line(f"\n   patient-level table saved locally: {out.relative_to(x1.ROOT)} ({len(f):,} patients, "
             f"{f.shape[1] - 3} features) - NEVER share this file")

    # ---- summary (TRAIN only)
    tr_ = f[f["split"].astype(str).str.startswith("train")]
    y = tr_["is_case"].to_numpy()
    rep.h("SUMMARY - TRAIN only: availability and how each feature splits the patients")
    rep.line("   largest group = share of patients in the most common value: close to 100% means the feature")
    rep.line("   hardly separates patients; 'available' = not missing.")
    rows = []
    cat_cols = ["sex", "race", "bmi_group", "admission_type", "admission_location", "service", "icu_type",
                "admission_reason", "ed_acuity"]
    bool_cols = ["surgery_before_icu"] + list(CHRONIC) + [c for c in f.columns if c.endswith("_before")]
    num_cols = ["age", "hours_hosp_to_icu", "icu_hours_at_window_start", "n_chronic", "bmi"]
    for c in num_cols:
        x = pd.to_numeric(tr_[c], errors="coerce")
        av = 100 * x.notna().mean()
        q = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})" if s.notna().any() else "n/a"
        rep.line(f"   {c:<28} available {av:5.1f}% | median (IQR): cases {q(x[y])} | controls {q(x[~y])}")
        rows.append({"feature": c, "kind": "number", "available_pct": round(av, 1),
                     "cases_median": round(float(x[y].median()), 2) if x[y].notna().any() else np.nan,
                     "controls_median": round(float(x[~y].median()), 2) if x[~y].notna().any() else np.nan})
    for c in cat_cols:
        x = tr_[c]
        av = 100 * x.notna().mean()
        vc = x.value_counts(normalize=True)
        top = 100 * vc.iloc[0] if len(vc) else np.nan
        dist = lambda m: " ".join(f"{k}:{100 * v:.0f}%" for k, v in x[m].value_counts(normalize=True).head(7).items()
                                  if (x[m] == k).sum() >= 10)
        rep.line(f"   {c:<28} available {av:5.1f}% | groups {len(vc)} | largest {top:5.1f}%")
        rep.line(f"      cases:    {dist(y)}")
        rep.line(f"      controls: {dist(~y)}")
        rows.append({"feature": c, "kind": "category", "available_pct": round(av, 1), "n_groups": len(vc),
                     "largest_group_pct": round(top, 1)})
    rep.line("")
    for c in bool_cols:
        x = tr_[c].astype(bool)
        pc, pk = x[y].sum(), x[~y].sum()
        rep.line(f"   {c:<28} yes: cases {rep.pct(pc, y.sum()):<20} controls {rep.pct(pk, (~y).sum())}")
        rows.append({"feature": c, "kind": "yes/no", "cases_yes_pct": round(100 * pc / y.sum(), 1),
                     "controls_yes_pct": round(100 * pk / (~y).sum(), 1)})
    pd.DataFrame(rows).to_csv(rep_dir / "x05_feature_summary.csv", index=False)
    rep.line(f"\nFiles: reports/{PART}/x05_feature_summary.csv (+ the local patient table, not to be shared)")
    rep.save()


if __name__ == "__main__":
    main()

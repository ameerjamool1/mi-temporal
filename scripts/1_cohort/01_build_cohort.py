"""
01 – BUILD THE COHORT from raw MIMIC-IV with all approved rules (04.12.2026).

Every rule below was explored in scripts c02–c06 (reports/c0*.txt) and approved.
Output:
  data_local/first_cohort/cohort.csv          one row per patient (cases + controls) – NEVER share
  reports/01_cohort.txt          flow diagram + description + comparison with the old cohort – OK to share

RULES
  1  Troponin T only (labevents itemid 51003); time = charttime (blood draw).
     Value = valuenum; if empty, read from comments: "<0.01" -> 0.01, ">25" -> 25; anything else dropped.
     Same patient + same draw time -> one test, the highest value.
  2  A test belongs to an ICU stay if intime <= charttime <= outtime (by patient and time).
     Real ICU units only (first_careunit; no intermediate / step-down / PACU / ward units). Any ICU stay.
  3  CASE = two consecutive tests in the same ICU stay, <= 24h apart:
       type 1: previous <= 0.01 -> current >= 0.03            (normal -> high)
       type 2: previous > 0.01  -> current >= +50% and +0.02  (high -> higher)
     t0 = draw time of the current (rise) test. First rise per patient only.
  4  CONTROL = ICU stay with >= 2 tests, all <= 0.01; first two ICU tests <= 24h apart;
     all troponin tests of the hospital admission (incl. ED) normal; patient is never a case;
     t0 = draw time of the 2nd ICU test. First eligible ICU stay per patient.
  5  EXCLUSIONS (cases and controls alike), in this order:
       a cardiac surgery in the admission (ICD procedure or cardiac-surgery service)
       b acute MI = principal diagnosis
       c coronary angiography / PCI on or before the day of t0
       d troponin already abnormal (type 1) or already rising (type 2) earlier in the admission
       e other cardiac or aortic principal diagnosis (HF, arrhythmia, arrest, valve, cardiomyopathy,
         cardiogenic shock, chest pain, ischaemic heart disease, aortic dissection / aneurysm)
       f cardiac chief complaint in the discharge summary (MIMIC-IV-Note)
       g cardiac chief complaint at ED triage (MIMIC-IV-ED), incl. chest pain
       h chronic dialysis / end-stage kidney disease
  6  >= 6h in the ICU before t0.

Run from the project folder:
    python scripts/1_cohort/01_build_cohort.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config  # noqa: E402
from src.io_mimic import load_local, mimic_file, read_filtered, save_local  # noqa: E402
from src.report import Report  # noqa: E402

TNT_ITEMID = 51003
URL = 0.01
EPS = 1e-9
REAL_ICU = [
    "Medical Intensive Care Unit (MICU)", "Medical/Surgical Intensive Care Unit (MICU/SICU)",
    "Cardiac Vascular Intensive Care Unit (CVICU)", "Surgical Intensive Care Unit (SICU)",
    "Coronary Care Unit (CCU)", "Trauma SICU (TSICU)",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)", "Intensive Care Unit (ICU)",
]
# ICD prefixes (no dots), by icd_version
CARDIAC_SURGERY_PROC = {
    9: ["350", "351", "352", "353", "354", "355", "356", "357", "358", "359", "361",
        "3731", "3732", "3733", "3734", "3735", "375", "3762", "3763", "3765", "3766"],
    10: ["021", "02R", "02Q", "02U", "02B", "02T", "02V", "02Y"],
}
ANGIO_PCI_PROC = {
    9: ["0066", "3601", "3602", "3603", "3605", "3606", "3607", "3609", "3721", "3722", "3723",
        "8853", "8854", "8855", "8856", "8857"],
    10: ["027", "02C0", "02C1", "02C2", "02C3", "B20", "B21", "4A023N"],
}
AMI_DX = {9: ["410"], 10: ["I21", "I22"]}
OTHER_CARDIAC_AORTIC_DX = {
    9: ["411", "412", "413", "414", "428", "40201", "40211", "40291", "40401", "40403", "40411", "40413",
        "40491", "40493", "426", "427", "394", "395", "396", "397", "424", "420", "421", "422", "423",
        "425", "429", "78551", "7865", "441"],
    10: ["I20", "I23", "I24", "I25", "I50", "I110", "I130", "I132", "I44", "I45", "I46", "I47", "I48",
         "I49", "I05", "I06", "I07", "I08", "I34", "I35", "I36", "I37", "I38", "I39", "I30", "I31", "I32",
         "I33", "I40", "I41", "I42", "I43", "I51", "I52", "R570", "R07", "I71"],
}
DIALYSIS_DX = {9: ["5856", "V4511", "V560", "V561", "V568"],
               10: ["N186", "Z992", "Z4901", "Z4902", "Z4931", "Z4932"]}
CARDIAC_WORDS = (r"chest\s*(?:pain|pressure|tightness|discomfort)|\bcp\b|angina|\bstemi\b|\bnstemi\b|\bmi\b|"
                 r"myocardial infarction|\bacs\b|acute coronary|heart failure|\bchf\b|\bhf\b|atrial fib|"
                 r"\bafib\b|\ba\.?\s*fib|\bvt\b|\bvf\b|v[- ]?tach|v[- ]?fib|brady|tachycardia|palpitation|"
                 r"heart block|arrhythm|cardiac arrest|cardiopulmonary arrest|\bpea\b|asystole|\brosc\b|"
                 r"cardiac cath|\bcath\b|cath lab|\bcabg\b|\bavr\b|\bmvr\b|\btavr\b|valve")


def has_code(df, codes):
    m = pd.Series(False, index=df.index)
    for ver, pre in codes.items():
        m |= (df["icd_version"] == ver) & df["icd_code"].str.startswith(tuple(pre))
    return m


def find_table(folder: Path, name: str):
    for ext in (".csv.gz", ".csv"):
        if (folder / f"{name}{ext}").exists():
            return folder / f"{name}{ext}"
    return None


def is_rise(prev, cur, prev_cens=None):
    t1 = (prev <= URL) & (cur >= 0.03 - EPS)
    t2 = (prev > URL) & (cur >= 1.5 * prev - EPS) & (cur - prev >= 0.02 - EPS)
    if prev_cens is not None:
        t2 &= prev_cens != ">"
    return t1, t2


# =============================================================================
# RULE 1 – troponin tests
# =============================================================================
def rule1_troponin(cfg, rep):
    cache = cfg["paths"]["data_local"] / "01_troponin_raw"
    raw = load_local(cache)
    if raw is None or "comments" not in raw.columns:
        print("Reading labevents (roughly 10–30 min)...", flush=True)
        raw, total = read_filtered(
            mimic_file(cfg, "hosp", "labevents"),
            usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "comments"],
            filter_col="itemid", keep=[TNT_ITEMID], dtype={"comments": "string"},
            parse_dates=("charttime",), chunksize=cfg["io"]["chunksize"], label="labevents")
        save_local(raw, cache)
    df = raw[raw["itemid"] == TNT_ITEMID].copy()
    n0 = len(df)
    df["censored"] = ""
    no_num = df["valuenum"].isna()
    t = df.loc[no_num, "comments"].fillna("").astype(object).astype(str).str.upper().str.strip()
    m = t.str.extract(r"^(<|>|LESS THAN|GREATER THAN)\s*([0-9]*\.?[0-9]+)")
    df.loc[no_num, "valuenum"] = pd.to_numeric(m[1], errors="coerce").astype("float64")
    df.loc[no_num, "censored"] = m[0].replace({"LESS THAN": "<", "GREATER THAN": ">"}).fillna("").astype(str)
    bad = df["valuenum"].isna()
    df = df[~bad]
    n1 = len(df)
    df = (df.sort_values("valuenum", ascending=False)
            .drop_duplicates(["subject_id", "charttime"]).sort_values(["subject_id", "charttime"]))
    df = df.rename(columns={"valuenum": "tnt"})
    df["normal"] = df["tnt"] <= URL
    rep.h("RULE 1 – Troponin T tests")
    rep.line(f"Troponin T rows (51003):                          {rep.n(n0)}")
    rep.line(f"  - no usable value ('___')                       {rep.n(bad.sum())}")
    rep.line(f"  - duplicates (same patient + time; kept highest) {rep.n(n1 - len(df))}")
    rep.line(f"Clean tests:                                      {rep.n(len(df))} | patients {rep.n(df['subject_id'].nunique())}")
    return df[["subject_id", "charttime", "tnt", "censored", "normal"]].reset_index(drop=True)


# =============================================================================
# RULE 2 – tests inside real ICU stays
# =============================================================================
def rule2_icu(cfg, rep, trop):
    icu = pd.read_csv(mimic_file(cfg, "icu", "icustays"), parse_dates=["intime", "outtime"])
    m = trop.merge(icu[["subject_id", "hadm_id", "stay_id", "intime", "outtime", "first_careunit"]],
                   on="subject_id")
    t = m[(m["charttime"] >= m["intime"]) & (m["charttime"] <= m["outtime"])]
    rep.h("RULE 2 – Tests inside an ICU stay (by time); real ICU units only")
    rep.line(f"Tests inside any ICU stay:                        {rep.n(len(t))} | stays {rep.n(t['stay_id'].nunique())}")
    t = t[t["first_careunit"].isin(REAL_ICU)]
    rep.line(f"Tests inside a real ICU unit:                     {rep.n(len(t))} | stays {rep.n(t['stay_id'].nunique())} "
             f"| patients {rep.n(t['subject_id'].nunique())}")
    return t.sort_values(["stay_id", "charttime"]).reset_index(drop=True)


# =============================================================================
# RULES 3 + 4 – cases and controls
# =============================================================================
def rule3_cases(rep, t):
    g = t.groupby("stay_id")
    t = t.assign(prev=g["tnt"].shift(), prev_cens=g["censored"].shift(), prev_time=g["charttime"].shift())
    gap = (t["charttime"] - t["prev_time"]).dt.total_seconds() / 3600
    t1, t2 = is_rise(t["prev"], t["tnt"], t["prev_cens"])
    ev = t[(gap <= 24) & (t1 | t2)].copy()
    ev["type"] = "type 1"
    ev.loc[t2.reindex(ev.index), "type"] = "type 2"
    cases = ev.sort_values("charttime").drop_duplicates("subject_id")
    cases = cases.rename(columns={"charttime": "t0", "prev_time": "baseline_time",
                                  "prev": "baseline_tnt", "tnt": "t0_tnt"})
    cases["group"] = "case"
    rep.h("RULE 3 – Cases (first rise per patient)")
    rep.line(f"Patients with a rise:                             {rep.n(len(cases))} "
             f"(type 1 {rep.n((cases['type'] == 'type 1').sum())}, type 2 {rep.n((cases['type'] == 'type 2').sum())})")
    return cases, set(ev["subject_id"])


def rule4_controls(rep, t, trop, adm, case_pts):
    rep.h("RULE 4 – Controls")
    per = t.groupby("stay_id").agg(n=("tnt", "size"), all_normal=("normal", "all"))
    ok = per[(per["n"] >= 2) & per["all_normal"]].index
    rep.line(f"ICU stays with >= 2 tests, all normal:            {rep.n(len(ok))}")
    f2 = t[t["stay_id"].isin(ok)].groupby("stay_id").head(2)
    c = f2.groupby("stay_id").agg(baseline_time=("charttime", "first"), t0=("charttime", "last"),
                                  baseline_tnt=("tnt", "first"), t0_tnt=("tnt", "last"),
                                  subject_id=("subject_id", "first"), hadm_id=("hadm_id", "first"),
                                  intime=("intime", "first"), first_careunit=("first_careunit", "first"))
    c = c[(c["t0"] - c["baseline_time"]).dt.total_seconds() <= 24 * 3600].reset_index()
    rep.line(f"  + first two ICU tests <= 24h apart:             {rep.n(len(c))}")
    c = c.merge(adm[["hadm_id", "adm_start", "dischtime"]], on="hadm_id", how="left")
    x = trop.merge(c[["subject_id", "hadm_id", "adm_start", "dischtime"]], on="subject_id")
    x = x[(x["charttime"] >= x["adm_start"]) & (x["charttime"] <= x["dischtime"])]
    c = c[~c["hadm_id"].isin(set(x.loc[x["tnt"] > URL, "hadm_id"]))]
    rep.line(f"  + all troponin of the admission normal:         {rep.n(len(c))}")
    c = c[~c["subject_id"].isin(case_pts)]
    rep.line(f"  + patient never a case:                         {rep.n(len(c))}")
    c = c.sort_values("t0").drop_duplicates("subject_id")
    rep.line(f"First eligible stay per patient:                  {rep.n(len(c))}")
    c["group"], c["type"] = "control", "control"
    return c.drop(columns=["adm_start", "dischtime"])


# =============================================================================
# RULES 5 + 6 – exclusions
# =============================================================================
def exclusion_flags(cfg, co, trop):
    hadms = set(co["hadm_id"])
    f = {}
    proc = pd.read_csv(mimic_file(cfg, "hosp", "procedures_icd"),
                       usecols=["hadm_id", "chartdate", "icd_code", "icd_version"],
                       dtype={"icd_code": str}, parse_dates=["chartdate"])
    proc = proc[proc["hadm_id"].isin(hadms)]
    serv = pd.read_csv(mimic_file(cfg, "hosp", "services"), usecols=["hadm_id", "curr_service"])
    surg = set(proc.loc[has_code(proc, CARDIAC_SURGERY_PROC), "hadm_id"]) | \
        set(serv.loc[serv["curr_service"] == "CSURG", "hadm_id"])
    f["a cardiac surgery in the admission"] = co["hadm_id"].isin(surg)

    dx = pd.read_csv(mimic_file(cfg, "hosp", "diagnoses_icd"),
                     usecols=["hadm_id", "seq_num", "icd_code", "icd_version"], dtype={"icd_code": str})
    dx = dx[dx["hadm_id"].isin(hadms)]
    pdx = dx[dx["seq_num"] == 1]
    f["b acute MI = principal diagnosis"] = co["hadm_id"].isin(set(pdx.loc[has_code(pdx, AMI_DX), "hadm_id"]))

    ap = proc[has_code(proc, ANGIO_PCI_PROC)][["hadm_id", "chartdate"]].merge(co[["hadm_id", "t0"]], on="hadm_id")
    f["c angiography / PCI on or before t0"] = co["hadm_id"].isin(
        set(ap.loc[ap["chartdate"] <= ap["t0"].dt.normalize(), "hadm_id"]))

    x = trop.merge(co[["subject_id", "hadm_id", "t0", "adm_start", "type"]], on="subject_id")
    x = x[(x["charttime"] >= x["adm_start"]) & (x["charttime"] < x["t0"])].sort_values(["hadm_id", "charttime"])
    t1_bad = set(x.loc[(x["type"] == "type 1") & (x["tnt"] > URL), "hadm_id"])
    x2 = x[x["type"] == "type 2"].copy()
    x2["p"] = x2.groupby("hadm_id")["tnt"].shift()
    r1, r2 = is_rise(x2["p"], x2["tnt"])
    t2_bad = set(x2.loc[r1 | r2, "hadm_id"])
    f["d troponin abnormal / rising earlier in admission"] = (
        ((co["type"] == "type 1") & co["hadm_id"].isin(t1_bad)) |
        ((co["type"] == "type 2") & co["hadm_id"].isin(t2_bad)))

    f["e other cardiac / aortic principal diagnosis"] = co["hadm_id"].isin(
        set(pdx.loc[has_code(pdx, OTHER_CARDIAC_AORTIC_DX), "hadm_id"]))

    notes_found = ed_found = False
    note_path = find_table(cfg["paths"]["note"] / "note", "discharge")
    cc = pd.Series(dtype=object)
    if note_path is not None:
        notes_found = True
        print("Reading discharge notes (a few minutes)...", flush=True)
        parts = [ch[ch["hadm_id"].isin(hadms)] for ch in
                 pd.read_csv(note_path, usecols=["hadm_id", "charttime", "text"], chunksize=20000)]
        notes = pd.concat(parts).sort_values("charttime").drop_duplicates("hadm_id")
        rx = re.compile(r"chief complaint:\s*(.*?)\s*(?:major surgical|history of present|$)",
                        re.IGNORECASE | re.DOTALL)
        cc = notes.set_index("hadm_id")["text"].map(
            lambda s: rx.search(s).group(1)[:150] if isinstance(s, str) and rx.search(s) else "")
    f["f cardiac chief complaint (discharge summary)"] = co["hadm_id"].map(cc).fillna("") \
        .str.lower().str.contains(CARDIAC_WORDS, regex=True)

    tri_p, eds_p = find_table(cfg["paths"]["ed"] / "ed", "triage"), find_table(cfg["paths"]["ed"] / "ed", "edstays")
    ed_cc = pd.Series(dtype=object)
    if tri_p is not None and eds_p is not None:
        ed_found = True
        eds = pd.read_csv(eds_p, usecols=["stay_id", "hadm_id"])
        tri = pd.read_csv(tri_p, usecols=["stay_id", "chiefcomplaint"]).merge(eds, on="stay_id")
        ed_cc = tri[tri["hadm_id"].isin(hadms)].groupby("hadm_id")["chiefcomplaint"] \
            .apply(lambda s: " | ".join(s.dropna().astype(str)))
    f["g cardiac complaint at ED triage"] = co["hadm_id"].map(ed_cc).fillna("") \
        .str.lower().str.contains(CARDIAC_WORDS, regex=True)

    f["h chronic dialysis / ESRD"] = co["hadm_id"].isin(set(dx.loc[has_code(dx, DIALYSIS_DX), "hadm_id"]))
    f["RULE 6: < 6h in the ICU before t0"] = (co["t0"] - co["intime"]).dt.total_seconds() < 6 * 3600
    return f, notes_found, ed_found


# =============================================================================
def compare_with_old(cfg, rep, co, final):
    rep.h("COMPARISON WITH THE OLD COHORT (cohort_final.py: 871 cases / 2,103 controls)")
    folder = cfg["paths"].get("old_cohort")
    files = {}
    if folder is not None and Path(folder).exists():
        for p in Path(folder).glob("*.csv"):
            name = p.name.lower()
            if "final_cases" in name:
                files["case"] = p
            elif "final_controls" in name:
                files["control"] = p
    if len(files) < 2:
        rep.line(f"Old cohort files (*final_cases*.csv / *final_controls*.csv) not found in {folder} – skipped.")
        rep.line("Set 'old_cohort' in config.yaml to the folder of LOCAL_final_cases.csv / LOCAL_final_controls.csv.")
        return
    st = co.set_index("subject_id")
    stage = st["stage"].where(st["stage"] != "in the final cohort", "in the new cohort as a " + st["group"])
    try:
        olds = {g: set(pd.read_csv(p, usecols=["subject_id"])["subject_id"]) for g, p in files.items()}
    except ValueError:
        rep.line("Old cohort files have no 'subject_id' column – comparison skipped.")
        return
    for grp, p in files.items():
        old = olds[grp]
        new = set(final.loc[final["group"] == grp, "subject_id"])
        rep.line(f"{grp}s: old {rep.n(len(old))} | new {rep.n(len(new))} | in both {rep.n(len(old & new))} "
                 f"| only old {rep.n(len(old - new))} | only new {rep.n(len(new - old))}")
        only_old = pd.Series(list(old - new))
        where = only_old.map(lambda s: stage.get(s, "not a candidate in the new rules (rules 1–4)"))
        rep.line(f"   why the 'only old' {grp}s are not in the new cohort:")
        rep.counts(where.value_counts(), total=len(only_old), top=20, label_width=55)
        only_new = pd.Series(list(new - old))
        if len(only_new):
            other = olds["control" if grp == "case" else "case"]
            rep.line(f"   'only new' {grp}s that were in the OTHER old group: {rep.n(only_new.isin(other).sum())}")


def main():
    cfg = load_config()
    loc = cfg["paths"]["data_local"]
    rep = Report(cfg["paths"]["reports"] / "1_cohort" / "01_cohort.txt",
                 "01 – COHORT (all approved rules, 04.12.2026) – aggregate report", cfg["report"]["min_cell"])

    trop = rule1_troponin(cfg, rep)
    t = rule2_icu(cfg, rep, trop)
    adm = pd.read_csv(mimic_file(cfg, "hosp", "admissions"),
                      usecols=["subject_id", "hadm_id", "admittime", "dischtime", "edregtime",
                               "hospital_expire_flag"],
                      parse_dates=["admittime", "dischtime", "edregtime"])
    adm["adm_start"] = adm[["admittime", "edregtime"]].min(axis=1)
    cases, case_pts = rule3_cases(rep, t)
    controls = rule4_controls(rep, t, trop, adm, case_pts)
    cols = ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "baseline_time", "baseline_tnt",
            "t0", "t0_tnt", "group", "type"]
    co = pd.concat([cases[cols], controls[cols]], ignore_index=True)
    co = co.merge(adm[["hadm_id", "admittime", "adm_start", "hospital_expire_flag"]], on="hadm_id", how="left")
    pts = pd.read_csv(mimic_file(cfg, "hosp", "patients"),
                      usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    co = co.merge(pts, on="subject_id", how="left")
    co["age"] = co["anchor_age"] + co["admittime"].dt.year - co["anchor_year"]

    flags, notes_found, ed_found = exclusion_flags(cfg, co, trop)
    groups = {"type 1": co["type"] == "type 1", "type 2": co["type"] == "type 2",
              "control": co["group"] == "control"}

    def row(label, mask):
        cells = " | ".join(f"{g}: {rep.n((mask & gm).sum()):>6}" for g, gm in groups.items())
        rep.line(f"{label[:50]:<50} {cells}")

    rep.h("RULES 5 + 6 – FLOW DIAGRAM (cases type 1 | cases type 2 | controls)")
    if not notes_found:
        rep.line("WARNING: discharge notes not found – exclusion f not applied (check 'note' in config.yaml)")
    if not ed_found:
        rep.line("WARNING: ED triage not found – exclusion g not applied (check 'ed' in config.yaml)")
    left = pd.Series(True, index=co.index)
    co["stage"] = "in the final cohort"
    row("start (rules 1–4)", left)
    for label, m in flags.items():
        out = left & m
        co.loc[out, "stage"] = f"excluded: {label}"
        row(f"  - {label}", out)
        left &= ~m
    row("FINAL COHORT", left)
    final = co[left].copy()

    rep.h("FINAL COHORT – description")
    for gname, gm in (("cases (all)", final["group"] == "case"), ("  type 1", final["type"] == "type 1"),
                      ("  type 2", final["type"] == "type 2"), ("controls", final["group"] == "control")):
        s = final[gm]
        if not len(s):
            continue
        h_icu = (s["t0"] - s["intime"]).dt.total_seconds() / 3600
        h_base = (s["t0"] - s["baseline_time"]).dt.total_seconds() / 3600
        rep.line(f"{gname:<12} n={rep.n(len(s))} | age median {s['age'].median():.0f} "
                 f"(IQR {s['age'].quantile(.25):.0f}–{s['age'].quantile(.75):.0f}) | "
                 f"male {rep.pct((s['gender'] == 'M').sum(), len(s))} | "
                 f"in-hospital death {rep.pct(s['hospital_expire_flag'].sum(), len(s))}")
        rep.line(f"{'':<12} hours ICU admission -> t0: median {h_icu.median():.1f} (IQR {h_icu.quantile(.25):.1f}–"
                 f"{h_icu.quantile(.75):.1f}) | hours baseline test -> t0: median {h_base.median():.1f} "
                 f"(IQR {h_base.quantile(.25):.1f}–{h_base.quantile(.75):.1f})")
    rep.line("")
    rep.line("First care unit:")
    for gname in ("case", "control"):
        s = final[final["group"] == gname]
        rep.line(f"   {gname}s:")
        rep.counts(s["first_careunit"].value_counts(), total=len(s))

    compare_with_old(cfg, rep, co, final)

    out = final.drop(columns=["anchor_age", "anchor_year", "stage"])
    (loc / "first_cohort").mkdir(exist_ok=True)
    out.to_csv(loc / "first_cohort" / "cohort.csv", index=False)
    rep.line("")
    rep.line(f"Saved data_local/first_cohort/cohort.csv ({len(out):,} rows) – NEVER share this file.")
    rep.save()


if __name__ == "__main__":
    main()

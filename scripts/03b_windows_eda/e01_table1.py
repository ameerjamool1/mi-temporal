"""
e01 – TABLE 1: who are the cases and the controls (chat 03b, step 4b). Descriptive, whole cohort.

Input : data_local/cohort.csv, clean_window, clean_treatments (from q01); MIMIC hosp/diagnoses_icd
Output: reports/03b_windows_eda/e01_table1.txt   readable table – OK to share
        reports/03b_windows_eda/e01_table1.csv   same table for slides – OK to share (counts < 10 hidden)
Run from the project folder (~1 min):  python scripts/03b_windows_eda/e01_table1.py

ADMISSION REASON = category of the PRINCIPAL diagnosis (seq_num 1) of the hospital admission,
checked in this order (first match wins); ICD-9 and ICD-10:
  Sepsis / infection   ICD-10 A, B, J09–J18, N39.0, L03, K65, R65.2 · ICD-9 001–139, 480–488, 590, 599.0, 682, 995.91–92, 038
  Respiratory          ICD-10 J (other) · ICD-9 460–519 (other)
  Trauma / injury      ICD-10 S, T00–T35, T66–T88 · ICD-9 800–959
  Poisoning / overdose ICD-10 T36–T65 · ICD-9 960–989
  Neurological / stroke ICD-10 G, I60–I69 · ICD-9 320–359, 430–438
  Gastrointestinal (incl. GI bleeding) ICD-10 K · ICD-9 520–579
  Cancer               ICD-10 C, D00–D49 · ICD-9 140–239
  Renal / metabolic    ICD-10 N, E · ICD-9 240–279, 580–629
  Other                everything else
SEPSIS (any diagnosis of the admission): ICD-10 A40, A41, R65.20, R65.21 · ICD-9 038, 995.91, 995.92, 785.52
SEVERITY MARKERS in the primary window [t0-6h, t0): vasopressor running, fluid bolus, transfusion,
arterial line, lactate measured; Hb value available within 24h before t0.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file, load_local  # noqa: E402
from src.report import Report  # noqa: E402

PART = "03b_windows_eda"
NAME = "e01_table1"
H = pd.Timedelta(hours=1)
CATS = ["Sepsis / infection", "Respiratory", "Trauma / injury", "Poisoning / overdose", "Neurological / stroke",
        "Gastrointestinal (incl. GI bleeding)", "Cancer", "Renal / metabolic", "Other"]


def category(code, version):
    c = str(code).strip().upper()
    if version == 10:
        L, num = c[:1], c[1:3]
        n = int(num) if num.isdigit() else -1
        if (L in "AB") or (L == "J" and 9 <= n <= 18) or c.startswith(("N390", "L03", "K65", "R652")):
            return CATS[0]
        if L == "J":
            return CATS[1]
        if L == "S" or (L == "T" and (n <= 35 or n >= 66)):
            return CATS[2]
        if L == "T":
            return CATS[3]
        if L == "G" or (L == "I" and 60 <= n <= 69):
            return CATS[4]
        if L == "K":
            return CATS[5]
        if L == "C" or (L == "D" and 0 <= n <= 49):
            return CATS[6]
        if L in "NE":
            return CATS[7]
        return CATS[8]
    # ICD-9
    if not c[:3].isdigit():  # V and E codes
        return CATS[8]
    n = int(c[:3])
    if (1 <= n <= 139) or (480 <= n <= 488) or n in (590, 682, 38) or c.startswith(("5990", "99591", "99592")):
        return CATS[0]
    if 460 <= n <= 519:
        return CATS[1]
    if 800 <= n <= 959:
        return CATS[2]
    if 960 <= n <= 989:
        return CATS[3]
    if (320 <= n <= 359) or (430 <= n <= 438):
        return CATS[4]
    if 520 <= n <= 579:
        return CATS[5]
    if 140 <= n <= 239:
        return CATS[6]
    if (240 <= n <= 279) or (580 <= n <= 629):
        return CATS[7]
    return CATS[8]


def is_sepsis(code, version):
    c = str(code).strip().upper()
    if version == 10:
        return c.startswith(("A40", "A41", "R6520", "R6521"))
    return c.startswith(("038", "99591", "99592", "78552"))


def main():
    cfg = load_config()
    loc = cfg["paths"]["data_local"]
    out = cfg["paths"]["reports"] / PART
    out.mkdir(parents=True, exist_ok=True)
    mc = cfg["report"]["min_cell"]
    rep = Report(out / f"{NAME}.txt", "e01 – TABLE 1: cohort description (whole cohort, aggregate)", mc)

    co = pd.read_csv(loc / "cohort.csv", parse_dates=["intime", "baseline_time", "t0"])
    m, tr = load_local(loc / "clean_window"), load_local(loc / "clean_treatments")
    if m is None or tr is None:
        sys.exit("clean_window / clean_treatments not found – run q01_clean.py first.")

    # diagnoses -----------------------------------------------------------------
    dx = pd.read_csv(mimic_file(cfg, "hosp", "diagnoses_icd"),
                     usecols=["hadm_id", "seq_num", "icd_code", "icd_version"])
    dx = dx[dx["hadm_id"].isin(set(co["hadm_id"]))]
    prin = dx[dx["seq_num"] == 1].drop_duplicates("hadm_id")
    prin = prin.assign(reason=[category(c, v) for c, v in zip(prin["icd_code"], prin["icd_version"])])
    sep = dx[[is_sepsis(c, v) for c, v in zip(dx["icd_code"], dx["icd_version"])]]["hadm_id"].unique()
    co = co.merge(prin[["hadm_id", "reason"]], on="hadm_id", how="left")
    co["reason"] = co["reason"].fillna("Other")
    co["sepsis"] = co["hadm_id"].isin(sep)

    # severity markers in the primary window --------------------------------------
    w = m[(m["hours_before_t0"] > 0) & (m["hours_before_t0"] <= 6)]
    art = set(w.loc[w["arterial"], "subject_id"])
    lac = set(w.loc[w["variable"] == "Lactate", "subject_id"])
    hb24 = set(m.loc[(m["variable"] == "Hb") & (m["hours_before_t0"] > 0) & (m["hours_before_t0"] <= 24), "subject_id"])
    t = tr.merge(co[["subject_id", "t0"]], on="subject_id")
    in_w = (t["start"] < t["t0"]) & (t["end"] >= t["t0"] - 6 * H)
    ev_w = (t["start"] < t["t0"]) & (t["start"] >= t["t0"] - 6 * H)
    vaso = set(t.loc[(t["concept"] == "VASOPRESSOR") & in_w, "subject_id"])
    bolus = set(t.loc[(t["concept"] == "FLUID_BOLUS") & ev_w, "subject_id"])
    trans = set(t.loc[(t["concept"] == "TRANSFUSION") & ev_w, "subject_id"])

    co["male"] = co["gender"] == "M"
    co["icu_h"] = (co["t0"] - co["intime"]) / H
    co["b_h"] = (co["t0"] - co["baseline_time"]) / H
    for name, s in [("vaso", vaso), ("bolus", bolus), ("trans", trans), ("art", art), ("lac", lac), ("hb24", hb24)]:
        co[name] = co["subject_id"].isin(s)

    G = {"Type 1": co["type"] == "type 1", "Type 2": co["type"] == "type 2",
         "All cases": co["group"] == "case", "Controls": co["group"] == "control"}
    rows = []  # (section, label, cells)

    def npct(mask):
        return [rep.pct((mask & g).sum(), g.sum()) for g in G.values()]

    def med(col, d=1):
        return [f"{co.loc[g, col].median():.{d}f} ({co.loc[g, col].quantile(.25):.{d}f}–{co.loc[g, col].quantile(.75):.{d}f})"
                for g in G.values()]

    rows.append(("", "N", [rep.n(g.sum()) for g in G.values()]))
    rows.append(("Demographics", "Age, years – median (IQR)", med("age", 0)))
    rows.append(("Demographics", "Male – n (%)", npct(co["male"])))
    for u in co["first_careunit"].value_counts().index:
        rows.append(("First ICU unit – n (%)", u.replace(" Intensive Care Unit", " ICU"), npct(co["first_careunit"] == u)))
    for c in CATS:
        rows.append(("Admission reason (principal diagnosis) – n (%)", c, npct(co["reason"] == c)))
    rows.append(("Sepsis", "Sepsis code in any diagnosis – n (%)", npct(co["sepsis"])))
    rows.append(("Timing", "Hours ICU admission -> t0 – median (IQR)", med("icu_h")))
    rows.append(("Timing", "Hours baseline test -> t0 – median (IQR)", med("b_h")))
    rows.append(("Troponin T, ng/mL", "Baseline test – median (IQR)", med("baseline_tnt", 2)))
    rows.append(("Troponin T, ng/mL", "t0 test – median (IQR)", med("t0_tnt", 2)))
    sev = [("vaso", "Vasopressor running"), ("bolus", "Fluid bolus"), ("trans", "Red-cell transfusion"),
           ("art", "Arterial line"), ("lac", "Lactate measured")]
    for col, lab in sev:
        rows.append(("Severity markers in [t0-6h, t0) – n (%)", lab, npct(co[col])))
    rows.append(("Severity markers in [t0-6h, t0) – n (%)", "Hb value within 24h before t0", npct(co["hb24"])))
    rows.append(("Outcome", "In-hospital death – n (%)", npct(co["hospital_expire_flag"] == 1)))

    # text table --------------------------------------------------------------------
    rep.h("TABLE 1")
    width = 46
    rep.line(f"{'':<{width}}" + "".join(f"{g:>22}" for g in G))
    section = None
    for sec, lab, cells in rows:
        if sec != section and sec:
            rep.line("")
            rep.line(sec)
            section = sec
        pre = "   " if sec else ""
        rep.line(f"{pre + lab[:width - len(pre)]:<{width}}" + "".join(f"{c:>22}" for c in cells))
    rep.line("")
    rep.line("Notes: units with < 10 patients in every group are listed but shown as <10. Sepsis from ICD codes")
    rep.line("under-counts true sepsis (coding sensitivity). Severity markers are descriptive, not tested here.")
    rep.save()

    pd.DataFrame([[sec, lab] + cells for sec, lab, cells in rows],
                 columns=["section", "characteristic"] + list(G)).to_csv(out / f"{NAME}.csv", index=False)
    print(f"Table saved to {out / (NAME + '.csv')}")


if __name__ == "__main__":
    main()

"""
k01 – HOW MANY patients have a high but STABLE troponin? Counting only: no vital sign, no pattern, no model is looked at,
and neither the cohort nor the split is changed.

Why: 76% of the cases (type 2) start from a high troponin and rise further, but every control has a normal one. A story
that is more frequent in the cases may then belong to "the troponin was already high" and not to "it rises". A fair
comparison for type 2 needs controls who also start high and stay as they are.

STABLE CONTROL = as rule 4 of 01_build_cohort.py, but high instead of normal:
  the first two troponin tests of an ICU stay, at most 24 h apart, t0 = the second one; both above 0.01;
  they differ by at most 20% or at most 0.01 (one step of this test);
  no rise (rule 3) anywhere in the hospital admission, and the patient is never a case; first eligible stay per patient.
  Then the same exclusions a-h and at least 6 h in the ICU, by the same code as the cohort.
Two other definitions are counted next to it: strict (at most 20%) and wide (any pair that is neither a rise nor a fall
of a third or more).  A strongly falling troponin is left out: it is the end of an earlier injury.

ENOUGH? Fixed before the count (24.12.2026), against the type 2 cases of the cohort:
  at least 1 control for every case = ENOUGH;  at least 1 for every 2 = USABLE, weaker;  fewer = NOT ENOUGH.

Inputs : MIMIC-IV hosp / icu, ED, Note (as 01_build_cohort.py); data_local/{01_troponin_raw, first_cohort/cohort.csv}
Output : reports/1_cohort/k01_count_stable.txt   aggregate, OK to share.   No patient file is written.
Press Run (a few minutes: it reads the discharge notes).   --selftest  only the self-test
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file  # noqa: E402
from src.report import Report  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_cohort", ROOT / "scripts" / "1_cohort" / "01_build_cohort.py")
co1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(co1)

EPS = co1.EPS
DEFINITIONS = {"main": "at most 20% or 0.01", "strict": "at most 20%", "wide": "no rise and no fall of a third"}
CKD_DX = {9: ["585"], 10: ["N18"]}
LEVELS, LEVEL_NAMES = [0, .045, .095, .295, 1e9], ["0.02-0.04", "0.05-0.09", "0.10-0.29", "0.30 and more"]


class Silent:
    """The rules of the cohort print their own report; here it is not wanted."""
    def h(self, *_):
        pass

    line = counts = h

    def n(self, x):
        return x

    def pct(self, *_):
        return ""


def is_stable(prev, cur, definition):
    d = (cur - prev).abs()
    share = d <= .2 * prev + EPS
    if definition == "strict":
        return share
    if definition == "main":
        return share | (d <= .01 + EPS)
    t1, t2 = co1.is_rise(prev, cur)
    return ~(t1 | t2) & (cur > prev * 2 / 3 + EPS)


def candidates(t, trop, adm, case_pts, step=lambda *_: None):
    """t: tests inside real ICU stays. -> one row per ICU stay whose first two tests are both high, no rise in the admission"""
    f = t.sort_values(["stay_id", "charttime"]).groupby("stay_id").head(2)
    g = f.groupby("stay_id")
    c = g.agg(n=("tnt", "size"), baseline_time=("charttime", "first"), t0=("charttime", "last"), baseline_tnt=("tnt", "first"), t0_tnt=("tnt", "last"),
              cens=("censored", lambda s: (s == ">").any()), subject_id=("subject_id", "first"), hadm_id=("hadm_id", "first"), intime=("intime", "first"),
              first_careunit=("first_careunit", "first")).reset_index()
    c = c[(c["n"] == 2) & (c["baseline_tnt"] > co1.URL + EPS) & (c["t0_tnt"] > co1.URL + EPS) & ~c["cens"]]
    step("ICU stays whose first two tests are both high", c)
    c = c[(c["t0"] - c["baseline_time"]).dt.total_seconds() <= 24 * 3600]
    step("  + at most 24 h apart", c)
    c = c[~c["subject_id"].isin(case_pts)]
    step("  + patient never a case", c)
    c = c.merge(adm, on=["hadm_id"], how="left")
    x = trop.merge(c[["subject_id", "hadm_id", "adm_start", "dischtime"]].drop_duplicates("hadm_id"), on="subject_id")
    x = x[(x["charttime"] >= x["adm_start"]) & (x["charttime"] <= x["dischtime"])].sort_values(["hadm_id", "charttime"])
    r1, r2 = co1.is_rise(x.groupby("hadm_id")["tnt"].shift(), x["tnt"])
    c = c[~c["hadm_id"].isin(set(x.loc[r1 | r2, "hadm_id"]))].reset_index(drop=True)
    step("  + no rise anywhere in the admission", c)
    return c


def first_stay(c, definition):
    return c[is_stable(c["baseline_tnt"], c["t0_tnt"], definition)].sort_values("t0").drop_duplicates("subject_id")


def answer(n, cases):
    return "ENOUGH" if n >= cases else "USABLE, weaker" if n >= cases / 2 else "NOT ENOUGH"


# ---------------------------------------------------------------- self-test
def selftest():
    a, z = pd.Series([.10, .10, .02, .02, .10, .30, .30]), pd.Series([.12, .13, .03, .04, .07, .22, .19])
    assert is_stable(a, z, "strict").tolist() == [True, False, False, False, False, False, False]
    assert is_stable(a, z, "main").tolist() == [True, False, True, False, False, False, False]
    assert is_stable(a, z, "wide").tolist() == [True, True, True, False, True, True, False]
    T = lambda h: pd.Timestamp("2150-01-01") + pd.Timedelta(hours=h)  # noqa: E731
    #        patient: (hour, troponin) in the ICU
    tests = {1: [(1, .05), (9, .05)],                    # stable
             2: [(1, .05), (9, .05), (20, .20)],         # rises later in the admission (and is a case)
             3: [(1, .01), (9, .01)],                    # normal
             4: [(1, .05), (30, .05)],                   # 29 h apart
             5: [(1, .05)],                              # one test
             6: [(1, .05), (9, .06), (40, .09)],         # rises later, more than 24 h after: no case, but not stable either
             7: [(1, .05), (9, .01)]}                    # back to normal
    t = pd.DataFrame([(p, p * 10, p * 100, T(h), v, "") for p, q in tests.items() for h, v in q], columns=["subject_id", "hadm_id", "stay_id", "charttime", "tnt", "censored"])
    t = t.assign(intime=T(0), first_careunit="x")
    adm = pd.DataFrame({"hadm_id": [p * 10 for p in tests], "adm_start": T(-5), "dischtime": T(100)})
    c = candidates(t, t[["subject_id", "charttime", "tnt", "censored"]], adm, {2})
    assert c["subject_id"].tolist() == [1] and first_stay(c, "main")["t0"].iloc[0] == T(9)
    assert [answer(n, 536) for n in (536, 268, 267)] == ["ENOUGH", "USABLE, weaker", "NOT ENOUGH"]
    print("k01 self-test passed (synthetic data).", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    cfg = load_config()
    out = cfg["paths"]["reports"] / "1_cohort"
    out.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(cfg["paths"]["data_local"] / "first_cohort" / "cohort.csv", parse_dates=["intime", "baseline_time", "t0"])
    type2 = cohort[cohort["type"] == "type 2"]
    print("Counting (a few minutes) ...", flush=True)
    trop = co1.rule1_troponin(cfg, Silent())
    t = co1.rule2_icu(cfg, Silent(), trop)
    cases, case_pts = co1.rule3_cases(Silent(), t)
    assert set(cohort.loc[cohort["group"] == "case", "subject_id"]) <= case_pts, "the cases of the cohort are not found again"
    adm = pd.read_csv(mimic_file(cfg, "hosp", "admissions"), usecols=["hadm_id", "admittime", "dischtime", "edregtime", "hospital_expire_flag"],
                      parse_dates=["admittime", "dischtime", "edregtime"])
    adm["adm_start"] = adm[["admittime", "edregtime"]].min(axis=1)
    rep = Report(out / "k01_count_stable.txt", "k01 – How many patients have a high but stable troponin? (counts only)", cfg["report"]["min_cell"])
    rep.h("From all ICU stays")
    step = lambda text, c: rep.line(f"{text:<50}{rep.n(len(c)):>8} stays{rep.n(c['subject_id'].nunique()):>8} patients")  # noqa: E731
    c = candidates(t, trop, adm.drop(columns="edregtime"), case_pts, step)
    normal = set(cohort.loc[cohort["group"] == "control", "subject_id"])
    chosen = {d: first_stay(c, d) for d in DEFINITIONS}
    every = pd.concat(chosen.values()).drop_duplicates("stay_id").reset_index(drop=True).assign(type="type 2", group="control")
    flags, notes, ed = co1.exclusion_flags(cfg, every, trop)
    flags = pd.DataFrame({k: v.to_numpy() for k, v in flags.items()}, index=every["stay_id"].to_numpy())
    rep.h("Stable controls: the exclusions of the cohort")
    if not (notes and ed):
        rep.line("WARNING: discharge notes or ED triage not found: exclusions f / g are not complete, the numbers are too high.")
    rep.line(f"{'':<52}" + "".join(f"{d:>9}" for d in DEFINITIONS))
    left = {d: q["stay_id"].to_numpy() for d, q in chosen.items()}
    rep.line(f"{'first eligible stay per patient':<52}" + "".join(f"{rep.n(len(v)):>9}" for v in left.values()))
    for name in flags:
        n = {}
        for d, v in left.items():
            bad = flags.loc[v, name].to_numpy(bool)
            n[d], left[d] = int(bad.sum()), v[~bad]
        rep.line(f"{'  - ' + name[:46]:<52}" + "".join(f"{rep.n(k):>9}" for k in n.values()))
    rep.line(f"{'LEFT':<52}" + "".join(f"{rep.n(len(v)):>9}" for v in left.values()))
    for d, text in DEFINITIONS.items():
        rep.line(f"   {d:<7} the two tests differ: {text}")
    rep.h("Enough?")
    final = every.set_index("stay_id", drop=False).loc[left["main"]]
    rep.line(f"Type 2 cases: {rep.n(len(type2))}. Stable controls (main definition): {rep.n(len(final))} = {len(final) / len(type2):.1f} for every case.  {answer(len(final), len(type2))}")
    rep.line(f"In TRAIN (60%) about {round(.6 * len(final)):,} controls and {round(.6 * len(type2)):,} cases.")
    rep.line(f"Of them in the present cohort as normal controls (another stay): {rep.n(final['subject_id'].isin(normal).sum())}")
    # do the two groups start alike?
    pts = pd.read_csv(mimic_file(cfg, "hosp", "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    f = final.drop(columns="stay_id").reset_index(drop=True).merge(pts, on="subject_id", how="left")
    f["age"] = f["anchor_age"] + f["admittime"].dt.year - f["anchor_year"]
    dx = pd.read_csv(mimic_file(cfg, "hosp", "diagnoses_icd"), usecols=["hadm_id", "icd_code", "icd_version"], dtype={"icd_code": str})
    ckd = set(dx.loc[co1.has_code(dx, CKD_DX), "hadm_id"])
    rep.h("Who are they? (main definition, next to the type 2 cases)")
    rows = {}
    for g, q in (("type 2 cases", type2), ("stable controls", f)):
        if not len(q):
            continue
        h, b = (q["t0"] - q["intime"]).dt.total_seconds() / 3600, (q["t0"] - q["baseline_time"]).dt.total_seconds() / 3600
        med = lambda s, k=0: f"{s.median():.{k}f} ({s.quantile(.25):.{k}f}-{s.quantile(.75):.{k}f})"  # noqa: E731
        rows[g] = {"age, median (quartiles)": med(q["age"]), "male": rep.pct((q["gender"] == "M").sum(), len(q)), "chronic kidney disease (code)": rep.pct(q["hadm_id"].isin(ckd).sum(), len(q)),
                   "died in hospital": rep.pct(q["hospital_expire_flag"].sum(), len(q)), "first troponin, median (quartiles)": med(q["baseline_tnt"], 2),
                   "hours ICU -> t0": med(h, 1), "hours first test -> t0": med(b, 1)}
        lv = pd.cut(q["baseline_tnt"], LEVELS, labels=LEVEL_NAMES).value_counts()
        rows[g].update({f"first troponin {k}": rep.pct(lv[k], len(q)) for k in LEVEL_NAMES})
    w = pd.DataFrame(rows)
    rep.line(f"{'':<36}" + "".join(f"{g:<24}" for g in w))
    for k, r in w.iterrows():
        rep.line(f"{k:<36}" + "".join(f"{v:<24}" for v in r))
    rep.line("Nothing was compared but the starting point; no vital sign and no pattern was looked at. The TEST patients were not opened.")
    rep.save()


if __name__ == "__main__":
    main()

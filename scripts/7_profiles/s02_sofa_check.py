"""
s02 – Do the findings hold when the patients are EQUALLY SICK? Findings of b02 and profiles of p01, with SOFA made equal.
TRAIN only; the TEST patients stay closed. It changes no earlier file or result.

b02 already made equal: ventilation, sedation, vasopressor, lactate, chronic kidney disease, age, hours in the ICU, length
of the window. Here the six organ scores of SOFA (s01) and the number of organs measured are added.

RULES, fixed before the results (24.12.2026)
  HOLDS     with all six organs: odds ratio >= 1.5 and one-sided p < 0.01 (the limits of b02)
  PARTLY    not so, but it holds when the organs that the stories are themselves made of are left out: circulation (blood
            pressure is part of the score) and kidneys (urine is part of it). Then SOFA and the story say the same thing and
            this test cannot separate them.
  FALLS     otherwise: the story mostly says that the patient is sicker.
  Check     a second, simpler method: patients compared only with patients of similar SOFA (0-2, 3-5, 6-8, 9 or more) and
            similar window length (Mantel-Haenszel). It is shown and does not decide.
PROFILES    injured patients only: does profile 1 still have more deaths than profile 2 with age and SOFA made equal?
            YES if the two-sided p < 0.05.
A story that holds is still not a cause, and the TEST set is still the final proof.

Inputs : data_local/ files of the pipeline, b_stories.csv (b02), p01_groups.csv (p01); MIMIC-IV hosp/{labevents, admissions}
Output : reports/7_profiles/s02_sofa_check.txt   aggregate, OK to share
Press Run: self-tests, s01 (reads labevents once), then the checks.   --selftest  only the self-tests
"""
import argparse
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_scripts / "2_data"), str(_scripts / "5_karmalego"), str(_scripts / "4_abstraction"), str(_scripts.parent)]
import a_common as c  # noqa: E402
import b01_karmalego as b  # noqa: E402
import b02_stories as b2  # noqa: E402
import s01_sofa as s1  # noqa: E402
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file  # noqa: E402

OWN = ["circulation", "kidneys"]


def sofa_groups(total):
    return np.digitize(np.asarray(total, float), [3, 6, 9])


def judge(has, y, Z, sofa, length):
    """has: patients with the story. -> odds ratios and the verdict"""
    L = np.column_stack([(length == g).astype(float) for g in np.unique(length)[1:]] or [np.zeros(len(y))])
    out = {}
    for name, extra in (("before", []), ("all", s1.ORGANS + ["measured"]), ("others", [k for k in s1.ORGANS if k not in OWN] + ["measured"])):
        odds, z = b2.logistic(has, np.column_stack([Z, sofa[extra].to_numpy(float), L]), y)
        out[name], out[name + "_ok"] = odds, odds >= b2.MIN_ODDS and b2.p_upper(z) < b2.P_SEVERITY
        out[name + "_p"] = b2.p_upper(z)
    out["similar"] = b2.mantel_haenszel(has, y, 1000 * sofa_groups(sofa["total"]) + length)[1]
    out["verdict"] = "HOLDS" if out["all_ok"] else "PARTLY" if out["others_ok"] else "FALLS"
    return out


def deaths(profile, dead, age, sofa):
    """Profile 1 against 2 among the cases. -> (odds, two-sided p) raw, with age, with age and SOFA"""
    m = np.isin(profile, (1, 2))
    a, extra = np.where(np.isnan(age), np.nanmedian(age), age), sofa[s1.ORGANS + ["measured"]].to_numpy(float)
    rng = np.arange(m.sum(), dtype=float) % 2                                   # a column that means nothing: logistic() wants one
    res = []
    for Z in (rng[:, None], a[m][:, None], np.column_stack([a[m], extra[m]])):
        odds, z = b2.logistic(profile[m] == 1, Z, dead[m].astype(int))
        res.append((odds, erfc(abs(z) / sqrt(2))))
    return res


# ---------------------------------------------------------------- self-test
def selftest():
    s1.selftest()
    rng = np.random.default_rng(12)
    n = 6000
    sick = rng.integers(0, 5, n)
    y = (rng.random(n) < .08 + .11 * sick).astype(int)
    S = pd.DataFrame({k: sick for k in s1.ORGANS}).assign(measured=6)
    S["total"] = S[s1.ORGANS].sum(axis=1)
    Z, length = rng.normal(size=(n, 2)), rng.integers(0, 2, n)
    only_sick, real = rng.random(n) < .03 + .12 * sick, rng.random(n) < np.where(y == 1, .3, .12)
    a, r = judge(only_sick, y, Z, S, length), judge(real, y, Z, S, length)
    assert a["before"] > 1.6 and a["verdict"] == "FALLS" and a["similar"] < 1.5, a
    assert r["verdict"] == "HOLDS" and r["similar"] > 2, r
    own = S.assign(**{k: 0 for k in s1.ORGANS if k not in OWN})                 # the score knows it only through the blood pressure
    assert judge(only_sick, y, Z, own, length)["verdict"] == "PARTLY"
    d = deaths(np.where(rng.random(n) < .2 + .15 * sick, 1, 2), rng.random(n) < .05 + .1 * sick, rng.normal(65, 10, n), S)
    assert d[0][1] < 1e-6 and abs(np.log(d[2][0])) < .3, d
    assert sofa_groups([0, 2, 3, 8, 9, 24]).tolist() == [0, 0, 1, 2, 3, 3]
    print("s02 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    if not (loc / "b_stories.csv").exists():
        sys.exit("data_local/b_stories.csv not found: run run_all.py first.")
    sofa = s1.build()
    print("Building the intervals (about half a minute) ...", flush=True)
    pts, _, iv, _, Z, _ = b2.load(paths)
    assert sofa["subject_id"].tolist() == pts["subject_id"].tolist()
    y, length = (pts["group"] == "case").to_numpy().astype(int), b2.length_groups(pts)
    st = pd.read_csv(loc / "b_stories.csv")
    st = st[(st["severity"] == "yes") & (st["onset"] == "yes")]
    out = paths["reports"] / "7_profiles"
    out.mkdir(parents=True, exist_ok=True)
    rep = c.Report(out / "s02_sofa_check.txt", "s02 – Do the findings hold when the patients are equally sick? (TRAIN only)", mc)
    rep.line(f"Patients: {y.sum():,} cases, {(1 - y).sum():,} controls. Rules fixed before the results (head of the script).")
    rep.h(f"The {len(st)} findings of b02: odds ratios")
    rep.line("raw = nothing made equal but window length;  b02 = as in b02;  +SOFA = six organs added;  +4 = without circulation and kidneys;")
    rep.line("similar = only patients of similar SOFA compared (check)")
    rep.line(f"{'arm':<5}{'raw':>5}{'b02':>6}{'+SOFA':>8}{'p':>9}{'+4':>6}{'similar':>9}   {'verdict':<9}story")
    n = {"HOLDS": 0, "PARTLY": 0, "FALLS": 0}
    for r in st.sort_values("z_severity", ascending=False).itertuples():
        has = b2.presence(iv[r.arm, r.range], pts, [r.key], 12)[:, 0]
        assert (has[y == 1].sum(), has[y == 0].sum()) == (r.n_case, r.n_control), f"other patients than in b02: {r.key}. Run run_all.py again."
        q = judge(has, y, Z.to_numpy(), sofa, length)
        assert abs(q["before"] - r.odds_severity) < 1e-3, f"the odds ratio of b02 is not found again: {r.key}"
        n[q["verdict"]] += 1
        rep.line(f"{r.arm:<5}{r.odds:>5.1f}{q['before']:>6.1f}{q['all']:>8.2f}{q['all_p']:>9.4f}{q['others']:>6.1f}{q['similar']:>9.1f}   {q['verdict']:<9}{b.in_words(r.key)}")
    rep.line("Check passed: the same patients and the same odds ratios as in b02 before SOFA was added.")
    rep.line("Summary: " + ", ".join(f"{k} {v}" for k, v in n.items()) + ".")
    f, adm = loc / "p01_groups.csv", load_config()["paths"]["mimic"] / "hosp" / "admissions.csv.gz"
    if f.exists() and adm.exists():
        dead = pd.read_csv(mimic_file(load_config(), "hosp", "admissions"), usecols=["hadm_id", "hospital_expire_flag"]).set_index("hadm_id")["hospital_expire_flag"]
        hadm = pd.read_csv(loc / "cohort.csv", usecols=["subject_id", "hadm_id"]).set_index("subject_id")["hadm_id"]
        g = pd.read_csv(f).set_index("subject_id").reindex(pts["subject_id"])
        case = y == 1
        died = (pts["subject_id"].map(hadm).map(dead) == 1).to_numpy()[case]
        for arm, name in c.ARMS.items():
            if f"nearest_{arm}" not in g:
                continue
            p, s = g[f"nearest_{arm}"].to_numpy()[case], sofa[case].reset_index(drop=True)
            rep.h(f"The profiles of the injured patients, {name}")
            for k in sorted(set(p[~pd.isna(p)])):
                m = p == k
                d = f"<{mc} patients" if 0 < died[m].sum() < mc else f"{100 * died[m].mean():.0f}%"
                rep.line(f"profile {k:.0f}: {rep.n(int(m.sum()))} patients, SOFA median {s.loc[m, 'total'].median():.0f}, died {d}")
            res = deaths(p, died, Z["age"].to_numpy()[case], s)
            for text, (odds, pv) in zip(("nothing made equal", "age made equal", "age and SOFA made equal"), res):
                rep.line(f"death, profile 1 against 2, {text:<26} odds ratio {odds:.2f}, p = {pv:.4f}")
            rep.line("Profile 1 has more deaths also in equally sick patients: " + ("YES" if res[2][1] < .05 and res[2][0] > 1 else "NOT SHOWN"))
    else:
        rep.line("Profiles left out: p01_groups.csv or admissions not found.")
    rep.save()


if __name__ == "__main__":
    main()

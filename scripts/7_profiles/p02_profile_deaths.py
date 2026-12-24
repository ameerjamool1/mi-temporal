"""
p02 – THE PROFILES (after p01): do they differ between patients who started the same way, and does the fast one still have more deaths among equally sick patients? TRAIN only.

FAST / SLOW are fixed by content, before the deaths are looked at: the profile with the most / the least time with heart rate
and respiratory rate above what is expected.
RULE, as in s02: more deaths in FAST = YES if two-sided p < 0.05 with age and SOFA made equal.

Inputs : data_local/{p01_groups.csv, s01_sofa.parquet, a_intervals_*}, MIMIC-IV hosp/admissions
Output : reports/7_profiles/p02_profile_deaths.txt   aggregate, OK to share
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / k) for k in ("7_profiles", "2_data", "5_karmalego", "4_abstraction")]
import p01_phenotypes as p1  # noqa: E402
import s02_sofa_check as s2  # noqa: E402

c = p1.c


def main():
    s2.selftest()
    if "--selftest" in sys.argv:
        return
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    pts = c.load_train(paths)
    ids, case, high = pts["subject_id"], (pts["group"] == "case").to_numpy(), (pts["begins"] == "high").to_numpy()
    g = pd.read_csv(loc / "p01_groups.csv").set_index("subject_id").reindex(ids)
    sofa = pd.read_parquet(loc / "s01_sofa.parquet").set_index("subject_id").reindex(ids).reset_index()
    age = pd.read_parquet(loc / "similarity_features.parquet").drop_duplicates("subject_id").set_index("subject_id")["age"].reindex(ids).to_numpy(float)
    dead = pd.read_csv(loc / "cohort.csv").set_index("subject_id")["hospital_expire_flag"].reindex(ids).to_numpy() == 1
    rep = c.Report(paths["reports"] / "7_profiles" / "p02_profile_deaths.txt", "p02 – The profiles, the start and the deaths (TRAIN only)", mc)
    pc = lambda k, n: f"<{mc}" if 0 < k < mc else f"{100 * k / max(n, 1):.0f}%"  # noqa: E731
    for arm, name in c.ARMS.items():
        rep.h(f"{name} (arm {arm})")
        if f"nearest_{arm}" not in g:
            rep.line("No stable division in p01.")
            continue
        p = g[f"nearest_{arm}"].to_numpy().astype(int)
        X = p1.cards(pd.read_parquet(loc / f"a_intervals_{arm}_{c.MAIN_WIDTH}.parquet"), pts)
        speed = (X["HR_ABOVE"] + X["RR_ABOVE"]).to_numpy()
        k = sorted(set(p[case]))
        mean = {q: speed[case & (p == q)].mean() for q in k}
        fast, slow = max(mean, key=mean.get), min(mean, key=mean.get)
        rep.line(f"{'':<34}" + "".join(f"{f'{q}' + (' fast' if q == fast else ' slow' if q == slow else ''):>10}" for q in k))
        n = {q: int((case & (p == q)).sum()) for q in k}
        rep.line(f"{'injured patients':<34}" + "".join(f"{rep.n(n[q]):>10}" for q in k))
        rep.line(f"{'share of the injured':<34}" + "".join(f"{pc(n[q], case.sum()):>10}" for q in k))
        rep.line(f"{'started with a high troponin':<34}" + "".join(f"{pc(int((case & high & (p == q)).sum()), n[q]):>10}" for q in k))
        rep.line(f"{'SOFA, median':<34}" + "".join(f"{np.median(sofa['total'][case & (p == q)]):>10.0f}" for q in k))
        rep.line(f"{'died in hospital':<34}" + "".join(f"{pc(int((case & dead & (p == q)).sum()), n[q]):>10}" for q in k))
        for text, m in (("high", high), ("normal", ~high)):
            cells, tab = [], []
            for q in k:
                a, d = int((m & case & (p == q)).sum()), int((m & ~case & (p == q)).sum())
                tab.append((a, d))
                cells.append("-" if a < mc or d < mc else f"{100 * a / (a + d):.0f}%")
            rep.line(f"{f'injured among all, started {text}':<34}" + "".join(f"{v:>10}" for v in cells) + f"   (all {100 * (m & case).sum() / m.sum():.0f}%; p = {p1.chi2_contingency(np.array(tab))[1]:.2g})")
        both = case & np.isin(p, (fast, slow))
        res = s2.deaths(np.where(p[both] == fast, 1, 2), dead[both], age[both], sofa[both].reset_index(drop=True))
        for text, (odds, pv) in zip(("nothing made equal", "age made equal", "age and SOFA made equal"), res):
            rep.line(f"death, fast against slow, {text:<26} odds ratio {odds:.2f}, p = {pv:.4f}")
        rep.line("More deaths in FAST also among equally sick patients: " + ("YES" if res[2][1] < .05 and res[2][0] > 1 else "NOT SHOWN"))
    rep.save()


if __name__ == "__main__":
    main()

"""
s03 – THE TEST: do the stories belong to the RISE of the troponin, or to a troponin that was already high?
TRAIN only; the TEST patients stay closed.

Every story is looked at twice, each time only between patients who started the same way:
  HIGH     started high and rose further   against   started high and stayed stable     (322 cases, the main answer)
  NORMAL   started normal and rose         against   started normal and stayed normal   (103 cases: few, only the direction)
Which stories: the 7 findings of the search in the first cohort (rules/first_findings.csv), whether they are
found again or not, and the findings of the search in the whole cohort (b02).

Made equal, as before: ventilation, sedation, vasopressor, lactate, chronic kidney disease, age, hours in the ICU, window
length, and the six organs of SOFA with the number of organs measured.

RULE, told to the user on 24.12.2026 at 09:52, before any result
  HOLDS     HIGH: odds ratio >= 1.5 and one-sided p < 0.01 with everything made equal, and NORMAL points the same way
            (odds ratio > 1)
  TOGETHER  not so, but both starts joined reach odds ratio >= 1.5 and p < 0.01: something is there, HIGH alone does not
            prove it
  FALLS     otherwise
  '+trop': HIGH with the first troponin made equal as well (the stable controls start a little higher). For information.
New findings were chosen in the same patients, so their numbers are a little too good. The 7 first ones were chosen in
the first cohort: the cases are the same, but the controls who started high are new to them.

Inputs : data_local/ files of the pipeline, b_stories.csv (b02), s01_sofa.parquet; rules/first_findings.csv
Output : reports/5_karmalego/s03_same_start.txt (aggregate, OK to share); data_local/s03_stories.csv
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_scripts / "5_karmalego"), str(_scripts / "4_abstraction")]
import a_common as c  # noqa: E402
import b01_karmalego as b  # noqa: E402
import b02_stories as b2  # noqa: E402

ORGANS = ["lungs", "coagulation", "liver", "circulation", "brain", "kidneys", "measured"]


def dummies(group):
    return np.column_stack([(group == g).astype(float) for g in np.unique(group)[1:]] or [np.zeros(len(group))])


def look(has, y, M, group, m, extra=None):
    """The patients in m. -> raw odds ratio, odds ratio with M made equal, one-sided p"""
    if not (has[m] & (y[m] == 1)).any() or not (has[m] & (y[m] == 0)).any():
        return np.nan, np.nan, 1.
    X = np.column_stack([M[m], dummies(group[m])] + ([] if extra is None else [extra[m]]))
    odds, z = b2.logistic(has[m], X, y[m])
    return b2.mantel_haenszel(has[m], y[m], group[m])[1], odds, b2.p_upper(z)


def ok(odds, p):
    return odds >= b2.MIN_ODDS and p < b2.P_SEVERITY


def test(has, y, M, group, high, trop):
    out = {}
    for name, m in (("high", high), ("normal", ~high), ("both", np.ones(len(y), bool))):
        out[f"{name}_raw"], out[f"{name}_odds"], out[f"{name}_p"] = look(has, y, M, group, m)
        for g, k in (("case", 1), ("control", 0)):
            out[f"{name}_{g}"] = int((has & m & (y == k)).sum())
    out["high_trop"] = look(has, y, M, group, high, trop)[1]
    out["verdict"] = "HOLDS" if ok(out["high_odds"], out["high_p"]) and out["normal_raw"] > 1 else "TOGETHER" if ok(out["both_odds"], out["both_p"]) else "FALLS"
    return out


# ---------------------------------------------------------------- self-test
def selftest():
    rng = np.random.default_rng(14)
    n = 8000
    high = rng.random(n) < .55
    sick = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(1.6 - .8 * high - .7 * sick))).astype(int)
    group, trop, M = rng.integers(0, 3, n) + 100 * high, rng.normal(size=n), sick[:, None]
    t = lambda has: test(has, y, M, group, high, trop)  # noqa: E731
    draw = lambda p: rng.random(n) < p  # noqa: E731
    assert t(draw(np.where(high, .35, .08)))["verdict"] == "FALLS"                              # only says "started high"
    assert t(draw(1 / (1 + np.exp(2 - 1.2 * sick))))["verdict"] == "FALLS"                      # only says "sicker"
    r = t(draw(np.where(y == 1, .28, .12)))
    assert r["verdict"] == "HOLDS" and r["high_odds"] > 2 and r["high_trop"] > 2, r             # belongs to the rise
    q = t(draw(np.where((y == 1) & ~high, .4, .1)))
    assert q["verdict"] != "HOLDS" and q["high_odds"] < 1.3 < q["normal_raw"], q                # only among the normal ones
    assert t(np.zeros(n, bool))["verdict"] == "FALLS"
    print("s03 self-test passed (synthetic data).", flush=True)


# ---------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    print("Building the intervals ...", flush=True)
    pts, _, iv, seen, Z, _ = b2.load(paths)
    sofa = pd.read_parquet(loc / "s01_sofa.parquet")
    assert sofa["subject_id"].tolist() == pts["subject_id"].tolist(), "SOFA belongs to other patients: run s01_sofa.py again"
    first = pd.read_csv(loc / "cohort.csv").set_index("subject_id")["baseline_tnt"].reindex(pts["subject_id"]).to_numpy()
    y, high, group = (pts["group"] == "case").to_numpy().astype(int), (pts["begins"] == "high").to_numpy(), b2.length_groups(pts)
    M, trop = np.column_stack([Z.to_numpy(float), sofa[ORGANS].to_numpy(float)]), np.log(first)
    finding = lambda q: q[(q["severity"] == "yes") & (q["onset"] == "yes")]  # noqa: E731
    old = finding(pd.read_csv(c.ROOT / "rules" / "first_findings.csv"))
    f = loc / "b_stories.csv"
    new = finding(pd.read_csv(f)) if f.exists() else old.iloc[:0]
    know_old, know_new = set(zip(old["arm"], old["key"])), set(zip(new["arm"], new["key"]))
    rows = []
    for source, q in (("first", old), ("new", new[[k not in know_old for k in zip(new["arm"], new["key"])]])):
        for r in q.itertuples():
            has = b2.presence(iv[r.arm, r.range], pts, [r.key], 12)[:, 0]
            rows.append({"source": source, "arm": r.arm, "range": r.range, "key": r.key, "story": b.in_words(r.key), "first_odds": r.odds_severity if source == "first" else np.nan,
                         "found_again": (r.arm, r.key) in know_new, "order_ok": r.order_ok, **test(has, y, M, group, high, trop)})
    t = pd.DataFrame(rows)
    t.to_csv(loc / "s03_stories.csv", index=False)
    out = paths["reports"] / "5_karmalego"
    out.mkdir(parents=True, exist_ok=True)
    rep = c.Report(out / "s03_same_start.txt", "s03 – Do the stories belong to the RISE of the troponin? (TRAIN only)", mc)
    size = {(k, g): int((h & (y == v)).sum()) for k, h in (("high", high), ("normal", ~high)) for g, v in (("case", 1), ("control", 0))}
    rep.line(f"HIGH: {size['high', 'case']:,} cases that rose, {size['high', 'control']:,} controls that stayed high.  NORMAL: {size['normal', 'case']:,} cases, {size['normal', 'control']:,} controls.")
    rep.line("Rule fixed before the results (head of the script). Odds ratios: raw = only window length equal; equal = also severity and SOFA.")
    pc = lambda k, n: f"<{mc}" if 0 < k < mc else f"{100 * k / n:.1f}%"  # noqa: E731
    num = lambda v, k: "-" if k < mc or not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
    for source, title in (("first", "THE FINDINGS OF THE FIRST SEARCH against controls with the same start"), ("new", "FINDINGS OF THE SEARCH in the whole cohort")):
        q = t[t["source"] == source] if len(t) else t
        rep.h(f"{title}: {len(q)}")
        if not len(q):
            continue
        rep.line(f"{'':<11}{'':<4}{'HIGH: rose / stable':>21}{'raw':>6}{'equal':>7}{'p':>8}{'+trop':>7}   {'NORMAL: rose / stayed':>22}{'raw':>6}   {'BOTH equal':>10}{'p':>8}" + (f"{'first':>6}" if source == "first" else ""))
        for r in q.assign(o=q["verdict"].map({"HOLDS": 0, "TOGETHER": 1, "FALLS": 2})).sort_values(["o", "high_p"]).itertuples():
            h, l = min(r.high_case, r.high_control), min(r.normal_case, r.normal_control)
            rep.line(f"{r.verdict:<11}{r.arm:<4}{pc(r.high_case, size['high', 'case']) + ' / ' + pc(r.high_control, size['high', 'control']):>21}{num(r.high_raw, h):>6}{num(r.high_odds, h):>7}{r.high_p:>8.4f}{num(r.high_trop, h):>7}   "
                     f"{pc(r.normal_case, size['normal', 'case']) + ' / ' + pc(r.normal_control, size['normal', 'control']):>22}{('>1' if r.normal_raw > 1 else '<=1') if l < mc else f'{r.normal_raw:.2f}':>6}   {num(r.both_odds, h + l):>10}{r.both_p:>8.4f}"
                     + (f"{r.first_odds:>6.1f}" if source == "first" else ""))
            rep.line(f"{'':<15}{r.story}   [range {r.range}" + (", found again by the new search]" if source == "first" and r.found_again else ", not found again by the new search]" if source == "first" else ", order " + ("matters]" if r.order_ok == "yes" else "not shown]")))
        rep.line("Summary: " + ", ".join(f"{k} {int((q['verdict'] == k).sum())}" for k in ("HOLDS", "TOGETHER", "FALLS")) + ".")
    rep.line("")
    rep.line("HOLDS = belongs to the rise, not only to a troponin that was already high. Not a cause. The final proof is the TEST set.")
    rep.save()


if __name__ == "__main__":
    main()

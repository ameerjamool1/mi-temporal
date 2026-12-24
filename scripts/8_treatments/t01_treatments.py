"""
t01 – KarmaLego WITH THE TREATMENTS: a separate experiment next to the 15 stories, which do not change (24.12.2026).
TRAIN only; the TEST patients stay closed.

WHAT ENTERS, besides the six concepts (BP, HR, RR, SPO2, URINE, TEMP: high, low, rises, falls)
  vasopressor started / dose up / dose down;  fluid bolus;  transfusion;  ventilation started;  sedation started;
  rate-control drug started
  Only a START that was seen inside the window counts: a drug that was already running says nothing about the order. "Started"
  = the same treatment was not running in the 6 hours before. The time is the clock hour, as for the measurements; the same
  hour = together (+).
  Laboratory tests are not in: they are measured every few hours, so nobody knows when they changed.
WHICH STORIES  at least one treatment AND at least one measurement of the body. Search, both ranges, three versions, halves,
  limits: exactly as in b02.
RULES, fixed before the results
  FINDING   as in b02: real, strong, SEVERITY and ONSET
  HOLDS     as in s03 (started high: odds ratio >= 1.5 and one-sided p < 0.01, started normal: the same direction), with
            severity, SOFA AND the treatments of the story themselves made equal. So a story must say more than "this patient
            got the drug".
  TOGETHER / FALLS as in s03.
A treatment is a decision of a doctor. A story that holds is not a reason to give or to stop a drug, and not a cause.

ALSO, a description: why does the oxygen rise in the leading story (HR rises -> SPO2 rises -> BP low, fixed range)? In how many
patients did ventilation start, or was the oxygen (FiO2) raised by 10 points or more, in the 2 hours before the rise began?

Inputs : data_local/ files of the pipeline
Outputs: reports/8_treatments/t01_treatments.txt (aggregate, OK to share); data_local/t01_stories.csv
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / k) for k in ("5_karmalego", "4_abstraction")]
import s03_same_start as s3  # noqa: E402

b2, b, c = s3.b2, s3.b, s3.c
COURSE = {"VASOPRESSOR": "VASO_START", "INVASIVE_VENT": "VENT_START", "SEDATION": "SEDATION_START", "RATE_CONTROL": "RATE_START"}
EVENT = {"VASO_UP": "VASO_UP", "VASO_DOWN": "VASO_DOWN", "FLUID_BOLUS": "FLUID_BOLUS", "TRANSFUSION": "BLOOD_GIVEN"}
WORDS = {"VASO_START": "VASOPRESSOR started", "VASO_UP": "VASOPRESSOR dose up", "VASO_DOWN": "VASOPRESSOR dose down", "VENT_START": "VENTILATION started",
         "SEDATION_START": "SEDATION started", "RATE_START": "RATE-CONTROL DRUG started", "FLUID_BOLUS": "FLUID BOLUS", "BLOOD_GIVEN": "TRANSFUSION"}
AWAY_H, BEFORE_H, FIO2_UP = 6.0, 2.0, 10
LEADING = "HR_INC,SPO2_INC,BP_BELOW:bbb"
_is_story = b.is_story


# ---------------------------------------------------------------- treatments as intervals
def starts(tr, pts):
    """tr: subject_id, concept, start, end (cleaned). -> one-hour intervals at the clock hour in which something began"""
    t = tr[tr["concept"].isin([*COURSE, *EVENT])].drop(columns="t0", errors="ignore").merge(pts[["subject_id", "t0", "win_start"]], on="subject_id")
    t["s"], t["e"] = ((t[k] - t["t0"]).dt.total_seconds() / 3600 for k in ("start", "end"))
    t = t.sort_values(["subject_id", "concept", "s", "e"])
    last = t.groupby(["subject_id", "concept"])["e"].cummax().groupby([t["subject_id"], t["concept"]]).shift()
    again = t["concept"].isin(COURSE) & last.notna() & (t["s"] - last < AWAY_H)
    t = t[~again & (t["s"] > t["win_start"] + 1e-6) & (t["s"] < c.WIN_END - c.EPS)]
    t["start_h"] = np.maximum(np.floor(t["s"] + c.EPS), t["win_start"])
    t["end_h"] = np.minimum(np.floor(t["s"] + c.EPS) + 1, c.WIN_END)
    t["concept"] = t["concept"].map({**COURSE, **EVENT})
    t = t[["subject_id", "concept", "start_h", "end_h"]].drop_duplicates().sort_values(["subject_id", "concept", "start_h"])
    joined = (t["start_h"] <= t.groupby(["subject_id", "concept"])["end_h"].shift() + c.EPS)
    t["block"] = (~joined).cumsum()
    return t.groupby("block").agg(subject_id=("subject_id", "first"), concept=("concept", "first"), start_h=("start_h", "min"), end_h=("end_h", "max")).reset_index(drop=True)


def mixed(key):
    con = b.split_key(key)[0]
    return _is_story(key) and any(q in WORDS for q in con) and any(q not in WORDS for q in con)


def in_words(key):
    con, rel = b.split_key(key)
    word = [WORDS.get(q) or b.in_words(q + ":") for q in con]
    out, at = word[0], 0
    for j in range(1, len(con)):
        out += (" -> " if rel[at + j - 1] == 0 else " + ") + word[j]
        at += j
    return out


def onset(iv, seen):
    """Measurements: only beginnings that were seen; treatments are all seen starts."""
    t = iv["concept"].isin(WORDS)
    return pd.concat([b2.seen_onset(iv[~t].reset_index(drop=True), seen), iv[t]], ignore_index=True)


def own_treatments(key, T, ids):
    """Yes / no columns: did the patient get each treatment of the story, at any time of the window?"""
    return np.column_stack([ids.isin(T.loc[T["concept"] == q, "subject_id"]).to_numpy(float) for q in sorted({q for q in b.split_key(key)[0] if q in WORDS})])


def search(pts, first, iv, ckd):
    b.is_story = mixed                                           # b02 looks only at the stories we want
    try:
        return b2.search(pts, first, iv, ckd)
    finally:
        b.is_story = _is_story


# ---------------------------------------------------------------- why does the oxygen rise?
def oxygen(iv, pts, raw, chart, y, rep, mc):
    x = iv[iv["concept"] == "SPO2_INC"].merge(pts[["subject_id", "t0"]], on="subject_id")
    vent = raw[raw["concept"] == "INVASIVE_VENT"].drop(columns="t0", errors="ignore").merge(pts[["subject_id", "t0"]], on="subject_id")
    vent["s"], vent["e"] = ((vent[k] - vent["t0"]).dt.total_seconds() / 3600 for k in ("start", "end"))
    f = chart[(chart["itemid"] == 223835) & chart["valuenum"].notna()].drop(columns="t0").merge(pts[["subject_id", "t0"]], on="subject_id")
    f["t"] = (f["charttime"] - f["t0"]).dt.total_seconds() / 3600
    f["v"] = np.where(f["valuenum"] <= 1, 100 * f["valuenum"], f["valuenum"])
    f = f[f["v"].between(21, 100)].sort_values(["subject_id", "t"])
    f = f[f["v"] - f.groupby("subject_id")["v"].shift() >= FIO2_UP]
    near = lambda z, col: set(pd.merge(x[["subject_id", "start_h"]], z[["subject_id", col]], on="subject_id").loc[lambda q: (q[col] >= q["start_h"] - BEFORE_H) & (q[col] <= q["start_h"] + 1), "subject_id"])  # noqa: E731
    q = x[["subject_id", "start_h"]].merge(vent[["subject_id", "s", "e"]], on="subject_id")
    on = set(q.loc[(q["s"] < q["start_h"] - BEFORE_H) & (q["e"] > q["start_h"]), "subject_id"])
    ids, new, more = pts["subject_id"], near(vent, "s"), near(f, "t")
    has = b2.presence(iv, pts, [LEADING], 12)[:, 0]
    rises = ids.isin(x["subject_id"]).to_numpy()
    rep.h("Why does the oxygen rise? (from 2 hours before the rise to its first hour)")
    rep.line(f"{'':<46}{'patients':>9}{'ventilation':>13}{'FiO2 raised':>13}{'one of the':>12}{'ventilated':>13}")
    rep.line(f"{'':<46}{'':>9}{'started':>13}{'10+ points':>13}{'two':>12}{'already':>13}")
    for text, m in (("the leading story, troponin rose", has & (y == 1)), ("the leading story, troponin did not rise", has & (y == 0)), ("every rise of oxygen, troponin rose", rises & (y == 1)), ("every rise of oxygen, troponin did not rise", rises & (y == 0))):
        n = int(m.sum())
        cell = lambda s: (lambda k: f"<{mc}" if 0 < k < mc else f"{100 * k / max(n, 1):.0f}%")(int((m & ids.isin(s).to_numpy()).sum()))  # noqa: E731
        rep.line(f"{text:<46}{rep.n(n):>9}{cell(new):>13}{cell(more):>13}{cell(new | more):>12}{cell(on):>13}")
    rep.line("FiO2 is charted only every few hours and mostly on a ventilator; oxygen by mask or nose is not seen here. So these are lower limits.")


# ---------------------------------------------------------------- self-test
def selftest():
    s3.selftest()
    H, t0 = pd.Timedelta(hours=1), pd.Timestamp("2150-01-02")
    pts = pd.DataFrame({"subject_id": [1, 2], "t0": t0, "win_start": [-15., -7.5]})
    tr = pd.DataFrame([(1, "VASOPRESSOR", -20, -12.), (1, "VASOPRESSOR", -10, -9.), (1, "VASOPRESSOR", -3.9, -1.), (1, "VASO_UP", -9.7, -9.7), (1, "VASO_UP", -8.2, -8.2), (1, "VASO_UP", -5., -5.),
                       (1, "TRANSFUSION", -2., -2.), (2, "INVASIVE_VENT", -7.4, -1.), (2, "SEDATION", -7.6, -1.), (2, "FLUID_BOLUS", -4.5, -4.5), (2, "DOBUTAMINE", -5., -4.)], columns=["subject_id", "concept", "a", "z"])
    tr = tr.assign(start=t0 + tr["a"] * H, end=t0 + tr["z"] * H)
    got = sorted(starts(tr, pts).itertuples(index=False, name=None))
    # -10 is a restart after 2 hours: not a start; -3.9 is more than 5 but less than 6 hours after -9: a restart too
    assert got == [(1, "VASO_UP", -10., -8.), (1, "VASO_UP", -5., -4.), (2, "FLUID_BOLUS", -5., -4.), (2, "VENT_START", -7.5, -7.)], got
    assert mixed("HR_INC,VASO_START:b") and not mixed("HR_INC,BP_BELOW:b") and not mixed("VASO_START,FLUID_BOLUS:b") and not mixed("HR_INC,VASO_START:c")
    assert in_words("HR_INC,VASO_START,BP_BELOW:bbc") == "HR rises -> VASOPRESSOR started + BP low"
    # the drug alone marks the cases; the ORDER of HR and the drug does so only in the second data set
    rng = np.random.default_rng(5)
    n = 5000
    y = (rng.random(n) < .3).astype(int)
    high = rng.random(n) < .5
    drug, hr = rng.random(n) < np.where(y == 1, .6, .2), rng.random(n) < .6
    for real in (False, True):
        hr_first = rng.random(n) < (np.where(y == 1, .75, .35) if real else .5)
        rows = [(i, "VASO_START", -9., -8.) for i in np.flatnonzero(drug)] + [(i, "HR_INC", -11. if hr_first[i] else -6., -5.) for i in np.flatnonzero(hr)]
        iv = pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"])
        p = pd.DataFrame({"subject_id": range(n), "group": np.where(y == 1, "case", "control"), "win_start": -15.})
        has = b2.presence(iv, p, ["HR_INC,VASO_START:b"], 12)[:, 0]
        own = own_treatments("HR_INC,VASO_START:b", iv, p["subject_id"])
        M, g = rng.normal(size=(n, 2)), 100 * high.astype(int)
        plain, fair = s3.test(has, y, M, g, high, M[:, 0]), s3.test(has, y, np.column_stack([M, own]), g, high, M[:, 0])
        assert plain["verdict"] == "HOLDS" and fair["verdict"] == ("HOLDS" if real else "FALLS"), (real, plain["high_odds"], fair["high_odds"], fair["high_p"])
    seen = pd.Series([-15.], index=pd.MultiIndex.from_tuples([(1, "HR")], names=["subject_id", "concept"]))
    assert len(onset(pd.DataFrame([(1, "HR_ABOVE", -15., -12.), (1, "HR_INC", -9., -8.), (1, "VASO_UP", -15., -14.)], columns=["subject_id", "concept", "start_h", "end_h"]), seen)) == 2
    print("t01 self-test passed (synthetic data).", flush=True)


# ---------------------------------------------------------------- real data
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    out = paths["reports"] / "8_treatments"
    out.mkdir(parents=True, exist_ok=True)
    print("Building the intervals ...", flush=True)
    pts, first, base, seen, Z, ckd = b2.load(paths)
    raw = pd.concat([pd.read_parquet(loc / f"{n}.parquet") for n in ("clean_treatments", "clean_treatments_new")], ignore_index=True)
    T = starts(raw, pts)
    iv = {k: pd.concat([q, T], ignore_index=True) for k, q in base.items()}
    y, high, group, ids = (pts["group"] == "case").to_numpy().astype(int), (pts["begins"] == "high").to_numpy(), b2.length_groups(pts), pts["subject_id"]
    size = {(k, v): int((h & (y == v)).sum()) for k, h in (("high", high), ("normal", ~high)) for v in (1, 0)}
    rep = c.Report(out / "t01_treatments.txt", "t01 – KarmaLego with the treatments (TRAIN only)", mc)
    rep.line(f"HIGH: {size['high', 1]:,} cases that rose, {size['high', 0]:,} controls that stayed high.  NORMAL: {size['normal', 1]:,} cases, {size['normal', 0]:,} controls. Rules fixed before the results.")
    pc = lambda k, n: f"<{mc}" if 0 < k < mc else f"{100 * k / n:.1f}%"  # noqa: E731
    sofa = pd.read_parquet(loc / "s01_sofa.parquet")
    assert sofa["subject_id"].tolist() == ids.tolist()
    M = np.column_stack([Z.to_numpy(float), sofa[s3.ORGANS].to_numpy(float)])
    trop = np.log(pd.read_csv(loc / "cohort.csv").set_index("subject_id")["baseline_tnt"].reindex(ids).to_numpy())
    rep.h("The treatments alone: who had one begin in the window? (raw odds ratio: only window length equal)")
    rep.line(f"{'':<30}{'HIGH: rose / stable':>21}{'raw':>6}   {'NORMAL: rose / stayed':>22}{'raw':>6}")
    for q, word in WORDS.items():
        has = ids.isin(T.loc[T["concept"] == q, "subject_id"]).to_numpy()
        n = {(k, v): int((has & h & (y == v)).sum()) for k, h in (("high", high), ("normal", ~high)) for v in (1, 0)}
        odds = {k: b2.mantel_haenszel(has[h], y[h], group[h])[1] if min(n[k, 1], n[k, 0]) >= mc else np.nan for k, h in (("high", high), ("normal", ~high))}
        say = lambda v: "-" if np.isnan(v) else f"{v:.2f}"  # noqa: E731
        rep.line(f"{word:<30}{pc(n['high', 1], size['high', 1]) + ' / ' + pc(n['high', 0], size['high', 0]):>21}{say(odds['high']):>6}   {pc(n['normal', 1], size['normal', 1]) + ' / ' + pc(n['normal', 0], size['normal', 0]):>22}{say(odds['normal']):>6}")
    t, info = search(pts, first, iv, ckd)
    s = t[t["strong"]].assign(main=lambda q: q["range"] == b2.MAIN).sort_values(["main", "z_confirm"], ascending=False).drop_duplicates(["arm", "key"])
    rep.h("The search: stories with at least one treatment and one measurement")
    for arm, name in c.ARMS.items():
        rep.line(f"{name}, range {b2.MAIN}: {info['all', arm, b2.MAIN][0]:,} stories looked at (5% of the cases of the first half); strong in any version: {int((s['arm'] == arm).sum())}")
    rows = []
    for r in s.itertuples():
        q = iv[r.arm, r.range]
        e = b2.examine(r.key, q, onset(q, seen), pts, Z.to_numpy())
        row = {"arm": r.arm, "range": r.range, "key": r.key, "story": in_words(r.key), **{k: e[k] for k in ("severity", "onset", "order_ok")}}
        has = b2.presence(q, pts, [r.key], 12)[:, 0]
        plain = s3.test(has, y, M, group, high, trop)
        fair = s3.test(has, y, np.column_stack([M, own_treatments(r.key, T, ids)]), group, high, trop)
        rows.append({**row, **fair, "plain_odds": plain["high_odds"], "plain_verdict": plain["verdict"]})
    res = pd.DataFrame(rows)
    res.to_csv(loc / "t01_stories.csv", index=False)
    good = res[(res["severity"] == "yes") & (res["onset"] == "yes")] if len(res) else res
    rep.line(f"Checked: {len(res)}; findings (severity and onset hold): {len(good)}." + (f" Onset has too few patients in {int((res['onset'] == 'few').sum())}, does not hold in {int((res['onset'] == 'no').sum())}; severity does not hold in {int((res['severity'] == 'no').sum())}." if len(res) else ""))
    rep.h(f"THE FINDINGS WITH TREATMENTS: {len(good)}")
    if len(good):
        num = lambda v, k: "-" if k < mc or not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
        rep.line("equal = severity and SOFA equal;  +treat = also the treatments of the story (this one decides);  p belongs to +treat")
        rep.line(f"{'':<11}{'':<4}{'HIGH: rose / stable':>21}{'equal':>7}{'+treat':>8}{'p':>8}   {'NORMAL: rose / stayed':>22}{'raw':>6}   {'BOTH +treat':>11}{'p':>8}")
        for r in good.assign(o=good["verdict"].map({"HOLDS": 0, "TOGETHER": 1, "FALLS": 2})).sort_values(["o", "high_p"]).itertuples():
            h, l = min(r.high_case, r.high_control), min(r.normal_case, r.normal_control)
            rep.line(f"{r.verdict:<11}{r.arm:<4}{pc(r.high_case, size['high', 1]) + ' / ' + pc(r.high_control, size['high', 0]):>21}{num(r.plain_odds, h):>7}{num(r.high_odds, h):>8}{r.high_p:>8.4f}   "
                     f"{pc(r.normal_case, size['normal', 1]) + ' / ' + pc(r.normal_control, size['normal', 0]):>22}{('>1' if r.normal_raw > 1 else '<=1') if l < mc else f'{r.normal_raw:.2f}':>6}   {num(r.both_odds, h + l):>11}{r.both_p:>8.4f}")
            rep.line(f"{'':<15}{r.story}   [range {r.range}, order {'matters' if r.order_ok == 'yes' else 'not shown'}" + (", would hold without '+treat']" if r.plain_verdict == "HOLDS" != r.verdict else "]"))
        rep.line("Summary: " + ", ".join(f"{k} {int((good['verdict'] == k).sum())}" for k in ("HOLDS", "TOGETHER", "FALLS")) + f". Different stories that hold: {good.loc[good['verdict'] == 'HOLDS', 'key'].nunique()}.")
    oxygen(base["F", b2.MAIN], pts, raw, pd.read_parquet(loc / "v01_chart.parquet"), y, rep, mc)
    rep.line("")
    rep.line("A treatment is a decision of a doctor: these stories describe what happened, they do not say that a drug helps or harms.")
    rep.save()


if __name__ == "__main__":
    main()

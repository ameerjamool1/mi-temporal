"""
a03 – Final interval tables for KarmaLego, with an aggregate report (TRAIN only).

Pattern tables: above, below, rising and falling of the six concepts BP, HR, RR, SPO2, URINE, TEMP. "As expected"
(WITHIN), STABLE and treatments are not in them (user, 23.12.2026, after experiments x1-x5).
  BP joins MAP, SBP and DBP: BP is below (falls ...) while at least one of them is below (falls ...) and none is
  above (rises ...). Opposite directions at the same time cancel each other.
Treatments are kept in a file of their own, for the model:

  VASOPRESSOR                                    start-end, cut to the window
  SEDATION, RATE_CONTROL, INVASIVE_VENT          start-end, at least 1 hour, cut to the window
  FLUID_BOLUS, TRANSFUSION, VASO_UP, VASO_DOWN   1 hour from the start, cut to the window
  Touching or overlapping intervals of the same treatment are joined.
  Dobutamine is not used (q01, rule 11).
Measurement indicators (for the model, not patterns): LACT_MEASURED = a valid lactate in the window;
ART_LINE = an arterial MAP/SBP in the window.

Inputs : data_local/{cohort.csv, split.csv, clean_window.parquet, clean_window_new.parquet,
         clean_treatments.parquet, clean_treatments_new.parquet, a_states.parquet, a_trends.parquet}
Outputs: data_local/a_intervals_<arm>_<range>.parquet, one per arm   – NEVER share
             subject_id, group, kind (state / trend), concept, start_h, end_h
         data_local/a_treatments.parquet   the same columns, kind = treatment   – NEVER share
         data_local/a_indicators.parquet   one row per TRAIN patient, also those without intervals
         reports/a_abstraction/a03_intervals.txt
Run from the project folder:  python scripts/a_abstraction/a03_intervals_report.py [--selftest]
"""
import argparse

import numpy as np
import pandas as pd

import a_common as c

EVENTS, EVENT_H = ("FLUID_BOLUS", "TRANSFUSION", "VASO_UP", "VASO_DOWN"), 1.0
COURSES = ("SEDATION", "RATE_CONTROL", "INVASIVE_VENT")              # at least EVENT_H long
COLS = ["subject_id", "group", "kind", "concept", "start_h", "end_h"]


def treatments(tr, pts):
    t = tr[tr["concept"].isin(("VASOPRESSOR",) + EVENTS + COURSES)].merge(pts, on="subject_id")
    t["s"] = (t["start"] - t["t0"]).dt.total_seconds() / 3600
    t["e"] = (t["end"] - t["t0"]).dt.total_seconds() / 3600
    ev = t["concept"].isin(EVENTS)
    t.loc[ev, "e"] = t.loc[ev, "s"] + EVENT_H
    course = t["concept"].isin(COURSES)
    t.loc[course, "e"] = np.maximum(t.loc[course, "e"], t.loc[course, "s"] + EVENT_H)
    t["s"], t["e"] = np.maximum(t["s"], t["win_start"]), np.minimum(t["e"], c.WIN_END)
    t = t[t["e"] - t["s"] > c.EPS].sort_values(["subject_id", "concept", "s"])
    keys = ["subject_id", "concept"]
    prev = t.groupby(keys)["e"].cummax().groupby([t[k] for k in keys]).shift()
    t["block"] = (prev.isna() | (t["s"] > prev + c.EPS)).cumsum()
    return t.groupby("block").agg(subject_id=("subject_id", "first"), concept=("concept", "first"),
                                  start_h=("s", "min"), end_h=("e", "max")).reset_index(drop=True)


def join_bp(iv):
    """MAP, SBP and DBP become BP. iv: abnormal intervals (subject_id, concept, start_h, end_h)."""
    v = iv["concept"].str.rsplit(pat="_", n=1)
    iv = iv.assign(var=v.str[0], what=v.str[1])
    is_bp = iv["var"].isin(c.BP_VARS)
    rows = []
    for up, down in (("ABOVE", "BELOW"), ("INC", "DEC")):
        for sid, g in iv[is_bp & iv["what"].isin([up, down])].groupby("subject_id"):
            s, e, sign = g["start_h"].to_numpy(), g["end_h"].to_numpy(), np.where(g["what"] == up, 1, -1)
            cuts, last = np.unique(np.r_[s, e]), None
            for a, z in zip(cuts[:-1], cuts[1:]):
                now = set(sign[(s <= a + c.EPS) & (e >= z - c.EPS)])
                if len(now) != 1:
                    continue
                name = "BP_" + (up if now == {1} else down)
                if last is not None and rows[last][1] == name and rows[last][3] == a:
                    rows[last][3] = z
                else:
                    rows.append([sid, name, a, z])
                    last = len(rows) - 1
    cols = ["subject_id", "concept", "start_h", "end_h"]
    return pd.concat([iv.loc[~is_bp, cols], pd.DataFrame(rows, columns=cols)], ignore_index=True).astype({"start_h": float, "end_h": float})


def pattern_table(states, trends, pts):
    """The final table of one arm. states: this arm and range."""
    x = pd.concat([states, trends], ignore_index=True)
    x = join_bp(x[~x["concept"].str.endswith(("_WITHIN", "_STABLE"))])
    trend = x["concept"].str.endswith(("_INC", "_DEC"))
    x = assemble({"state": x[~trend], "trend": x[trend]}, pts)
    assert set(x["concept"].str.rsplit(pat="_", n=1).str[0]) <= set(c.CONCEPTS), "something besides the six concepts is in the pattern table"
    return x


def assemble(parts, pts):
    """parts: {kind: intervals}"""
    x = pd.concat([x.assign(kind=k) for k, x in parts.items()], ignore_index=True)
    x = x.merge(pts[["subject_id", "group"]], on="subject_id", validate="many_to_one")
    return x[COLS].sort_values(["subject_id", "start_h", "end_h", "concept"]).reset_index(drop=True)


def check(x, pts):
    """Stops the run if the table breaks a rule KarmaLego relies on."""
    y = x.merge(pts[["subject_id", "win_start"]], on="subject_id", how="left")
    assert y["win_start"].notna().all(), "patient outside TRAIN"
    assert (y["end_h"] > y["start_h"]).all(), "empty interval"
    assert (y["start_h"] >= y["win_start"] - c.EPS).all() and (y["end_h"] <= c.WIN_END + c.EPS).all(), "outside the window"
    y["var"] = np.where(y["kind"] == "treatment", y["concept"], y["concept"].str.rsplit(pat="_", n=1).str[0])
    y = y.sort_values(["subject_id", "kind", "var", "start_h"])
    prev = y.groupby(["subject_id", "kind", "var"])["end_h"].shift()
    assert not (y["start_h"] < prev - c.EPS).any(), "one variable has two states/trends at the same time"
    assert not y["var"].isin([v.upper() for v in c.MODEL_ONLY]).any(), "a model-only variable is in the pattern table"


def per_concept(rep, tabs, pts):
    rep.h("Intervals per patient, average (above, below, rising, falling)")
    rep.line(f"{'':<13}" + "".join(f"{'arm ' + a:>9}" for a in c.ARMS))
    n = {a: tabs[a, c.MAIN_WIDTH]["concept"].str.rsplit(pat="_", n=1).str[0].value_counts() / len(pts) for a in c.ARMS}
    for v in c.CONCEPTS:
        rep.line(f"{v:<13}" + "".join(f"{n[a].get(v, 0):>9.2f}" for a in c.ARMS))
    rep.line(f"{'together':<13}" + "".join(f"{n[a].sum():>9.2f}" for a in c.ARMS))


def report(tabs, treat, ind, pts, path, mc):
    rep = c.Report(path, "a03 – Intervals ready for KarmaLego (TRAIN only)", mc)
    size = pts["group"].value_counts()
    rep.line(f"Patients: {size['case']:,} cases, {size['control']:,} controls. Window [t0-15h, t0-3h).")
    rep.line("Descriptive only: no tests, not adjusted for severity.")
    rep.line("Checks passed: TRAIN only, all intervals inside the window, no overlap within a variable.")
    rep.h("Measurement indicators")
    for k in ("LACT_MEASURED", "ART_LINE"):
        rep.line(f"{k:<14} " + " | ".join(f"{g}s {rep.pct(ind.loc[ind['group'] == g, k].sum(), size[g])}" for g in size.index[::-1]))
    cell = lambda k, n: f"<{mc}" if 0 < k < mc else f"{100 * k / n:.1f}"  # noqa: E731
    rep.h("Intervals per patient: median (p10 - p90)")
    rep.line(f"{'':<20}" + "".join(f"{w:>16}" for w in c.WIDTHS))
    for arm in c.ARMS:
        for g in ("case", "control"):
            q = [pts.loc[pts["group"] == g, "subject_id"].map(x.groupby("subject_id").size()).fillna(0)
                 for x in (tabs[arm, w] for w in c.WIDTHS)]
            rep.line(f"{f'arm {arm}, {g}s':<20}" + "".join(f"{f'{n.median():.0f} ({n.quantile(.1):.0f} - {n.quantile(.9):.0f})':>16}" for n in q))
    per_concept(rep, tabs, pts)
    for arm, name in c.ARMS.items():
        rep.h(f"Arm {arm} – {name}: patients with each concept (%), cases / controls | median hours (main width)")
        rep.line(f"{'':<20}" + "".join(f"{w:>16}" for w in c.WIDTHS) + f"{'hours':>8}")
        who = {w: tabs[arm, w].drop_duplicates(["subject_id", "concept"]).groupby(["concept", "group"]).size() for w in c.WIDTHS}
        main_tab = tabs[arm, c.MAIN_WIDTH]
        for kind in ("state", "trend"):
            for con in sorted(set().union(*(tabs[arm, w].loc[tabs[arm, w]["kind"] == kind, "concept"] for w in c.WIDTHS))):
                q = main_tab[main_tab["concept"] == con]
                dur = f"{(q['end_h'] - q['start_h']).median():.1f}" if q["subject_id"].nunique() >= mc else "-"
                cols = list(c.WIDTHS) if kind == "state" else [c.MAIN_WIDTH]
                rep.line(f"{con:<20}" + "".join(f"{cell(who[w].get((con, 'case'), 0), size['case']) + ' / ' + cell(who[w].get((con, 'control'), 0), size['control']):>16}" for w in cols)
                         + " " * 16 * (len(c.WIDTHS) - len(cols)) + f"{dur:>8}")
    rep.line("")
    rep.line("BELOW / ABOVE = below / above what is expected (the lower and the upper third), not necessarily abnormal.")
    rep.h("Treatments - for the model only, NOT in the patterns: patients (%), cases / controls | intervals per patient")
    for con, q in treat.groupby("concept"):
        k = q.drop_duplicates("subject_id")["group"].value_counts()
        rep.line(f"{con:<20}{cell(k.get('case', 0), size['case']) + ' / ' + cell(k.get('control', 0), size['control']):>16}{len(q) / len(pts):>9.2f}")
    rep.save()


def selftest():
    t0 = pd.Timestamp("2150-01-02")
    H = pd.Timedelta(hours=1)
    pts = pd.DataFrame({"subject_id": [1, 2], "group": ["case", "control"], "t0": t0, "win_start": [-9.0, -7.0]})
    rows = [(1, "VASOPRESSOR", -20, -8), (1, "VASOPRESSOR", -2, 0), (1, "FLUID_BOLUS", -6, -6), (1, "FLUID_BOLUS", -5, -5),
            (1, "TRANSFUSION", -3.5, -3.5), (2, "FLUID_BOLUS", -7.5, -7.5), (2, "VASOPRESSOR", -7.5, -7), (2, "DOBUTAMINE", -6, -5),
            (2, "RATE_CONTROL", -5, -4.98), (2, "INVASIVE_VENT", -20, -4), (1, "VASO_UP", -6, -6), (1, "VASO_UP", -5.5, -5.5)]
    tr = pd.DataFrame([(s, k, t0 + a * H, t0 + b * H) for s, k, a, b in rows], columns=["subject_id", "concept", "start", "end"])
    got = [tuple(r) for r in treatments(tr, pts).round(3).itertuples(index=False)]
    assert got == [(1, "FLUID_BOLUS", -6, -4), (1, "TRANSFUSION", -3.5, -3), (1, "VASOPRESSOR", -9, -8), (1, "VASO_UP", -6, -4.5),
                   (2, "FLUID_BOLUS", -7, -6.5), (2, "INVASIVE_VENT", -7, -4), (2, "RATE_CONTROL", -5, -4)], got
    ok = pd.DataFrame([(1, "case", "state", "HR_ABOVE", -9, -7), (1, "case", "trend", "HR_INC", -9, -5),
                       (1, "case", "state", "HR_WITHIN", -7, -3)], columns=COLS)
    check(ok, pts)
    for bad in (ok.assign(end_h=[-6, -5, -3]), ok.assign(end_h=[-7, -5, -2]), ok.assign(subject_id=9),
                ok.assign(concept=["HB_BELOW", "HR_INC", "HR_WITHIN"])):
        try:
            check(bad, pts)
        except AssertionError:
            continue
        raise SystemExit("a03 check did not catch a bad table")
    iv = pd.DataFrame([(1, "MAP_DEC", -9, -6), (1, "SBP_DEC", -7, -5), (1, "DBP_INC", -6, -5.5), (1, "MAP_BELOW", -9, -8), (1, "SBP_BELOW", -8, -7), (1, "MAP_WITHIN", -7, -5),
                       (1, "HR_INC", -8, -6), (2, "SBP_ABOVE", -6, -4), (2, "DBP_BELOW", -5, -4)], columns=["subject_id", "concept", "start_h", "end_h"])
    trend = iv["concept"].str.endswith(("_INC", "_DEC"))
    x = pattern_table(iv[~trend], iv[trend], pts)
    got = sorted(x[["subject_id", "kind", "concept", "start_h", "end_h"]].itertuples(index=False, name=None))
    assert got == [(1, "state", "BP_BELOW", -9, -7), (1, "trend", "BP_DEC", -9, -6), (1, "trend", "BP_DEC", -5.5, -5), (1, "trend", "HR_INC", -8, -6), (2, "state", "BP_ABOVE", -6, -5)], got
    check(x, pts)
    print("a03 self-test passed (synthetic data).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    pts = c.load_train(paths)
    wv = c.window_values(c.load_measurements(paths, pts), pts)
    treat = assemble({"treatment": treatments(pd.concat([pd.read_parquet(loc / f"{n}.parquet") for n in ("clean_treatments", "clean_treatments_new")], ignore_index=True), pts)}, pts)
    check(treat, pts)
    treat.to_parquet(loc / "a_treatments.parquet", index=False)
    states, trends = pd.read_parquet(loc / "a_states.parquet"), pd.read_parquet(loc / "a_trends.parquet")
    tabs = {}
    for arm in c.ARMS:
        for w in c.WIDTHS:
            x = tabs[arm, w] = pattern_table(states[(states["arm"] == arm) & (states["width"] == w)], trends, pts)
            check(x, pts)
            x.to_parquet(loc / f"a_intervals_{arm}_{w}.parquet", index=False)
    ind = pts[["subject_id", "group"]].copy()
    ind["LACT_MEASURED"] = ind["subject_id"].isin(wv.loc[wv["variable"] == "Lactate", "subject_id"])
    ind["ART_LINE"] = ind["subject_id"].isin(wv.loc[wv["arterial"].astype(bool), "subject_id"])
    ind.to_parquet(loc / "a_indicators.parquet", index=False)
    report(tabs, treat, ind, pts, paths["rep"] / "a03_intervals.txt", mc)


if __name__ == "__main__":
    main()

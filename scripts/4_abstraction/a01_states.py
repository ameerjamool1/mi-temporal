"""
a01 – STATE intervals: BELOW / WITHIN / ABOVE the reference range, arms P and F, thirds (TRAIN only).

  1  Hourly points; value < lo = BELOW, value > hi = ABOVE, otherwise WITHIN (limits are inside).
     SpO2 has no ABOVE. AF is yes / no: the state is called AF.
  2  Hourly variables: an interval needs >= 2 consecutive points in the same state, <= 2 h apart.
     URINE / Temp: one point is enough.
  3  A value holds until the next point, at most until its validity ends or the window closes (t0-3h).
  4  No valid value -> no interval. Missing is never WITHIN.
  Hb, Lactate, Shock Index and AF are not in the patterns: they are only simple numbers for the model.

Inputs : data_local/{cohort.csv, split.csv, clean_window.parquet, clean_window_new.parquet, a_ranges.parquet}
Output : data_local/a_states.parquet   subject_id, arm, width, variable, concept, start_h, end_h – NEVER share
         reports/4_abstraction/a01_states.txt
Run from the project folder:  python scripts/4_abstraction/a01_states.py [--selftest]
"""
import argparse

import numpy as np
import pandas as pd

import a_common as c

NAMES = np.array(["BELOW", "WITHIN", "ABOVE"])


def label_points(p, rng):
    """rng: one row per patient and variable (one arm, one width). Yes / no variables need no range."""
    yes_no = p[p["variable"].isin(c.YES_NO)][["subject_id", "variable"]].drop_duplicates().assign(lo=0.0, hi=0.5)
    rng = pd.concat([x for x in (rng[["subject_id", "variable", "lo", "hi"]], yes_no) if len(x)], ignore_index=True)
    p = p.merge(rng[["subject_id", "variable", "lo", "hi"]], on=["subject_id", "variable"], how="left")
    assert p["lo"].notna().all(), "a measurement has no range"
    p["state"] = np.where(p["value"] < p["lo"], "BELOW", np.where(p["value"] > p["hi"], "ABOVE", "WITHIN"))
    p.loc[p["variable"].isin(c.NO_ABOVE) & (p["state"] == "ABOVE"), "state"] = "WITHIN"
    return p.sort_values(["subject_id", "variable", "hour"]).reset_index(drop=True)


def intervals(p):
    """p: labelled points. Returns (intervals, number of vital points left out as single)."""
    g = p.groupby(["subject_id", "variable"])
    p = p.assign(end=np.fmin(p["valid_to"], g["t"].shift(-1)))
    p = p[p["end"] > p["t"]].reset_index(drop=True)       # carried value replaced at once by a new one
    g = p.groupby(["subject_id", "variable"])
    slow = p["variable"].isin(c.SLOW)
    prev_state, prev_hour, prev_end = g["state"].shift(), g["hour"].shift(), g["end"].shift()
    joined = (p["state"] == prev_state) & np.where(slow, prev_end >= p["t"] - c.EPS,
                                                   p["hour"] - prev_hour <= c.MAX_GAP_H)
    p["run"] = (~joined).cumsum()
    iv = p.groupby("run").agg(subject_id=("subject_id", "first"), variable=("variable", "first"),
                              state=("state", "first"), start_h=("t", "min"), end_h=("end", "max"), n=("t", "size"))
    keep = (iv["n"] >= 2) | iv["variable"].isin(c.SLOW)
    single = iv.loc[~keep].groupby("variable").size()
    iv = iv[keep].reset_index(drop=True)
    iv["concept"] = iv["variable"].str.upper() + "_" + iv["state"]
    iv["concept"] = iv["concept"].replace({f"{v}_ABOVE": v for v in c.YES_NO})
    return iv[["subject_id", "variable", "concept", "start_h", "end_h"]], single


def selftest():
    def run(var, hours, vals, lo=60, hi=100, ws=-9.0, carried=()):
        wv = pd.DataFrame({"subject_id": 1, "variable": var, "value": np.array(vals, float), "win_start": ws,
                           "t": np.array(hours, float), "carried": [h in carried for h in hours]})
        r = pd.DataFrame({"subject_id": [1], "variable": [var], "lo": [lo], "hi": [hi]})
        iv, _ = intervals(label_points(c.hourly_points(wv), r))
        return [(a.split("_")[1], round(s, 3), round(e, 3)) for a, s, e in zip(iv["concept"], iv["start_h"], iv["end_h"])]
    # one odd hour gives no interval and splits WITHIN; limits belong to WITHIN
    assert run("HR", [-9, -8, -7, -6, -5, -4], [60, 100, 120, 80, 80, 80]) == [("WITHIN", -9, -7), ("WITHIN", -6, -3)]
    # two hours above; one missed hour is bridged; three hours apart is not
    assert run("HR", [-9, -7, -4], [110, 110, 110]) == [("ABOVE", -9, -5)]
    # nothing measured late in the window -> validity ends the interval, no filling in
    assert run("HR", [-9, -8], [80, 80]) == [("WITHIN", -9, -6)]
    # dense sampling inside one hour is one point
    assert run("HR", [-9, -8.9, -8.8, -8.7], [120] * 4) == []
    # window that starts with the ICU stay
    assert run("HR", [-7.2, -6.5], [120, 120], ws=-7.3) == [("ABOVE", -7.3, -5)]
    # SpO2 never ABOVE
    assert run("SpO2", [-9, -8], [100, 100], 92, 99) == [("WITHIN", -9, -6)]
    # slow variables: carried value, expiry, one point enough
    assert run("Hb", [-20, -5.5], [7, 9], 8, 14, carried=(-20,)) == [("BELOW", -9, -6), ("WITHIN", -6, -3)]
    assert run("Temp", [-12], [39], 36, 38, carried=(-12,)) == [("ABOVE", -9, -7)]
    # yes / no variable: two hours of AF, then sinus rhythm; no range is given
    wv = pd.DataFrame({"subject_id": 1, "variable": "AF", "value": [1., 1., 0., 0.], "win_start": -9.0, "t": [-9., -8., -7., -6.], "carried": False})
    iv = intervals(label_points(c.hourly_points(wv), pd.DataFrame(columns=["subject_id", "variable", "lo", "hi"])))[0]
    assert list(zip(iv["concept"], iv["start_h"], iv["end_h"])) == [("AF", -9, -7), ("AF_WITHIN", -7, -4)]
    # urine: one value is enough and holds 4 h
    assert run("URINE", [-8], [10], 30, 200) == [("BELOW", -8, -4)]
    # a carried value that is replaced in the first hour leaves no empty interval
    assert run("Hb", [-12, -8.5], [7, 9], 8, 14, carried=(-12,)) == [("WITHIN", -9, -3)]
    print("a01 self-test passed (synthetic data).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    paths, mc = c.load_paths()
    pts = c.load_train(paths)
    rng = pd.read_parquet(paths["data_local"] / "a_ranges.parquet")
    p = c.hourly_points(c.window_values(c.load_measurements(paths, pts), pts))
    p = p[p["variable"].isin(c.PATTERN_VARS)].reset_index(drop=True)
    rep = c.Report(paths["rep"] / "a01_states.txt", "a01 – State intervals (TRAIN only)", mc)
    out, labels, single = [], {}, {}
    for arm in c.ARMS:
        for w in c.WIDTHS:
            lp = label_points(p, rng[(rng["arm"] == arm) & (rng["width"] == w)])
            labels[arm, w] = lp["state"]
            iv, single[arm, w] = intervals(lp)
            out.append(iv.assign(arm=arm, width=w))
    size = p["variable"].value_counts()
    for arm, name in c.ARMS.items():
        for state in ("WITHIN", "BELOW", "ABOVE"):
            rep.h(f"Arm {arm} – {name}: hourly points {state} (% of the points)")
            rep.line(f"{'variable':<13}{'points':>8}" + "".join(f"{w:>9}" for w in c.WIDTHS))
            for var in c.PATTERN_VARS:
                k = [int(((p["variable"] == var) & (labels[arm, w] == state)).sum()) for w in c.WIDTHS]
                rep.line(f"{var:<13}{rep.n(size[var]):>8}" + "".join(f"{(f'<{mc}' if 0 < q < mc else f'{100 * q / size[var]:.1f}'):>9}" for q in k))
    rep.h("Hourly variables: points left without an interval because they stand alone (main width)")
    for var in (v for v in c.PATTERN_VARS if v not in c.SLOW):
        rep.line(f"{var:<13} " + " | ".join(f"arm {a}: {rep.pct(single[a, c.MAIN_WIDTH].get(var, 0), size[var])}" for a in c.ARMS))
    rep.h("Points whose state differs between arm P and arm F (%)")
    rep.line(f"{'':<13}" + "".join(f"{w:>9}" for w in c.WIDTHS))
    for var in (v for v in c.PATTERN_VARS if v not in c.YES_NO):
        k = [int(((p["variable"] == var) & (labels["P", w] != labels["F", w])).sum()) for w in c.WIDTHS]
        rep.line(f"{var:<13}" + "".join(f"{(f'<{mc}' if 0 < q < mc else f'{100 * q / size[var]:.1f}'):>9}" for q in k))
    pd.concat(out, ignore_index=True).to_parquet(paths["data_local"] / "a_states.parquet", index=False)
    rep.save()


if __name__ == "__main__":
    main()

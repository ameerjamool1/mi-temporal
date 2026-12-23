"""
a02 – TREND intervals: INC / DEC / STABLE (TRAIN only). Same for both arms and all range widths.
Variables, limits and gaps: a_common.SIG_CHANGE and GAP_H. Temp and AF have no trend.

Based on the Trend abstraction of Sheetrit et al., KDD 2019 (Algorithm 2):
  1  Split the points where two neighbours are too far apart (2 h; urine 4 h, because a urine record is the
     volume since the previous record and a gap hides nothing).
  2  Keep only the turning points (where the direction changes) and the two ends.
  3  Between two turning points: change > sigValue = INC / DEC.
  4  Neighbouring small changes are taken together. Net change > sigValue = INC / DEC (slow drift);
     otherwise >= 2 h = STABLE; shorter = added to the interval before it (none before it: no interval).
Step 4 is OUR ADAPTATION. In the paper each small piece is judged alone (tStable = 1 h for vitals).
With hourly data and tStable = 2 h, a steady patient with a normal zig-zag (80, 82, 81, 83 ...)
would otherwise never be STABLE.
sigValue = about the 90th percentile of the ordinary change in TRAIN controls (OUR values; the paper's are
kept in a_common.SIG_CHANGE_LAB). SpO2 has a trend here; in the paper it has none.
Only values measured INSIDE the window are used.

Inputs : data_local/{cohort.csv, split.csv, clean_window.parquet, clean_window_new.parquet}
Output : data_local/a_trends.parquet   subject_id, variable, concept, start_h, end_h – NEVER share
         reports/a_abstraction/a02_trends.txt
Run from the project folder:  python scripts/a_abstraction/a02_trends.py [--selftest]
"""
import argparse

import numpy as np
import pandas as pd

import a_common as c


def trend_segments(hours, values, sig, gap=c.MAX_GAP_H):
    """Returns [label, first hour, last hour] for one patient and variable (hours sorted)."""
    h, v = np.asarray(hours, float), np.asarray(values, float)
    out = []
    for part in np.split(np.arange(len(h)), np.where(np.diff(h) > gap)[0] + 1):
        if len(part) < 2:
            continue
        ph, pv = h[part], v[part]
        d = np.sign(np.diff(pv))
        e = np.r_[0, np.where(d[1:] != d[:-1])[0] + 1, len(part) - 1]        # turning points + ends
        seg, small = [], None

        def close(small):
            if small is None:
                return
            i, j = small
            change = pv[j] - pv[i]
            if abs(change) > sig:
                seg.append(["INC" if change > 0 else "DEC", ph[i], ph[j]])
            elif ph[j] - ph[i] >= c.T_STABLE_H:
                seg.append(["STABLE", ph[i], ph[j]])
            elif seg:
                seg[-1][2] = ph[j]

        for i, j in zip(e[:-1], e[1:]):
            change = pv[j] - pv[i]
            if abs(change) <= sig:
                small = (small[0], j) if small else (i, j)
            else:
                close(small)
                small = None
                seg.append(["INC" if change > 0 else "DEC", ph[i], ph[j]])
        close(small)
        merged = []
        for s in seg:
            if merged and merged[-1][0] == s[0] and merged[-1][2] == s[1]:
                merged[-1][2] = s[2]
            else:
                merged.append(s)
        out += merged
    return out


def build(p):
    rows = []
    for (sid, var), g in p[p["variable"].isin(c.SIG_CHANGE)].groupby(["subject_id", "variable"]):
        ws = g["win_start"].iloc[0]
        for lab, a, b in trend_segments(g["hour"], g["value"], c.SIG_CHANGE[var], c.GAP_H[var]):
            rows.append((sid, var, f"{var.upper()}_{lab}", max(a, ws), b))
    x = pd.DataFrame(rows, columns=["subject_id", "variable", "concept", "start_h", "end_h"])
    return x[x["end_h"] > x["start_h"]].reset_index(drop=True)


def selftest():
    h = [-9, -8, -7, -6, -5, -4]
    t = lambda v, hh=h, s=10: trend_segments(hh, v, s)  # noqa: E731
    assert t([80, 85, 92, 100, 110, 120]) == [["INC", -9, -4]]
    assert t([80, 82, 81, 83, 80, 82]) == [["STABLE", -9, -4]]                    # zig-zag
    assert t([80, 84, 83, 88, 87, 92]) == [["INC", -9, -4]]                       # slow drift
    assert t([80, 100, 100, 100, 100, 80]) == [["INC", -9, -8], ["STABLE", -8, -5], ["DEC", -5, -4]]
    assert t([80, 90, 80, 90, 80, 90]) == [["STABLE", -9, -4]]                    # exactly 10 is not > 10
    assert t([80, 95, 94, 110, 111, 112]) == [["INC", -9, -4]]                    # short dip is smoothed
    assert t([80, 95], [-9, -6]) == [] and t([80], [-9]) == []                    # gap > 2 h; one point
    assert t([80, 82], [-9, -8]) == []                                            # too short for STABLE
    assert trend_segments([-9, -5], [40, 300], 130, 4) == [["INC", -9, -5]] and trend_segments([-9, -5], [40, 300], 130, 3) == []
    print("a02 self-test passed (synthetic data).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    paths, mc = c.load_paths()
    pts = c.load_train(paths)
    wv = c.window_values(c.load_measurements(paths, pts), pts)
    p = c.hourly_points(wv[~wv["carried"]])
    tr = build(p)
    tr.to_parquet(paths["data_local"] / "a_trends.parquet", index=False)
    rep = c.Report(paths["rep"] / "a02_trends.txt", "a02 – Trend intervals (TRAIN only)", mc)
    ctrl = set(pts.loc[pts["group"] == "control", "subject_id"])
    rep.h("Is the threshold above the ordinary change between neighbours? (controls, within the allowed gap)")
    for var, sig in c.SIG_CHANGE.items():
        g = p[(p["variable"] == var) & p["subject_id"].isin(ctrl)]
        if g.empty:
            continue
        by = g.groupby("subject_id")
        d = by["value"].diff().abs()[by["hour"].diff() <= c.GAP_H[var]]
        rep.line(f"{var:<12} threshold > {sig:<4} | change median {d.median():.3g}, p75 {d.quantile(.75):.3g}, "
                 f"p90 {d.quantile(.9):.3g} | above the threshold {rep.pct((d > sig).sum(), len(d))}")
    rep.h("Patients with at least one trend interval")
    for var in c.SIG_CHANGE:
        if var in c.VARIABLES:
            rep.line(f"{var:<12} {rep.pct(tr.loc[tr['variable'] == var, 'subject_id'].nunique(), len(pts))}")
    rep.save()


if __name__ == "__main__":
    main()

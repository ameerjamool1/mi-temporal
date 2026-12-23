"""
a00 – Reference ranges for the two abstraction arms, every patient with EQUAL WEIGHT (TRAIN only).

  Arm P (PeerNorm): percentiles of the patient's own peer group (x10).
  Arm F (fixed)   : percentiles of all TRAIN controls – one range for everyone.
  Range           : thirds, percentiles 33.3 and 66.7 (a_common.WIDTHS).
  Weight          : a peer with n values gives each of them weight 1/n, so a densely measured
                    peer does not count more.
  No peer has a value: the fixed range is used and the row is flagged.
  AF is yes / no and has no range.

Inputs : data_local/{cohort.csv, split.csv, clean_window.parquet, clean_window_new.parquet, x10_peer_groups.parquet}
Output : data_local/a_ranges.parquet      subject_id, variable, arm, width, lo, hi, n_peers, source – NEVER share
         reports/a_abstraction/a00_ranges.txt
Run from the project folder:  python scripts/a_abstraction/a00_ranges.py [--selftest]
"""
import argparse

import numpy as np
import pandas as pd

import a_common as c


def weighted_percentile(values, weights, qs):
    """Percentiles of a weighted sample: each value sits at the middle of its own weight,
    linear interpolation in between."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    return np.interp(np.asarray(qs) / 100, (np.cumsum(w) - w / 2) / w.sum(), v)


def limits(arrays):
    """arrays: one array of values per peer. All percentiles of c.WIDTHS, every peer weighted equally."""
    return weighted_percentile(np.concatenate(arrays), np.concatenate([np.full(len(a), 1 / len(a)) for a in arrays]),
                               [q for w in c.WIDTHS.values() for q in w])


def build(wv, pts, groups):
    controls = set(pts.loc[pts["group"] == "control", "subject_id"])
    rows = []
    for var in (v for v in c.VARIABLES if v not in c.YES_NO):
        by = {s: g.to_numpy() for s, g in wv[wv["variable"] == var].groupby("subject_id")["value"]}
        lib = [a for s, a in by.items() if s in controls]
        fixed = limits(lib)
        for sid, peers in zip(groups["subject_id"], groups["control_ids"]):
            peers = list(peers)
            assert sid not in peers and set(peers) <= controls, "wrong peer in a group"
            arr = [by[p] for p in peers if p in by]
            for arm, lim, n, src in (("P", limits(arr) if arr else fixed, len(arr), "group" if arr else "fixed"), ("F", fixed, len(lib), "fixed")):
                rows += [(sid, var, arm, w, lim[2 * i], lim[2 * i + 1], n, src) for i, w in enumerate(c.WIDTHS)]
    return pd.DataFrame(rows, columns=["subject_id", "variable", "arm", "width", "lo", "hi", "n_peers", "source"])


def report(rng, wv, pts, path, min_cell):
    rep = c.Report(path, "a00 – Reference ranges, equal weight per patient (TRAIN only)", min_cell)
    rep.line("Window [t0-15h, t0-3h). Arm P: median of the personal limits.")
    n, ctrl = len(pts), set(pts.loc[pts["group"] == "control", "subject_id"])
    for arm, name in c.ARMS.items():
        rep.h(f"Arm {arm} – {name}")
        rep.line(f"{'':<13}" + "".join(f"{w:>18}" for w in c.WIDTHS))
        m = rng[rng["arm"] == arm].groupby(["variable", "width"])[["lo", "hi"]].median()
        for var in (v for v in c.VARIABLES if v not in c.YES_NO):
            rep.line(f"{var:<13}" + "".join(f"{f'{m.lo[var, w]:.4g} - {m.hi[var, w]:.4g}':>18}" for w in c.WIDTHS))
    rep.h("How personal are the ranges, and on how many peers do they stand? (arm P, main width)")
    p = rng[(rng["arm"] == "P") & (rng["width"] == c.MAIN_WIDTH)]
    for var, g in p.groupby("variable"):
        rep.line(f"{var:<13} lower limit p10-p90 over patients {g['lo'].quantile(.1):.4g} - {g['lo'].quantile(.9):.4g} | upper "
                 f"{g['hi'].quantile(.1):.4g} - {g['hi'].quantile(.9):.4g} | fewer than 5 peers with data {rep.pct((g['n_peers'] < 5).sum(), n)}"
                 f" | fixed range used {rep.pct((g['source'] == 'fixed').sum(), n)}")
    rep.h("Shape in controls: p5 / p25 / p50 / p75 / p95")
    for var in (v for v in c.VARIABLES if v not in c.YES_NO):
        v = wv.loc[(wv["variable"] == var) & wv["subject_id"].isin(ctrl), "value"]
        rep.line(f"{var:<13} {' / '.join(f'{i:.4g}' for i in np.percentile(v, [5, 25, 50, 75, 95]))} | skewness {v.skew():.2f}")
    rep.save()


def selftest():
    # equal weights: every peer counts once, however often it was measured
    dense, sparse = np.full(1000, 50.0), [np.array([100.0]) for _ in range(9)]
    lim = limits([dense, *sparse])
    assert lim[0] == lim[1] == 100
    assert weighted_percentile([50.0] * 1000 + [100.0] * 9, np.ones(1009), [90])[0] == 50   # unweighted differs
    assert np.allclose(weighted_percentile([1, 2, 3, 4], [1] * 4, [50]), 2.5)
    few, many = [np.arange(30.), np.arange(100., 130.)], [np.repeat(np.arange(30.), 20), np.arange(100., 130.)]
    assert np.allclose(limits(few), limits(many), atol=.6) and limits(few)[0] < 30 and limits(few)[1] >= 100
    # each range lies inside the wider one; the patient itself is never its own peer
    pts = pd.DataFrame({"subject_id": [1, 2, 3, 4], "group": ["case"] + ["control"] * 3})
    groups = pd.DataFrame({"subject_id": [1, 2, 3, 4], "control_ids": [[2, 3, 4], [3, 4], [2, 4], [2, 3]]})
    r = np.random.default_rng(3)
    wv = pd.DataFrame([(s, v, 50 + 10 * s + r.normal(0, 9)) for s in (1, 2, 3, 4) for v in c.VARIABLES for _ in range(6)], columns=["subject_id", "variable", "value"])
    t = build(wv, pts, groups)
    lo, hi = (t.pivot(index=["subject_id", "variable", "arm"], columns="width", values=k)[list(c.WIDTHS)].to_numpy() for k in ("lo", "hi"))
    assert (np.diff(lo, axis=1) >= 0).all() and (np.diff(hi, axis=1) <= 0).all() and "AF" not in set(t["variable"])
    print("a00 self-test passed (synthetic data).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    paths, mc = c.load_paths()
    pts = c.load_train(paths)
    groups = pd.read_parquet(paths["data_local"] / "x10_peer_groups.parquet")
    assert set(groups["subject_id"]) == set(pts["subject_id"]), "x10 patients differ from TRAIN"
    wv = c.window_values(c.load_measurements(paths, pts), pts)
    rng = build(wv, pts, groups)
    assert rng[["lo", "hi"]].notna().all().all() and (rng["lo"] <= rng["hi"]).all()
    rng.to_parquet(paths["data_local"] / "a_ranges.parquet", index=False)
    report(rng, wv, pts, paths["rep"] / "a00_ranges.txt", mc)


if __name__ == "__main__":
    main()

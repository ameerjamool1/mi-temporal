"""
VERSION 2 (24.12.2026): every comparison is made between patients who STARTED THE SAME WAY (first troponin normal or high) and
have a similar window length; Mantel-Haenszel joins the answers into one. In the models start x length is a group. The two
halves have equal shares of both starts.

b02 – Which stories hold? Takes the search of b01 further, by rules fixed on 23.12.2026 before the results
(experiments x3-x5). TRAIN only; the TEST patients stay closed. Everything counts WHO STARTED FIRST, as in b01.

PART A  search in the main range (thirds, 33-67) and, only to see whether a story depends on the range, in six others,
  with PeerNorm (P) and the fixed range (F), three times: everything / without urine / without patients with chronic
  kidney disease (it causes both low urine and a high troponin).
  REAL    1  a story (b01): three different concepts, or two with a clear order; at least 5% of the cases have it
          2  found in one random half of the patients (one-sided p < 0.01, at most the 100 strongest), confirmed in the
             other half (false discovery rate 5%, over all runs together)
          3  more than its parts: next to its single intervals the story itself still points to injury (p < 0.05)
  STRONG  real in at least 3 of the 7 ranges. Stories of rising / falling only do not depend on the range: not counted.
  All comparisons are made between patients with a similar window length (Mantel-Haenszel).
PART B  every strong story against four questions, in all TRAIN patients:
  SEVERITY  with ventilation, sedation, vasopressor, highest lactate (and whether measured), chronic kidney disease,
            age, hours in the ICU and window length made equal: odds ratio >= 1.5 and one-sided p < 0.01
  ONSET     only intervals whose beginning was SEEN (the variable was measured before): odds ratio >= 1.5 and p < 0.05;
            fewer than 20 patients = 'few', no answer
  ORDER     among patients who had all its parts in any order: this order against the others, p < 0.05
  REVERSE   the opposite order, for information
FINDING = passes SEVERITY and ONSET.   ORDER MATTERS = a finding that also passes ORDER.
The stories were chosen in the same patients, so their numbers are a little too good. The TEST set is the final proof.

Inputs : data_local/{cohort.csv, split.csv, clean_window*.parquet, clean_treatments*.parquet, x10_peer_groups.parquet,
         similarity_features.parquet}
Outputs: data_local/b_stories.csv    the strong stories with all answers   (aggregate per story, but keep it local)
         reports/5_karmalego/b02_stories.txt   aggregate, OK to share
Run after b01 (about one minute).   --selftest  only the self-test
"""
import argparse
import sys
import time
from collections import Counter
from math import erfc, exp, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "4_abstraction")]
import a_common as c  # noqa: E402
import a00_ranges as a00  # noqa: E402
import a01_states as a01  # noqa: E402
import a02_trends as a02  # noqa: E402
import a03_intervals_report as a03  # noqa: E402
import b01_karmalego as b  # noqa: E402

RANGES = {"33-67": (100 / 3, 200 / 3), "10-90": (10, 90), "15-85": (15, 85), "20-80": (20, 80), "25-75": (25, 75), "30-70": (30, 70), "40-60": (40, 60)}
MAIN, STRONG = "33-67", 3
SUPPORT, P_FOUND, MOST, FDR, P_PARTS, SEED = 0.05, 0.01, 100, 0.05, 0.05, 2026
VERSIONS = {"all": "everything", "no urine": "without urine", "no CKD": "without chronic kidney disease"}
MIN_ODDS, P_SEVERITY, P_ONSET, P_ORDER, FEW = 1.5, .01, .05, .05, 20


# ---------------------------------------------------------------- statistics
def p_upper(z):
    return .5 * erfc(z / sqrt(2))


def length_groups(pts):
    """Groups of patients with the same start and a similar number of hours in the window (3-6, 6-9, 9-12, full)."""
    h = c.WIN_END - pts["win_start"].to_numpy()
    full = h >= c.WIN_END - c.WIN_START - 1e-6
    length = np.where(full, 99, np.minimum((h // 3).astype(int), 3))
    return length + 100 * (pts["begins"] == "high").to_numpy() if "begins" in pts else length


def mantel_haenszel(has, y, group):
    """-> z (> 0 = more frequent in cases), common odds ratio. Compared only inside the groups."""
    d = v = r = s = 0.
    for g in np.unique(group):
        m = group == g
        n, n1, k = m.sum(), y[m].sum(), has[m].sum()
        if n < 2:
            continue
        a = (has[m] & (y[m] == 1)).sum()
        d += a - n1 * k / n
        v += n1 * (n - n1) * k * (n - k) / (n * n * (n - 1))
        r += a * (n - n1 - k + a) / n
        s += (n1 - a) * (k - a) / n
    return (d / sqrt(v) if v > 0 else 0.), (r / s if s > 0 else np.inf)


def beyond_parts(has, parts, y, group):
    """z of the story in a logistic model that already holds its single intervals and the window length."""
    X = [np.ones(len(y)), has.astype(float)] + [(group == g).astype(float) for g in np.unique(group)[1:]] + [q.astype(float) for q in parts.T]
    X = np.column_stack(X)
    w, ridge = np.zeros(X.shape[1]), np.diag([0.] + [1e-2] * (X.shape[1] - 1))
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge
        step = np.linalg.solve(H, X.T @ (y - p) - ridge @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w[1] / sqrt(np.linalg.inv(H)[1, 1])


def logistic(has, Z, y):
    """Story + covariates Z (no constant). -> odds ratio of the story, z."""
    Z = Z[:, Z.std(axis=0) > 0]
    X = np.column_stack([np.ones(len(y)), has.astype(float), (Z - Z.mean(axis=0)) / Z.std(axis=0)])
    w, ridge = np.zeros(X.shape[1]), np.diag([0.] + [1e-2] * (X.shape[1] - 1))
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge
        step = np.linalg.solve(H, X.T @ (y - p) - ridge @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return exp(w[1]), w[1] / sqrt(np.linalg.inv(H)[1, 1])


def benjamini_hochberg(p, q):
    p = np.asarray(p, float)
    if not len(p):
        return np.zeros(0, bool)
    o = np.argsort(p)
    ok = np.flatnonzero(p[o] <= q * np.arange(1, len(p) + 1) / len(p))
    out = np.zeros(len(p), bool)
    out[o[:ok[-1] + 1 if len(ok) else 0]] = True
    return out


def halves(pts):
    """True = first half. Random, inside cases / controls and groups of window length."""
    rng, first = np.random.default_rng(SEED), np.zeros(len(pts), bool)
    for _, i in pd.Series(range(len(pts))).groupby([pts["group"].to_numpy(), length_groups(pts)]):
        i = rng.permutation(i.to_numpy())
        first[i[:len(i) // 2 + int(len(i) % 2 and rng.random() < .5)]] = True
    return first


# ---------------------------------------------------------------- the search
def frequent_cases(iv, pts, gap):
    """Keys of the patterns that at least SUPPORT of the cases in pts have."""
    db = b.Database(iv, pts, (), gap)
    need = b.min_patients(db.is_case.sum(), SUPPORT)
    keep = lambda prefix, code, n1, n0: n1 >= need  # noqa: E731
    return [b.make_key(*b._decode(p, db.names)) for p, _ in b._search(db, keep, b.MAX_SIZE)]


def presence(iv, pts, keys, gap):
    M = np.zeros((len(pts), len(keys)), bool)
    if keys:
        f = b.count_patterns(iv, pts, keys, gap)
        M[pd.Index(pts["subject_id"]).get_indexer(f["subject_id"]), f["pattern_id"]] = True
    return M


def stories(iv, pts, first):
    """-> table of the stories found in the first half, and how many were looked at."""
    y, group, gap = (pts["group"] == "case").to_numpy().astype(int), length_groups(pts), c.WIN_END - c.WIN_START
    keys = [k for k in frequent_cases(iv, pts[first], gap) if b.is_story(k)]
    M = presence(iv, pts, keys, gap)
    z = np.array([mantel_haenszel(M[first, k], y[first], group[first])[0] for k in range(len(keys))])
    good = [k for k in np.argsort(-z, kind="stable") if p_upper(z[k]) < P_FOUND and M[y == 1, k].mean() >= SUPPORT][:MOST]
    single = sorted({q for k in good for q in b.split_key(keys[k])[0]})
    S = presence(iv, pts, [q + ":" for q in single], gap)
    rows = []
    for k in good:
        con = sorted(set(b.split_key(keys[k])[0]))
        z2, _ = mantel_haenszel(M[~first, k], y[~first], group[~first])
        zp = beyond_parts(M[~first, k], S[~first][:, [single.index(q) for q in con]], y[~first], group[~first])
        rows.append((keys[k], len({b.variable_of(q) for q in con}), int(M[y == 1, k].sum()), int(M[y == 0, k].sum()), mantel_haenszel(M[:, k], y, group)[1],
                     z[k], z2, p_upper(z2), zp, p_upper(zp)))
    t = pd.DataFrame(rows, columns=["key", "concepts", "n_case", "n_control", "odds_ratio", "z_found", "z_confirm", "p_confirm", "z_parts", "p_parts"])
    t["confirmed"] = benjamini_hochberg(t["p_confirm"], FDR)
    t["real"] = t["confirmed"] & (t["p_parts"] < P_PARTS)
    return t, len(keys), sum(len({b.variable_of(q) for q in b.split_key(k)[0]}) >= 3 for k in keys)


def trends_only(key):
    return all(q.endswith(("_INC", "_DEC")) for q in b.split_key(key)[0])


def judge(t):
    """t: the found stories of all runs together. Joint false discovery rate, then REAL and STRONG."""
    t = t.copy()
    t["confirmed"] = benjamini_hochberg(t["p_confirm"], FDR)
    t["real"] = t["confirmed"] & (t["p_parts"] < P_PARTS)
    t["trend"] = [trends_only(k) for k in t["key"]]
    n = t[t["real"]].groupby(["arm", "order", "key"]).size().rename("ranges")
    t = t.join(n, on=["arm", "order", "key"]).fillna({"ranges": 0}).astype({"ranges": int})
    t["strong"] = t["real"] & ~t["trend"] & (t["ranges"] >= STRONG)
    return t


# ---------------------------------------------------------------- the four questions
def seen_onset(iv, first_seen):
    """Only the intervals that begin after the first measurement of their concept in the window.
    first_seen: Series (subject_id, concept without its ending) -> time."""
    key = pd.MultiIndex.from_arrays([iv["subject_id"], iv["concept"].str.rsplit(pat="_", n=1).str[0]])
    t = first_seen.reindex(key).to_numpy()
    assert not np.isnan(t).any(), "an interval without a measurement"
    return iv[iv["start_h"].to_numpy() > t + 1e-6].reset_index(drop=True)


def has_parts(iv, pts, key):
    """Patients who have all single intervals of the story, in any order."""
    out = np.ones(len(pts), bool)
    for con, k in Counter(b.split_key(key)[0]).items():
        out &= pts["subject_id"].map(iv.loc[iv["concept"] == con, "subject_id"].value_counts()).fillna(0).to_numpy() >= k
    return out


def opposite(key):
    con = b.split_key(key)[0][::-1]
    return b.make_key(con, [0] * (len(con) * (len(con) - 1) // 2))


def examine(key, iv, onset, pts, Z):
    """All questions of part B for one story."""
    y, group, up = (pts["group"] == "case").to_numpy().astype(int), length_groups(pts), p_upper
    has, back = (presence(iv, pts, [k], 12)[:, 0] for k in (key, opposite(key)))    # one by one: A -> B -> A is its own opposite
    new = presence(onset, pts, [key], 12)[:, 0]
    plain = mantel_haenszel(has, y, group)[1]
    odds_s, z_s = logistic(has, np.column_stack([Z] + [(group == g).astype(float) for g in np.unique(group)[1:]]), y)
    z_o, odds_o = mantel_haenszel(new, y, group)
    parts = has_parts(iv, pts, key)
    assert parts[has].all(), "a patient has the story but not its parts"
    z_r, odds_r = mantel_haenszel(has[parts], y[parts], group[parts])
    n = lambda m: (int(m[y == 1].sum()), int(m[y == 0].sum()))  # noqa: E731
    return dict(zip(("n_case", "n_control", "new_case", "new_control", "parts_case", "parts_control", "back_case", "back_control"), n(has) + n(new) + n(parts) + n(back)),
                odds=plain, odds_severity=odds_s, z_severity=z_s, odds_onset=odds_o, z_onset=z_o, odds_order=odds_r, z_order=z_r,
                severity="yes" if odds_s >= MIN_ODDS and up(z_s) < P_SEVERITY else "no",
                onset="few" if new.sum() < FEW else "yes" if odds_o >= MIN_ODDS and up(z_o) < P_ONSET else "no", order_ok="yes" if up(z_r) < P_ORDER else "no")


# ---------------------------------------------------------------- data
def load(paths):
    """-> patients, first half, {(arm, range): intervals}, first measurement of each concept, covariates, kidney disease."""
    loc = paths["data_local"]
    pts = c.load_train(paths)
    first = halves(pts)
    old, c.WIDTHS = c.WIDTHS, RANGES
    try:
        wv = c.window_values(c.load_measurements(paths, pts), pts)
        lactate = wv[wv["variable"] == "Lactate"].groupby("subject_id")["value"].max()
        wv = wv[wv["variable"].isin(c.PATTERN_VARS)]
        points = c.hourly_points(wv)
        trends = a02.build(c.hourly_points(wv[~wv["carried"]]))
        groups = pd.read_parquet(loc / "x10_peer_groups.parquet")
        assert set(groups["subject_id"]) == set(pts["subject_id"]), "x10 patients differ from TRAIN"
        everything, c.VARIABLES = c.VARIABLES, c.PATTERN_VARS
        try:
            peers = a00.build(wv, pts, groups)
            half = pts[first]                                  # the limits of arm F: controls of the first half only
            ctrl = set(half.loc[half["group"] == "control", "subject_id"])
            fixed = a00.build(wv, half, groups.assign(control_ids=[[p for p in g if p in ctrl] for g in groups["control_ids"]]))
        finally:
            c.VARIABLES = everything
    finally:
        c.WIDTHS = old
    iv = {}
    for arm, rng in (("P", peers), ("F", fixed)):
        for w in RANGES:
            states = a01.intervals(a01.label_points(points, rng[(rng["arm"] == arm) & (rng["width"] == w)]))[0]
            t = a03.pattern_table(states, trends, pts)
            a03.check(t, pts)
            iv[arm, w] = t[["subject_id", "concept", "start_h", "end_h"]]
    seen = points.assign(concept=points["variable"].where(~points["variable"].isin(c.BP_VARS), "BP").str.upper()).groupby(["subject_id", "concept"])["t"].min()
    # what is made equal in the question SEVERITY
    f = pd.read_parquet(loc / "similarity_features.parquet")
    assert {"subject_id", "age", "ckd"} <= set(f.columns), f"similarity_features has no age / ckd: {list(f.columns)}"
    f = f.drop_duplicates("subject_id").set_index("subject_id").reindex(pts["subject_id"])
    assert f["ckd"].notna().all(), "a TRAIN patient without similarity features"
    tr = a03.treatments(pd.concat([pd.read_parquet(loc / f"{n}.parquet") for n in ("clean_treatments", "clean_treatments_new")], ignore_index=True), pts)
    given = lambda k: pts["subject_id"].isin(tr.loc[tr["concept"] == k, "subject_id"]).to_numpy().astype(float)  # noqa: E731
    lac = pts["subject_id"].map(lactate).to_numpy(float)
    co = pd.read_csv(loc / "cohort.csv", parse_dates=["intime", "t0"], usecols=["subject_id", "intime", "t0"]).set_index("subject_id").loc[pts["subject_id"]]
    hours = (co["t0"] - co["intime"]).dt.total_seconds().to_numpy() / 3600
    age, ckd = f["age"].astype(float).to_numpy(), f["ckd"].astype(float).to_numpy()
    Z = pd.DataFrame({"ventilation": given("INVASIVE_VENT"), "sedation": given("SEDATION"), "vasopressor": given("VASOPRESSOR"),
                      "log lactate": np.log(np.where(np.isnan(lac), np.nanmedian(lac), np.maximum(lac, .1))), "lactate measured": (~np.isnan(lac)).astype(float),
                      "kidney disease": ckd, "age": np.where(np.isnan(age), np.nanmedian(age), age), "log hours in the ICU": np.log(np.maximum(hours, 1))})
    return pts, first, iv, seen, Z, ckd > 0



def search(pts, first, iv, ckd):
    found, info, t0 = [], {}, time.time()
    for v in VERSIONS:
        keep = ~ckd if v == "no CKD" else np.ones(len(pts), bool)
        p, half = pts[keep].reset_index(drop=True), first[keep]
        for (arm, w), q in iv.items():
            q = q[~q["concept"].str.startswith("URINE")] if v == "no urine" else q
            q = q[q["subject_id"].isin(p["subject_id"])]
            t, n, n3 = stories(q, p, half)
            info[v, arm, w] = n, n3
            found.append(t.assign(version=v, arm=arm, range=w, order="start", size_case=(p["group"] == "case").sum(), size_control=(p["group"] == "control").sum()))
        print(f"{v:<9} searched ({time.time() - t0:.0f} s)", flush=True)
    t = pd.concat([q for q in found if len(q)], ignore_index=True)
    t["arm0"], t["arm"] = t["arm"], t["arm"] + "|" + t["version"]              # judge() counts the ranges inside arm and version
    t = judge(t)
    return t.assign(arm=t["arm0"]).drop(columns="arm0"), info


# ---------------------------------------------------------------- report
def report(t, info, res, former, pts, Z, ckd, path, mc):
    size = pts["group"].value_counts()
    y = (pts["group"] == "case").to_numpy()
    rep = c.Report(path, "b02 – Which stories hold? (TRAIN only)", mc)
    rep.line(f"Patients: {size['case']:,} cases, {size['control']:,} controls. Rules fixed before the results (head of the script).")
    pc = lambda n, k: f"<{mc} pts" if 0 < n < mc else f"{100 * n / k:.1f}%"  # noqa: E731
    rep.h("What is made equal: cases / controls")
    for k in Z:
        v = Z[k].to_numpy()
        if set(np.unique(v)) <= {0., 1.}:
            rep.line(f"{k:<22} {pc(int(v[y].sum()), size['case'])} / {pc(int(v[~y].sum()), size['control'])}")
        else:
            f = np.exp if k.startswith("log") else (lambda q: q)
            rep.line(f"{k.replace('log ', ''):<22} median {f(np.median(v[y])):.1f} / {f(np.median(v[~y])):.1f}")
    rep.h("PART A: stories in the three versions")
    for v, label in VERSIONS.items():
        for arm, name in c.ARMS.items():
            q = t[(t["version"] == v) & (t["arm"] == arm)]
            rep.line(f"{label:<32} arm {arm}: REAL per range " + "  ".join(f"{w}: {int(((q['range'] == w) & q['real'] & ~q['trend']).sum())}" for w in RANGES)
                     + f" | different STRONG stories: {q.loc[q['strong'], 'key'].nunique()}")
    for v in ("no urine", "no CKD"):
        for arm in c.ARMS:
            q, old = (set(t.loc[(t["version"] == k) & (t["arm"] == arm) & t["strong"], "key"]) for k in (v, "all"))
            old = {k for k in old if "URINE" in k} if v == "no CKD" else old
            q2 = {k for k in q if "URINE" in k} if v == "no CKD" else q
            rep.line(f"{v}, arm {arm}: " + (f"urine stories strong before {len(old)}, still strong {len(old & q2)}, new {len(q2 - old)}" if v == "no CKD" else f"strong {len(q)}, of them new (not strong in 'all') {len(q - old)}"))
    rep.h("PART B: every strong story against the questions")
    rep.line("odds: raw / severity made equal / onset seen / this order against other orders. In: versions of part A where it is strong.")
    rep.line("All numbers here are from all TRAIN patients, also for stories found only in the version without kidney disease.")
    res = res.assign(finding=(res["severity"] == "yes") & (res["onset"] == "yes"))
    res["ordered"] = res["finding"] & (res["order_ok"] == "yes")
    both = res[res["finding"]].groupby("key")["arm"].nunique()
    for title, q in (("FINDINGS (severity and onset hold)", res[res["finding"]]), ("severity holds, onset: too few patients to answer", res[(res["severity"] == "yes") & (res["onset"] == "few")]),
                     ("DID NOT SURVIVE", res[~res["finding"] & ~((res["severity"] == "yes") & (res["onset"] == "few"))])):
        rep.line("")
        rep.line(f"--- {title}: {len(q)}")
        if not len(q):
            continue
        rep.line(f"{'arm':<4}{'cases':>7}{'controls':>10}{'raw':>6}{'sever.':>8}{'onset':>7}{'order':>7}   {'severity onset order':<22}{'reverse: cases / controls':<27}{'range':<7}story")
        for r in q.sort_values(["ordered", "z_severity"], ascending=False).itertuples():
            o = lambda val, n: f"{val:.1f}" if n >= mc and np.isfinite(val) else "-"  # noqa: E731
            rep.line(f"{r.arm:<4}{pc(r.n_case, size['case']):>7}{pc(r.n_control, size['control']):>10}{o(r.odds, r.n_control):>6}{o(r.odds_severity, r.n_control):>8}{o(r.odds_onset, r.new_control):>7}{o(r.odds_order, r.n_control):>7}"
                     f"   {r.severity:<9}{r.onset:<6}{r.order_ok:<7}{pc(r.back_case, size['case']) + ' / ' + pc(r.back_control, size['control']):<27}{r.range:<7}{b.in_words(r.key)}"
                     f"   [in: {r.versions}]" + ("   (finding in both arms)" if both.get(r.key, 0) == 2 else ""))
    if former is not None and len(former):
        rep.line("")
        rep.line(f"--- The {len(former)} findings of experiment x5 (peer groups as they were before): what are they now?")
        now = res.set_index(["arm", "key"])
        for r in former.itertuples():
            q = now.loc[(r.arm, r.key)] if (r.arm, r.key) in now.index else None
            state = "not strong any more" if q is None else "FINDING" if q["finding"] else f"strong, severity {q['severity']}, onset {q['onset']}"
            rep.line(f"{r.arm:<4}{state:<40}{b.in_words(r.key)}")
    rep.line("")
    rep.line(f"Summary: {len(res)} strong stories checked, {res['finding'].sum()} findings, in {res.loc[res['ordered'], 'key'].nunique()} different stories the order matters too, {(both == 2).sum()} are findings in both arms.")
    rep.line("'high' / 'low' = above / below what is expected, not necessarily abnormal. The final proof is the TEST set.")
    rep.save()


# ---------------------------------------------------------------- self-test
def selftest():
    rng = np.random.default_rng(8)
    iv = pd.DataFrame([(1, "HR_ABOVE", -15., -12.), (1, "HR_INC", -10., -9.), (1, "BP_BELOW", -14., -9.)], columns=["subject_id", "concept", "start_h", "end_h"])
    seen = pd.Series([-15., -15.], index=pd.MultiIndex.from_tuples([(1, "HR"), (1, "BP")], names=["subject_id", "concept"]))
    assert seen_onset(iv, seen)["concept"].tolist() == ["HR_INC", "BP_BELOW"]
    assert opposite("BP_DEC,HR_INC,RR_INC:bbc") == "RR_INC,HR_INC,BP_DEC:bbb"
    # sick patients have the story more often and are cases more often; the story itself means nothing
    n = 4000
    sick = rng.random(n) < .4
    y = (rng.random(n) < np.where(sick, .5, .1)).astype(int)
    fake, true = rng.random(n) < np.where(sick, .4, .05), rng.random(n) < np.where(y == 1, .3, .1)
    zero = np.zeros(n, int)
    assert mantel_haenszel(fake, y, zero)[1] > 2.5 and logistic(fake, sick[:, None].astype(float), y)[0] < 1.4
    assert logistic(true, sick[:, None].astype(float), y)[0] > 2.5
    # A and B in both groups equally often, but cases A first: together no difference, the order differs
    pts = pd.DataFrame({"subject_id": range(600), "group": ["case"] * 200 + ["control"] * 400, "win_start": -15.})
    rows = []
    for s, g in zip(pts["subject_id"], pts["group"]):
        a_first = rng.random() < (.8 if g == "case" else .3)
        rows += [(s, "BP_DEC", -12. if a_first else -8., -7.), (s, "HR_INC", -8. if a_first else -12., -7.)]
    iv = pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"])
    r = examine("BP_DEC,HR_INC:b", iv, iv, pts, rng.normal(size=(600, 2)))
    assert r["order_ok"] == r["severity"] == r["onset"] == "yes" and (r["parts_case"], r["parts_control"]) == (200, 400) and r["back_case"] == 200 - r["n_case"]
    # a story that is its own opposite (RR rises -> BP low -> RR rises) is counted like any other
    same = pd.DataFrame([(q, k, -14. + 3 * i, -13. + 3 * i) for q in range(90) for i, k in enumerate(("RR_INC", "BP_BELOW", "RR_INC"))], columns=["subject_id", "concept", "start_h", "end_h"])
    r = examine("RR_INC,BP_BELOW,RR_INC:bbb", same, same, pts, rng.normal(size=(600, 2)))
    assert r["n_case"] == r["back_case"] == 90, r
    # the statistics
    # one group of length = ordinary comparison; a by-hand odds ratio
    y0, has0 = np.r_[np.ones(20, int), np.zeros(40, int)], np.r_[np.ones(10), np.zeros(10), np.ones(8), np.zeros(32)].astype(bool)
    z, ratio = mantel_haenszel(has0, y0, np.zeros(60, int))
    assert abs(ratio - 4) < 1e-9 and abs(z - (10 - 6) / sqrt(20 * 40 * 18 * 42 / (60 * 60 * 59))) < 1e-9
    assert benjamini_hochberg([.001, .02, .9, .03], .05).tolist() == [True, True, False, True] and not benjamini_hochberg([.2, .5], .05).any()
    # a planted story is found; without one, and with longer windows in the cases, nothing is
    names, n1, n0 = ["BP_DEC", "HR_INC", "URINE_BELOW", "RR_ABOVE"], 300, 700
    def patients(planted, cases_longer):
        pts = pd.DataFrame({"subject_id": range(n1 + n0), "group": ["case"] * n1 + ["control"] * n0})
        full = rng.random(n1 + n0) < np.where(pts["group"] == "case", .8 if cases_longer else .5, .3 if cases_longer else .5)
        pts["win_start"] = np.where(full, -15., -9.)
        rows = []
        for sid, g, w in pts.itertuples(index=False):
            times = np.sort(rng.choice(np.arange(w, -4), 3, replace=False))
            order = rng.permutation(3)
            if planted and g == "case" and rng.random() < .5:
                order = np.arange(3)
            rows += [(sid, names[k], t, t + 1) for k, t in zip(order, times)]
            if w < -9 and rng.random() < .5:                       # more hours, more intervals
                rows.append((sid, "RR_ABOVE", -15., -14.))
        return pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"]).drop_duplicates(), pts
    iv, pts = patients(True, False)
    first = halves(pts)
    assert abs(first.mean() - .5) < .01 and abs(first[:n1].mean() - .5) < .02
    t, _, _ = stories(iv, pts, first)
    assert t.loc[t["real"], "key"].str.fullmatch("BP_DEC,HR_INC,URINE_BELOW:bbb").any(), "the planted story was not found"
    false = 0
    for _ in range(4):
        iv, pts = patients(False, True)                            # no story, but the cases have longer windows
        false += stories(iv, pts, halves(pts))[0]["real"].sum()
    assert false <= 2, f"{false} false stories"
    # a story that only says "started high" is found without the start and disappears with it
    n = 3000
    high = rng.random(n) < .5
    yy = (rng.random(n) < np.where(high, .5, .1)).astype(int)
    pts = pd.DataFrame({"subject_id": range(n), "group": np.where(yy == 1, "case", "control"), "win_start": -15.})
    story = rng.random(n) < np.where(high, .4, .1)
    assert mantel_haenszel(story, yy, length_groups(pts))[1] > 1.8 and abs(np.log(mantel_haenszel(story, yy, length_groups(pts.assign(begins=np.where(high, "high", "normal"))))[1])) < .3
    # REAL and STRONG
    rows = [("P", "exact", w, "BP_BELOW,HR_INC:b", .0001, .01) for w in ("33-67", "25-75", "30-70")] + [("P", "exact", w, "BP_DEC,HR_INC:b", .0001, .01) for w in RANGES] + \
           [("P", "exact", "10-90", "BP_BELOW,RR_INC:b", .0001, .01), ("P", "exact", "10-90", "BP_BELOW,RR_DEC:b", .0001, .5), ("F", "exact", "10-90", "BP_BELOW,HR_INC:b", .9, .01)]
    t = judge(pd.DataFrame(rows, columns=["arm", "order", "range", "key", "p_confirm", "p_parts"]))
    assert set(t.loc[t["strong"], "key"]) == {"BP_BELOW,HR_INC:b"} and t["real"].sum() == 11 and not t.iloc[-1]["real"]
    print("b02 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    loc, out = paths["data_local"], paths["reports"] / "5_karmalego"
    out.mkdir(parents=True, exist_ok=True)
    print("Building the intervals for 7 ranges ...", flush=True)
    pts, first, iv, seen, Z, ckd = load(paths)
    t, info = search(pts, first, iv, ckd)
    s = t[t["strong"]].assign(main=lambda q: q["range"] == MAIN)
    if not len(s):
        print("No strong story in any version.")
        return
    where = s.groupby(["arm", "key"])["version"].agg(lambda q: ", ".join(v for v in VERSIONS if v in set(q)))
    s = s.sort_values(["main", "z_confirm"], ascending=False).drop_duplicates(["arm", "key"])
    rows = []
    for r in s.itertuples():
        q = iv[r.arm, r.range]
        rows.append({"arm": r.arm, "key": r.key, "range": r.range, "versions": where[r.arm, r.key], **examine(r.key, q, seen_onset(q, seen), pts, Z.to_numpy())})
    print(f"{len(rows)} strong stories checked", flush=True)
    res = pd.DataFrame(rows)
    res.assign(story=[b.in_words(k) for k in res["key"]]).to_csv(loc / "b_stories.csv", index=False)
    f, old = loc / "experiments" / "x5_check.csv", None
    if f.exists():
        old = pd.read_csv(f)
        old = old[(old["severity"] == "yes") & (old["onset"] == "yes")]
    report(t, info, res, old, pts, Z, ckd, out / "b02_stories.txt", mc)


if __name__ == "__main__":
    main()

"""
m03 – The way of the lab: ALL patterns, normal states included, in a random forest. Do they help to predict the injury?
TRAIN only; the TEST patients stay closed. Uses m01_model.py and changes no other file or result.

What is new against m01 / m02
  states    also "as expected" (WITHIN) and STABLE. BP is WITHIN when at least one of MAP, SBP, DBP is as expected and none
            is above or below; STABLE in the same way. The other intervals are exactly those of a03.
  patterns  every frequent pattern of 1-5 intervals (at least 5% of the cases or controls of the training patients).
            Nothing is filtered by hand. A longer pattern is not searched: all its shorter parts are already in.
  model     random forest, 200 trees, everything else default (the lab used the default forest, BDCC 2026).
How the patterns meet the simple numbers
  There are thousands of patterns and about 111 simple columns: in one forest the simple ones would drown. So a first forest
  sees only the patterns and gives every patient ONE GRADE; the grade enters the model as one more column. For the
  training patients it comes only from trees that did not see them (out of bag).
  Check: the 100 strongest patterns enter as columns instead of the grade.
Folds as in m01: 5 x 4. Ranges, intervals, patterns and grades are made from the training patients only.

RULE, fixed before the results (24.12.2026)
  The patterns ADD if forest(simple + grade) is better than forest(simple) in AUC by more than 2 standard errors (corrected,
  Nadeau & Bengio 2003). The logistic model with the grade is the check. If they do not add, the question of prediction is
  closed and no further kind of model is tried on TRAIN.

Output: reports/6_model/m03_forest.txt   aggregate, OK to share;   data_local/m03_folds.csv
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import m01_model as m  # first: it sets one thread per process before numpy
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier

b, c = m.b, m.c
TREES, TOP, GB_PER_WORKER = 200, 100, 3
NORMAL = ("_WITHIN", "_STABLE")
KINDS = {"forest": "random forest (main)", "logistic": "logistic (check)"}
SETS = {"all": "all patterns", "not only normal": "without patterns made only of normal / stable", "abnormal": "only high, low, rises, falls (as before)"}
_abnormal_table = m.a03.pattern_table


# ---------------------------------------------------------------- normal states
def bp_normal(x, good, bad):
    """BP_<good>: at least one of MAP / SBP / DBP is <good> and none is in <bad>."""
    v = x["concept"].str.rsplit(pat="_", n=1)
    x = x[v.str[0].isin(c.BP_VARS)].assign(what=v.str[1])
    rows = []
    for sid, g in x[x["what"].isin([good, *bad])].groupby("subject_id"):
        s, e, ok = g["start_h"].to_numpy(), g["end_h"].to_numpy(), (g["what"] == good).to_numpy()
        cuts, last = np.unique(np.r_[s, e]), None
        for a, z in zip(cuts[:-1], cuts[1:]):
            now = (s <= a + c.EPS) & (e >= z - c.EPS)
            if now.any() and ok[now].all():
                if last is not None and last[3] == a:
                    last[3] = z
                else:
                    last = [sid, f"BP_{good}", a, z]
                    rows.append(last)
    return pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"])


def full_table(states, trends, pts):
    """The table of a03 + the normal and stable intervals."""
    cols = ["subject_id", "concept", "start_h", "end_h"]
    x = pd.concat([states[cols], trends[cols]], ignore_index=True)
    other = x[x["concept"].str.endswith(NORMAL) & ~x["concept"].str.startswith(tuple(f"{v}_" for v in c.BP_VARS))]
    parts = [_abnormal_table(states, trends, pts)[cols], other, bp_normal(x, "WITHIN", ("ABOVE", "BELOW")), bp_normal(x, "STABLE", ("INC", "DEC"))]
    return pd.concat([q for q in parts if len(q)], ignore_index=True)


def all_intervals(data, known):
    """data.intervals of m01, with full_table in the place of the table of a03."""
    m.a03.pattern_table = full_table
    try:
        return data.intervals(known)
    finally:
        m.a03.pattern_table = _abnormal_table


# ---------------------------------------------------------------- patterns as columns
def pattern_matrix(iv, pts, tr, te):
    """Patterns of the training rows -> sparse matrix for tr and te (mean duration in hours, 0 = absent), names."""
    pat, f1 = b.mine(iv, pts.iloc[tr])
    keys = pat["key"].tolist()
    f2 = b.count_patterns(iv, pts.iloc[te], keys)
    pos = pd.Index(pts["subject_id"])
    rows = np.r_[pos.get_indexer(f1["subject_id"]), pos.get_indexer(f2["subject_id"])]
    vals, cols = np.r_[f1["mean_dur_h"], f2["mean_dur_h"]].astype(np.float32), np.r_[f1["pattern_id"], f2["pattern_id"]]
    return sparse.csc_matrix((vals, (rows, cols)), shape=(len(pts), len(keys))), keys


def column_sets(keys):
    normal = [[q.endswith(NORMAL) for q in b.split_key(k)[0]] for k in keys]
    return {"all": np.ones(len(keys), bool), "not only normal": np.array([not all(q) for q in normal]), "abnormal": np.array([not any(q) for q in normal])}


def strongest(S, y, tr):
    """The TOP columns with the largest |z| between cases and controls in the training rows, as a dense matrix."""
    has = (S[tr] > 0).astype(np.float64)
    q, k1 = np.asarray(has.mean(axis=0)).ravel(), y[tr] == 1
    d = np.asarray(has[k1].mean(axis=0)).ravel() - np.asarray(has[~k1].mean(axis=0)).ravel()
    top = np.argsort(-np.abs(d) / np.sqrt(np.maximum(q * (1 - q), 1e-9)), kind="stable")[:TOP]
    return S[:, top].toarray().astype(float)


# ---------------------------------------------------------------- models
def forest(X, y, tr, te, grades=False):
    """-> scores of te; with grades also the out-of-bag scores of tr."""
    X = X.tocsr() if sparse.issparse(X) else np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X[tr], axis=0)), X)
    f = RandomForestClassifier(TREES, oob_score=grades, random_state=m.SEED).fit(X[tr], y[tr])
    new = f.predict_proba(X[te])[:, 1]
    return (new, f.oob_decision_function_[:, 1]) if grades else new


def evaluate(X1, columns, y, tr, te):
    """columns: {arm: (sparse matrix, keys)} -> rows (kind, model, arm, AUC)"""
    fits = {"forest": lambda x: forest(x, y, tr, te), "logistic": lambda x: m.logistic(x, None, y, tr, te)[0]}
    rows = [(kind, "simple", "-", m.auc(y[te], fit(X1))) for kind, fit in fits.items()]
    for arm, (S, keys) in columns.items():
        grade = np.zeros(len(y))
        for name, cols in column_sets(keys).items():
            new, old = forest(S[:, np.flatnonzero(cols)], y, tr, te, grades=True)
            rows.append(("forest", name, arm, m.auc(y[te], new)))
            if name == "all":
                grade[te], grade[tr] = new, old
        top = strongest(S, y, tr)
        for kind, fit in fits.items():
            rows.append((kind, "simple + grade", arm, m.auc(y[te], fit(np.column_stack([X1, grade])))))
            rows.append((kind, "simple + strongest", arm, m.auc(y[te], fit(np.column_stack([X1, top])))))
    return rows


def some_folds(which):
    warnings.filterwarnings("ignore")
    paths, _ = c.load_paths()
    data, start, rows, sizes = m.Data(paths), time.time(), [], []
    X1 = data.X1.to_numpy(float)
    for n in which:
        tr, te = m.splits(data.y)[n]
        iv = all_intervals(data, data.pts["subject_id"].iloc[tr])
        columns = {arm: pattern_matrix(iv[arm], data.pts, tr, te) for arm in c.ARMS}
        for arm, (_, keys) in columns.items():
            size = np.bincount([len(b.split_key(k)[0]) for k in keys], minlength=b.MAX_SIZE + 1)[1:]
            sizes.append((n, arm, *size, *(int(q.sum()) for q in column_sets(keys).values())))
        rows += [(n, *q) for q in evaluate(X1, columns, data.y, tr, te)]
        print(f"   fold {n + 1:>2} done ({(time.time() - start) / 60:.1f} min)", flush=True)
    return rows, sizes


# ---------------------------------------------------------------- report
def verdict(d, se):
    return "ADDS" if d > 2 * se else "worse" if d < -2 * se else "no clear difference"


def report(res, sizes, y, path, mc):
    rep = c.Report(path, "m03 – All patterns, normal states included, in a random forest (TRAIN only, cross-validation)", mc)
    rep.line(f"Patients: {int(y.sum()):,} cases, {int((1 - y).sum()):,} controls. {m.FOLDS} folds x {m.REPEATS} repeats, the folds of m01. AUC in patients not used for learning (0.5 = guessing).")
    t = {k: g.set_index("fold")["auc"].sort_index() for k, g in res.groupby(["kind", "model", "arm"])}
    rep.h("How many patterns? (median over the folds)")
    rep.line(f"{'intervals':<20}" + "".join(f"{k:>9}" for k in range(1, b.MAX_SIZE + 1)) + f"{'together':>11}{'not only normal':>18}{'abnormal':>11}")
    for arm, name in c.ARMS.items():
        q = sizes[sizes["arm"] == arm].drop(columns=["fold", "arm"]).median()
        rep.line(f"{name:<20}" + "".join(f"{q[str(k)]:>9,.0f}" for k in range(1, b.MAX_SIZE + 1)) + "".join(f"{q[k]:>{w},.0f}" for k, w in (("all", 11), ("not only normal", 18), ("abnormal", 11))))
    rep.h("Only patterns, random forest")
    rep.line(f"{'':<50}{'PeerNorm':>10}{'fixed':>8}")
    for k, text in SETS.items():
        rep.line(f"{text:<50}{t['forest', k, 'P'].mean():>10.3f}{t['forest', k, 'F'].mean():>8.3f}")
    for k in ("not only normal", "abnormal"):
        out = []
        for a in c.ARMS:
            d, se = m.mean_se(t["forest", "all", a] - t["forest", k, a])
            out.append(f"{a} {d:+.3f} ({se:.3f})")
        rep.line(f"   all patterns minus '{k}': " + ", ".join(out))
    for kind, text in KINDS.items():
        rep.h(f"Simple numbers and patterns together: {text}")
        base = t[kind, "simple", "-"]
        rep.line(f"{'only simple numbers':<46}{base.mean():.3f}")
        for model, label in (("simple + grade", "+ grade of all patterns"), ("simple + strongest", f"+ {TOP} strongest patterns")):
            for arm, name in c.ARMS.items():
                d, se = m.mean_se(t[kind, model, arm] - base)
                rep.line(f"{label + ', ' + name:<46}{t[kind, model, arm].mean():.3f}   {d:+.3f} ({se:.3f})   {verdict(d, se)}")
    rep.line("After the AUC: gain over 'only simple numbers' (standard error).")
    rep.h("The rule (random forest, grade)")
    for arm, name in c.ARMS.items():
        d, se = m.mean_se(t["forest", "simple + grade", arm] - t["forest", "simple", "-"])
        rep.line(f"{name}: the patterns {'ADD' if d > 2 * se else 'do NOT clearly add'}.")
    rep.save()


# ---------------------------------------------------------------- self-test
def selftest():
    m.selftest()
    warnings.filterwarnings("ignore")
    # normal BP: only where nothing is abnormal; other variables pass through; a03 part unchanged
    pts = pd.DataFrame({"subject_id": [1], "group": ["case"], "win_start": [-15.]})
    mk = lambda r: pd.DataFrame(r, columns=["subject_id", "concept", "start_h", "end_h"])  # noqa: E731
    st = mk([(1, "MAP_WITHIN", -15., -9.), (1, "SBP_WITHIN", -14., -5.), (1, "DBP_BELOW", -12., -10.), (1, "HR_WITHIN", -15., -3.)])
    tr = mk([(1, "MAP_STABLE", -15., -9.), (1, "SBP_INC", -9., -7.), (1, "RR_STABLE", -8., -6.)])
    got = sorted(full_table(st, tr, pts).itertuples(index=False, name=None))
    assert got == [(1, "BP_BELOW", -12, -10), (1, "BP_INC", -9, -7), (1, "BP_STABLE", -15, -9), (1, "BP_WITHIN", -15, -12), (1, "BP_WITHIN", -10, -5),
                   (1, "HR_WITHIN", -15, -3), (1, "RR_STABLE", -8, -6)], got
    s = column_sets(["BP_WITHIN,HR_STABLE:b", "BP_WITHIN,BP_BELOW:b", "HR_INC:"])
    assert [q.tolist() for q in s.values()] == [[True] * 3, [False, True, True], [False, False, True]]
    # everybody has the same intervals; only the ORDER with a normal state tells the groups apart
    rng = np.random.default_rng(8)
    n = 600
    p = pd.DataFrame({"subject_id": range(n), "group": np.where(rng.random(n) < .35, "case", "control"), "win_start": -15.})
    y = (p["group"] == "case").to_numpy().astype(int)
    first = rng.random(n) < np.where(y == 1, .8, .25)
    iv = mk([(i, q, -14. + 3 * k, -13. + 3 * k) for i in range(n) for k, q in enumerate(("BP_WITHIN", "BP_BELOW") if first[i] else ("BP_BELOW", "BP_WITHIN"))])
    X1 = np.column_stack([y + rng.normal(0, 2, n), rng.normal(size=(n, 3))])
    X1[rng.random(n) < .1, 1] = np.nan
    for real in (True, False):
        yy = y if real else rng.permutation(y)
        pp = p.assign(group=np.where(yy == 1, "case", "control"))
        r = []
        for a, z in m.splits(yy)[:m.FOLDS]:
            S, keys = pattern_matrix(iv, pp, a, z)
            f = b.count_patterns(iv, pp, keys)                     # the same matrix by the route of m01
            D = np.zeros(S.shape)
            D[f["subject_id"], f["pattern_id"]] = f["mean_dur_h"]
            assert np.allclose(S.toarray(), D)
            r += evaluate(X1, {"P": (S, keys)}, yy, a, z)
        r = pd.DataFrame(r, columns=["kind", "model", "arm", "auc"]).groupby(["kind", "model"])["auc"].mean()
        if real:
            assert r["forest", "all"] > .7 and r["forest", "abnormal"] < .6, r
            assert all(r[k, f"simple + {w}"] > r[k, "simple"] + .05 for k in KINDS for w in ("grade", "strongest")), r
        else:
            assert (r - .5).abs().max() < .1, f"AUC without any signal: information leaks\n{r}"
    print("m03 self-test passed (synthetic data).", flush=True)


def n_workers():
    """One process less than the processors, at most 5, and about 3 GB of memory for each."""
    try:
        gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        gb = 8
    return max(1, min((os.cpu_count() or 2) - 1, 5, int(gb // GB_PER_WORKER)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    out = paths["reports"] / "6_model"
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    y = m.Data(paths).y                                               # stops here, not in the processes, if something is missing
    total, t, workers = m.FOLDS * m.REPEATS, time.time(), n_workers()
    print(f"{total} folds, {workers} at a time; a line appears after each fold (the first ones take the longest to appear).", flush=True)
    rows, sizes = [], []
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(some_folds, list(range(k, total, workers))) for k in range(workers)]):
            r, s = job.result()
            rows, sizes = rows + r, sizes + s
    print(f"All folds done ({(time.time() - t) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows, columns=["fold", "kind", "model", "arm", "auc"])
    assert len(res) == total * (2 + 2 * 7) and res["auc"].between(0, 1).all()
    res.to_csv(paths["data_local"] / "m03_folds.csv", index=False)
    # the simple logistic model must give the result of m01 again
    f = paths["data_local"] / "m01_folds.csv"
    if f.exists():
        old = pd.read_csv(f).query("kind == 'logistic' and model == 'model 1'").set_index("fold")["auc"].sort_index()
        new = res[(res["kind"] == "logistic") & (res["model"] == "simple")].set_index("fold")["auc"].sort_index()
        assert np.allclose(old, new, atol=1e-6), "the simple model differs from m01"
        print("Check passed: the simple logistic model is the same as in m01.", flush=True)
    sizes = pd.DataFrame(sizes, columns=["fold", "arm", *(str(k) for k in range(1, b.MAX_SIZE + 1)), *SETS])
    report(res, sizes, y, out / "m03_forest.txt", mc)


if __name__ == "__main__":
    main()

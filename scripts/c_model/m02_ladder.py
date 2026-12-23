"""
m02 – WHAT do the stories know? The same test as m01, starting from models that know less (idea of the user, 23.12.2026).
It EXPLAINS the result of m01 and does not replace it. TRAIN only; the TEST patients stay closed. Uses m01_model.py.

What the model knows before the patterns are added:
  background   static only: age, sex, admission, service, ICU type, surgery, chronic conditions, and how long the patient
               has been in the ICU and in the window (a longer window gives more stories)
  every hour   background + the value of HR, MAP, SBP, DBP, RR, SpO2, urine and temperature in every one of the 12 hours:
               what was measured and WHEN. An hour without a value takes the last one before it (or the first one after);
               how many hours were measured is a column too
  everything   model 1 of m01
What is added:
  stories       as in m01 (two or more different concepts)
  all patterns  every frequent pattern, also single intervals ("HR rises" alone) - as the lab does, but without the
                "as expected" and stable intervals
Folds, ranges, intervals and patterns as in m01: 5 x 4, from the training patients only.
"adds" = the gain in AUC is more than 2 standard errors. There are 12 comparisons for each kind of model: a single "adds"
just above the limit may be chance.

Output: reports/c_model/m02_ladder.txt   aggregate, OK to share;   data_local/m02_folds.csv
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

b, c = m.b, m.c
STATIC = ("age", "male", "surgery", "log hours", "chronic", "admission_", "service", "icu_type", "hours of the window")
BASES = {"background": "background only", "every hour": "background + every hour", "everything": "everything (model 1)"}
ADDED = {"stories": "+ stories", "patterns": "+ all patterns"}


def hourly_table(points, ids):
    """One column per variable and hour. points: subject_id, variable, hour, value (hour = -15 ... -4)."""
    out, hours = {}, np.arange(c.WIN_START, c.WIN_END)
    for v in c.PATTERN_VARS:
        w = points[points["variable"] == v].pivot(index="subject_id", columns="hour", values="value").reindex(index=ids, columns=hours)
        full = w.ffill(axis=1).bfill(axis=1)
        for h in hours:
            out[f"{v} at {h:.0f} h"] = full[h].to_numpy(float)
        out[f"{v} hours measured"] = w.notna().sum(axis=1).to_numpy(float)
    return pd.DataFrame(out)


def bases(data):
    x = data.X1
    static = x[[k for k in x.columns if k.startswith(STATIC)]]
    p = m.c.hourly_points(data.wv[~data.wv["carried"]])
    hourly = pd.concat([static.reset_index(drop=True), hourly_table(p, data.pts["subject_id"])], axis=1)
    return {"background": static, "every hour": hourly, "everything": x}


def pattern_columns(iv, pts, tr):
    """All frequent patterns of the training rows -> matrix (mean duration, 0 = absent), and which columns are stories."""
    pat, _ = b.mine(iv, pts.iloc[tr])
    keys = pat["key"].tolist()
    S = np.zeros((len(pts), len(keys)))
    if keys:
        f = b.count_patterns(iv, pts, keys)
        S[pd.Index(pts["subject_id"]).get_indexer(f["subject_id"]), f["pattern_id"]] = f["mean_dur_h"]
    return S, np.array([b.is_story(k) for k in keys], bool)


def evaluate(X, columns, y, tr, te):
    """X: {base: matrix}; columns: {arm: (S, is story)}. -> rows (kind, base, added, arm, AUC)"""
    rows = []
    for kind, fit in (("logistic", m.logistic), ("boosting", m.boosting)):
        for base, q in {**X, "nothing": None}.items():
            if q is not None:
                rows.append((kind, base, "-", "-", m.auc(y[te], fit(q, None, y, tr, te)[0])))
            for arm, (S, story) in columns.items():
                for what, s in (("stories", S[:, story]), ("patterns", S)):
                    rows.append((kind, base, what, arm, m.auc(y[te], fit(q, s, y, tr, te)[0])))
    return rows


def some_folds(which):
    warnings.filterwarnings("ignore")
    paths, _ = c.load_paths()
    data, start, rows = m.Data(paths), time.time(), []
    X = {k: v.to_numpy(float) for k, v in bases(data).items()}
    for n in which:
        tr, te = m.splits(data.y)[n]
        iv = data.intervals(data.pts["subject_id"].iloc[tr])
        rows += [(n, *q) for q in evaluate(X, {arm: pattern_columns(iv[arm], data.pts, tr) for arm in c.ARMS}, data.y, tr, te)]
        print(f"   fold {n + 1:>2} done ({(time.time() - start) / 60:.1f} min)", flush=True)
    return rows


def report(res, columns, y, path, mc):
    rep = c.Report(path, "m02 – What do the stories know? (TRAIN only, cross-validation)", mc)
    rep.line(f"Patients: {int(y.sum()):,} cases, {int((1 - y).sum()):,} controls. {m.FOLDS} folds x {m.REPEATS} repeats. Mean AUC in patients not used for learning (0.5 = guessing).")
    rep.line("This explains m01 and does not replace it. Columns: " + ", ".join(f"{BASES[k]} {n}" for k, n in columns.items()) + ".")
    t = {k: g.set_index("fold")["auc"].sort_index() for k, g in res.groupby(["kind", "base", "added", "arm"])}
    for kind in ("logistic", "boosting"):
        rep.h(kind + (" (main)" if kind == "logistic" else " (check)"))
        rep.line(f"{'the model knows':<27}{'alone':>7}   {'added':<16}{'PeerNorm':<34}{'fixed range':<34}")
        for base, text in {**BASES, "nothing": "nothing else"}.items():
            for i, (what, label) in enumerate(ADDED.items()):
                line = f"{text if i == 0 else '':<27}" + (f"{t[kind, base, '-', '-'].mean():>7.3f}" if base in BASES and i == 0 else " " * 7) + f"   {label:<16}"
                for arm in ("P", "F"):
                    q = t[kind, base, what, arm]
                    if base in BASES:
                        d, se = m.mean_se(q - t[kind, base, "-", "-"])
                        line += f"{f'{q.mean():.3f}  {d:+.3f} ({se:.3f}) ' + ('ADDS' if d > 2 * se else 'worse' if d < -2 * se else ''):<34}"
                    else:
                        line += f"{q.mean():<34.3f}"
                rep.line(line)
        rep.line("After the AUC: gain over 'alone' (standard error).")
    d, se = m.mean_se(t["logistic", "every hour", "-", "-"] - t["logistic", "everything", "-", "-"])
    rep.line("")
    rep.line(f"Every hour against everything, without patterns (logistic): {d:+.3f} ({se:.3f}).")
    rep.save()


def selftest():
    m.selftest()
    warnings.filterwarnings("ignore")
    p = pd.DataFrame([(1, "HR", -15., 80.), (1, "HR", -13., 90.), (2, "HR", -5., 70.)], columns=["subject_id", "variable", "hour", "value"])
    w = hourly_table(p, pd.Series([1, 2, 3]))
    assert w.shape == (3, 13 * len(c.PATTERN_VARS)) and w.loc[0, ["HR at -15 h", "HR at -14 h", "HR at -13 h", "HR at -4 h"]].tolist() == [80, 80, 90, 90]
    assert w.loc[1, "HR at -15 h"] == 70 and w["HR hours measured"].tolist() == [2, 1, 0] and np.isnan(w.loc[2, "HR at -4 h"])
    # the story IS the information: it helps a model that knows nothing about it, and not one that already has it
    rng = np.random.default_rng(6)
    n = 600
    y = (rng.random(n) < .35).astype(int)
    has = rng.random(n) < np.where(y == 1, .6, .15)
    pts = pd.DataFrame({"subject_id": range(n), "group": np.where(y == 1, "case", "control"), "win_start": -15.})
    iv = pd.DataFrame([(i, q, -14. + 3 * k, -13. + 3 * k) for i in range(n) for k, q in enumerate(("HR_INC", "BP_BELOW") if has[i] else ("BP_BELOW", "HR_INC"))],
                      columns=["subject_id", "concept", "start_h", "end_h"])
    X = {"background": rng.normal(size=(n, 3)), "everything": np.column_stack([rng.normal(size=(n, 3)), has])}
    r = pd.DataFrame([q for tr, te in m.splits(y)[:m.FOLDS] for q in evaluate(X, {"P": pattern_columns(iv, pts, tr)}, y, tr, te)], columns=["kind", "base", "added", "arm", "auc"])
    r = r.groupby(["kind", "base", "added"])["auc"].mean()
    for kind in ("logistic", "boosting"):
        assert r[kind, "background", "stories"] > r[kind, "background", "-"] + .1 and abs(r[kind, "everything", "stories"] - r[kind, "everything", "-"]) < .03, r
    print("m02 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    out = paths["reports"] / "c_model"
    out.mkdir(parents=True, exist_ok=True)
    data = m.Data(paths)
    sizes = {k: v.shape[1] for k, v in bases(data).items()}
    total, t = m.FOLDS * m.REPEATS, time.time()
    workers = max(1, min((os.cpu_count() or 2) - 1, 5))
    print(f"Columns: {sizes}. {total} folds, {workers} at a time; a line appears after each fold.", flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(some_folds, list(range(k, total, workers))) for k in range(workers)]):
            rows += job.result()
    print(f"All folds done ({(time.time() - t) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows, columns=["fold", "kind", "base", "added", "arm", "auc"])
    assert len(res) == total * 2 * (3 + 4 * 4) and res["auc"].between(0, 1).all()
    res.to_csv(paths["data_local"] / "m02_folds.csv", index=False)
    # the model that knows everything must give the result of m01 again
    f = paths["data_local"] / "m01_folds.csv"
    if f.exists():
        old = pd.read_csv(f).query("model == 'model 1'").set_index(["kind", "fold"])["auc"].sort_index()
        new = res[(res["base"] == "everything") & (res["added"] == "-")].set_index(["kind", "fold"])["auc"].sort_index()
        assert np.allclose(old, new, atol=1e-6), "model 1 differs from m01"
        print("Check passed: model 1 is the same as in m01.", flush=True)
    report(res, sizes, data.y, out / "m02_ladder.txt", mc)


if __name__ == "__main__":
    main()

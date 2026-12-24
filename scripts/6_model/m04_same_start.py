"""
m04 – PREDICTION IN VERSION 2: do the stories help, when the model is judged between patients who STARTED THE SAME WAY?
TRAIN only, by cross-validation; the TEST patients stay closed. Uses m01_model.py and m03_forest.py; no new kind of model.

The start (first troponin normal or high) is NOT given to the model: how many of each kind there are is our own choice.
AUC is counted inside each start: a case that rose from a high troponin against controls that stayed high, and the same for
the normal ones. JOINED = the two AUCs, weighted by the number of cases.
Folds: 5 x 4, with equal shares of the four kinds of patients. Ranges, patterns and grades from the training patients only.
Models, as before
  logistic   everything simple (m01);  + stories (m01);  + the grade of all patterns (m03)
  forest     everything simple;  + the grade of all patterns (m03)
  only patterns   the grade alone

RULE, the same as in m01 and m03: the patterns ADD if the gain in AUC (JOINED) is more than 2 corrected standard errors, in
  logistic + stories  or in  forest + grade.  If not, the question of prediction stays closed.

Output: reports/6_model/m04_same_start.txt (aggregate, OK to share); data_local/m04_folds.csv
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import m01_model as m  # first: it sets one thread per process before numpy
import m03_forest as f3
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

b, c = m.b, m.c
WHERE = ("joined", "high", "normal")


def splits(y, high):
    kind = 2 * high.astype(int) + y
    return [s for r in range(m.REPEATS) for s in StratifiedKFold(m.FOLDS, shuffle=True, random_state=m.SEED + r).split(kind, kind)]


def aucs(y, high, score):
    """AUC inside each start, and the two joined (weighted by the number of cases)."""
    a, n = m.auc(y[high], score[high]), y[high].sum()
    o, k = m.auc(y[~high], score[~high]), y[~high].sum()
    return (a * n + o * k) / (n + k), a, o


def evaluate(X1, columns, y, high, tr, te):
    """columns: {arm: (sparse matrix, keys)} -> rows (kind, model, arm, joined, high, normal)"""
    rows = []
    add = lambda kind, model, arm, score: rows.append((kind, model, arm, *aucs(y[te], high[te], score)))  # noqa: E731
    add("logistic", "simple", "-", m.logistic(X1, None, y, tr, te)[0])
    add("forest", "simple", "-", f3.forest(X1, y, tr, te))
    for arm, (S, keys) in columns.items():
        story = np.flatnonzero([b.is_story(k) and not any(q.endswith(f3.NORMAL) for q in b.split_key(k)[0]) for k in keys])
        add("logistic", "+ stories", arm, m.logistic(X1, S[:, story].toarray().astype(float), y, tr, te)[0])
        grade = np.zeros(len(y))
        grade[te], grade[tr] = f3.forest(S, y, tr, te, grades=True)
        add("forest", "only patterns", arm, grade[te])
        G = np.column_stack([X1, grade])
        add("logistic", "+ grade", arm, m.logistic(G, None, y, tr, te)[0])
        add("forest", "+ grade", arm, f3.forest(G, y, tr, te))
    return rows


def some_folds(which):
    warnings.filterwarnings("ignore")
    paths, _ = c.load_paths()
    data, start, rows = m.Data(paths), time.time(), []
    X1, high = data.X1.to_numpy(float), (data.pts["begins"] == "high").to_numpy()
    for n in which:
        tr, te = splits(data.y, high)[n]
        iv = f3.all_intervals(data, data.pts["subject_id"].iloc[tr])
        rows += [(n, *q) for q in evaluate(X1, {arm: f3.pattern_matrix(iv[arm], data.pts, tr, te) for arm in c.ARMS}, data.y, high, tr, te)]
        print(f"   fold {n + 1:>2} done ({(time.time() - start) / 60:.1f} min)", flush=True)
    return rows


def report(res, y, high, path, mc):
    rep = c.Report(path, "m04 – Prediction between patients who started the same way (TRAIN only, cross-validation)", mc)
    rep.line(f"Started high: {int(y[high].sum()):,} cases, {int((1 - y[high]).sum()):,} controls. Started normal: {int(y[~high].sum()):,} cases, {int((1 - y[~high]).sum()):,} controls.")
    rep.line("AUC in patients not used for learning (0.5 = guessing), counted only between patients with the same start. The start is not given to the model.")
    t = {k: g.set_index("fold")[list(WHERE)].sort_index() for k, g in res.groupby(["kind", "model", "arm"])}
    rep.line("")
    rep.line(f"{'':<46}{'JOINED':>8}{'high':>8}{'normal':>8}   gain JOINED (standard error)")
    won = []
    for kind, models in (("logistic", ("+ stories", "+ grade")), ("forest", ("+ grade", "only patterns"))):
        base = t[kind, "simple", "-"]
        rep.line(f"{kind + ', everything simple':<46}" + "".join(f"{base[w].mean():>8.3f}" for w in WHERE))
        for model in models:
            for arm, name in c.ARMS.items():
                q = t[kind, model, arm]
                line = f"{'   ' + model + ', ' + name:<46}" + "".join(f"{q[w].mean():>8.3f}" for w in WHERE)
                if model != "only patterns":
                    d, se = m.mean_se(q["joined"] - base["joined"])
                    line += f"   {d:+.3f} ({se:.3f})  {f3.verdict(d, se)}"
                    if (kind, model) in (("logistic", "+ stories"), ("forest", "+ grade")) and d > 2 * se:
                        won.append(f"{kind} {model}, {name}")
                rep.line(line)
    rep.line("")
    rep.line("THE RULE: the patterns " + ("ADD: " + "; ".join(won) if won else "do NOT clearly add to the prediction."))
    rep.save()


def selftest():
    f3.selftest()
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(4)
    n = 4000
    high = rng.random(n) < .5
    y = (rng.random(n) < np.where(high, .45, .1)).astype(int)
    j, a, o = aucs(y, high, high + rng.normal(0, .01, n))                       # knows only the start
    assert m.auc(y, high + rng.normal(0, .01, n)) > .7 and max(abs(j - .5), abs(a - .5), abs(o - .5)) < .06
    s = y + rng.normal(0, 1, n)                                                  # knows the injury
    assert aucs(y, high, s)[0] > .7
    kind = 2 * high + y
    for tr, te in splits(y, high)[:m.FOLDS]:
        assert not set(tr) & set(te) and np.abs(np.bincount(kind[te]) / len(te) - np.bincount(kind) / n).max() < .01
    print("m04 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    warnings.filterwarnings("ignore")
    paths, mc = c.load_paths()
    out = paths["reports"] / "6_model"
    out.mkdir(parents=True, exist_ok=True)
    data = m.Data(paths)
    y, high = data.y, (data.pts["begins"] == "high").to_numpy()
    assert not [k for k in data.X1.columns if "trop" in k.lower() or "begin" in k.lower() or "start" in k.lower()], "the start is among the columns of the model"
    total, t, workers = m.FOLDS * m.REPEATS, time.time(), f3.n_workers()
    print(f"The simple model has {data.X1.shape[1]} columns. {total} folds, {workers} at a time.", flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(some_folds, list(range(k, total, workers))) for k in range(workers)]):
            rows += job.result()
    print(f"All folds done ({(time.time() - t) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows, columns=["fold", "kind", "model", "arm", *WHERE])
    assert len(res) == total * (2 + 2 * 4) and res[list(WHERE)].notna().all().all()
    res.to_csv(paths["data_local"] / "m04_folds.csv", index=False)
    report(res, y, high, out / "m04_same_start.txt", mc)


if __name__ == "__main__":
    main()

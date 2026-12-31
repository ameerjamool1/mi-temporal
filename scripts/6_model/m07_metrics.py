"""
m07 – MEASURES OF SUCCESS of the final model (m05: logistic, 111 simple numbers + start). The model is not changed.
TRAIN only, by the same cross-validation (5 folds x 4 repeats): every patient is scored by models that did not learn from him.
The TEST patients stay closed.

ROC-AUC, PR-AUC (guessing = the share of injured), and at one working point: recall, specificity, precision, negative
predictive value and alert rate.
WORKING POINT, fixed before the results: the limit that catches 80% of the injured. For every fold the limit is taken from
the OTHER folds, so the recall that comes out need not be exactly 80%.
In brackets: 95% interval, 1,000 bootstrap samples of the patients.

Output: reports/6_model/m07_metrics.txt (aggregate, OK to share).   Press Run (self-test first).   --selftest  only that
"""
import argparse
import warnings

import m05_with_start as m5  # first: it sets one thread per process before numpy
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

m4, m, c = m5.m4, m5.m, m5.c
RECALL, BOOT, SEED = .80, 1000, 2026
NAMES = ("ROC-AUC", "PR-AUC", "recall (sensitivity)", "specificity", "precision", "negative predictive value", "alert rate")


def limits(score, y, fold):
    """alarm yes / no. The limit of a fold = the score that catches 80% of the injured in the other folds."""
    out = np.zeros(len(y), bool)
    for f in np.unique(fold):
        out[fold == f] = score[fold == f] >= np.quantile(score[(fold != f) & (y == 1)], 1 - RECALL)
    return out


def measures(y, score, alarm):
    a, b, d, e = (alarm & (y == 1)).sum(), (alarm & (y == 0)).sum(), (~alarm & (y == 1)).sum(), (~alarm & (y == 0)).sum()
    return np.array([roc_auc_score(y, score), average_precision_score(y, score), a / (a + d), e / (b + e), a / max(1, a + b), e / max(1, d + e), alarm.mean()])


def everything(y, scores, folds, rng):
    """scores, folds: one row per repeat -> value, low, high of every measure"""
    alarms = [limits(s, y, f) for s, f in zip(scores, folds)]
    full = np.mean([measures(y, s, a) for s, a in zip(scores, alarms)], axis=0)
    boot = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        boot.append(np.mean([measures(y[i], s[i], a[i]) for s, a in zip(scores, alarms)], axis=0))
    return full, *np.quantile(boot, [.025, .975], axis=0), alarms


def selftest():
    global BOOT
    keep, BOOT = BOOT, 60
    try:
        rng = np.random.default_rng(7)
        y = (rng.random(20000) < .16).astype(int)
        fold = rng.integers(0, 5, len(y))
        s = np.array([y + rng.normal(0, 1, len(y)) for _ in range(2)])
        v, lo, hi, _ = everything(y, s, [fold, fold], rng)
        assert abs(v[0] - .760) < .015 and abs(v[2] - .8) < .02 and abs(v[3] - .564) < .02 and (lo <= v).all() and (v <= hi).all(), v
        assert abs(v[6] - (.16 * v[2] + .84 * (1 - v[3]))) < .01
        v = everything(y, rng.normal(size=(1, len(y))), [fold], rng)[0]
        assert abs(v[0] - .5) < .02 and abs(v[1] - .16) < .02
    finally:
        BOOT = keep
    print("m07 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    warnings.filterwarnings("ignore")
    paths, mc = c.load_paths()
    data = m.Data(paths)
    y, high = data.y, (data.pts["begins"] == "high").to_numpy()
    X = np.column_stack([data.X1.to_numpy(float), high.astype(float)])
    scores, folds, auc = np.zeros((m.REPEATS, len(y))), np.zeros((m.REPEATS, len(y)), int), []
    for n, (tr, te) in enumerate(m4.splits(y, high)):
        r, f = divmod(n, m.FOLDS)
        s = np.asarray(m.logistic(X, None, y, tr, te)[0], float)
        scores[r, te], folds[r, te] = s, f
        auc.append(m.auc(y[te], s))
        print(f"   fold {n + 1} of {m.FOLDS * m.REPEATS} done", flush=True)
    v, lo, hi, alarms = everything(y, scores, folds, np.random.default_rng(SEED))
    rep = c.Report(paths["reports"] / "6_model" / "m07_metrics.txt", "m07 – Measures of success of the final model (TRAIN only, cross-validation)", mc)
    rep.line(f"{len(y):,} patients, {int(y.sum()):,} injured ({100 * y.mean():.1f}%). Average AUC of the folds: {np.mean(auc):.3f} (m05: 0.721).")
    rep.h("Measures (95% interval)")
    for name, a, b, d in zip(NAMES, v, lo, hi):
        rep.line(f"{name:<28}{a:>7.3f}   ({b:.3f} - {d:.3f})")
    rep.line(f"PR-AUC of guessing: {y.mean():.3f}; the model is {v[1] / y.mean():.1f} times better. Precision {v[4]:.3f} against {y.mean():.3f} without a model: {v[4] / y.mean():.1f} times.")
    a = np.mean([[(q & (y == 1)).sum(), (q & (y == 0)).sum(), (~q & (y == 1)).sum(), (~q & (y == 0)).sum()] for q in alarms], axis=0)
    rep.line(f"Average of the repeats: injured with alarm {a[0]:.0f}, without {a[2]:.0f}; not injured with alarm {a[1]:.0f}, without {a[3]:.0f}")
    rep.h("Injured patients in five equal groups, from the lowest to the highest risk")
    for g in range(5):
        k = [y[np.argsort(np.argsort(s)) * 5 // len(y) == g].mean() for s in scores]
        rep.line(f"group {g + 1}   {100 * np.mean(k):5.1f}%")
    rep.h("Curves (for the figure; average of the repeats)")
    grid = np.linspace(0, 1, 21)
    roc = np.mean([np.interp(grid, *roc_curve(y, s)[:2]) for s in scores], axis=0)
    pr = np.mean([np.interp(grid, *(q[::-1] for q in precision_recall_curve(y, s)[1::-1])) for s in scores], axis=0)
    rep.line("x (false alarms / recall)  " + " ".join(f"{q:.2f}" for q in grid))
    rep.line("ROC: recall                " + " ".join(f"{q:.2f}" for q in roc))
    rep.line("PR:  precision             " + " ".join(f"{q:.2f}" for q in pr))
    rep.line("")
    rep.line("The final proof is the TEST set.")
    rep.save()


if __name__ == "__main__":
    main()

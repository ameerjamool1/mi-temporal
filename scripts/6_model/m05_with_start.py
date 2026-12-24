"""
m05 – THE MODEL MAY KNOW HOW THE PATIENT STARTED (question of the user, 24.12.2026). The models and folds of m04, plus one
column: the first troponin was normal (0) or high (1). TRAIN only, by cross-validation; the TEST patients stay closed.

Why it is not a leak: both starts have cases AND controls, and the first test is known before the second one.
Not given: the exact first troponin, because "rise" is calculated from it; the type of the patient, because it names the group.

Two numbers for every model
  ALL     all patients together: what the model is worth when it also knows the start
  JOINED  only between patients with the same start (as in m04): what it knows beyond the start

RULE, fixed before the results: the patterns ADD if, with the start in the model, the gain in AUC (ALL) is more than 2
corrected standard errors, in logistic + stories or in forest + grade.

Output: reports/6_model/m05_with_start.txt (aggregate, OK to share); data_local/m05_folds.csv
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import m04_same_start as m4  # first: it sets one thread per process before numpy
import numpy as np
import pandas as pd

m, f3, c = m4.m, m4.f3, m4.c
WHERE = ("all", "joined", "high", "normal")
_inside = m4.aucs
m4.aucs = lambda y, high, score: (m.auc(y, score), *_inside(y, high, score))       # m4.evaluate now also gives ALL


def models(X1, columns, y, high, tr, te):
    """-> rows (start known, kind, model, arm, all, joined, high, normal)"""
    rows = [("no", "logistic", "simple", "-", *m4.aucs(y[te], high[te], m.logistic(X1, None, y, tr, te)[0])),
            ("no", "forest", "simple", "-", *m4.aucs(y[te], high[te], f3.forest(X1, y, tr, te))),
            ("only", "-", "start", "-", *m4.aucs(y[te], high[te], high[te].astype(float)))]
    return rows + [("yes", *q) for q in m4.evaluate(np.column_stack([X1, high.astype(float)]), columns, y, high, tr, te)]


def some_folds(which):
    warnings.filterwarnings("ignore")
    paths, _ = c.load_paths()
    data, start, rows = m.Data(paths), time.time(), []
    X1, high = data.X1.to_numpy(float), (data.pts["begins"] == "high").to_numpy()
    for n in which:
        tr, te = m4.splits(data.y, high)[n]
        iv = f3.all_intervals(data, data.pts["subject_id"].iloc[tr])
        rows += [(n, *q) for q in models(X1, {a: f3.pattern_matrix(iv[a], data.pts, tr, te) for a in c.ARMS}, data.y, high, tr, te)]
        print(f"   fold {n + 1:>2} done ({(time.time() - start) / 60:.1f} min)", flush=True)
    return rows


def report(res, y, high, path, mc):
    rep = c.Report(path, "m05 – The model may know how the patient started (TRAIN only, cross-validation)", mc)
    rep.line(f"Cases: {100 * y[high].mean():.0f}% of those who started high, {100 * y[~high].mean():.0f}% of those who started normal.")
    rep.line("ALL = AUC over all patients. JOINED = only between patients with the same start. 0.5 = guessing.")
    t = {k: g.set_index("fold")[list(WHERE)].sort_index() for k, g in res.groupby(["known", "kind", "model", "arm"])}
    show = lambda text, q: f"{text:<50}" + "".join(f"{q[w].mean():>8.3f}" for w in WHERE)  # noqa: E731
    rep.line("")
    rep.line(f"{'':<50}" + "".join(f"{w.upper() if w in ('all', 'joined') else w:>8}" for w in WHERE) + "   gain ALL (standard error)")
    rep.line(show("only the start, nothing else", t["only", "-", "start", "-"]))
    won = []
    for kind, more in (("logistic", ("+ stories", "+ grade")), ("forest", ("+ grade",))):
        old, base = t["no", kind, "simple", "-"], t["yes", kind, "simple", "-"]
        rep.line("")
        rep.line(show(f"{kind}, everything simple", old))
        d, se = m.mean_se(base["all"] - old["all"])
        rep.line(show(f"{kind}, everything simple + START", base) + f"   {d:+.3f} ({se:.3f})  {f3.verdict(d, se)}")
        for model in more:
            for arm, name in c.ARMS.items():
                q = t["yes", kind, model, arm]
                d, se = m.mean_se(q["all"] - base["all"])
                rep.line(show(f"      {model}, {name}", q) + f"   {d:+.3f} ({se:.3f})  {f3.verdict(d, se)}")
                if (kind, model) in (("logistic", "+ stories"), ("forest", "+ grade")) and d > 2 * se:
                    won.append(f"{kind} {model}, {name}")
    rep.line("")
    rep.line("Gain of START: against the same model without it. Gain of the patterns: against the model that already has START.")
    rep.line("THE RULE: with the start in the model the patterns " + ("ADD: " + "; ".join(won) if won else "do NOT clearly add to the prediction."))
    rep.save()


def selftest():
    keep, m4.aucs = m4.aucs, _inside                         # m04 tests itself with its own three numbers
    m4.selftest()
    m4.aucs = keep
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(6)
    n = 1500
    high = rng.random(n) < .5
    y = (rng.random(n) < np.where(high, .4, .1)).astype(int)
    pts = pd.DataFrame({"subject_id": range(n), "group": np.where(y == 1, "case", "control"), "win_start": -15.})
    first = rng.random(n) < .5
    iv = pd.DataFrame([(i, q, -14. + 3 * j, -13. + 3 * j) for i in range(n) for j, q in enumerate(("HR_INC", "BP_BELOW") if first[i] else ("BP_BELOW", "HR_INC"))], columns=["subject_id", "concept", "start_h", "end_h"])
    tr, te = m4.splits(y, high)[0]
    r = pd.DataFrame(models(rng.normal(size=(n, 4)), {"F": f3.pattern_matrix(iv, pts, tr, te)}, y, high, tr, te), columns=["known", "kind", "model", "arm", *WHERE]).set_index(["known", "kind", "model"])
    assert len(r) == 3 + 2 + 4 and abs(r.loc[("only", "-", "start"), "joined"] - .5) < 1e-9 < r.loc[("only", "-", "start"), "all"] - .6
    # the start helps over all patients and not inside a start
    a, b = r.loc[("yes", "logistic", "simple")], r.loc[("no", "logistic", "simple")]
    assert a["all"] > b["all"] + .08 and abs(a["joined"] - .5) < .1, r
    print("m05 self-test passed (synthetic data).", flush=True)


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
    total, t, workers = m.FOLDS * m.REPEATS, time.time(), f3.n_workers()
    print(f"{data.X1.shape[1]} simple columns + the start. {total} folds, {workers} at a time.", flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(some_folds, list(range(k, total, workers))) for k in range(workers)]):
            rows += job.result()
    print(f"All folds done ({(time.time() - t) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows, columns=["fold", "known", "kind", "model", "arm", *WHERE])
    assert len(res) == total * (3 + 2 + 2 * 4) and res[list(WHERE)].notna().all().all()
    res.to_csv(paths["data_local"] / "m05_folds.csv", index=False)
    f = paths["data_local"] / "m04_folds.csv"
    if f.exists():
        a = pd.read_csv(f).query("model == 'simple'").set_index(["kind", "fold"])["joined"].sort_index()
        b = res[(res["known"] == "no") & (res["model"] == "simple")].set_index(["kind", "fold"])["joined"].sort_index()
        assert np.allclose(a, b, atol=1e-6), "the models without the start differ from m04"
        print("Check passed: without the start the models are the same as in m04.", flush=True)
    report(res, y, high, out / "m05_with_start.txt", mc)


if __name__ == "__main__":
    main()

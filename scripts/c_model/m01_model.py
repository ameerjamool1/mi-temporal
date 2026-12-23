"""
m01 – THE MODEL (step 07): do the stories help to predict the injury, beyond everything simple we know?
TRAIN only, by cross-validation; the TEST patients stay closed.

The same patients in every model; nobody and no variable is taken out.
  Model 1   background, treatments, laboratory tests and simple numbers of ALL variables
  Model 2   model 1 + the stories (KarmaLego, who started first)
  Stories   only the stories, for comparison
Each with the stories of PeerNorm (P) and of the fixed range (F).

MODEL 1 HOLDS
  background   age, sex, admission reason, admission type, service, ICU type, surgery before the ICU, hours from the
               hospital to the ICU, chronic conditions; hours in the ICU and hours of the window
  numbers      last / lowest / highest value in the window and "not measured": HR, MAP, SBP, DBP, Shock Index, RR, SpO2,
               urine, temperature, Hb, lactate, GCS, RASS, Braden, FiO2, PEEP; AF or flutter in the window
  treatments   yes / no in the window: vasopressor, dose up, dose down, fluid bolus, transfusion, ventilation, sedation,
               rate control, furosemide
  NOT used     baseline troponin and type of rise (they belong to the definition of the injury); heart failure (its code
               is given at discharge and may be a result of the injury).
CROSS-VALIDATION  5 folds x 4 repeats, the same folds for all models. In every fold, from the training patients ONLY:
  ranges -> intervals -> stories (at least 5% of the cases or controls) -> the strongest stories -> model.
  A story enters as its mean duration in hours, 0 = the patient does not have it.
TWO KINDS OF MODEL
  logistic   regression with L2; its strength and the number of stories (0, 10, 30 or 100) by an inner 3-fold CV. MAIN.
  boosting   gradient-boosted trees with fixed settings, the 30 strongest stories. Check: also sees bends and combinations.
MEASURES  AUC (0.5 = guessing, 1 = perfect) and average precision (guessing = the share of cases).

RULE, fixed before the results (23.12.2026)
  The stories ADD if, in the logistic model, model 2 is better than model 1 in AUC by more than 2 standard errors
  (corrected for overlapping folds, Nadeau & Bengio 2003). P against F is judged in the same way.
  If they do not add, that is the answer: they describe what happens before the injury, but simple numbers are enough
  to predict it.
LIMIT  The admission reason and the chronic conditions come from codes given at discharge. They are the same in both
  models, so the comparison is fair, but the AUC itself is a little too good for use at the bedside.

Inputs : data_local/ files of the pipeline (run_all.py) + v01_chart / v01_input
Outputs: reports/c_model/m01_model.txt   aggregate, OK to share
         data_local/m01_folds.csv, m01_chosen.csv
Press Run (self-test first).   --selftest  only the self-test
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"            # before numpy: the folds already run side by side
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / "a_abstraction"), str(_scripts / "b_karmalego")]
import a_common as c  # noqa: E402
import a00_ranges as a00  # noqa: E402
import a01_states as a01  # noqa: E402
import a02_trends as a02  # noqa: E402
import a03_intervals_report as a03  # noqa: E402
import b01_karmalego as b  # noqa: E402

try:
    from scipy.stats import rankdata
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold
except ImportError:
    sys.exit("The package scikit-learn is missing. In the PyCharm terminal: pip install scikit-learn")

FOLDS, REPEATS, SEED = 5, 4, 2026
STRENGTHS, SIZES, TREE_STORIES = (0.001, 0.003, 0.01, 0.03, 0.1), (0, 10, 30, 100), 30
CHRONIC = ["htn", "diabetes", "ckd", "copd", "afib", "liver", "cancer", "prior_stroke"]
GROUPS = ["admission_reason", "admission_type", "service", "icu_type"]
CHART = {"GCS": ([220739, 223900, 223901], (3, 15)), "RASS": ([228096], (-5, 4)), "Braden": ([224054, 224055, 224056, 224057, 224058, 224059], (6, 23)),
         "FiO2": ([223835], (21, 100)), "PEEP": ([220339], (0, 30))}
FUROSEMIDE = [221794, 228340]


# ---------------------------------------------------------------- model 1: everything simple
def chart_values(chart, pts):
    """GCS and Braden = sum of their parts, only if all were charted together. Values inside the window."""
    out = []
    x = chart[chart["valuenum"].notna()].merge(pts[["subject_id", "win_start"]], on="subject_id")
    x["t"] = (x["charttime"] - x["t0"]).dt.total_seconds() / 3600
    x = x[(x["t"] >= x["win_start"] - c.EPS) & (x["t"] < c.WIN_END - c.EPS)]
    for name, (items, (lo, hi)) in CHART.items():
        q = x[x["itemid"].isin(items)].drop_duplicates(["subject_id", "t", "itemid"])
        g = q.groupby(["subject_id", "t"]).agg(value=("valuenum", "sum"), parts=("itemid", "size")).reset_index()
        g = g[g["parts"] == len(items)]
        if name == "FiO2":
            g["value"] = np.where(g["value"] <= 1, 100 * g["value"], g["value"])
        out.append(g[g["value"].between(lo, hi)].assign(variable=name)[["subject_id", "variable", "t", "value"]])
    return pd.concat(out, ignore_index=True)


def simple_table(pts, values, treat, features, icu_hours):
    """One row per patient; missing numbers stay missing (filled inside the folds)."""
    ids = pts["subject_id"]
    X = {}
    f = features.drop_duplicates("subject_id").set_index("subject_id").reindex(ids)
    missing = [k for k in ["age", "sex", "surgery_before_icu", "hours_hosp_to_icu", *CHRONIC, *GROUPS] if k not in f.columns]
    assert not missing, f"not in similarity_features: {missing}"
    X["age"] = f["age"].astype(float).to_numpy()
    X["male"] = (f["sex"].astype(str).str.upper().str[0] == "M").astype(float).to_numpy()
    X["surgery before ICU"] = f["surgery_before_icu"].astype(float).to_numpy()
    X["log hours hospital to ICU"] = np.log1p(f["hours_hosp_to_icu"].astype(float).clip(lower=0)).to_numpy()
    for k in CHRONIC:
        X[f"chronic: {k}"] = f[k].astype(float).to_numpy()
    X["chronic conditions, number"] = f[CHRONIC].astype(float).sum(axis=1).to_numpy()
    for k in GROUPS:
        v = f[k].astype(str)
        for level, n in v.value_counts().items():
            if n >= 20:
                X[f"{k}: {level}"] = (v == level).astype(float).to_numpy()
    X["log hours in ICU"] = np.log(np.maximum(icu_hours, 1))
    X["hours of the window"] = (c.WIN_END - pts["win_start"]).to_numpy()
    g = values.sort_values("t", kind="stable").groupby(["variable", "subject_id"])["value"].agg(["last", "min", "max"])
    for v in values["variable"].unique():
        q = g.loc[v].reindex(ids)
        if v == "AF":
            X["AF in the window"] = q["max"].fillna(0).to_numpy()
            continue
        for s, word in (("last", "last"), ("min", "lowest"), ("max", "highest")):
            X[f"{v} {word}"] = q[s].to_numpy(float)
        X[f"{v} not measured"] = q["last"].isna().astype(float).to_numpy()
    for k, q in treat.groupby("concept"):
        X[f"treatment: {k}"] = ids.isin(q["subject_id"]).astype(float).to_numpy()
    return pd.DataFrame(X)


class Data:
    def __init__(self, paths):
        loc = paths["data_local"]
        need = ["v01_chart.parquet", "v01_input.parquet", "a_treatments.parquet", "similarity_features.parquet", "x10_peer_groups.parquet"]
        miss = [f for f in need if not (loc / f).exists()]
        if miss:
            sys.exit(f"Not found in data_local: {miss}. Run scripts/run_all.py first.")
        self.pts = pts = c.load_train(paths)
        self.y = (pts["group"] == "case").to_numpy().astype(int)
        wv = c.window_values(c.load_measurements(paths, pts), pts)
        ch = chart_values(pd.read_parquet(loc / "v01_chart.parquet"), pts)
        inp = pd.read_parquet(loc / "v01_input.parquet")
        inp = inp[inp["itemid"].isin(FUROSEMIDE)].merge(pts[["subject_id", "win_start"]], on="subject_id")
        s, e = ((inp[k] - inp["t0"]).dt.total_seconds() / 3600 for k in ("starttime", "endtime"))
        furo = inp.loc[(s < c.WIN_END) & (e >= inp["win_start"]), ["subject_id"]].assign(concept="FUROSEMIDE")
        treat = pd.concat([pd.read_parquet(loc / "a_treatments.parquet")[["subject_id", "concept"]], furo], ignore_index=True)
        co = pd.read_csv(loc / "cohort.csv", parse_dates=["intime", "t0"], usecols=["subject_id", "intime", "t0"]).set_index("subject_id").loc[pts["subject_id"]]
        icu = (co["t0"] - co["intime"]).dt.total_seconds().to_numpy() / 3600 + c.WIN_END        # known at t0-3h
        self.X1 = simple_table(pts, pd.concat([wv[["subject_id", "variable", "t", "value"]], ch], ignore_index=True), treat,
                               pd.read_parquet(loc / "similarity_features.parquet"), icu)
        self.wv = wv[wv["variable"].isin(c.PATTERN_VARS)]
        self.points = c.hourly_points(self.wv)
        self.trends = a02.build(c.hourly_points(self.wv[~self.wv["carried"]]))
        self.groups = pd.read_parquet(loc / "x10_peer_groups.parquet")
        assert set(self.groups["subject_id"]) == set(pts["subject_id"]), "x10 patients differ from TRAIN"

    def intervals(self, known):
        """{arm: intervals of everybody}; the ranges come only from the controls among the patients in known."""
        half = self.pts[self.pts["subject_id"].isin(set(known))]
        ctrl = set(half.loc[half["group"] == "control", "subject_id"])
        groups = self.groups.assign(control_ids=[[p for p in g if p in ctrl] for g in self.groups["control_ids"]])
        everything, c.VARIABLES = c.VARIABLES, c.PATTERN_VARS
        try:
            rng = a00.build(self.wv, half, groups)
        finally:
            c.VARIABLES = everything
        return {arm: a03.pattern_table(a01.intervals(a01.label_points(self.points, rng[(rng["arm"] == arm) & (rng["width"] == c.MAIN_WIDTH)]))[0], self.trends, self.pts)
                for arm in c.ARMS}


# ---------------------------------------------------------------- stories as columns
def story_columns(iv, pts, tr):
    """Stories found in the training rows -> matrix for everybody (mean duration, 0 = absent), names."""
    pat, _ = b.mine(iv, pts.iloc[tr])
    keys = [k for k in pat["key"] if b.is_story(k)]
    S = np.zeros((len(pts), len(keys)))
    if keys:
        f = b.count_patterns(iv, pts, keys)
        S[pd.Index(pts["subject_id"]).get_indexer(f["subject_id"]), f["pattern_id"]] = f["mean_dur_h"]
    return S, keys


def ranking(S, y):
    """Columns from the largest to the smallest |z| of the difference between two proportions."""
    has, n1, n0 = S > 0, y.sum(), (1 - y).sum()
    q = has.mean(axis=0)
    d = has[y == 1].mean(axis=0) - has[y == 0].mean(axis=0)
    return np.argsort(-np.abs(d) / np.sqrt(np.maximum(q * (1 - q), 1e-9) * (1 / n1 + 1 / n0)), kind="stable")


# ---------------------------------------------------------------- models
def auc(y, score):
    r, n1 = rankdata(score), y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def logistic(X1, S, y, tr, te):
    """X1: simple numbers or None; S: stories or None. -> scores of te, columns of S that entered."""
    S = np.zeros((len(y), 0)) if S is None else S
    sizes = sorted({min(k, S.shape[1]) for k in SIZES if k or X1 is not None})

    def fit(rows, new):
        order, out = ranking(S[rows], y[rows]) if S.shape[1] else np.arange(0), {}
        base = np.zeros((len(y), 0)) if X1 is None else np.where(np.isnan(X1), np.nan_to_num(np.nanmedian(X1[rows], axis=0)), X1)
        for k in sizes:
            X = np.column_stack([base, S[:, order[:k]]])
            X = X[:, X[rows].std(axis=0) > 0]
            X = (X - X[rows].mean(axis=0)) / X[rows].std(axis=0)
            X = np.clip(X, -5, 5)
            for C in STRENGTHS:
                out[k, C] = LogisticRegression(C=C, solver="newton-cholesky").fit(X[rows], y[rows]).decision_function(X[new]) if X.shape[1] else np.zeros(len(new))
        return out, order
    inner = [(tr[v], fit(tr[u], tr[v])[0]) for u, v in StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr, y[tr])]
    best = max(inner[0][1], key=lambda o: (np.mean([auc(y[v], q[o]) for v, q in inner]), -o[0], -o[1]))
    out, order = fit(tr, te)
    return out[best], order[:best[0]]


def boosting(X1, S, y, tr, te):
    top = ranking(S[tr], y[tr])[:TREE_STORIES] if S is not None else []
    X = np.column_stack([q for q in (X1, None if S is None else S[:, top]) if q is not None])
    m = HistGradientBoostingClassifier(learning_rate=.05, max_iter=150, max_depth=3, min_samples_leaf=20, l2_regularization=1., random_state=SEED)
    return m.fit(X[tr], y[tr]).decision_function(X[te]), top


def evaluate(X1, stories, y, tr, te):
    """stories: {arm: (matrix, keys)}. -> rows (kind, model, arm, AUC, average precision), chosen stories."""
    rows, chosen = [], []
    for kind, fit in (("logistic", logistic), ("boosting", boosting)):
        todo = [("model 1", "-", X1, None)] + [(m, arm, x, stories[arm][0]) for arm in stories for m, x in (("model 2", X1), ("stories", None))]
        for model, arm, x, S in todo:
            score, cols = fit(x, S, y, tr, te)
            rows.append((kind, model, arm, auc(y[te], score), average_precision_score(y[te], score)))
            if kind == "logistic" and model == "model 2":
                chosen += [(arm, stories[arm][1][k]) for k in cols]
    return rows, chosen


def splits(y):
    return [s for r in range(REPEATS) for s in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r).split(y, y)]


def some_folds(which):
    """Runs in its own process: reads the data once and works through its folds."""
    warnings.filterwarnings("ignore")
    paths, _ = c.load_paths()
    data, start, rows, chosen = Data(paths), time.time(), [], []
    X1 = data.X1.to_numpy(float)
    for n in which:
        tr, te = splits(data.y)[n]
        iv = data.intervals(data.pts["subject_id"].iloc[tr])
        r, ch = evaluate(X1, {arm: story_columns(iv[arm], data.pts, tr) for arm in c.ARMS}, data.y, tr, te)
        rows += [(n, *q) for q in r]
        chosen += [(n, *q) for q in ch]
        print(f"   fold {n + 1:>2} done ({(time.time() - start) / 60:.1f} min)", flush=True)
    return rows, chosen


# ---------------------------------------------------------------- report
def mean_se(d):
    """Mean and corrected standard error over the folds (test : training = 1 : FOLDS - 1)."""
    d = np.asarray(d, float)
    return d.mean(), np.sqrt((1 / len(d) + 1 / (FOLDS - 1)) * d.var(ddof=1))


def report(res, chosen, data, path, mc):
    y, X1 = data.y, data.X1
    n1, n0, total = int(y.sum()), int((1 - y).sum()), FOLDS * REPEATS
    rep = c.Report(path, "m01 – Do the stories help to predict the injury? (TRAIN only, cross-validation)", mc)
    rep.line(f"Patients: {n1:,} cases, {n0:,} controls. {FOLDS} folds x {REPEATS} repeats. Model 1 has {X1.shape[1]} columns.")
    rep.line("Mean over patients that did not take part in the learning. The rule was fixed before the results (head of the script).")
    t = {k: g.set_index("fold")[["auc", "ap"]].sort_index() for k, g in res.groupby(["kind", "model", "arm"])}
    names = [("model 1", "-", "Model 1: everything simple"), ("model 2", "P", "Model 2: + stories, PeerNorm"), ("model 2", "F", "Model 2: + stories, fixed range"),
             ("stories", "P", "Only stories, PeerNorm"), ("stories", "F", "Only stories, fixed range")]
    for kind in ("logistic", "boosting"):
        rep.h(f"{kind}" + (" (main)" if kind == "logistic" else " (check)"))
        rep.line(f"{'':<36}{'AUC':>7}{'worst - best fold':>20}{'average precision':>20}   (guessing {n1 / (n1 + n0):.3f})")
        for model, arm, text in names:
            q = t[kind, model, arm]
            rep.line(f"{text:<36}{q['auc'].mean():>7.3f}{q['auc'].min():>12.3f} - {q['auc'].max():.3f}{q['ap'].mean():>20.3f}")
        rep.line("Differences: mean (standard error)")
        for text, a, k in (("stories add, PeerNorm", ("model 2", "P"), ("model 1", "-")), ("stories add, fixed range", ("model 2", "F"), ("model 1", "-")), ("PeerNorm minus fixed range, model 2", ("model 2", "P"), ("model 2", "F")),
                           ("PeerNorm minus fixed range, only stories", ("stories", "P"), ("stories", "F"))):
            m, se = mean_se(t[(kind, *a)]["auc"] - t[(kind, *k)]["auc"])
            m2, se2 = mean_se(t[(kind, *a)]["ap"] - t[(kind, *k)]["ap"])
            verdict = "YES" if m > 2 * se else "NO (worse)" if m < -2 * se else "no clear difference"
            rep.line(f"   {text:<42} AUC {m:+.3f} ({se:.3f})   average precision {m2:+.3f} ({se2:.3f})   {verdict}")
    rep.h("The rule (logistic, AUC)")
    for arm, name in c.ARMS.items():
        m, se = mean_se(t["logistic", "model 2", arm]["auc"] - t["logistic", "model 1", "-"]["auc"])
        k = chosen[chosen["arm"] == arm].groupby("fold").size().reindex(range(total)).fillna(0)
        rep.line(f"{name}: the stories {'ADD' if m > 2 * se else 'do NOT clearly add'}. The model wanted no story at all in {int((k == 0).sum())} of {total} folds; median number of stories {k.median():.0f}.")
    rep.h("Which stories does model 2 take most often? (share of the folds, up to 15; at least a quarter of the folds)")
    for arm, name in c.ARMS.items():
        q = chosen[chosen["arm"] == arm]["key"].value_counts() / total
        rep.line(f"{name}:")
        for key, v in q[q >= .25].head(15).items():
            rep.line(f"   {100 * v:>4.0f}%  {b.in_words(key)}")
        if not (q >= .25).any():
            rep.line("   none")
    rep.h("What does model 1 look at? (logistic on all TRAIN, effect per standard deviation, 15 largest)")
    X = np.where(np.isnan(X1), np.nan_to_num(np.nanmedian(X1, axis=0)), X1)
    ok = X.std(axis=0) > 0
    w = LogisticRegression(C=.01, solver="newton-cholesky").fit(np.clip((X[:, ok] - X[:, ok].mean(axis=0)) / X[:, ok].std(axis=0), -5, 5), y).coef_[0]
    for i in np.argsort(-np.abs(w))[:15]:
        rep.line(f"   {w[i]:+.2f}  {X1.columns[ok][i]}")
    rep.line("Not causes. Columns that go together share their effect. + = more injury.")
    rep.save()


# ---------------------------------------------------------------- self-test
def selftest():
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(21)
    t0 = pd.Timestamp("2150-01-01")
    pts = pd.DataFrame({"subject_id": [1, 2], "win_start": [-15., -5.]})
    ch = pd.DataFrame([(1, 220739, 4., -10), (1, 223900, 5., -10), (1, 223901, 6., -10), (1, 220739, 4., -8), (1, 223835, .5, -6), (2, 223835, 40., -6), (2, 220339, 5., -4), (1, 220339, 5., -2)],
                      columns=["subject_id", "itemid", "valuenum", "h"])
    ch = ch.assign(t0=t0, charttime=t0 + pd.to_timedelta(ch["h"], unit="h"))
    got = sorted(chart_values(ch, pts).itertuples(index=False, name=None))
    assert got == [(1, "FiO2", -6, 50), (1, "GCS", -10, 15), (2, "PEEP", -4, 5)], got
    assert auc(np.array([0, 1, 0, 1]), np.array([1., 2., 2., 3.])) == .875
    # a story that means something is found and helps; the same data with shuffled groups gives nothing
    n = 700
    p = pd.DataFrame({"subject_id": range(n), "group": np.where(np.arange(n) < 250, "case", "control"), "win_start": -15.}).sample(frac=1, random_state=2).reset_index(drop=True)
    y = (p["group"] == "case").to_numpy().astype(int)
    rows = []
    for s, k in zip(p["subject_id"], y):
        names = ["HR_INC", "BP_BELOW", "RR_ABOVE"] if rng.random() < (.7 if k else .2) else ["BP_BELOW", "RR_ABOVE", "HR_INC"]
        rows += [(s, q, -14. + 3 * i, -13. + 3 * i) for i, q in enumerate(names)]
    iv = pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"])
    X1 = np.column_stack([y + rng.normal(0, 2, n), rng.normal(size=(n, 3))])
    X1[rng.random(n) < .1, 1] = np.nan
    for real in (True, False):
        yy = y if real else rng.permutation(y)
        pp = p.assign(group=np.where(yy == 1, "case", "control"))
        r = pd.DataFrame([q for tr, te in splits(yy)[:FOLDS] for q in evaluate(X1, {"P": story_columns(iv, pp, tr)}, yy, tr, te)[0]], columns=["kind", "model", "arm", "auc", "ap"]).groupby(["kind", "model"])["auc"].mean()
        if real:
            assert r["logistic", "model 2"] > r["logistic", "model 1"] + .05 and r["boosting", "model 2"] > r["boosting", "model 1"] + .05 and r["logistic", "stories"] > .7, r
        else:
            assert (r - .5).abs().max() < .1, f"AUC without any signal: information leaks\n{r}"
    print("m01 self-test passed (synthetic data).", flush=True)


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
    warnings.filterwarnings("ignore")
    data = Data(paths)                                                    # stops here, not in the processes, if something is missing
    total, t = FOLDS * REPEATS, time.time()
    workers = max(1, min((os.cpu_count() or 2) - 1, 5))
    print(f"Model 1 has {data.X1.shape[1]} columns. {total} folds, {workers} at a time; a line appears after each fold.", flush=True)
    rows, chosen = [], []
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(some_folds, list(range(k, total, workers))) for k in range(workers)]):
            r, ch = job.result()
            rows, chosen = rows + r, chosen + ch
    print(f"All folds done ({(time.time() - t) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows, columns=["fold", "kind", "model", "arm", "auc", "ap"])
    assert len(res) == total * 10 and res[["auc", "ap"]].notna().all().all()
    chosen = pd.DataFrame(chosen, columns=["fold", "arm", "key"])
    res.to_csv(paths["data_local"] / "m01_folds.csv", index=False)
    chosen.to_csv(paths["data_local"] / "m01_chosen.csv", index=False)
    report(res, chosen, data, out / "m01_model.txt", mc)


if __name__ == "__main__":
    main()

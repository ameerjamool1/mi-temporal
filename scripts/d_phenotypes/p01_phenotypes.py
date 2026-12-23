"""
p01 – PHENOTYPES (step 09): are there different KINDS of injured patients, by what happened in the 12 hours before?
TRAIN only; the TEST patients stay closed.

CARD of a patient   for each of the six concepts (BP, HR, RR, SPO2, URINE, TEMP): share of the hours of the window spent
                    above and below what is expected, and rising and falling. Every column is standardized.
GROUPING            only the injured patients (cases), k-means, 2 to 6 groups. The computer sees nothing but the card.
Both ranges: fixed (F) and PeerNorm (P).

RULES, fixed before the results (23.12.2026). A number of groups k is accepted if
  STABLE    when 80% of the patients are grouped again (100 times), every group comes back: mean Jaccard >= 0.75
  SIZE      every group has at least 10% of the cases
  Of the accepted numbers the largest is taken. Then:
  SEPARATE  the groups stand apart (silhouette) more than in 95% of 200 artificial data sets that have the same columns
            and the same correlations but NO groups. (A computer always returns groups, also from one continuous cloud.)
  TYPES     = stable and separate.
  GRADIENT  = stable, not separate: a useful division of a continuum, not natural types. They must not be called types.
  NOTHING   = no stable division.
THEN, for the description:
  meaning     do the groups differ in what the computer did not see (age, kidney disease, treatments, death ...)?
              Chi-square or Kruskal-Wallis, false discovery rate 5%.
  uniqueness  the controls are put into the nearest group. If they fall into the groups in the same shares as the cases,
              these are groups of ICU patients, not of heart injury.
  stories     which stories are more frequent in each group. They are built from the same measurements as the card, so this
              explains a group and proves nothing.
Names are given by people, after the results.

Inputs : data_local/ files of the pipeline; MIMIC-IV hosp/admissions (death in hospital; left out if not found)
Outputs: reports/d_phenotypes/p01_phenotypes.txt   aggregate, OK to share
         data_local/p01_groups.csv                 NEVER share
Press Run (self-test first).   --selftest  only the self-test
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / "a_abstraction"), str(_scripts / "b_karmalego"), str(_scripts.parent)]
import a_common as c  # noqa: E402
import b01_karmalego as b  # noqa: E402

try:
    from scipy.stats import chi2_contingency, kruskal, norm, rankdata
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
except ImportError:
    sys.exit("The package scikit-learn is missing. In the PyCharm terminal: pip install scikit-learn")

NUMBERS, SEED = (2, 3, 4, 5, 6), 2026
RESAMPLES, SHARE, MIN_JACCARD, MIN_SIZE, NULLS = 100, .8, .75, .10, 200
WORDS = {"ABOVE": "high", "BELOW": "low", "INC": "rising", "DEC": "falling"}


# ---------------------------------------------------------------- the card
def cards(iv, pts):
    """Share of the window hours each patient spends in every concept. Columns nobody has are left out."""
    hours = (c.WIN_END - pts.set_index("subject_id")["win_start"])
    t = iv.assign(h=iv["end_h"] - iv["start_h"]).groupby(["subject_id", "concept"])["h"].sum().unstack(fill_value=0)
    t = t.reindex(index=pts["subject_id"], fill_value=0).fillna(0)
    t = t.div(hours.reindex(t.index), axis=0)
    assert (t.to_numpy() <= 1 + 1e-6).all(), "more hours than the window has"
    return t[sorted(t.columns)]


# ---------------------------------------------------------------- grouping
def group(Z, k, seed=SEED, starts=20):
    return KMeans(k, n_init=starts, random_state=seed).fit(Z)


def stability(Z, k, rng):
    """Mean Jaccard of every group with its best partner when 80% of the patients are grouped again."""
    full, J = group(Z, k).labels_, []
    for r in range(RESAMPLES):
        i = rng.choice(len(Z), int(SHARE * len(Z)), replace=False)
        new, old = group(Z[i], k, seed=r, starts=5).labels_, full[i]
        J.append([max(((old == a) & (new == q)).sum() / max(1, ((old == a) | (new == q)).sum()) for q in range(k)) for a in range(k)])
    return full, np.mean(J, axis=0)


def one_cloud(X, rng):
    """Artificial patients: the same columns and the same rank correlations, but one continuous cloud."""
    G = norm.ppf(np.column_stack([rankdata(q) for q in X.T]) / (len(X) + 1))
    R = np.corrcoef(G.T) + 1e-6 * np.eye(X.shape[1])
    N = rng.multivariate_normal(np.zeros(X.shape[1]), R, size=len(X))
    return np.column_stack([np.sort(X[:, j])[np.argsort(np.argsort(N[:, j]))] for j in range(X.shape[1])])


def scale(X, like=None):
    like = X if like is None else like
    s = like.std(axis=0)
    return (X - like.mean(axis=0)) / np.where(s > 0, s, 1)


def decide(X, rng):
    """X: cards of the cases. -> table per k, chosen k (or None), verdict, labels, p of the separation"""
    Z, rows, labels = scale(X), [], {}
    for k in NUMBERS:
        labels[k], J = stability(Z, k, rng)
        small = np.bincount(labels[k]).min() / len(Z)
        rows.append((k, J.min(), J.mean(), small, silhouette_score(Z, labels[k]), J.min() >= MIN_JACCARD and small >= MIN_SIZE))
    t = pd.DataFrame(rows, columns=["k", "weakest", "mean", "smallest", "silhouette", "accepted"])
    good = t.loc[t["accepted"], "k"]
    if not len(good):
        return t, None, "NOTHING", None, np.nan
    k = int(good.max())
    null = [silhouette_score(q, group(q, k, starts=5).labels_) for q in (scale(one_cloud(X, rng)) for _ in range(NULLS))]
    p = (1 + sum(v >= t.set_index("k").loc[k, "silhouette"] for v in null)) / (1 + NULLS)
    lab = labels[k]
    order = np.argsort(-np.bincount(lab))                                  # group 1 = the largest
    return t, k, "TYPES" if p < .05 else "GRADIENT", np.argsort(order)[lab], p


# ---------------------------------------------------------------- description
def outside(paths, pts):
    """What the computer did not see. Yes / no columns as 0 / 1, numbers as numbers."""
    loc, ids = paths["data_local"], pts["subject_id"]
    f = pd.read_parquet(loc / "similarity_features.parquet").drop_duplicates("subject_id").set_index("subject_id").reindex(ids)
    out = {"age": f["age"].astype(float).to_numpy()}
    if "sex" in f:
        out["male"] = (f["sex"].astype(str).str.upper().str[0] == "M").to_numpy()
    for k, name in (("ckd", "kidney disease"), ("heart_failure", "heart failure"), ("afib", "atrial fibrillation"), ("htn", "hypertension"), ("diabetes", "diabetes"),
                    ("copd", "COPD"), ("liver", "liver disease"), ("cancer", "cancer"), ("surgery_before_icu", "surgery before the ICU")):
        if k in f:
            out[name] = f[k].astype(float).to_numpy() > 0
    if "admission_reason" in f:
        for level, n in f["admission_reason"].astype(str).value_counts().items():
            if n >= 50:
                out[f"admitted for: {level}"] = (f["admission_reason"].astype(str) == level).to_numpy()
    tr = pd.read_parquet(loc / "a_treatments.parquet")
    for k, name in (("VASOPRESSOR", "vasopressor"), ("INVASIVE_VENT", "ventilation"), ("SEDATION", "sedation"), ("FLUID_BOLUS", "fluid bolus"), ("TRANSFUSION", "transfusion")):
        out[name] = ids.isin(tr.loc[tr["concept"] == k, "subject_id"]).to_numpy()
    wv = c.window_values(c.load_measurements(paths, pts), pts)
    for v, how in (("Lactate", "max"), ("Hb", "min")):
        out[f"{v} ({'highest' if how == 'max' else 'lowest'})"] = ids.map(wv[wv["variable"] == v].groupby("subject_id")["value"].agg(how)).to_numpy(float)
    co = pd.read_csv(loc / "cohort.csv", parse_dates=["intime", "t0"]).set_index("subject_id").reindex(ids)
    out["hours in the ICU before the test"] = ((co["t0"] - co["intime"]).dt.total_seconds() / 3600).to_numpy()
    if "type" in co:
        out["injury type 2 (rise on a raised level)"] = (co["type"].astype(str) == "type 2").to_numpy()
    out["hours of the window"] = (c.WIN_END - pts["win_start"]).to_numpy()
    try:
        from src.config import load_config
        from src.io_mimic import mimic_file
        a = pd.read_csv(mimic_file(load_config(), "hosp", "admissions"), usecols=["hadm_id", "hospital_expire_flag"]).set_index("hadm_id")["hospital_expire_flag"]
        out["died in hospital"] = co["hadm_id"].map(a).to_numpy() == 1
    except Exception as e:  # the file or a column is not there: go on without it
        print(f"   death in hospital left out ({type(e).__name__}: {e})", flush=True)
    return pd.DataFrame(out)


def compare(v, lab):
    """p value: do the groups differ in v?"""
    v = np.asarray(v)
    if v.dtype == bool:
        t = np.array([[((lab == g) & (v == s)).sum() for s in (True, False)] for g in np.unique(lab)])
        return chi2_contingency(t)[1] if (t.sum(axis=0) > 0).all() else 1.
    parts = [v[(lab == g) & ~np.isnan(v)] for g in np.unique(lab)]
    return kruskal(*parts)[1] if all(len(q) > 1 for q in parts) and len(np.unique(v[~np.isnan(v)])) > 1 else 1.


def bh(p, q=.05):
    p = np.asarray(p, float)
    o = np.argsort(p)
    ok = np.flatnonzero(p[o] <= q * np.arange(1, len(p) + 1) / len(p))
    out = np.zeros(len(p), bool)
    out[o[:ok[-1] + 1 if len(ok) else 0]] = True
    return out


def say(col):
    v, w = col.rsplit("_", 1)
    return f"{v} {WORDS[w]}"


def describe(rep, X, lab, k, y, out, pts, iv, mc):
    """X, out: all TRAIN patients; lab: groups of the cases."""
    case, n1, n0 = y == 1, int(y.sum()), int((y == 0).sum())
    Z = scale(X.to_numpy(), X.to_numpy()[case])
    centre = np.array([Z[case][lab == g].mean(axis=0) for g in range(k)])
    near = np.argmin(((Z[:, None] - centre[None]) ** 2).sum(axis=2), axis=1)
    pc = lambda a, n: f"<{mc}" if 0 < a < mc else f"{100 * a / max(n, 1):.0f}%"  # noqa: E731
    rep.line("")
    rep.line("What stands out in each group (hours of the window, against all cases; at least 0.4 standard deviations):")
    for g in range(k):
        o = np.argsort(-np.abs(centre[g]))
        big = [f"{say(X.columns[j])} {'more' if centre[g, j] > 0 else 'less'} ({centre[g, j]:+.1f})" for j in o if abs(centre[g, j]) >= .4][:7]
        rep.line(f"  Group {g + 1}  n = {rep.n((lab == g).sum())} ({pc((lab == g).sum(), n1)}): " + (", ".join(big) or "nothing: the average patient"))
    rep.line("")
    rep.line("Uniqueness: where do the controls fall?")
    a, d = (np.bincount(near[m], minlength=k) for m in (case, ~case))
    rep.line(f"{'':<28}" + "".join(f"{f'Group {g + 1}':>10}" for g in range(k)))
    rep.line(f"{'cases (nearest group)':<28}" + "".join(f"{pc(v, n1):>10}" for v in a))
    rep.line(f"{'controls (nearest group)':<28}" + "".join(f"{pc(v, n0):>10}" for v in d))
    rep.line(f"{'injured, of all in the group':<28}" + "".join(f"{pc(v, v + w) if v >= mc and w >= mc else '-':>10}" for v, w in zip(a, d)) + f"   (all patients {100 * n1 / (n1 + n0):.0f}%; p = {chi2_contingency(np.array([a, d]))[1]:.2g})")
    rep.line("")
    rep.line("Meaning: what the computer did not see, cases only (* = the groups differ, false discovery rate 5%)")
    o1 = out[case].reset_index(drop=True)
    p = [compare(o1[q].to_numpy(), lab) for q in o1]
    star = bh(p)
    for q, pv, s in sorted(zip(o1, p, star), key=lambda r: r[1]):
        v = o1[q].to_numpy()
        cells = [pc(v[lab == g].sum(), (lab == g).sum()) if v.dtype == bool else f"{np.nanmedian(v[lab == g].astype(float)):.1f}" for g in range(k)]
        rep.line(f"{'*' if s else ' '} {q[:30]:<32}" + "".join(f"{q2:>10}" for q2 in cells) + f"   p = {pv:.2g}")
    rep.line("")
    rep.line("Stories that are more frequent in a group than in the other cases (largest differences, up to 4)")
    cs = pts[case].reset_index(drop=True)
    pat, _ = b.mine(iv[iv["subject_id"].isin(cs["subject_id"])], pts)
    keys = [q for q in pat["key"] if b.is_story(q)]
    M = np.zeros((len(cs), len(keys)), bool)
    f = b.count_patterns(iv, cs, keys)
    M[pd.Index(cs["subject_id"]).get_indexer(f["subject_id"]), f["pattern_id"]] = True
    for g in range(k):
        m = lab == g
        dif = M[m].mean(axis=0) - M[~m].mean(axis=0)
        rep.line(f"  Group {g + 1}: " + "; ".join(f"{b.in_words(keys[j])} ({pc(M[m, j].sum(), m.sum())} / {pc(M[~m, j].sum(), (~m).sum())})" for j in np.argsort(-dif)[:4]))
    return near


# ---------------------------------------------------------------- self-test
def selftest():
    warnings.filterwarnings("ignore")
    global RESAMPLES, NULLS
    keep, (RESAMPLES, NULLS) = (RESAMPLES, NULLS), (20, 40)
    try:
        pts = pd.DataFrame({"subject_id": [1, 2], "win_start": [-15., -7.]})
        iv = pd.DataFrame([(1, "BP_BELOW", -15., -9.), (1, "BP_BELOW", -6., -3.), (2, "HR_INC", -5., -3.)], columns=["subject_id", "concept", "start_h", "end_h"])
        t = cards(iv, pts)
        assert t.loc[1].tolist() == [.75, 0] and t.loc[2].tolist() == [0, .5]
        rng = np.random.default_rng(12)
        # three real types; one correlated cloud without types
        centre = rng.normal(0, 1, (3, 12)) * 2.2
        X = centre[np.repeat([0, 1, 2], [150, 120, 90])] + rng.normal(0, 1, (360, 12))
        _, k, verdict, lab, p = decide(X, rng)
        assert (k, verdict) == (3, "TYPES") and np.bincount(lab).tolist() == [150, 120, 90] and p < .05, (k, verdict, p)
        L = rng.normal(size=(12, 3))
        cloud = np.maximum(rng.normal(size=(360, 3)) @ L.T + rng.normal(0, 1, (360, 12)), 0)
        _, k, verdict, _, p = decide(cloud, rng)
        assert verdict != "TYPES", f"types in one cloud (k {k}, p {p:.3f})"
        g = np.repeat([0, 1], 100)
        assert compare(np.r_[np.ones(60, bool), np.zeros(40, bool), np.ones(20, bool), np.zeros(80, bool)], g) < .001 < compare(np.tile([True, False], 100), g)
        assert bh([.001, .02, .9, .03]).tolist() == [True, True, False, True]
    finally:
        RESAMPLES, NULLS = keep
    print("p01 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    warnings.filterwarnings("ignore")
    paths, mc = c.load_paths()
    folder = paths["reports"] / "d_phenotypes"
    folder.mkdir(parents=True, exist_ok=True)
    pts, t0 = c.load_train(paths), time.time()
    y = (pts["group"] == "case").to_numpy().astype(int)
    out = outside(paths, pts)
    rep = c.Report(folder / "p01_phenotypes.txt", "p01 – Kinds of injured patients (TRAIN only)", mc)
    rep.line(f"Patients: {int(y.sum()):,} cases are grouped; {int((1 - y).sum()):,} controls only for comparison. Rules fixed before the results (head of the script).")
    save, labels = pts[["subject_id", "group"]].copy(), {}
    for arm in ("F", "P"):
        iv = pd.read_parquet(paths["data_local"] / f"a_intervals_{arm}_{c.MAIN_WIDTH}.parquet")
        assert set(iv["subject_id"]) <= set(pts["subject_id"]), "a patient outside TRAIN"
        X = cards(iv, pts)
        t, k, verdict, lab, p = decide(X.to_numpy()[y == 1], np.random.default_rng(SEED))
        rep.h(f"{c.ARMS[arm]} (arm {arm}): {verdict}" + (f", {k} groups" if k else ""))
        rep.line(f"{'groups':<8}{'weakest group comes back':>26}{'all, mean':>11}{'smallest group':>16}{'silhouette':>12}   accepted")
        for r in t.itertuples():
            rep.line(f"{r.k:<8}{r.weakest:>26.2f}{r.mean:>11.2f}{100 * r.smallest:>15.0f}%{r.silhouette:>12.3f}   {'yes' if r.accepted else 'no'}")
        if k:
            rep.line(f"Separation of {k} groups against one continuous cloud: p = {p:.3f} -> " + ("they stand apart." if verdict == "TYPES" else "NOT more than a cloud without groups: a division of a continuum, not natural types."))
            near = describe(rep, X, lab, k, y, out, pts, iv, mc)
            save[f"nearest_{arm}"] = near + 1
            labels[arm] = lab
        print(f"{c.ARMS[arm]}: {verdict}" + (f", {k} groups" if k else "") + f"   ({time.time() - t0:.0f} s)", flush=True)
    if len(labels) == 2:
        rep.h("Do the two ranges give the same groups?")
        rep.line(f"Agreement (adjusted Rand index, 1 = the same, 0 = chance): {adjusted_rand_score(labels['F'], labels['P']):.2f}")
    save.to_csv(paths["data_local"] / "p01_groups.csv", index=False)
    rep.line("")
    rep.line("'high' / 'low' = above / below what is expected. Names are given by people, after the results. TEST is the final proof.")
    rep.save()


if __name__ == "__main__":
    main()

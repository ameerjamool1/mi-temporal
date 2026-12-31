"""
p03 – PHENOTYPES BUILT FROM THE PATTERNS: which injured patients went through the same stories, in the same order?
TRAIN only; the TEST patients stay closed. p01 used only HOW LONG every state lasted; here the ORDER decides.

PATIENT     = the list of KarmaLego stories he had (all stories found in at least 5% of the injured), yes / no.
WEIGHT      a story that nearly everybody has says little, a rarer one says more (tf-idf, as for the words of a text).
LENGTH      every patient is brought to length 1: it matters WHICH stories he had, not HOW MANY.
SUMMARY     many stories overlap, so they are summed up in 10 directions (SVD). 10 was fixed before the results.
GROUPING    k-means, 2 to 6 groups, injured patients only. The computer does not see death, SOFA, age or treatments.
Patients with fewer than 5 stories are not grouped ("too little happened to say").

RULES, fixed before the results (24.12.2026), the same as in p01
  STABLE    80% of the patients are taken again 100 times and EVERYTHING is made again: every group comes back, mean
            Jaccard >= 0.75.   SIZE: every group has at least 10%.   The largest accepted number of groups is taken.
  REAL      more apart than in 95% of 100 artificial data sets. Verdict: PHENOTYPES = stable and real; WEAK = only stable;
            NOTHING = not stable.
            An artificial patient is put together from six different patients with a similar window: the blood pressure of
            one, the heart rate of another ... Every measure stays real, only the connection between them is gone, and the
            stories are searched again. This shows that the groups come from what happens TOGETHER in one patient. It does
            not show sharp borders between the groups, so they must not be called separate types.
  USEFUL    the groups differ in deaths also with age and SOFA made equal (likelihood ratio, p < 0.05).
  SAME      the fixed range and PeerNorm give the same groups: agreement (adjusted Rand) >= 0.5.
It is run once. If it is not stable, the profiles of p01 stay and this is reported as it is.

Output: reports/7_profiles/p03_phenotypes_by_patterns.txt (aggregate, OK to share); data_local/p03_groups.csv (NEVER share)
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / k) for k in ("7_profiles", "5_karmalego", "4_abstraction")]
import p01_phenotypes as p1  # noqa: E402  (first: it limits the threads)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, chi2_contingency  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402

c, b = p1.c, p1.b
DIRECTIONS, MIN_STORIES, AGREE = 10, 5, .5
RESAMPLES, NULLS = p1.RESAMPLES, 100
ORGANS = ["lungs", "coagulation", "liver", "circulation", "brain", "kidneys", "measured"]


def unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n > 0, n, 1)


class Space:
    """Learned from the patients in M (yes / no per story); also places other patients in it."""
    def __init__(self, M):
        self.idf = np.log((1 + len(M)) / (1 + M.sum(axis=0))) + 1
        _, _, V = np.linalg.svd(unit(M * self.idf), full_matrices=False)
        self.V = V[:DIRECTIONS].T

    def raw(self, M):
        return unit(M * self.idf) @ self.V

    def __call__(self, M):
        return unit(self.raw(M))


def mixed(iv, pts, rng):
    """Artificial patients without kinds: every measure is taken from another patient with a similar window."""
    size = np.digitize((c.WIN_END - pts["win_start"]).to_numpy(), [6, 9, 11.9])
    ids, out = pts["subject_id"].to_numpy(), []
    var = iv["concept"].map(b.variable_of)
    for v in sorted(var.unique()):
        to = ids.copy()
        for g in np.unique(size):
            i = np.flatnonzero(size == g)
            to[i] = ids[rng.permutation(i)]
        q = iv[(var == v).to_numpy() & iv["subject_id"].isin(ids).to_numpy()]
        out.append(q.assign(subject_id=q["subject_id"].map(dict(zip(ids, to)))))
    M, _ = table(pd.concat(out, ignore_index=True), pts.assign(win_start=c.WIN_START))
    return M[M.sum(axis=1) >= MIN_STORIES]


def decide(M, rng, iv, pts):
    S = Space(M)
    Z = S(M)
    full = {k: p1.group(Z, k).labels_ for k in p1.NUMBERS}
    J = {k: [] for k in p1.NUMBERS}
    for r in range(RESAMPLES):
        i = rng.choice(len(M), int(p1.SHARE * len(M)), replace=False)
        Zi = Space(M[i])(M[i])
        for k in p1.NUMBERS:
            new, old = p1.group(Zi, k, seed=r, starts=5).labels_, full[k][i]
            J[k].append([max(((old == a) & (new == q)).sum() / max(1, ((old == a) | (new == q)).sum()) for q in range(k)) for a in range(k)])
    rows = []
    for k in p1.NUMBERS:
        j, small = np.mean(J[k], axis=0), np.bincount(full[k]).min() / len(M)
        rows.append((k, j.min(), j.mean(), small, silhouette_score(Z, full[k]), j.min() >= p1.MIN_JACCARD and small >= p1.MIN_SIZE))
    t = pd.DataFrame(rows, columns=["k", "weakest", "mean", "smallest", "silhouette", "accepted"])
    good = t.loc[t["accepted"], "k"]
    if not len(good):
        return t, None, "NOTHING", None, np.nan, S
    k = int(good.max())
    null = []
    for _ in range(NULLS):
        N = mixed(iv, pts, rng)
        q = Space(N)(N)
        null.append(silhouette_score(q, p1.group(q, k, starts=5).labels_))
    p = (1 + sum(v >= t.set_index("k").loc[k, "silhouette"] for v in null)) / (1 + NULLS)
    order = np.argsort(-np.bincount(full[k]))                               # group 1 = the largest
    return t, k, "PHENOTYPES" if p < .05 else "WEAK", np.argsort(order)[full[k]], p, S


def fit(X, y):
    """Logistic regression. -> coefficients, standard errors, log likelihood"""
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    ridge = 1e-6 * np.eye(len(w))
    for _ in range(60):
        q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        H = (X * (q * (1 - q))[:, None]).T @ X + ridge
        d = np.linalg.solve(H, X.T @ (y - q))
        w += d
        if np.abs(d).max() < 1e-9:
            break
    q = np.clip(1 / (1 + np.exp(-np.clip(X @ w, -30, 30))), 1e-12, 1 - 1e-12)
    return w, np.sqrt(np.diag(np.linalg.inv(H))), float((y * np.log(q) + (1 - y) * np.log(1 - q)).sum())


def deaths(lab, k, dead, Z):
    """Do the groups differ in deaths beyond Z? -> p (likelihood ratio), odds ratio and p of every group against group 1"""
    Z = (Z - Z.mean(axis=0)) / np.where(Z.std(axis=0) > 0, Z.std(axis=0), 1)
    G, y = np.column_stack([(lab == g).astype(float) for g in range(1, k)]), dead.astype(float)
    w, s, l1 = fit(np.column_stack([G, Z]), y)
    l0 = fit(Z, y)[2]
    z = np.abs(w[1:k] / s[1:k])
    return chi2.sf(2 * (l1 - l0), k - 1), np.exp(w[1:k]), chi2.sf(z ** 2, 1)


# ---------------------------------------------------------------- self-test
def selftest():
    warnings.filterwarnings("ignore")
    global RESAMPLES, NULLS
    keep, (RESAMPLES, NULLS) = (RESAMPLES, NULLS), (20, 40)
    try:
        rng = np.random.default_rng(21)
        # three kinds of patients with the SAME states for the SAME time, only the order differs; some have many more events
        orders = [["RR_INC", "BP_DEC", "HR_ABOVE", "SPO2_DEC"], ["BP_DEC", "SPO2_DEC", "RR_INC", "HR_ABOVE"], ["HR_ABOVE", "RR_INC", "SPO2_DEC", "BP_DEC"]]
        rows, true = [], np.repeat([0, 1, 2], [110, 90, 70])
        for s, g in enumerate(true):
            at = -14 + rng.random()
            for q in orders[g]:
                if rng.random() < .9:
                    rows.append((s, q, at, at + 1.))
                at += 1.5 + rng.random()
            for q in ("TEMP_ABOVE", "URINE_BELOW", "BP_INC", "HR_BELOW", "SPO2_BELOW", "RR_DEC"):    # chance events
                if rng.random() < .2:
                    a = rng.uniform(-14.5, -5)
                    rows.append((s, q, a, a + 1))
        iv = pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"])
        pts = pd.DataFrame({"subject_id": range(270), "group": "case", "win_start": -15.})
        M, keys = table(iv, pts)
        _, k, verdict, lab, p, S = decide(M, rng, iv, pts)
        pure = sum(np.bincount(true[lab == q]).max() for q in range(k or 0)) / len(true)      # a kind may be split further, never mixed
        assert verdict == "PHENOTYPES" and k >= 3 and pure > .9, (k, verdict, p, pure)
        X = p1.scale(p1.cards(iv, pts).to_numpy())
        assert adjusted_rand_score(true, p1.group(X, 3).labels_) < .1, "the time in the states should not know the order"
        assert np.allclose(S(M), S(M.copy())) and np.allclose(np.linalg.norm(S(M), axis=1), 1)
        # the same states in a random order: nothing
        iv2 = iv.assign(start_h=rng.uniform(-14.5, -5, len(iv)))
        iv2["end_h"] = iv2["start_h"] + 1
        _, _, verdict, _, _, _ = decide(table(iv2, pts)[0], rng, iv2, pts)
        assert verdict != "PHENOTYPES", verdict
        sick = rng.normal(size=6000)
        g = (sick + rng.normal(size=6000) > 0).astype(int)
        by_sick = rng.random(6000) < 1 / (1 + np.exp(1 - 1.5 * sick))
        assert deaths(g, 2, by_sick, rng.normal(size=(6000, 1)))[0] < 1e-6 and deaths(g, 2, by_sick, sick[:, None])[0] > .01
        q, odds, _ = deaths(g, 2, rng.random(6000) < np.where(g == 1, .4, .25), sick[:, None])
        assert q < 1e-6 and 1.6 < odds[0] < 2.5, odds
    finally:
        RESAMPLES, NULLS = keep
    print("p03 self-test passed (synthetic data).", flush=True)


# ---------------------------------------------------------------- real data
def table(iv, pts, keys=None):
    """yes / no: patient x story. keys: the stories; None = find those in at least 5% of these patients."""
    if keys is None:
        pat, _ = b.mine(iv[iv["subject_id"].isin(pts["subject_id"])], pts)
        keys = [q for q in pat["key"] if b.is_story(q)]
    M = np.zeros((len(pts), len(keys)))
    f = b.count_patterns(iv, pts, keys)
    M[pd.Index(pts["subject_id"]).get_indexer(f["subject_id"]), f["pattern_id"]] = 1
    return M, keys


def describe(rep, M, keys, lab, k, X, out, few, mc):
    pc = lambda a, n: f"<{mc}" if 0 < a < mc else f"{100 * a / max(n, 1):.0f}%"  # noqa: E731
    rep.line("")
    rep.line("The stories of each group: share in the group / in the other injured patients (largest differences, every pair of measures once)")
    for g in range(k):
        m = lab == g
        rep.line(f"  GROUP {g + 1}   n = {rep.n(m.sum())} ({pc(m.sum(), len(lab))})")
        dif, shown, used = M[m].mean(axis=0) - M[~m].mean(axis=0), 0, set()
        for j in np.argsort(-dif):
            con = tuple(dict.fromkeys(b.split_key(keys[j])[0]))
            if con in used or shown == 7:
                continue
            used.add(con)
            shown += 1
            rep.line(f"      {pc(M[m, j].sum(), m.sum()):>5} / {pc(M[~m, j].sum(), (~m).sum()):<5} {b.in_words(keys[j])}")
        Z = p1.scale(X)[m].mean(axis=0)
        big = [f"{p1.say(X.columns[j])} {'more' if Z.iloc[j] > 0 else 'less'}" for j in np.argsort(-np.abs(Z.to_numpy())) if abs(Z.iloc[j]) >= .4][:6]
        rep.line("      time in the states: " + (", ".join(big) or "nothing stands out"))
    rep.line("")
    rep.line("What the computer did not see (* = the groups differ, false discovery rate 5%)")
    rep.line(f"{'':<34}" + "".join(f"{f'Group {g + 1}':>10}" for g in range(k)))
    p = [p1.compare(out[q].to_numpy(), lab) for q in out]
    for q, pv, s in sorted(zip(out, p, p1.bh(p)), key=lambda r: r[1]):
        v = out[q].to_numpy()
        cells = [pc(v[lab == g].sum(), (lab == g).sum()) if v.dtype == bool else f"{np.nanmedian(v[lab == g].astype(float)):.1f}" for g in range(k)]
        rep.line(f"{'*' if s else ' '} {q[:30]:<32}" + "".join(f"{q2:>10}" for q2 in cells) + f"   p = {pv:.2g}")
    if few:
        rep.line(f"Not grouped, fewer than {MIN_STORIES} stories: {rep.n(few)} injured patients.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    loc, t0 = paths["data_local"], time.time()
    pts = c.load_train(paths)
    case = (pts["group"] == "case").to_numpy()
    cs, ct = pts[case].reset_index(drop=True), pts[~case].reset_index(drop=True)
    print("Reading what the computer will NOT see (deaths, SOFA, treatments) for the description ...", flush=True)
    out = p1.outside(paths, pts)[case].reset_index(drop=True)
    sofa = pd.read_parquet(loc / "s01_sofa.parquet").set_index("subject_id").reindex(cs["subject_id"])
    out["SOFA"] = sofa["total"].to_numpy(float)
    out["started with a high troponin"] = (cs["begins"] == "high").to_numpy()
    before = pd.read_csv(loc / "p01_groups.csv").set_index("subject_id").reindex(cs["subject_id"])
    rep = c.Report(paths["reports"] / "7_profiles" / "p03_phenotypes_by_patterns.txt", "p03 – Phenotypes built from the patterns (TRAIN only)", mc)
    rep.line(f"{len(cs):,} injured patients are grouped by the stories they had. Rules fixed before the results (head of the script).")
    save, labels, sums = pts[["subject_id", "group"]].copy(), {}, []
    for arm, name in c.ARMS.items():
        iv = pd.read_parquet(loc / f"a_intervals_{arm}_{c.MAIN_WIDTH}.parquet")
        assert set(iv["subject_id"]) <= set(pts["subject_id"]), "a patient outside TRAIN"
        M, keys = table(iv, cs)
        n = M.sum(axis=1)
        use = n >= MIN_STORIES
        t, k, verdict, lab, p, S = decide(M[use], np.random.default_rng(p1.SEED), iv, cs)
        rep.h(f"{name} (arm {arm}): {verdict}" + (f", {k} groups" if k else ""))
        rep.line(f"{len(keys):,} stories; per injured patient, median {np.median(n):.0f} (from {np.quantile(n, .1):.0f} to {np.quantile(n, .9):.0f}); grouped: {rep.n(use.sum())} patients")
        rep.line(f"{'groups':<8}{'weakest group comes back':>26}{'all, mean':>11}{'smallest group':>16}{'silhouette':>12}   accepted")
        for r in t.itertuples():
            rep.line(f"{r.k:<8}{r.weakest:>26.2f}{r.mean:>11.2f}{100 * r.smallest:>15.0f}%{r.silhouette:>12.3f}   {'yes' if r.accepted else 'no'}")
        full = np.full(len(cs), -1)
        useful = "-"
        if k:
            full[use] = lab
            rep.line(f"{k} groups against artificial patients, put together from parts of different patients: p = {p:.3f} -> " + ("REAL: the groups come from what happens together in one patient." if verdict == "PHENOTYPES" else "NOT SHOWN to be real."))
            o = out[use].reset_index(drop=True).assign(**{"number of stories": n[use]})
            X = p1.cards(iv, pts)[case]
            describe(rep, M[use], keys, lab, k, X[use].reset_index(drop=True), o, int((~use).sum()), mc)
            rep.line("")
            if "died in hospital" in o:
                dead, age = o["died in hospital"].to_numpy(bool), o["age"].to_numpy(float)
                age = np.where(np.isnan(age), np.nanmedian(age), age)
                organs = np.nan_to_num(sofa[ORGANS].to_numpy(float)[use])
                sizes = [int((dead & (lab == g)).sum()) for g in range(k)]
                for text, Z in (("age", age[:, None]), ("age and SOFA", np.column_stack([age, organs])), ("age, SOFA, hours and number of stories", np.column_stack([age, organs, o["hours of the window"].to_numpy(float), np.log(n[use])]))):
                    q, odds, pg = deaths(lab, k, dead, Z)
                    rep.line(f"Deaths, {text} made equal: p = {q:.4f}.  Against group 1: " + ", ".join(f"group {g + 2} odds ratio " + (f"{odds[g]:.2f} (p {pg[g]:.3f})" if min(sizes[0], sizes[g + 1]) >= mc else "- (fewer than 10 deaths)") for g in range(k - 1)))
                    if text == "age and SOFA":
                        decides = q
                useful = "YES" if decides < .05 else "NO"
                rep.line(f"USEFUL (deaths differ also among equally sick patients): {useful}")
            # the controls in the nearest group, only against controls of the same start
            Mc, _ = table(iv, ct, keys)
            uc = Mc.sum(axis=1) >= MIN_STORIES
            Zs = S(M[use])
            centre = unit(np.array([Zs[lab == g].mean(axis=0) for g in range(k)]))
            near = lambda q: np.argmax(S(q) @ centre.T, axis=1)  # noqa: E731
            a, d = near(M[use]), near(Mc[uc])
            rep.line("")
            rep.line(f"{'Share injured in each group':<34}" + "".join(f"{f'Group {g + 1}':>10}" for g in range(k)))
            for start in ("high", "normal"):
                u, v = (np.bincount(q[(w["begins"] == start).to_numpy()[m]], minlength=k) for q, w, m in ((a, cs, use), (d, ct, uc)))
                rep.line(f"{'  started ' + start:<34}" + "".join(f"{100 * i / (i + j):.0f}%".rjust(10) if i >= mc and j >= mc else f"{'-':>10}" for i, j in zip(u, v))
                         + (f"   (p = {chi2_contingency(np.array([u, v]))[1]:.2g})" if ((u + v) > 0).all() else ""))
            old = before[f"nearest_{arm}"].to_numpy() if f"nearest_{arm}" in before else None
            if old is not None:
                rep.line(f"Agreement with the profiles of p01 (time in the states): {adjusted_rand_score(old[use], lab):.2f}")
        save[f"by_patterns_{arm}"] = pd.Series(full + 1, index=cs["subject_id"]).reindex(pts["subject_id"]).to_numpy()
        labels[arm] = full
        sums.append(f"{name:<18} {verdict}" + (f", {k} groups, weakest comes back {t.set_index('k').loc[k, 'weakest']:.2f}; useful: {useful}" if k else ""))
        print(f"{name} done ({time.time() - t0:.0f} s)", flush=True)
    rep.h("SUMMARY")
    for q in sums:
        rep.line(q)
    both = (labels["F"] >= 0) & (labels["P"] >= 0)
    if both.any():
        r = adjusted_rand_score(labels["F"][both], labels["P"][both])
        rep.line(f"The same groups with both ranges: agreement {r:.2f} -> {'YES' if r >= AGREE else 'NO'} (1 = the same, 0 = chance)")
    rep.line("Group numbers of the two ranges need not match. Names are given by people. The final proof is the TEST set.")
    save.to_csv(loc / "p03_groups.csv", index=False)
    rep.save()


if __name__ == "__main__":
    main()

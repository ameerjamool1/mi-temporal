"""
x10 – FINAL peer groups for every TRAIN patient (cases AND controls). Rules approved in Chat 04.

The peers of a patient START AS THE PATIENT DID. Who began with a high troponin gets only controls
with a high (stable) troponin, who began with a normal one gets only controls who stayed normal. The start says which
library is used; it is not a feature and gives no points.

Library  : TRAIN controls of the same start (1,109 normal, 1,115 high). TEST patients are not read.
Subjects : every TRAIN patient – cases (e.g. Danny) and controls (e.g. Yossi).
For each subject:
  1. Candidates = all library controls of the same start, except the subject itself.
  2. Core = same sex + age within +-10 + same admission reason.
     Top-up: if fewer than 30 candidates pass this core, ALL of them are taken and the group is
     completed to 30 from the other sex + age +-10 candidates by score (core_level = "topped_up").
  3. Features of the subject = only what it HAS (its categorical values, ICU hour +-3h,
     conditions it has, treatments it received). A feature nobody in the core shares is dropped.
  4. Score per candidate = number of the subject's features it shares.
  5. Group = the 30 highest scores; candidates tied with the 30th are all included
     (for "topped_up": all same-reason candidates + the best of the rest, ties included).
Built-in checks (the run STOPS if one fails): no subject in its own group; only controls of the same start in
groups; only TRAIN in groups; every patient appears once.

Input : data_local/similarity_features.parquet, data_local/cohort.csv (column start)
Output: data_local/x10_peer_groups.parquet   (one row per subject – patient-level, NEVER share)
        reports/3_peernorm/x10_peer_groups.txt (aggregate, counts < 10 hidden)

Run from the project folder:
    python scripts/3_peernorm/x10_build_peer_groups.py --selftest   # synthetic only
    python scripts/3_peernorm/x10_build_peer_groups.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from src.report import Report  # noqa: E402
import x07_similarity_score as x07  # noqa: E402  (column names, prepare())

MIN_PEERS = 30          # 24.12.2026: 30 instead of 15, chosen in n01 on controls only, without looking at who was injured
AGE_TOL = 10
STARTS = {"normal": "started with a normal troponin", "high": "started with a high troponin"}
ID = x07.ID


# ------------------------------------------------------------------ one subject
def subject_features(s, cand):
    """Feature -> boolean array over candidates (who shares it). Only features the subject HAS."""
    sh = {}
    for lab in x07.CATEGORICAL:
        if s[lab] is not None:
            sh[lab] = (cand[lab] == s[lab]).to_numpy()
    if pd.notna(s["icu_hour"]):
        sh[x07.ICU_LABEL] = ((cand["icu_hour"] - s["icu_hour"]).abs() <= x07.ICU_HOUR_TOL).to_numpy()
    for lab in x07.YES_NO:
        if s[lab]:
            sh[lab] = cand[lab].to_numpy()
    return sh


def top_with_ties(score, k):
    """Positions of the k highest scores; everything tied with the k-th is included."""
    order = np.argsort(-score, kind="stable")
    if len(score) <= k:
        return order
    return order[score[order] >= score[order[k - 1]]]


def build_one(s, library):
    cand = library[(library[ID] != s[ID]) & (library["start"] == s["start"])]          # never itself, same start
    base = cand[(cand["sex"] == s["sex"]) & ((cand["age"] - s["age"]).abs() <= AGE_TOL)]
    same = (base["admission_reason"] == s["admission_reason"]).to_numpy() \
        if s["admission_reason"] is not None else np.zeros(len(base), bool)
    n_same = int(same.sum())
    # features + scores, computed once over sex + age candidates
    pool = base[same] if n_same >= MIN_PEERS else base
    sh = subject_features(s, pool)
    feats = list(sh)
    kept = [f for f in feats if sh[f].any()]
    score = np.sum([sh[f] for f in kept], axis=0).astype(int) if kept else np.zeros(len(pool), int)
    if n_same >= MIN_PEERS:
        # enough with the same reason: top 15 among them
        level = "sex_age_reason"
        chosen = top_with_ties(score, MIN_PEERS)
    else:
        # take ALL with the same reason, top up to 15 from the rest of sex + age by score
        level = "topped_up"
        same_pos = np.flatnonzero(same)
        rest_pos = np.flatnonzero(~same)
        fill = rest_pos[top_with_ties(score[rest_pos], MIN_PEERS - n_same)] \
            if MIN_PEERS - n_same > 0 and len(rest_pos) else np.array([], int)
        chosen = np.r_[same_pos[np.argsort(-score[same_pos], kind="stable")], fill].astype(int)
    peers_reason = pool["admission_reason"].to_numpy()[chosen] == s["admission_reason"]
    return {"subject_id": s[ID], "is_case": bool(s["is_case"]), "start": s["start"], "core_level": level,
            "admission_reason": s["admission_reason"],
            "n_core": len(pool), "n_with_reason": n_same,
            "features": feats, "dropped": [f for f in feats if f not in kept],
            "n_features": len(feats),
            "control_ids": pool[ID].to_numpy()[chosen].tolist(),
            "scores": score[chosen].tolist(),
            "peer_same_reason": peers_reason.tolist(),
            "share_reason": float(peers_reason.mean()) if len(chosen) else np.nan}


def build_all(data, verbose=True):
    assert data[ID].is_unique, "a patient appears more than once"
    library = data[~data["is_case"]]
    rows = []
    for k, (_, s) in enumerate(data.iterrows(), 1):
        rows.append(build_one(s, library))
        if verbose and (k % 250 == 0 or k == len(data)):
            print(f"  {k}/{len(data)} subjects", flush=True)
    res = pd.DataFrame(rows)
    check(res, data)
    return res


def check(res, data):
    """Stops the run if a forbidden overlap happens."""
    controls = {k: set(data.loc[~data["is_case"] & (data["start"] == k), ID]) for k in STARTS}
    for _, r in res.iterrows():
        peers = set(r["control_ids"])
        assert r["subject_id"] not in peers, f"subject {r['subject_id']} is in its own group"
        assert peers <= controls[r["start"]], f"group of {r['subject_id']} has a non-control, a non-TRAIN patient or one with another start"
        assert len(peers) == len(r["control_ids"]), f"duplicate peer in group of {r['subject_id']}"
    assert res["subject_id"].is_unique
    print("  [ok] checks passed: nobody in own group; only TRAIN controls of the same start in groups; no duplicates.")


# ------------------------------------------------------------------ report
def dist(rep, series, title, total):
    rep.line("")
    rep.line(title)
    for val, k in series.value_counts().sort_index().items():
        if k == 0:
            continue
        bar = "#" * int(round(40 * k / total)) if k >= rep.min_cell else ""
        rep.line(f"   {str(val):>10}   {rep.pct(k, total):>22}   {bar}")


def write_report(res, path, min_cell):
    rep = Report(path, "x10 – Final peer groups, all TRAIN patients (library = TRAIN controls)",
                 min_cell)
    rep.line(f"Core: same sex, age +-{AGE_TOL}, same admission reason. If fewer than {MIN_PEERS}: all "
             f"same-reason controls + top-up from sex + age by score. Group = top {MIN_PEERS} by "
             f"shared-feature count, ties included.")
    rep.line("Checks passed: nobody in own group; only TRAIN controls of the same start in groups; no duplicates.")
    for who, r in ((f"{w}, {text}", res[(res["is_case"] == case) & (res["start"] == k)]) for k, text in STARTS.items() for w, case in (("CASES", True), ("CONTROLS", False))):
        n = len(r)
        if not n:
            continue
        rep.h(f"{who}  (n = {n:,})")
        rep.line(f"Whole group with the same admission reason: "
                 f"{rep.pct((r['core_level'] == 'sex_age_reason').sum(), n)}")
        rep.line(f"Topped up (fewer than {MIN_PEERS} with the same reason): "
                 f"{rep.pct((r['core_level'] == 'topped_up').sum(), n)}")
        fb = r[r["core_level"] == "topped_up"]
        if len(fb) >= min_cell:
            rep.line(f"   in topped-up groups, members with the same admission reason: "
                     f"median {fb['share_reason'].median():.0%}")
            same_n = fb["peer_same_reason"].apply(sum)
            bins = pd.cut(same_n, [-1, 0, 4, 9, 14], labels=["0", "1-4", "5-9", "10-14"])
            dist(rep, bins, "   number of same-reason members in topped-up groups:", len(fb))
            rep.line("   admission reason of the topped-up subjects:")
            rep.counts(fb["admission_reason"].fillna("(missing)").value_counts(), total=len(fb))
        q = r["n_core"].quantile([.1, .5, .9])
        rep.line(f"Candidates after the core: p10 / median / p90 = "
                 f"{q.iloc[0]:.0f} / {q.iloc[1]:.0f} / {q.iloc[2]:.0f}")
        size_labels = [str(i) for i in range(50)] + ["50+"]
        size = pd.Series(pd.Categorical(
            r["control_ids"].apply(len).clip(upper=50).map(lambda v: size_labels[v]),
            categories=size_labels, ordered=True))
        dist(rep, size, "1. Group size (ties included):", n)
        dist(rep, r["n_features"], "2. Number of features the subject has:", n)
        best = r["scores"].apply(lambda s: max(s) if s else 0)
        low = r["scores"].apply(lambda s: min(s) if s else 0)
        dist(rep, best, "3. MOST similar member: features shared with the subject:", n)
        dist(rep, low, "4. LEAST similar member: features shared with the subject:", n)
        share = (low / r["n_features"].replace(0, np.nan)).fillna(0)
        bins = pd.cut(share, [-.01, .2, .3, .4, .5, .6, .7, .8, 1.0],
                      labels=["0-20%", "21-30%", "31-40%", "41-50%", "51-60%", "61-70%",
                              "71-80%", "81-100%"])
        dist(rep, bins, "5. LEAST similar member: share of the subject's features it shares:", n)

    rep.h("RE-USE of library controls (how many groups each control is in)")
    used = pd.Series([c for ids in res["control_ids"] for c in ids]).value_counts()
    n_groups = len(res)
    rep.line(f"Library controls used at least once: {rep.n(len(used))}")
    q = used.quantile([.5, .9, .99])
    rep.line(f"Groups per used control: median {q.iloc[0]:.0f}, p90 {q.iloc[1]:.0f}, "
             f"p99 {q.iloc[2]:.0f}, max {used.max():.0f} (out of {n_groups:,} groups)")
    rep.line(f"Most-used control is in {used.max() / n_groups:.1%} of all groups.")
    rep.save()


# ------------------------------------------------------------------ self-test
def selftest():
    print("Self-test on SYNTHETIC data (no patient data).")
    rng = np.random.default_rng(0)
    n_c, n_k = 60, 500
    n = n_c + n_k
    df = pd.DataFrame({ID: np.arange(n) + 1, x07.CASE: np.r_[np.ones(n_c), np.zeros(n_k)].astype(int),
                       x07.SPLIT: rng.choice(["train", "test"], n, p=[.8, .2]),
                       x07.SEX: rng.choice(["M", "F"], n), x07.AGE: rng.normal(66, 12, n).round(),
                       x07.ICU_HOUR: rng.uniform(0, 30, n)})
    for lab, col in x07.CATEGORICAL.items():
        df[col] = rng.exponential(15, n) if lab == "hours_hosp_to_icu" else \
            rng.choice(list("abcdefg"), n, p=[.4, .2, .15, .1, .08, .05, .02])
    for col in x07.YES_NO.values():
        df[col] = (rng.random(n) < rng.uniform(.02, .4)).astype(int)
    data = x07.prepare(df)                                     # TRAIN only
    data["start"] = np.where(rng.random(len(data)) < .5, "high", "normal")
    test_ids = set(df.loc[df[x07.SPLIT] == "test", ID])
    res = build_all(data, verbose=False)
    by = data.set_index(ID)
    lib = data[~data["is_case"]]
    for _, r in res.iterrows():
        s = by.loc[r["subject_id"]]
        assert not (set(r["control_ids"]) & test_ids)
        assert r["start"] == s["start"] and (by.loc[r["control_ids"], "start"] == s["start"]).all()
        base = lib[(lib[ID] != r["subject_id"]) & (lib["sex"] == s["sex"]) & (lib["start"] == s["start"])
                   & ((lib["age"] - s["age"]).abs() <= AGE_TOL)]
        same = base[base["admission_reason"] == s["admission_reason"]]
        rest = base[base["admission_reason"] != s["admission_reason"]]
        assert r["core_level"] == ("sex_age_reason" if len(same) >= MIN_PEERS else "topped_up")

        def hand(k):
            t = 0
            for f in r["features"]:
                if f in r["dropped"]:
                    continue
                if f == x07.ICU_LABEL:
                    t += abs(k["icu_hour"] - s["icu_hour"]) <= x07.ICU_HOUR_TOL
                elif f in x07.CATEGORICAL:
                    t += k[f] == s[f]
                else:
                    t += bool(k[f])
            return int(t)
        for cid, sc in zip(r["control_ids"], r["scores"]):
            assert hand(by.loc[cid]) == sc
        ids = set(r["control_ids"])
        if r["core_level"] == "sex_age_reason":
            low = min(r["scores"])
            assert len(ids) >= MIN_PEERS and set(same[ID]) >= ids
            assert all(hand(k) < low for _, k in same[~same[ID].isin(ids)].iterrows())
        else:
            assert set(same[ID]) <= ids                           # ALL same-reason taken
            fill = ids - set(same[ID])
            assert len(same) + len(fill) >= min(MIN_PEERS, len(base))
            if fill:
                low = min(hand(by.loc[c]) for c in fill)
                assert all(hand(k) < low for _, k in rest[~rest[ID].isin(ids)].iterrows())
    # the self-check must catch a planted error: a peer with another start, and the patient itself
    bad, k = res.copy(), res.index[0]
    bad.at[k, "control_ids"] = bad.at[k, "control_ids"] + [int(lib.loc[lib["start"] != res.at[k, "start"], ID].iloc[0])]
    try:
        check(bad, data)
        raise SystemExit("check() missed a peer with another start")
    except AssertionError:
        pass
    bad = res.copy()
    bad.at[bad.index[-1], "control_ids"] = bad.at[bad.index[-1], "control_ids"] + [bad.at[bad.index[-1], "subject_id"]]
    try:
        check(bad, data)
        raise SystemExit("check() missed a planted error")
    except AssertionError:
        pass
    print(f"  [ok] {len(res)} subjects: top-up rule (all same-reason taken), hand scores, no better candidate left out, "
          f"no TEST patient; planted error caught.")
    print("Self-test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
        return
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = {}
    for key in ("data_local", "reports"):
        p = Path(cfg["paths"][key]).expanduser()
        paths[key] = p if p.is_absolute() else ROOT / p
    min_cell = int(cfg.get("report", {}).get("min_cell", 10))
    data = x07.prepare(pd.read_parquet(paths["data_local"] / "similarity_features.parquet"))
    start = pd.read_csv(paths["data_local"] / "cohort.csv", usecols=[ID, "start"]).set_index(ID)["start"]
    data["start"] = data[ID].map(start)
    assert data["start"].isin(list(STARTS)).all(), "a patient without start: run 01b_add_high_controls.py"
    print(f"TRAIN: {int(data['is_case'].sum())} cases, {int((~data['is_case']).sum())} controls")
    res = build_all(data)
    out = paths["data_local"] / "x10_peer_groups.parquet"
    res.to_parquet(out, index=False)
    print(f"Saved {out}  (patient-level – do NOT share)")
    (paths["reports"] / "3_peernorm").mkdir(parents=True, exist_ok=True)
    write_report(res, paths["reports"] / "3_peernorm" / "x10_peer_groups.txt", min_cell)


if __name__ == "__main__":
    main()

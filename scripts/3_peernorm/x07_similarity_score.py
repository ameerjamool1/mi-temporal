"""
x07 – Peer control group per case by SHARED-FEATURE COUNT (TRAIN only). User's method, Chat 04.

Example: Danny, male, 60.
  1. Core: all TRAIN controls of the same sex and age within +-AGE_TOL (55-65 for +-5).
  2. Danny's features = only what Danny HAS:
       - categorical: his value (admission reason, ICU type, service, admission type,
         admission location, hours hospital->ICU bin, race) and ICU hour at window start +-3h;
       - yes/no: only conditions he has and treatments he received ("no" is not a feature).
  3. A feature of Danny that no control in the core shares is dropped.
  4. Each control in the core gets a score = how many of Danny's features it shares.
  5. Group = the MIN_PEERS controls with the highest score; controls tied with the last one
     are all included (so the group can be larger than MIN_PEERS).
Run twice: AGE_TOL = 5 and 10.

Input : data_local/similarity_features.parquet
Output: data_local/x07_groups.parquet   (one row per case – patient-level, NEVER share)
        reports/x07_similarity_score.txt (aggregate, counts < 10 hidden)

Run from the project folder:
    python scripts/3_peernorm/x07_similarity_score.py --selftest   # synthetic only
    python scripts/3_peernorm/x07_similarity_score.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.report import Report  # noqa: E402

MIN_PEERS = 10          # user decision 09.12: core = sex + age only, groups of at least 10
AGE_TOLS = (5, 10)
ICU_HOUR_TOL = 3.0

ID, CASE, SPLIT = "subject_id", "is_case", "split"
SEX, AGE, ICU_HOUR = "sex", "age", "icu_hours_at_window_start"

# label -> column. Categorical: the case's value is a feature.
CATEGORICAL = {
    "admission_reason": "admission_reason",
    "icu_type": "icu_type",
    "service": "service",
    "admission_type": "admission_type",
    "admission_location": "admission_location",
    "hours_hosp_to_icu": "hours_hosp_to_icu",     # numeric -> binned below
    "race": "race",
}
HOURS_BINS = ([-np.inf, 6, 24, np.inf], ["<6", "6-24", ">24"])
# label -> column. Yes/no: a feature only when the case has it (value 1 / True).
YES_NO = {
    "hypertension": "htn", "diabetes": "diabetes", "ckd": "ckd", "copd": "copd",
    "afib": "afib", "liver_disease": "liver", "cancer": "cancer", "prior_stroke": "prior_stroke",
    "pre_vasopressor": "vasopressor_before", "pre_sedation": "sedation_before",
    "pre_invasive_vent": "invasive_vent_before", "pre_fluid_bolus": "fluid_bolus_before",
    "pre_transfusion": "transfusion_before", "pre_beta_blocker": "beta_blocker_iv_before",
    "pre_dobutamine": "dobutamine_before", "pre_niv": "noninvasive_vent_before",
    "pre_crrt": "crrt_before",
}
ICU_LABEL = "icu_hour_pm3"
ALL_LABELS = list(CATEGORICAL) + [ICU_LABEL] + list(YES_NO)


def prepare(df):
    needed = [ID, CASE, SPLIT, SEX, AGE, ICU_HOUR, *CATEGORICAL.values(), *YES_NO.values()]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print("Columns not found:", missing, "\nAvailable:", sorted(df.columns))
        sys.exit(1)
    df = df[df[SPLIT].astype(str).str.lower() == "train"].drop_duplicates(ID).reset_index(drop=True)
    out = pd.DataFrame({ID: df[ID], "is_case": df[CASE].astype(int) == 1,
                        "sex": df[SEX].astype("object"),
                        "age": pd.to_numeric(df[AGE], errors="coerce"),
                        "icu_hour": pd.to_numeric(df[ICU_HOUR], errors="coerce")})
    for lab, col in CATEGORICAL.items():
        s = df[col]
        if lab == "hours_hosp_to_icu" and pd.api.types.is_numeric_dtype(s):
            s = pd.cut(s, HOURS_BINS[0], labels=HOURS_BINS[1], right=False)
        out[lab] = s.astype("object").where(s.notna(), None)
    for lab, col in YES_NO.items():
        s = df[col]
        if s.dtype == object:
            s = s.astype(str).str.lower().map({"1": 1, "true": 1, "yes": 1, "0": 0, "false": 0, "no": 0})
        out[lab] = pd.to_numeric(s, errors="coerce").fillna(0).astype(int) == 1
    return out


def group_for_case(case, ctrls, age_tol):
    """Returns a dict with the case's features, dropped features and the peer group."""
    core = ctrls[(ctrls["sex"] == case["sex"]) & ((ctrls["age"] - case["age"]).abs() <= age_tol)]
    # the case's features and, per feature, which core controls share it
    shares = {}
    for lab in CATEGORICAL:
        if case[lab] is not None:
            shares[lab] = (core[lab] == case[lab]).to_numpy()
    if pd.notna(case["icu_hour"]):
        shares[ICU_LABEL] = ((core["icu_hour"] - case["icu_hour"]).abs() <= ICU_HOUR_TOL).to_numpy()
    for lab in YES_NO:
        if case[lab]:
            shares[lab] = core[lab].to_numpy()
    case_feats = list(shares)
    kept = [f for f in case_feats if shares[f].any()]
    dropped = [f for f in case_feats if not shares[f].any()]
    if kept:
        score = np.sum([shares[f] for f in kept], axis=0).astype(int)
    else:
        score = np.zeros(len(core), dtype=int)
    order = np.argsort(-score, kind="stable")
    if len(core) <= MIN_PEERS:
        chosen = order
    else:
        cutoff = score[order[MIN_PEERS - 1]]
        chosen = order[score[order] >= cutoff]
    return {"n_core_controls": len(core), "case_features": case_feats, "dropped_features": dropped,
            "n_case_features": len(case_feats), "n_kept_features": len(kept),
            "control_ids": core[ID].to_numpy()[chosen].tolist(),
            "scores": score[chosen].tolist(),
            "shared_per_feature": {f: int(shares[f][chosen].sum()) for f in kept}}


def run(data, age_tol):
    cases, ctrls = data[data["is_case"]], data[~data["is_case"]]
    rows = []
    for _, c in cases.iterrows():
        r = group_for_case(c, ctrls, age_tol)
        rows.append({"case_id": c[ID], "age_tol": age_tol, **r,
                     "group_size": len(r["control_ids"])})
    return pd.DataFrame(rows)


def write_report(res, n_cases, n_ctrls, path, min_cell):
    rep = Report(path, "x07 – Peer group by shared-feature count (TRAIN only)", min_cell)
    rep.line(f"TRAIN cases: {rep.n(n_cases)}   TRAIN controls: {rep.n(n_ctrls)}")
    rep.line(f"Core: same sex, age +-tol. Case features = what the case HAS (categorical values, "
             f"ICU hour +-{ICU_HOUR_TOL:g}h, conditions/treatments = yes). "
             f"Group = top {MIN_PEERS} by score, ties included.")
    for tol, r in res.groupby("age_tol"):
        rep.h(f"Age +-{tol}")

        def q(s, fmt="{:.0f}"):
            v = s.quantile([.1, .5, .9])
            return " / ".join(fmt.format(x) for x in v)
        rep.line(f"Controls in the core            p10 / median / p90 = {q(r['n_core_controls'])}")
        rep.line(f"Cases with fewer than {MIN_PEERS} in the core: "
                 f"{rep.pct((r['n_core_controls'] < MIN_PEERS).sum(), len(r))}")
        rep.line(f"Features per case               p10 / median / p90 = {q(r['n_case_features'])}")
        rep.line(f"Dropped (nobody shares)         p10 / median / p90 = "
                 f"{q(r['n_case_features'] - r['n_kept_features'])}")
        rep.line(f"Group size (ties included)      p10 / median / p90 = {q(r['group_size'])}")
        top = r["scores"].apply(lambda s: s[0] if s else 0)
        low = r["scores"].apply(lambda s: s[-1] if s else 0)
        share_low = low / r["n_case_features"].replace(0, np.nan)
        rep.line(f"Best score in group             p10 / median / p90 = {q(top)}")
        rep.line(f"Lowest score in group           p10 / median / p90 = {q(low)}")
        rep.line(f"Lowest score / case features    p10 / median / p90 = {q(share_low, '{:.0%}')}")

        rep.line("")
        rep.line("Per feature (cases that have it; dropped; mean share of group members who share it):")
        rep.line(f"   {'feature':<20} {'cases with it':>22} {'dropped':>22} {'group shares':>13}")
        for lab in ALL_LABELS:
            has = r["case_features"].apply(lambda f: lab in f)
            drop = r["dropped_features"].apply(lambda f: lab in f)
            kept = has & ~drop
            share = (r.loc[kept, "shared_per_feature"].apply(lambda d: d[lab])
                     / r.loc[kept, "group_size"]).mean() if kept.any() else np.nan
            share_txt = "-" if np.isnan(share) else f"{share:.0%}"
            n_has = int(has.sum())
            if n_has < min_cell:                      # hide small groups completely
                drop_txt, share_txt = f"(<{min_cell} cases)", "-"
            else:
                drop_txt = rep.pct(drop.sum(), n_has)
            rep.line(f"   {lab:<20} {rep.pct(n_has, len(r)):>22} {drop_txt:>22} {share_txt:>13}")
    write_distributions(rep, res)
    rep.save()


def dist(rep, series, title, total):
    """Full distribution: every value on its own line (counts 1..min_cell-1 hidden)."""
    rep.line("")
    rep.line(title)
    vc = series.value_counts().sort_index()
    for val, k in vc.items():
        if k == 0:
            continue
        bar = "#" * int(round(40 * k / total)) if k >= rep.min_cell else ""
        rep.line(f"   {str(val):>10}   {rep.pct(k, total):>22}   {bar}")


def write_distributions(rep, res):
    """Per case: group size, number of features, best / least similar member."""
    for tol, r in res.groupby("age_tol"):
        rep.h(f"DISTRIBUTIONS over cases – age +-{tol}  (one line per value)")
        n = len(r)
        has_group = r["n_core_controls"] >= MIN_PEERS
        rep.line(f"Cases with fewer than {MIN_PEERS} controls in the core (no full group): "
                 f"{rep.pct((~has_group).sum(), n)}")
        rep.line("All tables below: number of cases (share of all cases).")
        size_labels = [str(i) for i in range(40)] + ["40+"]
        size = pd.Categorical(r["group_size"].clip(upper=40).map(lambda v: size_labels[v]),
                              categories=size_labels, ordered=True)
        dist(rep, pd.Series(size),
             "1. Group size (controls in the group, ties included):", n)
        dist(rep, r["n_case_features"], "2. Number of features the case has:", n)
        best = r["scores"].apply(lambda s: s[0] if s else 0)
        low = r["scores"].apply(lambda s: s[-1] if s else 0)
        dist(rep, best, "3. MOST similar member: number of features shared with the case:", n)
        dist(rep, low, "4. LEAST similar member: number of features shared with the case:", n)
        share = (low / r["n_case_features"].replace(0, np.nan)).fillna(0)
        bins = pd.cut(share, [-.01, .2, .3, .4, .5, .6, .7, .8, 1.0],
                      labels=["0-20%", "21-30%", "31-40%", "41-50%", "51-60%",
                              "61-70%", "71-80%", "81-100%"])
        dist(rep, bins, "5. LEAST similar member: share of the case's features it shares:", n)
        gap = r["n_case_features"] - low
        dist(rep, gap, "6. LEAST similar member: number of the case's features it does NOT share:", n)


def selftest():
    print("Self-test on SYNTHETIC data (no patient data).")
    rng = np.random.default_rng(0)
    n_c, n_k = 60, 900
    n = n_c + n_k
    df = pd.DataFrame({ID: np.arange(n) + 1, CASE: np.r_[np.ones(n_c), np.zeros(n_k)].astype(int),
                       SPLIT: rng.choice(["train", "test"], n, p=[.8, .2]),
                       SEX: rng.choice(["M", "F"], n), AGE: rng.normal(66, 12, n).round(),
                       ICU_HOUR: rng.uniform(0, 30, n)})
    for lab, col in CATEGORICAL.items():
        df[col] = rng.exponential(15, n) if lab == "hours_hosp_to_icu" else rng.choice(list("abcde"), n)
    for col in YES_NO.values():
        df[col] = (rng.random(n) < rng.uniform(.02, .4)).astype(int)
    data = prepare(df)
    res = run(data, 5)
    by = data.set_index(ID)
    for _, r in res.iterrows():
        c = by.loc[r["case_id"]]
        assert r["group_size"] >= min(MIN_PEERS, r["n_core_controls"])
        assert r["scores"] == sorted(r["scores"], reverse=True)
        # recompute every score by hand
        def hand(k):
            total = 0
            for f in r["case_features"]:
                if f in r["dropped_features"]:
                    continue
                if f == ICU_LABEL:
                    total += abs(k["icu_hour"] - c["icu_hour"]) <= ICU_HOUR_TOL
                elif f in CATEGORICAL:
                    total += k[f] == c[f]
                else:
                    assert c[f]
                    total += bool(k[f])
            return int(total)
        for cid, sc in zip(r["control_ids"], r["scores"]):
            k = by.loc[cid]
            assert not k["is_case"] and k["sex"] == c["sex"] and abs(k["age"] - c["age"]) <= 5
            assert hand(k) == sc
        # every control outside the group scores lower than the lowest member (ties are inside)
        core = by[(~by["is_case"]) & (by["sex"] == c["sex"]) & ((by["age"] - c["age"]).abs() <= 5)]
        outside = core[~core.index.isin(r["control_ids"])]
        for _, k in outside.iterrows():
            assert hand(k) < r["scores"][-1]
    print(f"  [ok] {len(res)} cases: scores recomputed by hand, groups sorted, ties included.")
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

    data = prepare(pd.read_parquet(paths["data_local"] / "similarity_features.parquet"))
    n_cases, n_ctrls = int(data["is_case"].sum()), int((~data["is_case"]).sum())
    print(f"TRAIN: {n_cases} cases, {n_ctrls} controls")
    res = pd.concat([run(data, t) for t in AGE_TOLS], ignore_index=True)
    out = paths["data_local"] / "x07_groups.parquet"
    res.drop(columns=["shared_per_feature"]).to_parquet(out, index=False)
    print(f"Saved {out}  (patient-level – do NOT share)")
    write_report(res, n_cases, n_ctrls, paths["reports"] / "3_peernorm" / "x07_similarity_score.txt", min_cell)


if __name__ == "__main__":
    main()

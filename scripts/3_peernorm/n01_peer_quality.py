"""
n01 – DOES PEERNORM KNOW WHAT IS EXPECTED FOR A PATIENT? A test of the ranges themselves (24.12.2026).
Only TRAIN CONTROLS: the injured patients are taken out in the first lines. Nobody looks at who was injured, at patterns or
at a model, so a version of PeerNorm cannot be chosen because it gives nicer findings.

The question   a range says: a third of this patient's values will be below it, a third inside, a third above. The patient's
own values are hidden, the range is made from OTHER controls, then the values are shown: how wrong was the range?
Error          pinball loss of the two limits (percentiles 33.3 and 66.7), the proper score for a percentile. Every patient
counts once. SpO2: only the lower limit is used in the project, so only it is judged.
10 parts       the controls are divided into 10 parts; the range of a patient comes from the 9 other parts, in every method.

METHODS
  fixed        one range for everybody (used now, arm F)
  fixed/start  one range for those who started high, one for those who started normal
  peers K      the K most similar controls with the same start (sex, age +-10, admission reason, then shared features; x10).
               K = 15, 30 (used now, arm P), 50, 100
  half K       halfway between 'fixed' and 'peers K'

RULE, fixed before the results
  1  WINNER = the method (other than fixed) with the smallest error, average over the 8 variables, in a random HALF of the controls.
  2  It is confirmed in the OTHER half: error at least 2% smaller than 'fixed', more than 2 standard errors, better in at
     least 5 of the 8 variables.
  Confirmed      -> this ONE version goes once through the whole pipeline.
  Not confirmed  -> PeerNorm is closed; the fixed range stays.
Also shown, does not decide: how much the limits move when a fifth of the other controls is left out.

Output: reports/3_peernorm/n01_peer_quality.txt (aggregate, OK to share); data_local/n01_errors.npz
Press Run (self-test first).   --selftest  only the self-test
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / k) for k in ("4_abstraction", "3_peernorm")] + [str(_scripts.parent)]
import a_common as c  # noqa: E402
import a00_ranges as a00  # noqa: E402
import x07_similarity_score as x07  # noqa: E402
import x10_build_peer_groups as x10  # noqa: E402

KS, PARTS, SEED = (15, 30, 50, 100), 10, 2026
METHODS = ["fixed", "fixed/start"] + [f"peers {k}" for k in KS] + [f"half {k}" for k in KS]
MIN_GAIN, MIN_BETTER = .02, 5
Q = np.array([1 / 3, 2 / 3])
ONLY_LOW = c.NO_ABOVE


def pinball(values, lim, both=True):
    """Mean error of the two limits for one patient's values."""
    v = np.asarray(values, float)[:, None]
    d = v - np.asarray(lim, float)[None, :]
    loss = np.where(d >= 0, Q * d, (Q - 1) * d).mean(axis=0)
    return loss.sum() if both else loss[0]


def groups(data, library):
    """{K: list of peer ids, one entry per row of data}; the rules of x10 with another size."""
    keep, out = x10.MIN_PEERS, {}
    try:
        for k in KS:
            x10.MIN_PEERS = k
            out[k] = [x10.build_one(s, library)["control_ids"] for _, s in data.iterrows()]
    finally:
        x10.MIN_PEERS = keep
    return out


def ranges(sub, library, by):
    """Limits of every method. sub, library: tables of x07.prepare with start; by: {variable: {patient: values}}
    -> array [patient, variable, method, 2]"""
    peers = groups(sub, library)
    lib, start = library["subject_id"].tolist(), library.set_index("subject_id")["start"]
    R = np.full((len(sub), len(by), len(METHODS), 2), np.nan)
    for j, own in enumerate(by.values()):
        fixed = a00.limits([own[p] for p in lib if p in own])
        each = {s: a00.limits([own[p] for p in lib if p in own and start[p] == s]) for s in start.unique()}
        for i, s in enumerate(sub["start"]):
            R[i, j, 0], R[i, j, 1] = fixed, each.get(s, fixed)
            for n, k in enumerate(KS):
                a = [own[p] for p in peers[k][i] if p in own]
                R[i, j, 2 + n] = a00.limits(a) if a else fixed
                R[i, j, 2 + len(KS) + n] = (R[i, j, 2 + n] + np.asarray(fixed)) / 2
    return R


def errors(data, by, say=False):
    """-> error [patient, variable, method], movement of the limits [patient, variable, method]"""
    rng, t = np.random.default_rng(SEED), time.time()
    part = rng.permutation(np.arange(len(data)) % PARTS)
    E = np.full((len(data), len(by), len(METHODS)), np.nan)
    D = E.copy()
    for k in range(PARTS):
        i = np.flatnonzero(part == k)
        sub, lib = data.iloc[i], data.iloc[np.flatnonzero(part != k)]
        assert not set(sub["subject_id"]) & set(lib["subject_id"])
        R = ranges(sub, lib, by)
        less = ranges(sub, lib.sample(frac=.8, random_state=k), by)
        for j, (v, own) in enumerate(by.items()):
            both = v not in ONLY_LOW
            for a, s in zip(range(len(i)), sub["subject_id"]):
                if s in own:
                    E[i[a], j] = [pinball(own[s], R[a, j, m], both) for m in range(len(METHODS))]
            D[i, j] = np.abs(R[:, j] - less[:, j])[..., :2 if both else 1].mean(axis=-1)
        if say:
            print(f"   part {k + 1} of {PARTS} done ({(time.time() - t) / 60:.1f} min)", flush=True)
    return E, D


def gains(E):
    """Gain over 'fixed' as a share of its error, per variable and method, and the average over variables with its error."""
    base = np.nanmean(E[:, :, 0], axis=0)
    G = (E[:, :, :1] - E) / base[None, :, None]                    # per patient, in units of the error of 'fixed'
    per = np.nanmean(G, axis=0)
    mine = np.nanmean(G, axis=1)                                   # one number per patient: patients are independent
    ok = ~np.isnan(mine).any(axis=1)
    return per, mine[ok].mean(axis=0), mine[ok].std(axis=0, ddof=1) / np.sqrt(ok.sum())


def decide(E):
    half = np.random.default_rng(SEED + 1).permutation(np.arange(len(E)) % 2) == 0
    _, first, _ = gains(E[half])
    w = 1 + int(np.argmax(first[1:]))
    per, mean, se = gains(E[~half])
    better = int((per[:, w] > 0).sum())
    ok = mean[w] >= MIN_GAIN and mean[w] > 2 * se[w] and better >= min(MIN_BETTER, len(per))
    return w, first[w], mean[w], se[w], better, bool(ok)


# ---------------------------------------------------------------- self-test
def selftest():
    r = np.random.default_rng(3)
    v = r.normal(50, 10, 20001)
    best = pinball(v, np.quantile(v, Q))
    assert all(best < pinball(v, np.quantile(v, Q) + s) for s in ([3, 0], [0, 3], [-3, -3])), "the true percentiles must have the smallest error"
    n = 500
    base = pd.DataFrame({"subject_id": range(n), "is_case": False, "sex": r.choice(["M", "F"], n), "age": r.uniform(40, 90, n).round(), "icu_hour": 0., "start": r.choice(["normal", "high"], n)})
    for lab in x07.CATEGORICAL:
        base[lab] = r.choice(list("abc"), n)
    for lab in x07.YES_NO:
        base[lab] = False
    for matters in (True, False):
        mid = 80 + (12 * (base["admission_reason"] == "a") - 12 * (base["admission_reason"] == "b") + .5 * (base["age"] - 65) if matters else 0) + r.normal(0, 5, n)
        by = {"HR": {s: r.normal(m, 4, 8) for s, m in zip(base["subject_id"], mid)}}
        E, D = errors(base, by)
        w, _, g, se, _, ok = decide(E)
        assert ok == matters, (matters, METHODS[w], g, se)
        assert np.nanmean(D[:, 0, METHODS.index("peers 15")]) > np.nanmean(D[:, 0, 0]), "few peers must move more than everybody"
    print("n01 self-test passed (synthetic data).", flush=True)


# ---------------------------------------------------------------- real data
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    pts = c.load_train(paths)
    pts = pts[pts["group"] == "control"].reset_index(drop=True)                 # from here on there are no injured patients
    wv = c.window_values(c.load_measurements(paths, pts), pts)
    by = {v: {s: g.to_numpy() for s, g in wv[wv["variable"] == v].groupby("subject_id")["value"]} for v in c.PATTERN_VARS}
    data = x07.prepare(pd.read_parquet(loc / "similarity_features.parquet"))
    data = data[~data["is_case"]].set_index("subject_id").loc[pts["subject_id"]].reset_index()
    data["start"] = pts["begins"].to_numpy()
    assert not data["is_case"].any() and all(set(q) <= set(data["subject_id"]) for q in by.values())
    print(f"{len(data):,} controls, no injured patient. Hiding each one and guessing the range ...", flush=True)
    E, D = errors(data, by, say=True)
    np.savez_compressed(loc / "n01_errors.npz", E=E, D=D, ids=data["subject_id"].to_numpy())
    out = paths["reports"] / "3_peernorm"
    out.mkdir(parents=True, exist_ok=True)
    rep = c.Report(out / "n01_peer_quality.txt", "n01 – Does PeerNorm know what is expected for a patient? (TRAIN controls only)", mc)
    rep.line(f"Patients: {len(data):,} controls ({int((data['start'] == 'high').sum()):,} started high). No injured patient, no pattern, no model.")
    per, mean, se = gains(E)
    rep.h("How much smaller is the error than with the FIXED range? (%, + = better than fixed)")
    rep.line(f"{'':<14}" + "".join(f"{v:>8}" for v in by) + f"{'AVERAGE':>10}   (standard error)")
    for m, name in enumerate(METHODS):
        rep.line(f"{name:<14}" + "".join(f"{100 * per[j, m]:>+8.1f}" for j in range(len(by))) + f"{100 * mean[m]:>+10.1f}   ({100 * se[m]:.1f})")
    rep.h("How much do the limits move when a fifth of the other controls is left out? (average, units of the variable)")
    rep.line(f"{'':<14}" + "".join(f"{v:>8}" for v in by))
    for m, name in enumerate(METHODS):
        rep.line(f"{name:<14}" + "".join(f"{np.nanmean(D[:, j, m]):>8.2f}" for j in range(len(by))))
    w, g1, g2, s2, better, ok = decide(E)
    rep.h("The rule")
    rep.line(f"Winner in the first half: {METHODS[w]} ({100 * g1:+.1f}%). In the other half: {100 * g2:+.1f}% (standard error {100 * s2:.1f}), better in {better} of {len(by)} variables.")
    rep.line("CONFIRMED: this one version goes once through the pipeline." if ok else f"NOT CONFIRMED (needed: {100 * MIN_GAIN:.0f}%, 2 standard errors, {MIN_BETTER} variables): PeerNorm is closed, the fixed range stays.")
    rep.save()


if __name__ == "__main__":
    main()

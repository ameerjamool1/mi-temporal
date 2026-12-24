"""
s01 – SOFA: how sick was the patient? One score per TRAIN patient, from the 24 hours that end when the analysis window
ends: the WORST value in [t0-27h, t0-3h). Nothing after t0-3h is used. The TEST patients are not scored.

Six organs, 0 (normal) to 4 (failure), limits of Vincent 1996 as in the public mimic-code; total 0-24
  lungs        arterial PaO2 / FiO2 (FiO2 of the same blood gas, or the last one charted up to 4 h before);
               3 and 4 only on a ventilator (invasive or mask)
  coagulation  platelets
  liver        total bilirubin
  circulation  MAP < 70 -> 1; dobutamine or low dopamine -> 2; norepinephrine, epinephrine, dopamine > 5 -> 3 or 4 by dose.
               As in mimic-code, vasopressin and phenylephrine are not in SOFA (they are in the vasopressor column of b02)
  brain        GCS; an intubated patient whose speech cannot be tested counts as 15
  kidneys      creatinine; urine of 24 h only if the patient was in the ICU for all 24 hours
An organ without a measurement gets 0, as is usual; how many organs were measured is kept as well.

Reads MIMIC-IV hosp/labevents once (several minutes); all the rest is already in data_local.
Outputs: data_local/s01_labs.parquet, s01_sofa.parquet   – NEVER share
         reports/2_data/s01_sofa.txt                 aggregate, OK to share
Not needed to run it by hand: s02_sofa_check.py runs it.   --selftest   --refresh = read MIMIC again
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_scripts / "4_abstraction"), str(_scripts.parent)]
import a_common as c  # noqa: E402
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file  # noqa: E402

START, END, STORE_H = -27.0, -3.0, 36
H = pd.Timedelta(hours=1)
LABS = {50912: ("creatinine", "creatinine", (.1, 40)), 50885: ("bilirubin", "bilirubin", (0, 100)), 51265: ("platelets", "platelet", (1, 3000)),
        50821: ("pao2", "po2", (20, 700)), 50816: ("fio2", "oxygen", (21, 100))}
SPECIMEN = (52033, 50800)                       # the kind of blood of a blood gas: ART. = arterial
FIO2, GCS, VERBAL = 223835, (220739, 223900, 223901), 223900
NOREPI, EPI, DOPA, DOBU = 221906, 221289, 221662, 221653
VENT, IRRIGANT = (225792, 225794), 227488
ORGANS = ["lungs", "coagulation", "liver", "circulation", "brain", "kidneys"]


# ---------------------------------------------------------------- reading MIMIC
def read_labs(cfg, co, loc, refresh):
    f = loc / "s01_labs.parquet"
    if f.exists() and not refresh:
        print("Using the stored laboratory tests (--refresh reads MIMIC again).", flush=True)
        return pd.read_parquet(f)
    label = pd.read_csv(mimic_file(cfg, "hosp", "d_labitems"), usecols=["itemid", "label"]).set_index("itemid")["label"].astype(str)
    bad = [f"{i} ({label.get(i, 'missing')}) for {name}" for i, (name, word, _) in LABS.items() if not re.search(word, label.get(i, ""), re.I)]
    if bad:
        sys.exit("Laboratory codes that do not match their name in d_labitems:\n  " + "\n  ".join(bad))
    kinds = [i for i in SPECIMEN if re.search("specimen", label.get(i, ""), re.I)]
    ids, items, parts, total, t = set(co["subject_id"]), {*LABS, *kinds}, [], 0, time.time()
    for ch in pd.read_csv(mimic_file(cfg, "hosp", "labevents"), usecols=["subject_id", "specimen_id", "itemid", "charttime", "value", "valuenum"],
                          dtype={"value": str}, chunksize=int(cfg["io"]["chunksize"]), low_memory=False):
        total += len(ch)
        parts.append(ch[ch["itemid"].isin(items) & ch["subject_id"].isin(ids)])
        print(f"  labevents: {total:,} rows read, {(time.time() - t) / 60:.1f} min", flush=True)
    x = pd.concat(parts, ignore_index=True)
    x["charttime"] = pd.to_datetime(x["charttime"])
    x = x.merge(co[["subject_id", "t0"]], on="subject_id")
    x = x[(x["charttime"] >= x["t0"] - STORE_H * H) & (x["charttime"] <= x["t0"])].reset_index(drop=True)
    x.to_parquet(f, index=False)
    return x


# ---------------------------------------------------------------- the score
def points(x, limits, below=False):
    """0-4: how many of the four limits are reached. below: small values are bad (strictly below the limit)."""
    x = np.asarray(x, float)
    return sum(((x < k) if below else (x >= k)).astype(int) for k in limits)


def inside(x, pts, time_col="charttime"):
    """Rows of these patients in [START, END); t = hours relative to t0."""
    x = x.drop(columns="t0", errors="ignore").merge(pts[["subject_id", "t0"]], on="subject_id")
    x["t"] = (x[time_col] - x["t0"]) / H
    return x[(x["t"] >= START) & (x["t"] < END)]


def lung_table(labs, chart, proc, pts):
    """One row per arterial PaO2 with an FiO2: ratio, on a ventilator or not."""
    w = inside(labs, pts)
    po2 = w[(w["itemid"] == 50821) & w["valuenum"].between(*LABS[50821][2])]
    kind = w[w["itemid"].isin(SPECIMEN)].drop_duplicates("specimen_id").set_index("specimen_id")["value"].astype(str).str.upper()
    kind = po2["specimen_id"].map(kind)
    if kind.str.startswith("ART").any():
        po2 = po2[kind.str.startswith("ART").fillna(False).astype(bool)]
    gas = w[(w["itemid"] == 50816) & w["valuenum"].between(*LABS[50816][2])].drop_duplicates("specimen_id").set_index("specimen_id")["valuenum"]
    po2 = po2.assign(own=po2["specimen_id"].map(gas))[["subject_id", "t", "valuenum", "own"]].sort_values("t")
    f = chart[(chart["itemid"] == FIO2) & chart["valuenum"].notna()].drop(columns="t0").merge(pts[["subject_id", "t0"]], on="subject_id")
    f["ft"] = (f["charttime"] - f["t0"]) / H
    f["charted"] = np.where(f["valuenum"] <= 1, 100 * f["valuenum"], f["valuenum"])
    f = f.loc[f["charted"].between(21, 100), ["subject_id", "ft", "charted"]].sort_values("ft")
    x = pd.merge_asof(po2, f, left_on="t", right_on="ft", by="subject_id", tolerance=4.0)
    x["ratio"] = 100 * x["valuenum"] / x["own"].fillna(x["charted"])
    x = x[x["ratio"].notna()].reset_index(drop=True)
    v = proc[proc["itemid"].isin(VENT)].drop(columns="t0").merge(pts[["subject_id", "t0"]], on="subject_id")
    v = v.assign(s=(v["starttime"] - v["t0"]) / H, e=(v["endtime"] - v["t0"]) / H)[["subject_id", "s", "e"]]
    q = x.reset_index().merge(v, on="subject_id")
    x["vent"] = x.index.isin(q.loc[(q["s"] <= q["t"]) & (q["t"] <= q["e"]), "index"])
    return x


def sofa(pts, icu_h, labs, chart, inp, out, proc, bp):
    """pts: subject_id, t0. icu_h: hours relative to t0 at which the ICU stay began. bp: subject_id, t, value (MAP).
    -> one row per patient: the six organs, total, measured."""
    ids = pts["subject_id"]
    T = pd.DataFrame(index=ids)
    x = lung_table(labs, chart, proc, pts)
    p = points(x["ratio"], (400, 300), True) + np.where(x["vent"], points(x["ratio"], (200, 100), True), 0)
    T["lungs"] = pd.Series(p, index=x["subject_id"].to_numpy(), dtype=float).groupby(level=0).max()
    w = inside(labs, pts)
    lab = {name: w[(w["itemid"] == i) & w["valuenum"].between(*rng)].groupby("subject_id")["valuenum"] for i, (name, _, rng) in LABS.items()}
    for organ, g, limits, below in (("coagulation", lab["platelets"].min(), (150, 100, 50, 20), True), ("liver", lab["bilirubin"].max(), (1.2, 2, 6, 12), False)):
        T[organ] = pd.Series(points(g, limits, below), index=g.index, dtype=float)
    # circulation
    m = bp[(bp["t"] >= START) & (bp["t"] < END)].groupby("subject_id")["value"].min()
    parts = [pd.Series((m < 70).astype(float), index=m.index)]
    d = inp[inp["itemid"].isin((NOREPI, EPI, DOPA, DOBU))].drop(columns="t0").merge(pts[["subject_id", "t0"]], on="subject_id")
    d = d[((d["starttime"] - d["t0"]) / H < END) & ((d["endtime"] - d["t0"]) / H > START) & ~(d["rate"] <= 0)]
    unit = d["rateuom"].astype(str).str.lower()
    rate = np.where(unit == "mcg/kg/min", d["rate"], np.where(unit == "mg/kg/min", 1000 * d["rate"], np.nan))      # other units: given, dose unknown
    s = np.where(d["itemid"].isin((NOREPI, EPI)), np.where(rate > .1, 4, 3), np.where(d["itemid"] == DOPA, np.where(rate > 15, 4, np.where(rate > 5, 3, 2)), 2))
    parts.append(pd.Series(s, index=d["subject_id"].to_numpy(), dtype=float))
    T["circulation"] = pd.concat(parts).groupby(level=0).max()
    # brain
    g = inside(chart[chart["itemid"].isin(GCS) & chart["valuenum"].notna()], pts).drop_duplicates(["subject_id", "t", "itemid"])
    g["tube"] = (g["itemid"] == VERBAL) & g["value"].astype(str).str.contains("ETT", case=False)
    g = g.groupby(["subject_id", "t"]).agg(total=("valuenum", "sum"), n=("itemid", "size"), tube=("tube", "max")).reset_index()
    g = g[(g["n"] == 3) | g["tube"]]
    worst = g.assign(total=np.where(g["tube"], 15, g["total"])).groupby("subject_id")["total"].min()
    T["brain"] = pd.Series(points(worst, (15, 13, 10, 6), True), index=worst.index, dtype=float)
    # kidneys
    k = lab["creatinine"].max()
    k = pd.Series(points(k, (1.2, 2, 3.5, 5)), index=k.index, dtype=float)
    u = inside(out, pts)
    u = u.assign(ml=np.where(u["itemid"] == IRRIGANT, -1, 1) * u["value"].astype(float)).groupby("subject_id")["ml"].sum()
    u = u[u.index.isin(ids[np.asarray(icu_h) <= START])]
    u = pd.Series(np.where(u < 200, 4, np.where(u < 500, 3, 0)), index=u.index, dtype=float)
    T["kidneys"] = pd.concat([k, u]).groupby(level=0).max()
    T["measured"] = T[ORGANS].notna().sum(axis=1)
    raw = T[ORGANS].copy()
    T[ORGANS] = T[ORGANS].fillna(0)
    T["total"] = T[ORGANS].sum(axis=1)
    return T.reset_index(), raw


# ---------------------------------------------------------------- self-test
def selftest():
    assert points([400, 399, 250, 90], (400, 300, 200, 100), True).tolist() == [0, 1, 2, 4] and points([1.1, 1.2, 5], (1.2, 2, 3.5, 5)).tolist() == [0, 1, 4]
    t0 = pd.Timestamp("2150-01-02")
    pts = pd.DataFrame({"subject_id": [1, 2, 3], "t0": t0})
    at = lambda h: t0 + pd.to_timedelta(h, unit="h")  # noqa: E731
    L = pd.DataFrame([(1, 1, 50821, -10, None, 80.), (1, 1, 52033, -10, "ART.", None), (1, 1, 50816, -10, None, 50.),      # 160 on a ventilator -> 3
                      (2, 2, 50821, -10, None, 80.), (2, 2, 52033, -10, "ART.", None),                                    # charted 0.5 -> 160, no ventilator -> 2
                      (3, 3, 50821, -10, None, 30.), (3, 3, 52033, -10, "VEN.", None),                                    # venous: not used
                      (1, 4, 50912, -28, None, 9.), (1, 5, 50912, -2, None, 9.), (1, 6, 50912, -5, None, 2.1),            # only the middle of the three is inside
                      (2, 7, 51265, -5, None, 45.), (2, 8, 50885, -5, None, 6.)], columns=["subject_id", "specimen_id", "itemid", "h", "value", "valuenum"])
    L = L.assign(charttime=at(L["h"]), t0=t0).drop(columns="h")
    C = pd.DataFrame([(2, FIO2, -12, "0.5", .5), (1, 220739, -9, "", 1.), (1, VERBAL, -9, "No Response-ETT", 1.), (1, 223901, -9, "", 1.),
                      (2, 220739, -9, "", 3.), (2, VERBAL, -9, "", 4.), (2, 223901, -9, "", 5.)], columns=["subject_id", "itemid", "h", "value", "valuenum"])
    C = C.assign(charttime=at(C["h"]), t0=t0).drop(columns="h")
    I = pd.DataFrame([(1, NOREPI, -5, -2, .05, "mcg/kg/min"), (2, NOREPI, -2, -1, .5, "mcg/kg/min"), (3, DOPA, -9, -8, 6., "mcg/kg/min")], columns=["subject_id", "itemid", "s", "e", "rate", "rateuom"])
    I = I.assign(starttime=at(I["s"]), endtime=at(I["e"]), t0=t0)
    U = pd.DataFrame({"subject_id": [1, 3], "itemid": 226559, "charttime": at(-10), "value": 100., "t0": t0})
    V = pd.DataFrame({"subject_id": [1], "itemid": 225792, "starttime": at(-20), "endtime": at(-5), "t0": t0})
    T, raw = sofa(pts, np.array([-10., -10., -40.]), L, C, I, U, V, pd.DataFrame({"subject_id": [1, 2], "t": [-6., -6.], "value": [80., 65.]}))
    got = T.set_index("subject_id")[ORGANS + ["measured", "total"]].astype(int).to_numpy().tolist()
    #                 lungs coag liver circ brain kidneys measured total
    assert got == [[3, 0, 0, 3, 0, 2, 4, 8], [2, 3, 3, 1, 2, 0, 5, 11], [0, 0, 0, 3, 0, 4, 2, 7]], got
    assert np.isnan(raw.loc[2, "kidneys"]) and np.isnan(raw.loc[3, "lungs"])
    print("s01 self-test passed (synthetic data).", flush=True)


def build(refresh=False):
    cfg = load_config()
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    miss = [f for f in ("v01_chart", "v01_input", "v01_output", "v01_procedure", "clean_window") if not (loc / f"{f}.parquet").exists()]
    if miss:
        sys.exit(f"Not found in data_local: {miss}. Run the pipeline first (README, steps 1-8).")
    co = pd.read_csv(loc / "cohort.csv", usecols=["subject_id", "intime", "t0"], parse_dates=["intime", "t0"])
    labs = read_labs(cfg, co, loc, refresh)
    pts = c.load_train(paths)
    icu = pts["subject_id"].map(((co["intime"] - co["t0"]) / H).set_axis(co["subject_id"])).to_numpy()
    bp = pd.read_parquet(loc / "clean_window.parquet", columns=["subject_id", "variable", "value", "hours_before_t0"])
    bp = bp[bp["variable"] == "MAP"].assign(t=lambda q: -q["hours_before_t0"])
    T, raw = sofa(pts, icu, labs, *(pd.read_parquet(loc / f"v01_{n}.parquet") for n in ("chart", "input", "output", "procedure")), bp)
    assert T["subject_id"].tolist() == pts["subject_id"].tolist() and T["total"].between(0, 24).all() and T[ORGANS].isin(range(5)).all().all()
    T.to_parquet(loc / "s01_sofa.parquet", index=False)
    out = paths["reports"] / "2_data"
    out.mkdir(parents=True, exist_ok=True)
    rep = c.Report(out / "s01_sofa.txt", "s01 – SOFA, worst values in [t0-27h, t0-3h) (TRAIN only)", mc)
    y = (pts["group"] == "case").to_numpy()
    pc = lambda m: f"<{mc} pts" if 0 < m.sum() < mc else f"{100 * m.mean():.0f}%"  # noqa: E731
    rep.line(f"Patients: {y.sum():,} cases, {(~y).sum():,} controls. Descriptive. An organ without a measurement counts as 0.")
    rep.line(f"{'':<14}{'measured: cases / controls':<30}{'2 points or more: cases / controls'}")
    for k in ORGANS:
        a, z = raw[k].notna().to_numpy(), (T[k] >= 2).to_numpy()
        rep.line(f"{k:<14}{pc(a[y]) + ' / ' + pc(a[~y]):<30}{pc(z[y])} / {pc(z[~y])}")
    for g, m in (("cases", y), ("controls", ~y)):
        q = T.loc[m, "total"]
        rep.line(f"total SOFA, {g:<9} median {q.median():.0f} (quarter below {q.quantile(.25):.0f}, quarter above {q.quantile(.75):.0f})")
    rep.save()
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    selftest()
    if not a.selftest:
        build(a.refresh)


if __name__ == "__main__":
    main()

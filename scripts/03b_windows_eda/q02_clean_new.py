"""
q02 – CLEAN the new variables and treatments extracted by v01 (second part of q01).

Input : data_local/{v01_chart, v01_output, v01_input, v01_procedure}.parquet, cohort.csv
Output: data_local/clean_window_new.parquet      same columns as clean_window       – NEVER share
        data_local/clean_treatments_new.parquet  same columns as clean_treatments   – NEVER share
        reports/03b_windows_eda/q02_clean_new.txt   aggregate, all patients pooled – OK to share
Run from the project folder (seconds, no MIMIC reading):
    python scripts/03b_windows_eda/q02_clean_new.py [--selftest]

MEASUREMENTS
  DBP    10-200 mmHg. Arterial is used; a cuff value is kept only if there is no arterial value within 60 min
         (rule 5 of q01).
  AF     heart rhythm text: atrial fibrillation or flutter = 1, any other rhythm = 0.
  URINE  ml per hour. Records of one clock hour are summed (irrigation fluid is subtracted) and divided by the
         hours since the previous record, at most 6 h back. Outside 0-2000 ml/h = removed. The value stands at the
         time of the last record of the hour. A patient's first record has no rate.
TREATMENTS
  SEDATION       propofol, fentanyl, midazolam, dexmedetomidine: start-end, pauses up to 1 h are bridged
  RATE_CONTROL   metoprolol, esmolol, diltiazem, labetalol, amiodarone: the same
  INVASIVE_VENT  invasive ventilation: the same
  VASO_UP / VASO_DOWN   event: the rate of the same vasopressor changed by more than 10% (next row within 1 h)
SHOCK_INDEX (HR / SBP) is not made here; it is computed in a_common from the hourly HR and SBP.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.report import Report  # noqa: E402

PART, NAME = "03b_windows_eda", "q02_clean_new"
H = pd.Timedelta(hours=1)
EPS = 1e-9
DBP_ART, DBP_CUFF, RHYTHM, IRRIGANT_IN = 220051, 220180, 220048, 227488
DBP_RANGE, URINE_RANGE, URINE_BACK_H, CUFF_H = (10, 200), (0, 2000), 6, 1.0
VASO = [221906, 221289, 222315, 221749, 221662]
COURSES = {"SEDATION": ("input", [222168, 221744, 225942, 221668, 225150, 229420]),
           "RATE_CONTROL": ("input", [225974, 221429, 221468, 225153, 221347]),
           "INVASIVE_VENT": ("procedure", [225792])}
BRIDGE_H, MIN_DOSE_CHANGE = 1.0, 0.10


def hours_to_t0(x, col="charttime"):
    return (x[col] - x["t0"]) / H


# ---------------------------------------------------------------- measurements
def dbp(ch):
    x = ch[ch["itemid"].isin([DBP_ART, DBP_CUFF]) & ch["valuenum"].between(*DBP_RANGE)]
    x = x.assign(t=hours_to_t0(x), arterial=x["itemid"] == DBP_ART, value=x["valuenum"])
    art, cuff = x[x["arterial"]].sort_values("t"), x[~x["arterial"]].sort_values("t")
    j = pd.merge_asof(cuff, art[["subject_id", "t"]].assign(near=1), on="t", by="subject_id", direction="nearest", tolerance=CUFF_H)
    return pd.concat([art, j[j["near"].isna()]]).assign(variable="DBP")


def rhythm(ch):
    x = ch[(ch["itemid"] == RHYTHM) & ch["value"].notna()]
    return x.assign(t=hours_to_t0(x), variable="AF", arterial=False, value=x["value"].astype(str).str.match(r"\s*(AF|A Flut)\b").astype(float))


def urine(ou):
    x = ou[ou["value"].notna()]
    x = x.assign(t=hours_to_t0(x), ml=np.where(x["itemid"] == IRRIGANT_IN, -x["value"].abs(), x["value"]))
    x["hour"] = np.floor(x["t"] + EPS)
    key = ["subject_id", "hour"]
    rec = x[x["itemid"] != IRRIGANT_IN].groupby(key)["t"].max().rename("t")                # irrigation alone is no record
    g = x.groupby(key)["ml"].sum().to_frame().join(rec, how="inner").reset_index()
    since = g["hour"] - g.groupby("subject_id")["hour"].shift()
    g["value"] = g["ml"] / since
    return g[(since <= URINE_BACK_H) & g["value"].between(*URINE_RANGE)].assign(variable="URINE", arterial=False)


def measurements(ch, ou):
    m = pd.concat([f[["subject_id", "variable", "value", "arterial", "t"]] for f in (dbp(ch), rhythm(ch), urine(ou))], ignore_index=True)
    m["hours_before_t0"] = -m["t"]
    return m.drop(columns="t").sort_values(["subject_id", "variable", "hours_before_t0"], ascending=[True, True, False]).reset_index(drop=True)


# ---------------------------------------------------------------- treatments
def join(x, bridge_h):
    """x: subject_id, concept, start, end. Pieces of one concept that touch (pause <= bridge_h) become one."""
    x = x.sort_values(["subject_id", "concept", "start", "end"])
    prev = x.groupby(["subject_id", "concept"])["end"].cummax().groupby([x["subject_id"], x["concept"]]).shift()
    x["block"] = (prev.isna() | (x["start"] > prev + bridge_h * H)).cumsum()
    return x.groupby("block").agg(subject_id=("subject_id", "first"), concept=("concept", "first"), start=("start", "min"),
                                  end=("end", "max"), n_rows=("start", "size")).reset_index(drop=True)


def dose_changes(inp):
    x = inp[inp["itemid"].isin(VASO) & (inp["rate"] > 0)].sort_values(["subject_id", "itemid", "starttime"])
    g = x.groupby(["subject_id", "itemid"])
    before = g["rate"].shift()
    ok = (x["starttime"] - g["endtime"].shift() <= H) & (x["rateuom"] == g["rateuom"].shift())
    hits = {"VASO_UP": x["rate"] > before * (1 + MIN_DOSE_CHANGE), "VASO_DOWN": x["rate"] < before * (1 - MIN_DOSE_CHANGE)}
    return pd.concat([pd.DataFrame({"subject_id": y["subject_id"], "concept": k, "start": y["starttime"], "end": y["starttime"], "n_rows": 1})
                      for k, y in ((k, x[ok & h]) for k, h in hits.items())])


def treatments(inp, pro):
    parts = [dose_changes(inp)]
    for name, (src, items) in COURSES.items():
        x = inp if src == "input" else pro
        x = x[x["itemid"].isin(items)]
        parts.append(join(pd.DataFrame({"subject_id": x["subject_id"], "concept": name, "start": x["starttime"], "end": x["endtime"]}), BRIDGE_H))
    return pd.concat(parts, ignore_index=True).sort_values(["subject_id", "start", "concept"]).reset_index(drop=True)


# ---------------------------------------------------------------- self-test
def selftest():
    t0 = pd.Timestamp("2150-03-01 12:00")
    at = lambda h: t0 + h * H  # noqa: E731
    ch = pd.DataFrame([(1, at(-8.5), DBP_CUFF, "70", 70.), (1, at(-8.2), DBP_ART, "60", 60.), (1, at(-5.5), DBP_CUFF, "75", 75.), (1, at(-4.5), DBP_CUFF, "999", 999.),
                       (2, at(-8), RHYTHM, "AF (Atrial Fibrillation)", np.nan), (2, at(-7), RHYTHM, "A Flut (Atrial Flutter)", np.nan),
                       (2, at(-6), RHYTHM, "SR (Sinus Rhythm)", np.nan), (2, at(-5), RHYTHM, "1st AV (First degree AV Block) ", np.nan)],
                      columns=["subject_id", "charttime", "itemid", "value", "valuenum"]).assign(t0=t0)
    # 300 ml after 3 h = 100 ml/h; next hour 160 - 100 irrigation = 60; irrigation alone is no record; 7 h back = no rate
    ou = pd.DataFrame([(1, at(-11.5), 226559, 50.), (1, at(-8.5), 226559, 300.), (1, at(-7.5), 226559, 160.), (1, at(-7.4), IRRIGANT_IN, 100.),
                       (1, at(-6.5), IRRIGANT_IN, 80.), (2, at(-12.5), 226560, 100.), (2, at(-5.5), 226560, 350.)],
                      columns=["subject_id", "charttime", "itemid", "value"]).assign(t0=t0)
    got = [(s, v, round(x, 6), round(h, 2)) for s, v, x, h in measurements(ch, ou)[["subject_id", "variable", "value", "hours_before_t0"]].itertuples(index=False)]
    assert got == [(1, "DBP", 60, 8.2), (1, "DBP", 75, 5.5), (1, "URINE", 100, 8.5), (1, "URINE", 60, 7.5),
                   (2, "AF", 1, 8), (2, "AF", 1, 7), (2, "AF", 0, 6), (2, "AF", 0, 5)], got
    inp = pd.DataFrame([(1, at(-12), at(-8), 221906, .10, "u"), (1, at(-8), at(-7), 221906, .105, "u"), (1, at(-7), at(-5), 221906, .2, "u"), (1, at(-5), at(-3), 221906, .1, "u"),
                        (1, at(0), at(1), 221906, .5, "u"), (1, at(-8), at(-7), 222168, 9., "u"), (1, at(-6.5), at(-6), 221744, 9., "u"), (1, at(-4), at(-3.9), 221744, 9., "u")],
                       columns=["subject_id", "starttime", "endtime", "itemid", "rate", "rateuom"])
    pro = pd.DataFrame([(2, at(-20), at(-4), 225792)], columns=["subject_id", "starttime", "endtime", "itemid"])
    got = [(s, k, (a - t0) / H, round((e - t0) / H, 2)) for s, k, a, e in treatments(inp, pro)[["subject_id", "concept", "start", "end"]].itertuples(index=False)]
    assert got == [(1, "SEDATION", -8, -6), (1, "VASO_UP", -7, -7), (1, "VASO_DOWN", -5, -5), (1, "SEDATION", -4, -3.9), (2, "INVASIVE_VENT", -20, -4)], got
    print("q02 self-test passed (synthetic data).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    cfg = load_config()
    loc, mc = cfg["paths"]["data_local"], cfg["report"]["min_cell"]
    files = {k: loc / f"v01_{k}.parquet" for k in ("chart", "output", "input", "procedure")}
    if not all(f.exists() for f in files.values()):
        sys.exit("v01 files not found in data_local/ – run scripts/c_variables/v01_candidates.py first.")
    d = {k: pd.read_parquet(f) for k, f in files.items()}
    out_dir = cfg["paths"]["reports"] / PART
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = Report(out_dir / f"{NAME}.txt", "q02 – CLEANING of the new variables (aggregate, all patients pooled)", mc)
    n = pd.read_csv(loc / "cohort.csv", usecols=["subject_id"])["subject_id"].nunique()
    m, t = measurements(d["chart"], d["output"]), treatments(d["input"], d["procedure"])
    assert m["value"].notna().all() and (t["end"] >= t["start"]).all()
    ch, ou = d["chart"], d["output"]
    raw = {"DBP": int((ch["itemid"].isin([DBP_ART, DBP_CUFF]) & ch["valuenum"].notna()).sum()), "AF": int(((ch["itemid"] == RHYTHM) & ch["value"].notna()).sum()),
           "URINE": int((ou["itemid"] != IRRIGANT_IN).sum())}
    rep.h("Measurements in [t0-36h, t0]")
    for v in ("DBP", "AF", "URINE"):
        x = m[m["variable"] == v]
        rep.line(f"{v:<7} raw rows {rep.n(raw[v]):>8} | clean {rep.n(len(x)):>8} | patients {rep.pct(x['subject_id'].nunique(), n)}")
        if v == "AF":
            rep.line(f"        patients with AF or flutter at least once {rep.pct(x.loc[x['value'] == 1, 'subject_id'].nunique(), n)}")
        else:
            rep.line("        p1 / p5 / p50 / p95 / p99: " + " / ".join(f"{x['value'].quantile(q):.4g}" for q in (.01, .05, .5, .95, .99)))
    rep.h("Treatments touching [t0-36h, t0]")
    for k in ("SEDATION", "RATE_CONTROL", "INVASIVE_VENT", "VASO_UP", "VASO_DOWN"):
        x = t[t["concept"] == k]
        hours = (x["end"] - x["start"]) / H
        rep.line(f"{k:<14} patients {rep.pct(x['subject_id'].nunique(), n)} | items {rep.n(len(x))} | raw rows {rep.n(x['n_rows'].sum())}"
                 + (f" | median length {hours.median():.1f} h" if k in COURSES and x["subject_id"].nunique() >= mc else ""))
    m.to_parquet(loc / "clean_window_new.parquet", index=False)
    t.to_parquet(loc / "clean_treatments_new.parquet", index=False)
    rep.save()


if __name__ == "__main__":
    main()

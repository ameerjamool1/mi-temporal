"""
v01 – Which NEW variables can enter the patterns? Coverage and frequency only.

Candidates: DBP (Prof. Shahar, 08.12), the strongest signals of the Smart Alert project (GCS, urine output,
RASS, Braden, sedation, furosemide, amiodarone) and a few with a cardiac reason (heart rhythm, ventilation,
FiO2, PEEP, vasopressor dose changes, rate-control drugs).

NO values are compared between cases and controls. A variable is chosen by how often it is measured, by a
rule fixed BEFORE the data were seen (23.12.2026):
    TREND + STATE   measured in at least 2/3 of the hours of the window (and >= 3 hours), in >= 50% of the
                    cases AND >= 50% of the controls
    STATE only      at least one value in the window in >= 50% of both groups
    TREATMENT       given in the window to >= 10% of the cases or of the controls (the pattern limit)
    otherwise       not a pattern variable (it can still be a simple number in the model)
Whether a variable HELPS is a different question; it is tested in the model (07), inside cross-validation.

Window: [max(ICU admission, t0-9h), t0-3h). The report uses TRAIN only. The raw values of all cohort patients in
[t0-36h, t0] are stored (as in w02), so MIMIC has to be read only once.
HR is read too, as a check: it must come out as measured almost every hour.

Inputs : data_local/{cohort.csv, split.csv}; MIMIC-IV icu/{d_items, chartevents, outputevents, inputevents,
         procedureevents}
Outputs: data_local/v01_{chart,output,input,procedure}.parquet      – NEVER share
         reports/c_variables/v01_candidates.txt                     aggregate, OK to share
Press Run. The first run reads chartevents (about 20-60 minutes). A second run uses the stored files.
    --selftest  only the self-test      --refresh  read MIMIC again
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

for _p in Path(__file__).resolve().parents:
    if (_p / "scripts" / "a_abstraction" / "a_common.py").exists():
        sys.path.insert(0, str(_p / "scripts" / "a_abstraction"))
        break
else:
    sys.exit("Put this file inside the mi_temporal project: scripts/c_variables/v01_candidates.py")
import a_common as c  # noqa: E402
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file  # noqa: E402

STORE_H = 36
H = pd.Timedelta(hours=1)
DENSE_SHARE, DENSE_MIN_H = 2 / 3, 3
MIN_BOTH, MIN_TREAT = 0.50, 0.10

# name: (items, word that must appear in the MIMIC name of every item, where the idea comes from)
CHART = {
    "HR (check)": ([220045], "heart rate", "check"),
    "DBP": ([220051, 220180], "diastolic", "Prof. Shahar"),
    "HEART_RHYTHM": ([220048], "rhythm", "cardiac"),
    "GCS": ([220739, 223900, 223901], "gcs", "Smart Alert"),
    "RASS": ([228096], "richmond", "Smart Alert"),
    "BRADEN": ([224054, 224055, 224056, 224057, 224058, 224059], "braden", "Smart Alert"),
    "FIO2": ([223835], "inspired o2", "cardiac"),
    "PEEP": ([220339], "peep", "cardiac"),
}
OUTPUT = {
    "URINE": ([226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227489],
              "foley|void|condom|ileoconduit|suprapubic|nephrostomy|straight cath|ureteral|irrigant", "Smart Alert"),
}
IRRIGANT_IN = 227488            # stored for the later net volume (mimic-code: counts as negative); not a measurement
INPUT = {
    "VASOPRESSOR (check)": ([221906, 221289, 222315, 221749, 221662],
                            "norepinephrine|epinephrine|vasopressin|phenylephrine|dopamine", "check"),
    "INOTROPE": ([221653, 221986], "dobutamine|milrinone", "cardiac"),
    "SEDATION": ([222168, 221744, 225942, 221668, 225150, 229420],
                 "propofol|fentanyl|midazolam|dexmedetomidine", "Smart Alert"),
    "RATE_CONTROL": ([225974, 221429, 221468, 225153, 221347],
                     "metoprolol|esmolol|diltiazem|labetalol|amiodarone", "cardiac"),
    "FUROSEMIDE": ([221794, 228340], "furosemide", "Smart Alert"),
}
PROCEDURE = {
    "INVASIVE_VENT": ([225792], "invasive ventilation", "cardiac"),
    "NONINVASIVE_VENT": ([225794], "non-invasive ventilation", "cardiac"),
}
VASO = "VASOPRESSOR (check)"


def items_of(table):
    return {i for ids, _, _ in table.values() for i in ids}


# ---------------------------------------------------------------- reading MIMIC
def check_items(d_items):
    """Every item code must exist and carry the expected name."""
    label = d_items.set_index("itemid")["label"].astype(str)
    bad = [f"{i} ({label.get(i, 'missing')}) for {name}"
           for table in (CHART, OUTPUT, INPUT, PROCEDURE) for name, (ids, word, _) in table.items()
           for i in ids if not re.search(word, label.get(i, ""), re.I)]
    return label, bad


def read(path, cols, items, co, start, end, chunksize, name):
    """Rows of the cohort's ICU stays with a wanted item that touch [t0-36h, t0]."""
    keys, parts, total, began = set(co["stay_id"]), [], 0, time.time()
    for ch in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False,
                          dtype={"value": str} if name == "chartevents" else None):
        total += len(ch)
        parts.append(ch[ch["itemid"].isin(items) & ch["stay_id"].isin(keys)])
        print(f"  {name}: {total:,} rows read, {(time.time() - began) / 60:.0f} min", flush=True)
    x = pd.concat(parts, ignore_index=True)
    for k in {start, end}:
        x[k] = pd.to_datetime(x[k])
    x = x.merge(co[["stay_id", "subject_id", "t0"]], on="stay_id")
    return x[(x[start] <= x["t0"]) & (x[end] >= x["t0"] - STORE_H * H)].reset_index(drop=True)


def extract(cfg, loc, refresh):
    names = ("chart", "output", "input", "procedure")
    files = {n: loc / f"v01_{n}.parquet" for n in names}
    if not refresh and all(f.exists() for f in files.values()):
        print("Using the stored v01 files (use --refresh to read MIMIC again).", flush=True)
        return {n: pd.read_parquet(f) for n, f in files.items()}
    label, bad = check_items(pd.read_csv(mimic_file(cfg, "icu", "d_items"), usecols=["itemid", "label"]))
    if bad:
        sys.exit("Item codes that do not match their name in d_items:\n  " + "\n  ".join(bad))
    co = pd.read_csv(loc / "cohort.csv", usecols=["subject_id", "stay_id", "t0"], parse_dates=["t0"])
    cs = int(cfg["io"]["chunksize"])
    plan = [("output", "outputevents", ["stay_id", "charttime", "itemid", "value"], items_of(OUTPUT) | {IRRIGANT_IN}, "charttime", "charttime"),
            ("input", "inputevents", ["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "amount", "amountuom"], items_of(INPUT), "starttime", "endtime"),
            ("procedure", "procedureevents", ["stay_id", "starttime", "endtime", "itemid"], items_of(PROCEDURE), "starttime", "endtime"),
            ("chart", "chartevents", ["stay_id", "charttime", "itemid", "value", "valuenum"], items_of(CHART), "charttime", "charttime")]
    out = {}
    for n, table, cols, items, start, end in plan:        # the short tables first: an error shows up early
        out[n] = read(mimic_file(cfg, "icu", table), cols, items, co, start, end, cs, table)
        out[n].to_parquet(files[n], index=False)
    return out


# ---------------------------------------------------------------- coverage
def measured(x, table, pts):
    """One row per TRAIN patient and variable: hours of the window with a value."""
    x = x.drop(columns="t0").merge(pts, on="subject_id")
    x["t"] = (x["charttime"] - x["t0"]) / H
    x = x[(x["t"] >= x["win_start"] - c.EPS) & (x["t"] < c.WIN_END - c.EPS)]
    x = x[x["value"].notna() & (x["value"].astype(str).str.strip() != "")]
    x["hour"] = np.floor(x["t"] + c.EPS)
    name = {i: n for n, (ids, _, _) in table.items() for i in ids}
    x["variable"] = x["itemid"].map(name)
    n = x.dropna(subset=["variable"]).groupby(["subject_id", "variable"])["hour"].nunique().unstack(fill_value=0)
    n = n.reindex(index=pts["subject_id"], columns=list(table), fill_value=0)
    hours = np.ceil(-3 - np.floor(pts["win_start"].to_numpy() + c.EPS))          # clock hours in the window
    dense = (n.to_numpy() >= DENSE_SHARE * hours[:, None] - c.EPS) & (n.to_numpy() >= DENSE_MIN_H)
    return n, pd.DataFrame(dense, index=n.index, columns=n.columns)


def treated(x, table, pts):
    """Per TRAIN patient and treatment: given in the window; started or stopped inside it."""
    x = x.drop(columns="t0").merge(pts, on="subject_id")
    x["s"], x["e"] = (x["starttime"] - x["t0"]) / H, (x["endtime"] - x["t0"]) / H
    name = {i: n for n, (ids, _, _) in table.items() for i in ids}
    x["variable"] = x["itemid"].map(name)
    x = x.dropna(subset=["variable"]).sort_values(["subject_id", "variable", "s", "e"])
    key = [x["subject_id"], x["variable"]]                 # join rows of one course (gap <= 1 h, any drug of the group)
    prev = x.groupby(["subject_id", "variable"])["e"].cummax().groupby(key).shift()
    x["block"] = (prev.isna() | (x["s"] > prev + 1)).cumsum()
    b = x.groupby("block").agg(subject_id=("subject_id", "first"), variable=("variable", "first"), s=("s", "min"),
                               e=("e", "max"), win_start=("win_start", "first"))
    b = b[(b["s"] < c.WIN_END) & (b["e"] >= b["win_start"])]
    b["change"] = (b["s"] >= b["win_start"]) | (b["e"] < c.WIN_END)

    def wide(col):
        t = b.assign(given=True).groupby(["subject_id", "variable"])[col].any().unstack(fill_value=False)
        return t.reindex(index=pts["subject_id"], columns=list(table), fill_value=False).fillna(False).astype(bool)
    return wide("given"), wide("change")


def dose_changes(x, pts):
    """Vasopressor rate of the SAME drug went up / down inside the window (next row starts within 1 h)."""
    x = x[x["itemid"].isin(INPUT[VASO][0]) & x["rate"].notna()].drop(columns="t0").merge(pts, on="subject_id")
    x["s"], x["e"] = (x["starttime"] - x["t0"]) / H, (x["endtime"] - x["t0"]) / H
    x = x.sort_values(["subject_id", "itemid", "s"])
    g = x.groupby(["subject_id", "itemid"])
    same = (x["s"] - g["e"].shift() <= 1) & (x["rateuom"] == g["rateuom"].shift())
    inside = same & (x["s"] >= x["win_start"]) & (x["s"] < c.WIN_END)
    d = x["rate"] - g["rate"].shift()
    ids = pts["subject_id"]
    return {"VASOPRESSOR dose up": ids.isin(x.loc[inside & (d > 1e-6), "subject_id"]).to_numpy(),
            "VASOPRESSOR dose down": ids.isin(x.loc[inside & (d < -1e-6), "subject_id"]).to_numpy()}


# ---------------------------------------------------------------- report
def share(flag, case):
    return [(int(flag[g].sum()), int(g.sum())) for g in (case, ~case)]


def cell(k, n, mc):
    return f"<{mc}" if 0 < k < mc else f"{100 * k / n:.1f}%"


def report(data, pts, rep, mc):
    case = (pts["group"] == "case").to_numpy()
    rep.line(f"TRAIN: {case.sum():,} cases, {(~case).sum():,} controls. Window [max(ICU admission, t0-9h), t0-3h).")
    rep.line("Coverage and frequency only. No values were compared between the groups.")
    rep.line("Rule, fixed before the data were seen:")
    rep.line("  TREND + STATE  measured in >= 2/3 of the window hours (>= 3 h) in >= 50% of cases AND of controls")
    rep.line("  STATE only     >= 1 value in the window in >= 50% of both groups")
    rep.line("  TREATMENT      given in the window to >= 10% of cases OR of controls")
    rep.line("Passing the rule means 'can be used', not 'helps'. A gap between the groups in these numbers shows who is")
    rep.line("measured or treated more (severity), not a cause.")
    verdict = {}
    rep.h("Measurements (cases / controls)")
    rep.line(f"{'variable':<14}{'idea from':<14}{'>= 1 value':>18}{'almost hourly':>18}{'median hours':>15}   result")
    for x, table in ((data["chart"], CHART), (data["output"], OUTPUT)):
        n, dense = measured(x, table, pts)
        for v, (_, _, src) in table.items():
            any_, den = share(n[v].to_numpy() > 0, case), share(dense[v].to_numpy(), case)
            med = [n.loc[g & (n[v].to_numpy() > 0), v] for g in (case, ~case)]
            med = " / ".join(f"{m.median():.0f}" if len(m) >= mc else "-" for m in med)
            ok = lambda s: all(k / t >= MIN_BOTH for k, t in s)  # noqa: E731
            verdict[v] = "TREND + STATE" if ok(den) else "STATE only" if ok(any_) else "not a pattern variable"
            rep.line(f"{v:<14}{src:<14}{' / '.join(cell(*s, mc) for s in any_):>18}{' / '.join(cell(*s, mc) for s in den):>18}{med:>15}   {verdict[v]}")
    rep.line("almost hourly = a value in >= 2/3 of the hours of the patient's window.")
    rep.h("Treatments (cases / controls)")
    rep.line(f"{'variable':<24}{'idea from':<14}{'in the window':>18}{'started or stopped':>21}   result")
    for x, table in ((data["input"], INPUT), (data["procedure"], PROCEDURE)):
        given, change = treated(x, table, pts)
        for v, (_, _, src) in table.items():
            s, ch = share(given[v].to_numpy(), case), share(change[v].to_numpy(), case)
            verdict[v] = "TREATMENT" if any(k / t >= MIN_TREAT for k, t in s) else "not a pattern variable"
            rep.line(f"{v:<24}{src:<14}{' / '.join(cell(*q, mc) for q in s):>18}{' / '.join(cell(*q, mc) for q in ch):>21}   {verdict[v]}")
    for v, flag in dose_changes(data["input"], pts).items():
        s = share(flag, case)
        verdict[v] = "TREATMENT" if any(k / t >= MIN_TREAT for k, t in s) else "not a pattern variable"
        rep.line(f"{v:<24}{'cardiac':<14}{' / '.join(cell(*q, mc) for q in s):>18}{'':>21}   {verdict[v]}")
    rep.line("started or stopped = the course begins or ends inside the window; without it the treatment is one bar over")
    rep.line("the whole window and carries no order.")
    rep.h("Heart rhythm: texts in the window (TRAIN, both groups together)")
    r = data["chart"]
    r = r[r["itemid"].isin(CHART["HEART_RHYTHM"][0])].drop(columns="t0").merge(pts, on="subject_id")
    t = (r["charttime"] - r["t0"]) / H
    r = r[(t >= r["win_start"]) & (t < c.WIN_END) & r["value"].notna()]
    rep.line("Patients who have each text at least once:")
    rep.counts(r.groupby("value")["subject_id"].nunique(), total=len(pts), top=20)
    rep.h("Result")
    for what in ("TREND + STATE", "STATE only", "TREATMENT", "not a pattern variable"):
        rep.line(f"{what:<24} " + (", ".join(v for v, q in verdict.items() if q == what and "check" not in v) or "-"))
    rep.line("")
    rep.line("Without reading MIMIC: Shock Index (HR / SBP) can be added from the values already extracted.")
    rep.line("Linked to variables in use: DBP with MAP and SBP; Shock Index with HR and SBP; PEEP, FiO2 and sedation with ventilation.")
    return verdict


# ---------------------------------------------------------------- self-test
def fake(n_case=30, n_ctrl=40):
    """Synthetic patients with known coverage. Returns the four tables and pts."""
    t0 = pd.Timestamp("2150-05-01 12:00")
    pts = pd.DataFrame({"subject_id": range(1, n_case + n_ctrl + 1), "group": ["case"] * n_case + ["control"] * n_ctrl,
                        "t0": t0, "win_start": -9.0})
    pts.loc[0, "win_start"] = -7.0
    ch, ou, inp, pr = [], [], [], []
    for i, s in enumerate(pts["subject_id"]):
        for h in range(-12, 0):
            t = t0 + (h + .2) * H
            ch.append((s, t, 220045, "80", 80.))
            ch.append((s, t, 220180 if i % 2 else 220051, "60", 60.))
            if i % 4 != 3:                                       # 3 of 4 patients: urine every hour
                ou.append((s, t, 226559, 30.))
        for h in (-8, -4):                                       # every 4 h, all three parts
            ch += [(s, t0 + (h + .5) * H, k, "4", 4.) for k in CHART["GCS"][0]]
        if i < 5:
            ch.append((s, t0 - 5 * H, 220048, "AF (Atrial Fibrillation)", np.nan))
        ch.append((s, t0 - 1 * H, 223835, "50", 50.))            # after the window: must not count
        ou.append((s, t0 - 5 * H, IRRIGANT_IN, 100.))            # irrigant in is not a measurement
        if i < 15:                                               # runs over the whole window; dose goes up, then down
            inp += [(s, t0 + a * H, t0 + b * H, 221906, r, "mcg/kg/min") for a, b, r in ((-12, -7, .1), (-7, -5, .2), (-5, -1, .05))]
        if 15 <= i < 20:                                         # ended before the window; another drug, no rate change
            inp += [(s, t0 - 14 * H, t0 - 10 * H, 221749, .5, "mcg/kg/min"), (s, t0 - 6 * H, t0 - 5 * H, 222168, 20., "mcg/kg/min")]
        if i >= 60:
            pr.append((s, t0 - 20 * H, t0 - 4 * H, 225792))
    d = {"chart": pd.DataFrame(ch, columns=["subject_id", "charttime", "itemid", "value", "valuenum"]),
         "output": pd.DataFrame(ou, columns=["subject_id", "charttime", "itemid", "value"]),
         "input": pd.DataFrame(inp, columns=["subject_id", "starttime", "endtime", "itemid", "rate", "rateuom"]),
         "procedure": pd.DataFrame(pr, columns=["subject_id", "starttime", "endtime", "itemid"])}
    return {k: v.assign(t0=t0) for k, v in d.items()}, pts


def selftest():
    data, pts = fake()
    n, dense = measured(data["chart"], CHART, pts)
    assert n["HR (check)"].tolist() == [4] + [6] * 69 and dense["HR (check)"].all()     # window of 4 h and of 6 h
    assert dense["DBP"].all() and (n["GCS"].iloc[1:] == 2).all() and not dense["GCS"].any()
    assert (n["FIO2"] == 0).all() and (n["HEART_RHYTHM"] > 0).sum() == 5
    u, ud = measured(data["output"], OUTPUT, pts)
    assert (u["URINE"] > 0).tolist() == [i % 4 != 3 for i in range(70)] and ud["URINE"].sum() == (u["URINE"] > 0).sum()
    given, change = treated(data["input"], INPUT, pts)
    assert given[VASO].sum() == 15 and not change[VASO].any()                            # -12 to -1: one long bar
    assert given["SEDATION"].sum() == 5 and change["SEDATION"].sum() == 5
    dc = dose_changes(data["input"], pts)
    # patient 1 has a window from -7: the change AT -7 is inside
    assert dc["VASOPRESSOR dose up"].sum() == 15 and dc["VASOPRESSOR dose down"].sum() == 15
    pg, pc = treated(data["procedure"], PROCEDURE, pts)
    assert pg["INVASIVE_VENT"].sum() == 10 and pc["INVASIVE_VENT"].all() == False and pc["INVASIVE_VENT"].sum() == 10  # noqa: E712

    class Quiet(c.Report):
        def line(self, text=""):
            self.lines.append(text)

        def h(self, title):
            self.lines += ["", title]
    rep = Quiet(Path("unused"), "t", 10)
    v = report(data, pts, rep, 10)
    assert v["DBP"] == v["URINE"] == "TREND + STATE" and v["GCS"] == "STATE only" and v["FIO2"] == "not a pattern variable"
    assert v["INVASIVE_VENT"] == "TREATMENT" and v["NONINVASIVE_VENT"] == "not a pattern variable"
    assert any("<10" in q and "HEART_RHYTHM" in q for q in rep.lines) and not any("Atrial" in q for q in rep.lines)   # 5 patients: hidden
    good = pd.DataFrame([(i, w.split("|")[0]) for t in (CHART, OUTPUT, INPUT, PROCEDURE) for ids, w, _ in t.values() for i in ids],
                        columns=["itemid", "label"])
    assert check_items(good)[1] == [] and len(check_items(good.assign(label="x"))[1]) == len(good)
    print("v01 self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    selftest()
    if a.selftest:
        return
    cfg = load_config()
    paths, mc = c.load_paths()
    out = paths["reports"] / "c_variables"
    out.mkdir(parents=True, exist_ok=True)
    pts = c.load_train(paths)
    data = extract(cfg, paths["data_local"], a.refresh)
    rep = c.Report(out / "v01_candidates.txt", "v01 – Candidate variables for the patterns: coverage and frequency (TRAIN)", mc)
    report(data, pts, rep, mc)
    rep.save()
    print("\nDone. Share ONLY reports/c_variables/v01_candidates.txt.")


if __name__ == "__main__":
    main()

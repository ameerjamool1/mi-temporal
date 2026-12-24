"""
01b – THE COHORT: the first cohort (01_build_cohort.py) + controls whose troponin is HIGH but STABLE.

Why: 536 of the 708 cases start from a high troponin, but in the first cohort every control starts from a normal one. A pattern
of the cases could then mean "the troponin was already high" and not "it rises".

  type 1         normal -> rises         case        from the first cohort
  type 2         high -> rises further   case        from the first cohort
  control        normal -> stays normal  control     from the first cohort
  control high   high -> stays stable    control     NEW; definition and exclusions in 1_cohort/k01_count_stable.py
A new column, start = normal / high, says where the patient began (the first of the two tests).

RULES FOR ALL LATER STEPS
  1  The patients of the first cohort stay in the TRAIN / TEST part they had: TRAIN has been looked at, and a new draw would bring
     such patients into TEST. Only the new controls are drawn (60 / 40, fixed seed).
  2  A patient who is already in the first cohort is not added a second time.
  3  Cases are compared with controls of the SAME start; the two answers are then combined. The same for the peers of PeerNorm.
  4  A prediction model may know the start (normal / high), never the exact first troponin or the column type.
The split is LOCKED: a second run finds the same patients and changes nothing.

Inputs : data_local/first_cohort/{cohort.csv, split.csv}, data_local/01_troponin_raw; MIMIC-IV hosp / icu, ED, Note
Outputs: data_local/{cohort.csv, split.csv}   – NEVER share
         reports/1_cohort/01b_cohort.txt      aggregate, OK to share
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "1_cohort")]
import k01_count_stable as k  # noqa: E402
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file  # noqa: E402
from src.report import Report  # noqa: E402

SEED, TRAIN = 2026, 0.60
NEW = "control high"
START = {"type 1": "normal", "control": "normal", "type 2": "high", NEW: "high"}
DATES = ["intime", "baseline_time", "t0", "admittime", "adm_start"]


def draw(ids):
    """60 / 40. The order of the input does not matter."""
    ids = np.sort(np.asarray(ids))
    np.random.default_rng(SEED).shuffle(ids)
    n = int(round(TRAIN * len(ids)))
    return pd.DataFrame({"subject_id": ids, "split": ["train"] * n + ["test"] * (len(ids) - n)})


def join(old, old_split, new):
    """-> the whole cohort and its split"""
    new = new[~new["subject_id"].isin(set(old["subject_id"]))].assign(group="control", type=NEW)
    co = pd.concat([old, new[old.columns]], ignore_index=True)
    co["start"] = co["type"].map(START)
    sp = pd.concat([old_split, draw(new["subject_id"])], ignore_index=True).sort_values("subject_id").reset_index(drop=True)
    return co, sp


def check(co, sp, old, old_split):
    assert co["subject_id"].is_unique and co["stay_id"].is_unique and co["start"].notna().all()
    assert set(co["subject_id"]) == set(sp["subject_id"]) and sp["subject_id"].is_unique
    a = old_split.set_index("subject_id")["split"]
    assert (sp.set_index("subject_id")["split"].reindex(a.index) == a).all(), "a patient of the first cohort changed sides"
    assert co.iloc[:len(old)][list(old.columns)].equals(old), "the patients of the first cohort changed"
    high = co["baseline_tnt"] > k.co1.URL + k.EPS
    assert (high == (co["start"] == "high")).all(), "start does not agree with the first test"
    n = co[co["type"] == NEW]
    assert k.is_stable(n["baseline_tnt"], n["t0_tnt"], "main").all() and (n["t0"] - n["intime"] >= pd.Timedelta(hours=6)).all()
    assert ((n["t0"] - n["baseline_time"]) <= pd.Timedelta(hours=24)).all()


def find_new(cfg, rep):
    """The stable controls after all exclusions, with the columns of cohort.csv."""
    trop = k.co1.rule1_troponin(cfg, k.Silent())
    t = k.co1.rule2_icu(cfg, k.Silent(), trop)
    _, case_pts = k.co1.rule3_cases(k.Silent(), t)
    adm = pd.read_csv(mimic_file(cfg, "hosp", "admissions"), usecols=["hadm_id", "admittime", "dischtime", "edregtime", "hospital_expire_flag"],
                      parse_dates=["admittime", "dischtime", "edregtime"])
    adm["adm_start"] = adm[["admittime", "edregtime"]].min(axis=1)
    c = k.first_stay(k.candidates(t, trop, adm.drop(columns="edregtime"), case_pts), "main").reset_index(drop=True)
    flags, notes, ed = k.co1.exclusion_flags(cfg, c.assign(type="type 2"), trop)
    if not (notes and ed):
        sys.exit("Discharge notes or ED triage not found (config.yaml: note, ed). Without them the exclusions are not complete.")
    out = np.column_stack([v.to_numpy(bool) for v in flags.values()]).any(axis=1)
    rep.line(f"High and stable, before the exclusions: {rep.n(len(c))}; excluded by a-h or less than 6 h in the ICU: {rep.n(out.sum())}; left: {rep.n((~out).sum())}")
    pts = pd.read_csv(mimic_file(cfg, "hosp", "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    c = c[~out].merge(pts, on="subject_id", how="left")
    c["age"] = c["anchor_age"] + c["admittime"].dt.year - c["anchor_year"]
    return c


def selftest():
    k.selftest()
    T = pd.Timestamp("2150-01-01")
    mk = lambda ids, kind, b, z: pd.DataFrame({"subject_id": ids, "stay_id": [i + 1000 for i in ids], "intime": T, "baseline_time": T + pd.Timedelta(hours=1), "t0": T + pd.Timedelta(hours=9),  # noqa: E731
                                               "baseline_tnt": b, "t0_tnt": z, "group": "control" if kind == "control" else "case", "type": kind})
    old = pd.concat([mk([1, 2], "type 1", .01, .05), mk([3, 4], "type 2", .05, .2), mk([5, 6, 7], "control", .01, .01)], ignore_index=True)
    split = pd.DataFrame({"subject_id": range(1, 8), "split": ["train", "test", "train", "test", "train", "train", "test"]})
    new = mk([7, *range(20, 30)], "x", .05, .05)                         # 7 is already a normal control
    co, sp = join(old, split, new)
    check(co, sp, old, split)
    assert len(co) == 17 and (co["type"] == NEW).sum() == 10 and sp[sp["subject_id"] >= 20]["split"].value_counts().to_dict() == {"train": 6, "test": 4}
    assert join(old, split, new.sample(frac=1, random_state=1))[1].equals(sp), "the draw depends on the order"
    try:
        check(co, sp.assign(split=sp["split"].map({"train": "test", "test": "train"})), old, split)
    except AssertionError:
        pass
    else:
        raise AssertionError("a changed split was not noticed")
    print("01b self-test passed (synthetic data).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    only = ap.parse_args().selftest
    selftest()
    if only:
        return
    cfg = load_config()
    loc = cfg["paths"]["data_local"]
    if not (loc / "first_cohort" / "cohort.csv").exists():
        sys.exit("data_local/first_cohort/cohort.csv not found. Run 01_build_cohort.py and e00_split.py first.")
    old, old_split = pd.read_csv(loc / "first_cohort" / "cohort.csv", parse_dates=DATES), pd.read_csv(loc / "first_cohort" / "split.csv")
    rep = Report(cfg["paths"]["reports"] / "1_cohort" / "01b_cohort.txt", "01b – The cohort: first cohort + controls with a high but stable troponin", cfg["report"]["min_cell"])
    print("Building the cohort (a few minutes: it reads the discharge notes) ...", flush=True)
    rep.h("The new controls")
    new = find_new(cfg, rep)
    co, sp = join(old, old_split, new)
    rep.line(f"Already in the first cohort (not added again): {rep.n(new['subject_id'].isin(set(old['subject_id'])).sum())}; added: {rep.n((co['type'] == NEW).sum())}")
    check(co, sp, old, old_split)
    f = loc / "split.csv"
    if f.exists():
        before = pd.read_csv(f)
        if not before.equals(sp):
            sys.exit("split.csv exists and is different. It is LOCKED and was not changed. Send this message.")
        rep.line("split.csv already existed and is the same.")
    co.to_csv(loc / "cohort.csv", index=False)
    sp.to_csv(f, index=False)
    x = co.merge(sp, on="subject_id")
    rep.h("Patients")
    rep.line(f"{'':<46}{'TRAIN':>8}{'TEST':>8}{'all':>8}")
    text = {"type 1": "case, normal -> rises", "control": "control, normal -> stays normal", "type 2": "case, high -> rises further", NEW: "control, high -> stays stable (NEW)"}
    for kind, name in text.items():
        q = x[x["type"] == kind]
        rep.line(f"{name:<46}{rep.n((q['split'] == 'train').sum()):>8}{rep.n((q['split'] == 'test').sum()):>8}{rep.n(len(q)):>8}")
    rep.line(f"{'together':<46}{rep.n((x['split'] == 'train').sum()):>8}{rep.n((x['split'] == 'test').sum()):>8}{rep.n(len(x)):>8}")
    rep.h("Are the two comparisons fair now?")
    med = lambda s, d=0: f"{s.median():.{d}f}"  # noqa: E731
    rep.line(f"{'':<46}{'age':>6}{'male':>7}{'died':>7}{'first troponin':>16}{'hours ICU -> t0':>17}")
    for kind, name in text.items():
        q = co[co["type"] == kind]
        rep.line(f"{name:<46}{med(q['age']):>6}{100 * (q['gender'] == 'M').mean():>6.0f}%{100 * q['hospital_expire_flag'].mean():>6.0f}%{med(q['baseline_tnt'], 2):>16}{med((q['t0'] - q['intime']).dt.total_seconds() / 3600, 1):>17}")
    rep.line("Medians. 0.01 = normal.")
    rep.h("The new controls: do TRAIN and TEST look alike?")
    for s in ("train", "test"):
        q = x[(x["type"] == NEW) & (x["split"] == s)]
        rep.line(f"{s:<6} {rep.n(len(q)):>6} | age {med(q['age'])} | male {100 * (q['gender'] == 'M').mean():.0f}% | first troponin {med(q['baseline_tnt'], 2)}")
    rep.line("")
    rep.line("Checks passed: every patient once; nobody of the first cohort changed or moved between TRAIN and TEST; start agrees with the")
    rep.line("first test; every new control is stable, at most 24 h between the tests, at least 6 h in the ICU.")
    rep.line("No vital sign and no pattern was looked at.")
    rep.save()


if __name__ == "__main__":
    main()

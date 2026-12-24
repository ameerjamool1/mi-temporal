"""
a_common – Shared definitions of the abstraction step. Not run by itself.

Decisions approved by the user on 23.12.2026, after experiments x1-x5:
  Window   [t0-15h, t0-3h), shorter if the ICU stay started later. Time axis = hours relative to t0
           (window = [-15, -3)). The 6 h window gave no confirmed story (x3).
  Grid     hourly: one value per patient, variable and hour (median of the hour's values).
  Lists    PATTERN_VARS enter the patterns; MODEL_ONLY are only simple numbers for the model.
           No treatments and no AF in the patterns. MAP, SBP and DBP become ONE concept, BP, in a03.
  Trends   a variable gets a trend if at least half of both groups have 2+ measurements close enough to each
           other (GAP_H) and a trend reaches 10% of the patients (measured in v02).
  Range    thirds: below / as expected / above, a third each (percentiles 33.3 and 66.7), arms P and F.
           (In x4 the rule pointed to 30-70 for arm P; thirds are used in both arms so that they are compared fairly.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.report import Report  # noqa: E402,F401

WIN_START, WIN_END = -15.0, -3.0
# ---- variables -------------------------------------------------------------------------------------------
PATTERN_VARS = ["HR", "MAP", "SBP", "DBP", "RR", "SpO2", "URINE", "Temp"]
BP_VARS = ("MAP", "SBP", "DBP")                      # joined into BP in a03
CONCEPTS = ["BP", "HR", "RR", "SPO2", "URINE", "TEMP"]   # what the patterns are made of
MODEL_ONLY = ["SHOCK_INDEX", "Hb", "Lactate", "AF"]
VARIABLES = PATTERN_VARS + MODEL_ONLY
SLOW = ["URINE", "Temp", "Hb", "Lactate"]            # one valid measurement is enough for a state
VALIDITY_H = {"HR": 2.0, "MAP": 2.0, "SBP": 2.0, "DBP": 2.0, "SHOCK_INDEX": 2.0, "RR": 2.0, "SpO2": 2.0, "AF": 2.0,
              "URINE": 4.0, "Temp": 5.0, "Hb": 24.0, "Lactate": 12.0}
MAX_GAP_H = 2                                        # states: consecutive hourly points at most 2 h apart
NO_ABOVE = {"SpO2"}                                  # above the range is not a finding -> WITHIN
YES_NO = {"AF"}                                      # 0 / 1, no range is needed
# ---- trends ----------------------------------------------------------------------------------------------
# Smallest change that counts (the change must be larger): about the 90th percentile of the ordinary change
# between neighbours in TRAIN controls. First four measured in a02, the others in v02 (23.12.2026).
SIG_CHANGE = {"HR": 15, "MAP": 20, "SBP": 25, "RR": 7, "SpO2": 4, "DBP": 20, "URINE": 130}
GAP_H = {**{v: 2 for v in SIG_CHANGE}, "URINE": 4}   # longest gap between two neighbours of a trend
# Values of Sheetrit et al., KDD 2019, Table 1 - for a sensitivity run. Too low for our hourly data:
# 17% (HR) to 56% (MAP) of the ordinary hourly changes in controls exceed them.
SIG_CHANGE_LAB = {"HR": 10, "MAP": 5, "SBP": 10, "DBP": 10, "RR": 3}
T_STABLE_H = 2
# ---- ranges ----------------------------------------------------------------------------------------------
WIDTHS = {"33-67": (100 / 3, 200 / 3)}
MAIN_WIDTH = "33-67"
ARMS = {"P": "PeerNorm", "F": "fixed population"}
EPS = 1e-9


def load_paths():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = {}
    for key in ("data_local", "reports"):
        p = Path(cfg["paths"][key]).expanduser()
        out[key] = p if p.is_absolute() else ROOT / p
    out["rep"] = out["reports"] / "4_abstraction"
    out["rep"].mkdir(parents=True, exist_ok=True)
    return out, int(cfg.get("report", {}).get("min_cell", 10))


def load_train(paths):
    """TRAIN patients only: subject_id, group, t0, win_start (hours relative to t0), begins (normal / high)."""
    co = pd.read_csv(paths["data_local"] / "cohort.csv", parse_dates=["intime", "t0"],
                     usecols=["subject_id", "group", "intime", "t0", "start"])
    assert set(co["start"]) == {"normal", "high"}, "the column start is missing: run 01b_add_high_controls.py"
    sp = pd.read_csv(paths["data_local"] / "split.csv")
    train = sp.loc[sp["split"].astype(str).str.lower() == "train", "subject_id"]
    co = co[co["subject_id"].isin(set(train))].reset_index(drop=True)
    assert co["subject_id"].is_unique and set(co["group"]) == {"case", "control"}
    icu = (co["intime"] - co["t0"]).dt.total_seconds() / 3600
    co["win_start"] = np.maximum(WIN_START, icu)
    assert (co["win_start"] < WIN_END).all(), "a patient has no window"
    return co.rename(columns={"start": "begins"})[["subject_id", "group", "t0", "win_start", "begins"]]    # treatments have their own "start"


def load_measurements(paths, pts):
    """Clean values of q01 (old variables) and q02 (new variables). SHOCK_INDEX is added in window_values."""
    parts = []
    for name in ("clean_window", "clean_window_new"):
        f = paths["data_local"] / f"{name}.parquet"
        assert f.exists(), f"{f.name} not found: run {'q01_clean.py' if name == 'clean_window' else 'q02_clean_new.py'} first"
        parts.append(pd.read_parquet(f, columns=["subject_id", "variable", "value", "arterial", "hours_before_t0"]))
    m = pd.concat(parts, ignore_index=True)
    m = m[m["subject_id"].isin(set(pts["subject_id"]))].copy()      # TEST rows are dropped here
    missing = set(VARIABLES) - set(m["variable"]) - {"SHOCK_INDEX"}
    assert not missing, f"variables not in the clean files: {missing}"
    m = m[m["variable"].isin(VARIABLES)]
    m["t"] = -m["hours_before_t0"]
    return m.drop(columns="hours_before_t0")


def shock_index(inside):
    """HR / SBP of the same clock hour (medians). inside: values of the window."""
    x = inside[inside["variable"].isin(["HR", "SBP"])]
    x = x.assign(hour=np.floor(x["t"] + EPS).clip(lower=WIN_START))
    w = x.groupby(["subject_id", "win_start", "hour", "variable"])["value"].median().unstack().reindex(columns=["HR", "SBP"]).dropna().reset_index()
    return pd.DataFrame({"subject_id": w["subject_id"], "variable": "SHOCK_INDEX", "value": w["HR"] / w["SBP"], "arterial": False,
                         "t": np.maximum(w["hour"], w["win_start"]), "win_start": w["win_start"], "carried": False})


def window_values(m, pts):
    """Raw values in force during the window: values inside it, and for the SLOW variables also the
    last earlier value if still valid when the window opens. carried = True for those earlier values."""
    m = m.merge(pts[["subject_id", "win_start"]], on="subject_id")
    # tolerance: win_start and t are computed from the same times by two routes
    inside = m[(m["t"] >= m["win_start"] - EPS) & (m["t"] < WIN_END - EPS)].assign(carried=False)
    b = m[m["variable"].isin(SLOW) & (m["t"] < m["win_start"] - EPS)]
    b = b[b["win_start"] - b["t"] <= b["variable"].map(VALIDITY_H)]
    b = b.sort_values("t").groupby(["subject_id", "variable"]).tail(1).assign(carried=True)
    parts = [inside, b] + ([shock_index(inside)] if {"HR", "SBP"} <= set(inside["variable"]) else [])
    return pd.concat(parts, ignore_index=True)


def hourly_points(wv):
    """One point per patient, variable and hour. hour = -15 ... -4; carried values keep their own
    time. t = when the point starts to count inside the window; valid_to = when it expires."""
    keys = ["subject_id", "variable", "win_start"]
    x = wv[~wv["carried"]].copy()
    x["hour"] = np.floor(x["t"] + EPS).clip(lower=WIN_START)
    g = x.groupby(keys + ["hour"], as_index=False)["value"].median()
    c = wv[wv["carried"]].rename(columns={"t": "hour"})[keys + ["hour", "value"]]
    p = pd.concat([c, g], ignore_index=True)
    yes_no = p["variable"].isin(YES_NO)
    p.loc[yes_no, "value"] = (p.loc[yes_no, "value"] >= 0.5).astype(float)
    p["t"] = np.maximum(p["hour"], p["win_start"])
    p["valid_to"] = np.minimum(p["hour"] + p["variable"].map(VALIDITY_H), WIN_END)
    p = p[p["valid_to"] > p["t"]]
    return p.sort_values(["subject_id", "variable", "hour"]).reset_index(drop=True)

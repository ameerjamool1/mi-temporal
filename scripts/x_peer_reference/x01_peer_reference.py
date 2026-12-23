"""
x01 - CONTROLLED EXPERIMENT: peer-referenced temporal abstraction (feasibility + first signal).

Question
    Can each patient-hour be judged against SIMILAR ICU patients who did NOT develop myocardial
    injury (TRAIN controls = "peers"), and do the resulting states carry more information about
    injury, beyond the patient's context, than fixed guideline thresholds or one global range?
    Which matching variables actually matter?

Design (pre-registered - written before any real result was seen)
    Population   TRAIN split only (60%). The TEST split is never read.
    Window       primary window [t0-6h, t0), hourly grid, validity as in chat 03b
                 (vitals 2h, Temp 5h, Hb 24h).
    Variables    HR, MAP, SBP, DBP (if extracted), SpO2, RR, Temp, Hb. Lactate is left out on purpose
                 (who gets tested depends on severity).
    Direction    fixed in advance from the rulebook: MAP/SBP/DBP/SpO2/Hb = low; HR/RR/Temp = high.
    Peers        for a patient-hour at ICU hour h: TRAIN controls with values at ICU hours h-3..h+3,
                 never the patient itself (leave-one-out for controls).
                 The percentile of the value is computed against the peers' hourly values, every peer
                 weighted equally (so a peer with many measurements does not dominate).
    Methods      (each P-level uses the K = 50 nearest peers; only the distance changes)
        FIX  fixed guideline threshold (rulebook v2; Hb also WHO 2024 by sex)
        G    one global range: percentile among all control hours of the primary window
        P1   ICU clock: peers at the same ICU hour (+/-3h), chosen at random among them
        P2   P1 + nearest by sex and age        (distance: 3 x sex mismatch + |age diff| / 10y)
        P3   P2 + ICU type                      (+2 for a different ICU type)
        P4   P3 + chronic condition chosen PER VARIABLE from the literature (+3 per mismatch):
                MAP, SBP, DBP -> chronic hypertension (SEPSISPAM, 65 trial)
                SpO2, RR      -> COPD (BTS 2017)
                Hb            -> chronic kidney disease
                HR, Temp      -> none
    States       below expected = percentile < 10%; above expected = > 90% (G and P-levels).
                 A patient "has the state" if it lasts >= 2 consecutive hours (D2 on the hourly grid).

Why the main metric is ADJUSTED
    Cases differ from controls in context (older, more sepsis). A state can look strong only because
    it marks "older patient". So states are compared by their association with injury AFTER
    stratifying by context: Mantel-Haenszel odds ratio over strata of sex x age group (<65, 65-79,
    80+) x ICU type. A lower crude AUC after matching is NOT a failure - it can mean that a
    confounded difference was removed.

Metrics
    M1 feasibility + match quality: peers available per patient-hour; share of the chosen peers that
         match exactly (sex, ICU type, chronic condition); mean age difference.
    M2 context effects (controls only): how much each context variable shifts each vital
         (eta-squared, median shift).
    M3 calibration: % of control hours flagged (expected ~10% for G and P-levels).
    M4 signal (PRIMARY): adjusted MH odds ratio of each state, with paired bootstrap 95% CI of the
         ratio "P4 / P1" (full knowledge-based matching vs ICU clock only) - fixed in advance, so no
         "pick the best level" optimism. Step-by-step ratios (P2/P1, P3/P2, P4/P3, P1/G, G/FIX) are
         reported as information: they show WHICH matching variable adds.
    M5 signal without thresholds (secondary): crude and context-adjusted AUC of a patient score
         (mean percentile; 1 - percentile for low variables); adjusted = AUC within strata, pooled.

Decision rules (pre-registered)
    FEASIBLE     >= 90% of patient-hours have >= 50 peers in the ICU-clock band, every variable.
    CALIBRATED   P1-P4: 7-13% of control hours flagged, every variable.
    MATCHING     adjusted OR(P4) / adjusted OR(P1) > 1 with CI lower bound > 1 in >= 2 variables,
                 and no variable significantly below 1.
    -> GO-STRONG  FEASIBLE and CALIBRATED and MATCHING
    -> GO-WEAK    FEASIBLE and CALIBRATED, matching not better but not worse (calibrated,
                  context-free states with no loss of signal)
    -> RETHINK    otherwise
    The verdict decides what to build next. It is not a test of the final method.

Inputs (found automatically in data_local/; override with --cohort / --window / --split)
    cohort table with t0 + case/control label, split.csv, clean_window (from q01),
    MIMIC hosp/patients, hosp/diagnoses_icd, icu/icustays.
Outputs (aggregate only - safe to share)
    reports/x_peer_reference/x01_peer_reference.txt + x01_*.csv tables
    figures/x_peer_reference/x01_adjusted_or.png
    If inputs are not recognised: the report lists column NAMES only (no values) and stops.

Run from the project folder:
    python scripts/x_peer_reference/x01_peer_reference.py
    python scripts/x_peer_reference/x01_peer_reference.py --probe      (column names only)
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.io_mimic import mimic_file, read_filtered  # noqa: E402
from src.report import Report  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
PART = "x_peer_reference"
SEED = 2026

# ---------------------------------------------------------------- pre-registered parameters
WIN_START, WIN_END = -6, 0          # primary window, hours relative to t0: [-6, 0)
EXTRACT_FROM = -36                  # extraction window of w02
ICU_BAND = 3                        # +/- hours on the ICU clock
K_PEERS = 50
MIN_PEERS = 30                      # below this, no reference for that hour
LOW_Q, HIGH_Q = 0.10, 0.90
D2_HOURS = 2
N_BOOT = 1000
W_SEX, W_AGE10, W_ICU, W_CHRONIC = 3.0, 1.0, 2.0, 3.0   # categories close to exact, age soft

VARS = ["HR", "MAP", "SBP", "DBP", "SpO2", "RR", "Temp", "Hb"]
DIRECTION = {"HR": "high", "MAP": "low", "SBP": "low", "DBP": "low", "SpO2": "low",
             "RR": "high", "Temp": "high", "Hb": "low"}
VALIDITY_H = {"HR": 2, "MAP": 2, "SBP": 2, "DBP": 2, "SpO2": 2, "RR": 2, "Temp": 5, "Hb": 24}
CHRONIC_FOR = {"MAP": ["htn"], "SBP": ["htn"], "DBP": ["htn"], "SpO2": ["copd"], "RR": ["copd"],
               "Hb": ["ckd"], "HR": [], "Temp": []}
# fixed guideline thresholds (rulebook v2; DBP < 50 is provisional, to be sourced in rulebook v3)
FIXED = {"HR": (">", 100), "MAP": ("<", 65), "SBP": ("<=", 100), "DBP": ("<", 50),
         "SpO2": ("<", 90), "RR": (">=", 22), "Temp": (">", 38.5), "Hb": ("<", 8)}
WHO_HB = {"M": 13.0, "F": 12.0}     # WHO 2024 anaemia cut-offs, g/dL

CHRONIC_ICD = {   # ICD codes in MIMIC have no dots
    "htn": {9: ["401", "402", "403", "404", "405"], 10: ["I10", "I11", "I12", "I13", "I15", "I16"]},
    "copd": {9: ["491", "492", "496"], 10: ["J43", "J44"]},
    "ckd": {9: ["585"], 10: ["N18"]},
}
VAR_ALIASES = {
    "HR": ["HR", "HEARTRATE"],
    "MAP": ["MAP", "MBP", "MEANBP", "MEANARTERIALPRESSURE", "ABPM", "NBPM"],
    "SBP": ["SBP", "SYSBP", "SYSTOLIC", "SYSTOLICBP", "ABPS", "NBPS"],
    "DBP": ["DBP", "DIABP", "DIASTOLIC", "DIASTOLICBP", "ABPD", "NBPD"],
    "SpO2": ["SPO2", "O2SAT", "SAO2"],
    "RR": ["RR", "RESPRATE", "RESPIRATORYRATE"],
    "Temp": ["TEMP", "TEMPC", "TEMPERATURE", "TEMPERATUREC"],
    "Hb": ["HB", "HGB", "HEMOGLOBIN", "HAEMOGLOBIN"],
}
PLEV = ["P1", "P2", "P3", "P4"]
TEXT = {"FIX": "fixed guideline threshold", "FIX-WHO": "WHO 2024 by sex (Hb)", "G": "one global range",
        "P0": "raw value", "P1": "ICU clock +/-3h", "P2": "+ sex + age", "P3": "+ ICU type",
        "P4": "+ chronic (per variable)"}


class InputError(Exception):
    pass


# =============================================================== input discovery
def _norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def _columns(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return list(pq.read_schema(path).names)
    if path.suffix == ".csv":
        return list(pd.read_csv(path, nrows=0).columns)
    if path.suffix == ".pkl":
        return list(pd.read_pickle(path).columns)
    return []


def _read(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".pkl":
        return pd.read_pickle(path)
    return pd.read_csv(path, low_memory=False)


def _local_tables(dl):
    out = []
    for p in sorted(dl.rglob("*")):
        if p.is_file() and p.suffix in (".parquet", ".csv", ".pkl") and p.stat().st_size < 500e6:
            try:
                out.append((p, _columns(p)))
            except Exception:  # noqa: BLE001
                pass
    return out


def probe(cfg, rep):
    rep.h("PROBE - column names of the local tables (no values are read)")
    for p, cols in _local_tables(cfg["paths"]["data_local"]):
        rep.line(f"{p.relative_to(cfg['paths']['data_local'])}")
        rep.line(f"   {', '.join(map(str, cols))[:900]}")


def pick(cols, candidates):
    low = {str(c).lower(): c for c in cols}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def find_inputs(cfg, args):
    dl = cfg["paths"]["data_local"]
    tables = _local_tables(dl)
    by_name = {p.name: p for p, _ in tables}

    def resolve(override, names, need):
        if override:
            p = Path(override)
            return p if p.is_absolute() else ROOT / p
        for n in names:
            if n in by_name:
                return by_name[n]
        return next((p for p, c in tables if need(p, c)), None)

    window = resolve(args.window, ["clean_window.parquet", "clean_window.pkl", "clean_window.csv"],
                     lambda p, c: "clean_window" in p.name)
    split = resolve(args.split, ["split.csv", "split.parquet"], lambda p, c: p.stem == "split")
    cohort = Path(args.cohort) if args.cohort else None
    if cohort is not None and not cohort.is_absolute():
        cohort = ROOT / cohort
    if cohort is None:
        def is_cohort(cols):
            lc = [str(x).lower() for x in cols]
            return "t0" in lc and any(x in lc for x in ("type", "group", "is_case", "label", "case"))
        cands = [p for p, c in tables if is_cohort(c)]
        cands.sort(key=lambda p: (0 if "cohort" in p.name.lower() else 1, -p.stat().st_mtime))
        cohort = cands[0] if cands else None
    missing = [n for n, p in (("clean_window", window), ("split", split), ("cohort", cohort)) if p is None]
    if missing:
        raise InputError(f"could not find: {', '.join(missing)}")
    return cohort, split, window


def case_label(df):
    c = pick(list(df.columns), ["type", "group", "label", "is_case", "case", "status"])
    if c is None:
        raise InputError("no case/control column (type / group / label / is_case) in the cohort table")
    v = df[c]
    if v.dtype == bool or set(pd.unique(v.dropna())) <= {0, 1}:
        return v.astype(bool), c
    s = v.astype(str).str.lower()
    if s.str.contains("control").any():
        return ~s.str.contains("control"), c
    if s.str.contains("case").any():
        return s.str.contains("case"), c
    raise InputError(f"cannot read case/control values from column '{c}'")


def ensure_icu_columns(cfg, co):
    """Make sure the cohort has subject_id, hadm_id, stay_id, intime, first_careunit."""
    need = [c for c in ("subject_id", "hadm_id", "stay_id", "intime", "first_careunit") if c not in co.columns]
    if not need:
        return co
    icu = pd.read_csv(mimic_file(cfg, "icu", "icustays"),
                      usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime", "first_careunit"],
                      parse_dates=["intime", "outtime"])
    if "stay_id" in co.columns:
        return co.merge(icu[["stay_id"] + [c for c in need if c != "stay_id"]], on="stay_id", how="left")
    if "subject_id" in co.columns:   # the ICU stay that contains t0
        m = co[["subject_id", "t0"]].merge(icu, on="subject_id")
        m = m[(m["t0"] >= m["intime"]) & (m["t0"] <= m["outtime"])].drop_duplicates("subject_id")
        return co.merge(m[["subject_id"] + [c for c in need if c != "subject_id"]], on="subject_id", how="left")
    raise InputError("cohort has neither stay_id nor subject_id")


def care_group(u):
    u = str(u).lower()
    if "neuro" in u:
        return "neuro"
    if "coronary" in u or "cvicu" in u or "cardiac" in u or "(ccu)" in u:
        return "cardiac"
    if "micu/sicu" in u or "medical/surgical" in u:
        return "mixed"
    if "trauma" in u or "sicu" in u or "surgical" in u:
        return "surgical"
    if "micu" in u or "medical" in u:
        return "medical"
    return "other"


def has_code(dx, codes):
    m = pd.Series(False, index=dx.index)
    for ver, prefixes in codes.items():
        m |= (dx["icd_version"] == ver) & dx["icd_code"].astype(str).str.startswith(tuple(prefixes))
    return m


# =============================================================== data preparation
def load_everything(cfg, args, rep):
    cohort_p, split_p, window_p = find_inputs(cfg, args)
    rep.h("INPUTS")
    for n, p in (("cohort", cohort_p), ("split", split_p), ("window", window_p)):
        rep.line(f"   {n:<8} {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")

    co = _read(cohort_p)
    for c in ("t0", "intime"):
        if c in co.columns:
            co[c] = pd.to_datetime(co[c])
    co["is_case"], label_col = case_label(co)
    rep.line(f"   case/control column: '{label_col}'")

    sp = _read(split_p)
    key = next((k for k in ("stay_id", "subject_id", "hadm_id") if k in co.columns and k in sp.columns), None)
    if key is None:
        raise InputError(f"no common id between cohort {list(co.columns)[:12]} and split {list(sp.columns)}")
    scol = pick(list(sp.columns), ["split", "set", "partition", "fold", "subset"])
    if scol is None:
        raise InputError(f"no split column in {list(sp.columns)}")
    sp = sp[[key, scol]].rename(columns={scol: "split"})
    sp["split"] = sp["split"].astype(str).str.lower()
    co = co.merge(sp, on=key, how="inner")
    co = co[co["split"].str.startswith("train")].drop_duplicates(key).copy()   # TEST is never used
    rep.line(f"   id: '{key}'  |  TRAIN only: {rep.n(co['is_case'].sum())} cases, "
             f"{rep.n((~co['is_case']).sum())} controls (TEST not read)")

    co = ensure_icu_columns(cfg, co)
    co["intime"] = pd.to_datetime(co["intime"])
    co = co.dropna(subset=["t0", "intime"])

    pat = pd.read_csv(mimic_file(cfg, "hosp", "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    co = co.drop(columns=[c for c in ("gender", "anchor_age", "anchor_year") if c in co.columns])
    co = co.merge(pat, on="subject_id", how="left")
    co["age"] = (co["anchor_age"] + (co["intime"].dt.year - co["anchor_year"])).clip(upper=91)
    co["sex"] = co["gender"].astype(str).str.upper().str[0]
    co["icu_type"] = co["first_careunit"].map(care_group)
    co["age_group"] = pd.cut(co["age"], [0, 64, 79, 200], labels=["<65", "65-79", "80+"]).astype(str)
    dx, _ = read_filtered(mimic_file(cfg, "hosp", "diagnoses_icd"),
                          usecols=["hadm_id", "icd_code", "icd_version"], filter_col="hadm_id",
                          keep=set(co["hadm_id"].dropna().astype(int)), dtype={"icd_code": str},
                          chunksize=cfg.get("io", {}).get("chunksize", 5_000_000), label="diagnoses_icd")
    for name, codes in CHRONIC_ICD.items():
        co[name] = co["hadm_id"].isin(set(dx.loc[has_code(dx, codes), "hadm_id"]))
    co["icu_h_at_t0"] = ((co["t0"] - co["intime"]).dt.total_seconds() // 3600).astype(int)

    w = _read(window_p)
    wcols = list(w.columns)
    vcol = pick(wcols, ["variable", "var", "concept", "name", "param", "parameter", "feature", "label", "item"])
    valcol = pick(wcols, ["value", "valuenum", "val", "value_clean", "value_num"])
    if vcol is None:   # wide table -> long
        found = {c: v for c in wcols for v, al in VAR_ALIASES.items() if _norm(c) in al}
        if not found:
            raise InputError(f"window table: no variable/value columns in {wcols}")
        w = w.melt(id_vars=[c for c in wcols if c not in found], value_vars=list(found),
                   var_name="variable", value_name="value")
        vcol, valcol = "variable", "value"
    if valcol is None:
        raise InputError(f"window table: no value column in {wcols}")
    wkey = key if key in w.columns else pick(wcols, ["stay_id", "subject_id", "hadm_id"])
    if wkey is None:
        raise InputError(f"window table has no id column: {wcols}")
    alias = {a: v for v, al in VAR_ALIASES.items() for a in al}
    vmap = {n: alias.get(_norm(n)) for n in pd.unique(w[vcol])}
    w["var"] = w[vcol].map(vmap)
    rep.line("   variables recognised: " + ", ".join(f"{n}->{v}" for n, v in vmap.items() if v)
             + "  |  ignored: " + (", ".join(str(n) for n, v in vmap.items() if not v)[:300] or "none"))
    w = w.dropna(subset=["var"])
    if wkey != key:
        w = w.merge(co[[key, wkey]].drop_duplicates(), on=wkey)
    w = w[w[key].isin(co[key])]
    tcol = pick(wcols, ["charttime", "time", "ts", "datetime"])
    if tcol is not None:
        w[tcol] = pd.to_datetime(w[tcol])
        w = w.merge(co[[key, "t0"]], on=key)
        w["k"] = np.floor((w[tcol] - w["t0"]).dt.total_seconds() / 3600).astype(int)
    else:
        rcol = pick(wcols, ["rel_h", "hours_from_t0", "h_rel", "t_rel_h", "hours_before_t0", "rel_hours"])
        if rcol is None:
            raise InputError(f"window table: no time column in {wcols}")
        rel = w[rcol].astype(float)
        w["k"] = np.floor(-rel if (rel >= 0).all() else rel).astype(int)
        rep.line(f"   time taken from relative column '{rcol}'")
    w = w[(w["k"] >= EXTRACT_FROM) & (w["k"] < 0)]
    w[valcol] = pd.to_numeric(w[valcol], errors="coerce")
    hourly = (w.dropna(subset=[valcol]).groupby([key, "var", "k"])[valcol].median()
              .rename("value").reset_index())
    return co.reset_index(drop=True), hourly, key


def build_grids(co, hourly, key):
    """Per variable: patients x 36 hourly bins (k = -36..-1), forward-filled within validity,
    NaN before ICU admission. Also the ICU hour of every bin."""
    pos = {v: i for i, v in enumerate(co[key].to_numpy())}
    ks = np.arange(EXTRACT_FROM, 0)
    t0 = co["t0"].to_numpy()
    intime = co["intime"].to_numpy()
    bin_start = t0[:, None] + ks[None, :].astype("timedelta64[h]")
    in_icu = bin_start >= intime[:, None]
    icu_hour = np.floor((bin_start - intime[:, None]) / np.timedelta64(1, "h")).astype(int)
    grids = {}
    for v in VARS:
        h = hourly[hourly["var"] == v]
        if h.empty:
            continue
        g = np.full((len(co), len(ks)), np.nan)
        g[h[key].map(pos).to_numpy(), (h["k"] - EXTRACT_FROM).to_numpy()] = h["value"].to_numpy()
        g = pd.DataFrame(g).ffill(axis=1, limit=VALIDITY_H[v] - 1).to_numpy(copy=True)
        g[~in_icu] = np.nan
        grids[v] = g
    return grids, icu_hour, in_icu


# =============================================================== the reference
def reference(co, grids, icu_hour, in_icu):
    """Percentile of every patient-hour in the primary window under G and P1-P4, plus diagnostics."""
    rng = np.random.default_rng(SEED)
    y = co["is_case"].to_numpy()
    ctrl = np.flatnonzero(~y)
    self_pos = {g: j for j, g in enumerate(ctrl)}
    jitter = rng.random(len(ctrl)) * 1e-3                    # random tie-break among equal distances
    c_age, c_sex = co["age"].to_numpy()[ctrl], co["sex"].to_numpy()[ctrl]
    c_typ = co["icu_type"].to_numpy()[ctrl]
    win = np.arange(WIN_START - EXTRACT_FROM, WIN_END - EXTRACT_FROM)
    max_h = int(min(np.max(np.where(in_icu, icu_hour, -1)), 24 * 30))
    out = {}
    for v, grid in grids.items():
        print(f"   peers for {v} ...", flush=True)
        R = np.full((len(ctrl), max_h + 1), np.nan)          # control x ICU hour
        gh, gv = icu_hour[ctrl], grid[ctrl]
        ok = ~np.isnan(gv) & (gh >= 0) & (gh <= max_h)
        r_, c_ = np.nonzero(ok)
        R[r_, gh[r_, c_]] = gv[r_, c_]
        cw = grid[np.ix_(ctrl, win)]
        pooled = np.sort(cw[~np.isnan(cw)])
        c_chr = [co[k].to_numpy()[ctrl] for k in CHRONIC_FOR[v]]
        n, T = len(co), len(win)
        rank = {m: np.full((n, T), np.nan) for m in ["G"] + PLEV}
        pool = np.full((n, T), np.nan)
        qual = {m: {"sex": [], "typ": [], "chr": [], "dage": []} for m in PLEV}
        for i in range(n):
            a, s, t_ = co.at[i, "age"], co.at[i, "sex"], co.at[i, "icu_type"]
            d2 = W_SEX * (c_sex != s) + W_AGE10 * np.abs(c_age - a) / 10
            d3 = d2 + W_ICU * (c_typ != t_)
            d4 = d3.copy()
            chr_match = np.ones(len(ctrl), bool)
            for k_name, arr in zip(CHRONIC_FOR[v], c_chr):
                mis = arr != co.at[i, k_name]
                d4 = d4 + W_CHRONIC * mis
                chr_match &= ~mis
            dist = {"P1": np.zeros(len(ctrl)), "P2": d2, "P3": d3, "P4": d4}
            j_self = self_pos.get(i)
            quality_done = False
            for t, col in enumerate(win):
                val, h = grid[i, col], icu_hour[i, col]
                if np.isnan(val) or not in_icu[i, col] or h > max_h:
                    continue
                rank["G"][i, t] = (np.searchsorted(pooled, val, "left") + np.searchsorted(pooled, val, "right")) \
                    / 2 / len(pooled)
                block = R[:, max(0, h - ICU_BAND): min(max_h, h + ICU_BAND) + 1]
                cnt = np.sum(~np.isnan(block), axis=1)
                avail = cnt > 0
                if j_self is not None:
                    avail[j_self] = False
                n_av = int(avail.sum())
                pool[i, t] = n_av
                if n_av < MIN_PEERS:
                    continue
                place = (np.nansum(block < val, axis=1) + 0.5 * np.nansum(block == val, axis=1)) / np.maximum(cnt, 1)
                k = min(K_PEERS, n_av)
                for m in PLEV:
                    dd = np.where(avail, dist[m] + jitter, np.inf)
                    idx = np.argpartition(dd, k - 1)[:k]
                    rank[m][i, t] = place[idx].mean()
                    if not quality_done:                      # match quality, once per patient
                        q = qual[m]
                        q["sex"].append(np.mean(c_sex[idx] == s))
                        q["typ"].append(np.mean(c_typ[idx] == t_))
                        q["chr"].append(np.mean(chr_match[idx]))
                        q["dage"].append(np.mean(np.abs(c_age[idx] - a)))
                quality_done = True
        out[v] = {"rank": rank, "pool": pool, "raw": grid[:, win], "qual": qual}
    return out


# =============================================================== statistics
def auc(score, y):
    ok = ~np.isnan(score)
    s, y = score[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def adjusted_auc(score, y, strata):
    """AUC within strata, pooled with weights n_cases x n_controls (covariate-adjusted AUC)."""
    num, den = 0.0, 0.0
    for s in np.unique(strata):
        m = (strata == s) & ~np.isnan(score)
        n1, n0 = y[m].sum(), (~y[m]).sum()
        if n1 and n0:
            num += auc(score[m], y[m]) * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


def mh_or(state, y, strata_codes, n_strata):
    """Mantel-Haenszel odds ratio over strata (no continuity correction; strata without both
    cases and controls carry no information)."""
    a = np.bincount(strata_codes, weights=(state & y), minlength=n_strata)
    b = np.bincount(strata_codes, weights=(~state & y), minlength=n_strata)
    c = np.bincount(strata_codes, weights=(state & ~y), minlength=n_strata)
    d = np.bincount(strata_codes, weights=(~state & ~y), minlength=n_strata)
    keep = ((a + b) > 0) & ((c + d) > 0)
    a, b, c, d = a[keep], b[keep], c[keep], d[keep]
    t = a + b + c + d
    den = np.sum(b * c / t)
    return np.sum(a * d / t) / den if den > 0 else np.nan


def crude_or(state, y):
    a, b = (state & y).sum() + .5, (~state & y).sum() + .5
    c, d = (state & ~y).sum() + .5, (~state & ~y).sum() + .5
    o = a * d / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return o, np.exp(np.log(o) - 1.96 * se), np.exp(np.log(o) + 1.96 * se)


def state_from_hours(flags):
    """patients x hours bool -> has >= D2_HOURS consecutive True."""
    run = np.zeros(flags.shape[0], int)
    best = np.zeros(flags.shape[0], int)
    for t in range(flags.shape[1]):
        run = np.where(flags[:, t], run + 1, 0)
        best = np.maximum(best, run)
    return best >= D2_HOURS


def hour_flags(v, d, co):
    """All methods -> patients x hours bool flags (beyond range in the variable's direction)."""
    raw = d["raw"]
    has = ~np.isnan(raw)
    op, thr = FIXED[v]
    with np.errstate(invalid="ignore"):
        f = {"FIX": {"<": raw < thr, "<=": raw <= thr, ">": raw > thr, ">=": raw >= thr}[op] & has}
        if v == "Hb":
            f["FIX-WHO"] = (raw < co["sex"].map(WHO_HB).fillna(12.5).to_numpy()[:, None]) & has
        for m in ["G"] + PLEV:
            r = d["rank"][m]
            f[m] = ((r < LOW_Q) if DIRECTION[v] == "low" else (r > HIGH_Q)) & ~np.isnan(r)
    return f


# =============================================================== report sections
def section_who(rep, co):
    rep.h("M1a. WHO ARE WE MATCHING? context of cases vs controls (TRAIN)")
    y = co["is_case"].to_numpy()
    for lab, m in (("cases", y), ("controls", ~y)):
        c = co[m]
        rep.line(f"   {lab:<9} n={rep.n(len(c))} | age median {c['age'].median():.0f} "
                 f"(IQR {c['age'].quantile(.25):.0f}-{c['age'].quantile(.75):.0f}) | male "
                 f"{rep.pct((c['sex'] == 'M').sum(), len(c))} | ICU hour at t0 median {c['icu_h_at_t0'].median():.0f}")
        rep.line("             ICU type: " + " | ".join(f"{k} {rep.pct(n, len(c))}" for k, n in c["icu_type"].value_counts().items()))
        rep.line("             chronic: " + " | ".join(f"{k} {rep.pct(c[k].sum(), len(c))}" for k in CHRONIC_ICD))


def section_context(rep, co, grids, tables):
    rep.h("M2. DOES THE CONTEXT CHANGE THE VALUES? (TRAIN controls only, patient mean over the window)")
    rep.line("   eta2 = share of between-patient variance explained by the factor (0-1); shift = largest minus")
    rep.line("   smallest group median. Groups with < 10 patients are not shown. Bigger = more reason to match on it.")
    ctrl = ~co["is_case"].to_numpy()
    win = np.arange(WIN_START - EXTRACT_FROM, WIN_END - EXTRACT_FROM)
    factors = {"sex": co["sex"], "age group": co["age_group"], "ICU type": co["icu_type"],
               "ICU hour at t0 (<12/12-24/>24h)": pd.cut(co["icu_h_at_t0"], [-1, 11, 24, 10 ** 6],
                                                       labels=["<12h", "12-24h", ">24h"]).astype(str),
               "hypertension": co["htn"], "COPD": co["copd"], "CKD": co["ckd"]}
    rows = []
    for v, g in grids.items():
        pm = np.nanmean(g[:, win], axis=1)
        rep.line(f"\n   {v}")
        for fname, f in factors.items():
            d = pd.DataFrame({"x": pm[ctrl], "f": f.to_numpy()[ctrl]}).dropna()
            sizes = d.groupby("f")["x"].size()
            d = d[d["f"].isin(sizes[sizes >= 10].index)]
            if d["f"].nunique() < 2:
                continue
            med = d.groupby("f")["x"].median()
            grand = d["x"].mean()
            ssb = sum(len(gx) * (gx.mean() - grand) ** 2 for _, gx in d.groupby("f")["x"])
            sst = ((d["x"] - grand) ** 2).sum()
            eta2 = ssb / sst if sst > 0 else np.nan
            rep.line(f"      {fname:<34} eta2 {eta2:5.3f} | shift {med.max() - med.min():6.2f} | "
                     + " ".join(f"{k}:{m:.1f}" for k, m in med.items()))
            rows.append({"variable": v, "factor": fname, "eta2": round(eta2, 4),
                         "shift": round(med.max() - med.min(), 3),
                         **{f"median_{k}": round(m, 2) for k, m in med.items()}})
    tables["x01_context_effects.csv"] = pd.DataFrame(rows)


def section_feasibility(rep, pr, tables):
    rep.h("M1b. FEASIBILITY AND MATCH QUALITY")
    rep.line(f"   pool = TRAIN controls with values within +/-{ICU_BAND}h of the same ICU hour (self excluded).")
    rep.line(f"   Each P-level then takes the {K_PEERS} nearest of the pool. Match quality = share of the chosen")
    rep.line("   peers that match exactly; 'chronic' = the variable's own chronic condition (n/a for HR, Temp).")
    rows = []
    for v, d in pr.items():
        has = ~np.isnan(d["raw"])
        p = d["pool"][has]
        ok_k = 100 * np.mean(p >= K_PEERS)
        ok_min = 100 * np.mean(p >= MIN_PEERS)
        rep.line(f"\n   {v}: pool median {np.nanmedian(p):.0f} (IQR {np.nanpercentile(p, 25):.0f}-"
                 f"{np.nanpercentile(p, 75):.0f}) | hours with >= {K_PEERS} peers {ok_k:.1f}% | >= {MIN_PEERS} {ok_min:.1f}%")
        row = {"variable": v, "pool_median": float(np.nanmedian(p)), "pct_hours_ge_K": round(ok_k, 1),
               "pct_hours_ge_min": round(ok_min, 1)}
        for m in PLEV:
            q = d["qual"][m]
            if not q["sex"]:
                continue
            chr_txt = f"{100 * np.mean(q['chr']):5.1f}%" if CHRONIC_FOR[v] else "  n/a "
            rep.line(f"      {m} {TEXT[m]:<26} same sex {100 * np.mean(q['sex']):5.1f}% | same ICU type "
                     f"{100 * np.mean(q['typ']):5.1f}% | same chronic {chr_txt} | mean age diff {np.mean(q['dage']):4.1f}y")
            row.update({f"{m}_same_sex": round(100 * np.mean(q["sex"]), 1), f"{m}_same_icu": round(100 * np.mean(q["typ"]), 1),
                        f"{m}_same_chronic": round(100 * np.mean(q["chr"]), 1), f"{m}_age_diff": round(np.mean(q["dage"]), 2)})
        rows.append(row)
    t = pd.DataFrame(rows)
    tables["x01_feasibility.csv"] = t
    return t


def section_states(rep, co, pr, tables, strata_codes, n_strata):
    rep.h("M3 + M4. CALIBRATION and STATES (>= 2 consecutive hours beyond the range) - PRIMARY RESULT")
    rep.line("   ctrl hours = % of control hours flagged: should be ~10% for G and P1-P4 (one tail).")
    rep.line("   crude OR = cases vs controls; ADJ OR = Mantel-Haenszel over sex x age group x ICU type, 95% CI.")
    rep.line("   Ratios of adjusted OR: paired bootstrap 95% CI. P4/P1 is the pre-registered primary comparison.")
    y = co["is_case"].to_numpy()
    rng = np.random.default_rng(SEED + 1)
    i1, i0 = np.flatnonzero(y), np.flatnonzero(~y)
    boots = [np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]) for _ in range(N_BOOT)]
    rows, ratios = [], []
    for v, d in pr.items():
        print(f"   states and bootstrap for {v} ...", flush=True)
        flags = hour_flags(v, d, co)
        has = ~np.isnan(d["raw"])
        states = {m: state_from_hours(f) for m, f in flags.items()}
        bs = {m: np.array([mh_or(st[b], y[b], strata_codes[b], n_strata) for b in boots]) for m, st in states.items()}
        rep.line(f"\n   {v} ({DIRECTION[v]})")
        adj = {}
        for m, st in states.items():
            ch = flags[m][~y][has[~y]]
            hr = 100 * ch.mean() if ch.size else np.nan
            a, c = (st & y).sum(), (st & ~y).sum()
            o, lo, hi = crude_or(st, y)
            adj[m] = mh_or(st, y, strata_codes, n_strata)
            alo, ahi = np.nanpercentile(bs[m], [2.5, 97.5])
            rep.line(f"      {m:<7} {TEXT.get(m, ''):<26} ctrl hours {hr:5.1f}% | cases {rep.pct(a, y.sum()):<19} "
                     f"controls {rep.pct(c, (~y).sum()):<19} crude OR {o:5.2f} | ADJ OR {adj[m]:5.2f} ({alo:.2f}-{ahi:.2f})")
            rows.append({"variable": v, "method": m, "control_hours_flagged_pct": round(hr, 1),
                         "cases_pct": round(100 * a / y.sum(), 1), "controls_pct": round(100 * c / (~y).sum(), 1),
                         "crude_OR": round(o, 3), "crude_lo": round(lo, 3), "crude_hi": round(hi, 3),
                         "adj_OR": round(adj[m], 3), "adj_lo": round(alo, 3), "adj_hi": round(ahi, 3)})
        for num, den in (("P4", "P1"), ("P2", "P1"), ("P3", "P2"), ("P4", "P3"), ("P1", "G"), ("G", "FIX")):
            r = bs[num] / bs[den]
            lo, hi = np.nanpercentile(r, [2.5, 97.5])
            label = f"{num}/{den}" + (" PRIMARY" if (num, den) == ("P4", "P1") else "")
            if num == "P4" and den == "P3" and not CHRONIC_FOR[v]:
                continue                                       # P4 = P3 when no chronic rule
            rep.line(f"      ratio of ADJ OR {label:<14} {adj[num] / adj[den]:5.2f} ({lo:.2f}-{hi:.2f})")
            ratios.append({"variable": v, "comparison": f"{num}/{den}", "is_primary": (num, den) == ("P4", "P1"),
                           "ratio": round(adj[num] / adj[den], 3), "lo": round(lo, 3), "hi": round(hi, 3)})
    tables["x01_states.csv"] = pd.DataFrame(rows)
    tables["x01_or_ratios.csv"] = pd.DataFrame(ratios)
    return pd.DataFrame(rows), pd.DataFrame(ratios)


def section_auc(rep, co, pr, tables, strata_codes):
    rep.h("M5. SECONDARY - signal without thresholds: crude and context-adjusted AUC of the patient score")
    rep.line("   score P0 = mean raw value (sign flipped for 'low'); G/P1-P4 = mean percentile (1 - p for 'low').")
    rep.line("   Adjusted AUC = AUC within sex x age group x ICU type strata, pooled. A lower CRUDE AUC after")
    rep.line("   matching can simply mean that a context difference (e.g. age) was removed.")
    y = co["is_case"].to_numpy()
    rows = []
    for v, d in pr.items():
        sign = -1 if DIRECTION[v] == "low" else 1
        sc = {"P0": sign * np.nanmean(d["raw"], axis=1)}
        for m in ["G"] + PLEV:
            mp = np.nanmean(d["rank"][m], axis=1)
            sc[m] = 1 - mp if DIRECTION[v] == "low" else mp
        common = np.all([~np.isnan(s) for s in sc.values()], axis=0)
        rep.line(f"\n   {v}: patients with data in all methods: cases {rep.n((common & y).sum())}, "
                 f"controls {rep.n((common & ~y).sum())}")
        for m, s in sc.items():
            ca = auc(s[common], y[common])
            aa = adjusted_auc(s[common], y[common], strata_codes[common])
            rep.line(f"      {m:<3} {TEXT[m]:<26} crude AUC {ca:.3f} | adjusted AUC {aa:.3f}")
            rows.append({"variable": v, "method": m, "crude_AUC": round(ca, 4), "adjusted_AUC": round(aa, 4)})
    tables["x01_auc.csv"] = pd.DataFrame(rows)


def section_decision(rep, feas, states, ratios):
    rep.h("DECISION (pre-registered rules - see the header of the script)")
    feasible = len(feas) > 0 and (feas["pct_hours_ge_K"] >= 90).all()
    rep.line(f"   FEASIBLE   (>= 90% of hours with >= {K_PEERS} peers, every variable): {'YES' if feasible else 'NO'}")
    rep.line("      " + " | ".join(f"{r.variable} {r.pct_hours_ge_K:.0f}%" for r in feas.itertuples()))
    p = states[states["method"].isin(PLEV)]
    calibrated = len(p) > 0 and p["control_hours_flagged_pct"].between(7, 13).all()
    rep.line(f"   CALIBRATED (P1-P4: 7-13% of control hours flagged): {'YES' if calibrated else 'NO'}")
    rep.line("      " + " | ".join(f"{v} {g['control_hours_flagged_pct'].min():.1f}-{g['control_hours_flagged_pct'].max():.1f}%"
                                   for v, g in p.groupby("variable", sort=False)))
    b = ratios[ratios["is_primary"]]
    up = b[b["lo"] > 1]
    down = b[b["hi"] < 1]
    matching = len(up) >= 2 and len(down) == 0
    rep.line(f"   MATCHING   (ADJ OR P4 / P1 > 1, CI > 1, in >= 2 variables, none < 1): "
             f"{'YES' if matching else 'NO'}")
    rep.line(f"      better: {', '.join(up['variable']) or 'none'} | worse: {', '.join(down['variable']) or 'none'}")
    g = ratios[ratios["comparison"] == "P1/G"]
    rep.line(f"   (info) ICU clock vs one global range, P1/G: CI > 1 in "
             f"{', '.join(g.loc[g['lo'] > 1, 'variable']) or 'none'} | CI < 1 in {', '.join(g.loc[g['hi'] < 1, 'variable']) or 'none'}")
    verdict = ("GO-STRONG" if feasible and calibrated and matching else
               "GO-WEAK" if feasible and calibrated and len(down) == 0 else "RETHINK")
    rep.line(f"\n   VERDICT: {verdict}")
    rep.line("   Read with care: TRAIN only, one window, strata adjust for context but not yet for severity;")
    rep.line("   the verdict decides what to build next, nothing more.")
    return verdict


def make_figure(cfg, states):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig_dir = cfg["paths"]["figures"] / PART
    fig_dir.mkdir(parents=True, exist_ok=True)
    methods = ["FIX", "G", "P1", "P2", "P3", "P4"]
    colors = ["#9aa0a6", "#76b7b2", "#4e79a7", "#59a14f", "#f28e2b", "#e15759"]
    vars_ = list(dict.fromkeys(states["variable"]))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.13
    for j, m in enumerate(methods):
        t = states[states["method"] == m].set_index("variable").reindex(vars_)
        x = np.arange(len(vars_)) + (j - 2.5) * width
        ax.errorbar(x, t["adj_OR"], yerr=[t["adj_OR"] - t["adj_lo"], t["adj_hi"] - t["adj_OR"]], fmt="o",
                    ms=4, color=colors[j], elinewidth=1, capsize=2, label=f"{m} {TEXT[m]}")
    ax.axhline(1, color="#333333", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(vars_)), vars_)
    ax.set_ylabel("adjusted odds ratio (log scale)")
    ax.set_title("State 'beyond range >= 2h' vs myocardial injury, adjusted for sex, age group, ICU type (TRAIN)",
                 fontsize=10)
    ax.legend(fontsize=7, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = fig_dir / "x01_adjusted_or.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


# =============================================================== main
def main():
    ap = argparse.ArgumentParser(description="x01 peer-referenced abstraction experiment")
    ap.add_argument("--cohort")
    ap.add_argument("--window")
    ap.add_argument("--split")
    ap.add_argument("--probe", action="store_true", help="write column names only and stop")
    args = ap.parse_args()

    cfg = load_config()
    rep_dir = cfg["paths"]["reports"] / PART
    rep_dir.mkdir(parents=True, exist_ok=True)
    min_cell = cfg.get("report", {}).get("min_cell", 10)

    if args.probe:
        rep = Report(rep_dir / "x01_probe.txt", "x01 - PROBE (column names only, no patient values)", min_cell)
        probe(cfg, rep)
        rep.save()
        return

    rep = Report(rep_dir / "x01_peer_reference.txt",
                 "x01 - CONTROLLED EXPERIMENT: peer-referenced temporal abstraction (TRAIN only)", min_cell)
    rep.line("Pre-registered design, metrics and decision rules: header of scripts/x_peer_reference/x01_peer_reference.py")
    rep.line(f"Parameters: window [{WIN_START}h, {WIN_END}h) | ICU clock +/-{ICU_BAND}h | K = {K_PEERS} nearest peers "
             f"(min {MIN_PEERS}) | states < {LOW_Q:.0%} / > {HIGH_Q:.0%} for >= {D2_HOURS}h | bootstrap {N_BOOT} | seed {SEED}")
    try:
        co, hourly, key = load_everything(cfg, args, rep)
    except InputError as e:
        rep.line(f"\nSTOPPED - input not recognised: {e}")
        probe(cfg, rep)
        rep.line("\nSend this file back; the column names above are enough to fix the script.")
        rep.save()
        sys.exit(1)

    grids, icu_hour, in_icu = build_grids(co, hourly, key)
    rep.line(f"   variables with data: {', '.join(grids)}"
             + ("" if "DBP" in grids else "  (DBP not in the cleaned window - not extracted yet)"))
    strata = co["sex"].astype(str) + "|" + co["age_group"].astype(str) + "|" + co["icu_type"].astype(str)
    strata_codes, uniq = pd.factorize(strata)
    tables = {}
    section_who(rep, co)
    section_context(rep, co, grids, tables)
    print("\ncomputing peer percentiles (a few minutes)...", flush=True)
    pr = reference(co, grids, icu_hour, in_icu)
    feas = section_feasibility(rep, pr, tables)
    states, ratios = section_states(rep, co, pr, tables, strata_codes, len(uniq))
    section_auc(rep, co, pr, tables, strata_codes)
    section_decision(rep, feas, states, ratios)
    for name, t in tables.items():
        t.to_csv(rep_dir / name, index=False)
    fig = make_figure(cfg, states)
    rep.line("\nFiles: " + ", ".join(f"reports/{PART}/{n}" for n in tables)
             + (f", figures/{PART}/{fig.name}" if fig else " (matplotlib not installed - no figure)"))
    rep.save()


if __name__ == "__main__":
    main()

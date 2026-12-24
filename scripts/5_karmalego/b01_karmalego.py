"""
b01 – KarmaLego: frequent temporal patterns (TIRPs) in the interval tables of a03 (TRAIN only).

Own implementation after Moskovitch & Shahar, KAIS 2015. Press Run: self-test on synthetic data first, then the real
data (arms P and F).

Definitions (approved by the user 23.12.2026, after experiments x1-x5)
  Concepts   BP, HR, RR, SPO2, URINE, TEMP: above / below what is expected, rising, falling.
  Order      only WHO STARTED FIRST: A -> B = B started later than A;  A + B = both started together. With the three
             relations of the paper (BEFORE, OVERLAPS, CONTAINS) one story was split into many rare versions (x4).
             The three relations are still in the code (order="exact") and are checked in the self-test.
  Pattern    1-5 intervals + the order of EVERY pair.
  Kept       >= 5% of the cases OR >= 5% of the controls have it; then counted in both groups.
  max_gap    none: the whole window.
  Story      three or more different concepts, or two different ones with a clear order.
  Per patient and pattern: number of occurrences (all of them, horizontal support) and mean duration
             (first start to latest end, mean over the occurrences). No row = the patient does not have it.

How it works
  Karma  relation of every pair of intervals; pairs that are not frequent are dropped.
  Lego   every frequent pattern is extended by one later interval, up to 5. A pattern is never more
         frequent than its beginning, so an infrequent one is not extended.
  Cases and controls are searched in one pass ("frequent in either group"). The result is the same as
  mining each group alone and joining the lists (checked in the self-test).

Inputs : data_local/{a_intervals_<arm>_<range>.parquet, cohort.csv, split.csv}
Outputs: data_local/b_patterns_<arm>_<range>.parquet   one row per kept pattern            – NEVER share
         data_local/b_features_<arm>_<range>.parquet   subject_id, pattern_id, n_occ, mean_dur_h – NEVER share
         reports/5_karmalego/b01_karmalego.txt, b01_patterns_<arm>_<range>.csv   aggregate, OK to share
For 07: mine() on the training folds, then count_patterns() on the held-out fold.
"""
import argparse
import itertools
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

for _p in Path(__file__).resolve().parents:
    if (_p / "scripts" / "4_abstraction" / "a_common.py").exists():
        sys.path.insert(0, str(_p / "scripts" / "4_abstraction"))
        break
else:
    sys.exit("Put this file inside the mi_temporal project: scripts/5_karmalego/b01_karmalego.py")
import a_common as c  # noqa: E402

MIN_SUPPORT = 0.05
MAX_SIZE = 5
MAX_GAP_H = 12.0
RELATIONS = ("BEFORE", "OVERLAPS", "CONTAINS")
SPOT_CHECK_N = 8
CSV_MAX = 5000


# ---------------------------------------------------------------- the interval database
class Database:
    """Sorted intervals of the given patients + the relation of every pair (the Karma step).
    pts: subject_id, group, win_start. Times are whole seconds, so 'equal' is exact."""

    def __init__(self, iv, pts, drop=(), max_gap_h=MAX_GAP_H, order="start"):
        self.ids = pts["subject_id"].to_numpy()
        self.is_case = (pts["group"] == "case").to_numpy()
        x = iv[iv["subject_id"].isin(set(self.ids))]
        if drop:
            x = x[~x["concept"].str.endswith(tuple(drop))]
        self.names = sorted(x["concept"].unique())            # code order = name order
        x = pd.DataFrame({"p": pd.Index(self.ids).get_indexer(x["subject_id"]),
                          "s": sec(x["start_h"]), "e": sec(x["end_h"]),
                          "c": x["concept"].map({n: i for i, n in enumerate(self.names)}).to_numpy(np.int64)})
        x = x.sort_values(["p", "s", "e", "c"])
        self.p, self.s, self.e, self.c = (x[k].to_numpy(np.int64) for k in "psec")
        self.at_open = self.s == sec(pts["win_start"])[self.p]
        self.at_close = self.e == sec(c.WIN_END)
        # all pairs (i, j) with i before j in the same patient; the pair is stored at off[i] + j - i - 1
        n, last = len(self.p), np.searchsorted(self.p, self.p, side="right")
        self.follow = last - np.arange(n) - 1
        self.off = np.r_[0, np.cumsum(self.follow)][:n].astype(np.int64)
        i, j = self.followers(np.arange(n))
        s, e = self.s, self.e
        self.rel = np.where(e[i] <= s[j], 0, np.where((s[i] < s[j]) & (e[i] < e[j]), 1, 2)).astype(np.int64)
        too_far = s[j] - e[i] > sec(max_gap_h)
        if order == "start":                                  # 0 = the first one started earlier, 2 = both together
            self.rel = np.where(s[i] < s[j], 0, 2).astype(np.int64)
        self.rel[too_far] = -1

    def followers(self, last):
        """For each interval in last: all later intervals of the same patient. -> (row number, interval)"""
        k = self.follow[last]
        row = np.repeat(np.arange(len(last)), k)
        step = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
        return row, last[row] + 1 + step


def sec(hours):
    return np.round(np.asarray(hours, float) * 3600).astype(np.int64)


# ---------------------------------------------------------------- the search (the Lego step)
def _search(db, keep, max_size):
    """keep(pattern so far, codes, n_case, n_control) -> True/False per code.
    A pattern is a tuple with one code per interval: concept * 3^k + its relations to the k earlier ones.
    Yields (pattern, occurrences) - occurrences: one row each, columns = the intervals used."""

    def split(prefix, occ, code):
        """Groups the occurrences by code and goes on with the kept ones."""
        if not len(code):
            return
        order = np.argsort(code, kind="stable")               # stays sorted by patient inside a code
        occ, code = occ[order], code[order]
        pat = db.p[occ[:, 0]]
        new_code = np.r_[True, code[1:] != code[:-1]]
        new_pat = new_code | np.r_[True, pat[1:] != pat[:-1]]
        start = np.flatnonzero(new_code)
        n_case = np.add.reduceat(new_pat & db.is_case[pat], start, dtype=np.int64)
        n_ctrl = np.add.reduceat(new_pat & ~db.is_case[pat], start, dtype=np.int64)
        stop = np.r_[start[1:], len(code)]
        for g in np.flatnonzero(keep(prefix, code[start], n_case, n_ctrl)):
            pattern, part = prefix + (int(code[start[g]]),), occ[start[g]:stop[g]]
            yield pattern, part
            if len(pattern) < max_size:
                yield from extend(pattern, part)

    def extend(prefix, occ):
        row, j = db.followers(occ[:, -1])
        old, code, ok = occ[row], db.c[j].copy(), np.ones(len(j), bool)
        for col in range(old.shape[1]):
            r = db.rel[db.off[old[:, col]] + j - old[:, col] - 1]
            ok &= r >= 0
            code = code * 3 + r
        yield from split(prefix, np.column_stack([old, j])[ok], code[ok])

    yield from split((), np.arange(len(db.p))[:, None], db.c.copy())


def _decode(pattern, names):
    """-> concepts, relations in the paper's order: r12, r13, r23, r14, r24, r34 ..."""
    con, rel = [], []
    for k, code in enumerate(pattern):
        con.append(names[code // 3 ** k])
        rel += [code % 3 ** k // 3 ** (k - 1 - i) % 3 for i in range(k)]
    return tuple(con), tuple(rel)


def make_key(con, rel):
    """Text name of a pattern, the same in every arm and fold: 'HR_INC,SPO2_INC,BP_BELOW:bbb'"""
    return ",".join(con) + ":" + "".join("boc"[r] for r in rel)


def split_key(key):
    con, rel = key.split(":")
    return tuple(con.split(",")), tuple("boc".index(r) for r in rel)


def _collect(db, found):
    """Turns the found patterns into (patterns, features)."""
    rows, feats = [], []
    for pid, (pattern, occ) in enumerate(found):
        con, rel = _decode(pattern, db.names)
        pat = db.p[occ[:, 0]]
        start = np.flatnonzero(np.r_[True, pat[1:] != pat[:-1]])
        n_occ = np.diff(np.r_[start, len(pat)])
        dur = (db.e[occ].max(axis=1) - db.s[occ[:, 0]]) / 3600
        mean_dur = np.add.reduceat(dur, start) / n_occ
        who, case = pat[start], db.is_case[pat[start]]
        row = {"pattern_id": pid, "key": make_key(con, rel), "size": len(con),
               "n_case": int(case.sum()), "n_control": int((~case).sum())}
        for g, m in (("case", case), ("control", ~case)):
            row[f"mean_occ_{g}"] = n_occ[m].mean() if m.any() else np.nan
            row[f"mean_dur_h_{g}"] = mean_dur[m].mean() if m.any() else np.nan
        row["n_occ_total"] = len(occ)
        row["n_occ_start_cut"] = int((db.at_open[occ].sum(axis=1) >= 2).sum())
        row["n_occ_end_cut"] = int((db.at_close[occ].sum(axis=1) >= 2).sum())
        rows.append(row)
        feats.append((np.full(len(who), pid, np.int32), who, n_occ.astype(np.int32), mean_dur.astype(np.float32)))
    if not rows:
        return pd.DataFrame(columns=["pattern_id", "key", "size", "n_case", "n_control"]), \
            pd.DataFrame(columns=["subject_id", "pattern_id", "n_occ", "mean_dur_h"])
    pid, who, n_occ, dur = (np.concatenate(z) for z in zip(*feats))
    return pd.DataFrame(rows), pd.DataFrame({"subject_id": db.ids[who], "pattern_id": pid, "n_occ": n_occ, "mean_dur_h": dur})


def min_patients(n, support):
    return max(1, int(np.ceil(support * n - 1e-9)))


def mine(iv, pts, drop=(), support=MIN_SUPPORT, max_size=MAX_SIZE, max_gap_h=MAX_GAP_H, order="start"):
    """All patterns that >= support of the cases or >= support of the controls in pts have.
    -> patterns (one row each), features (one row per patient who has the pattern)."""
    db = Database(iv, pts, drop, max_gap_h, order)
    need_case = min_patients(db.is_case.sum(), support)
    need_ctrl = min_patients((~db.is_case).sum(), support)
    frequent = lambda prefix, code, a, b: (a >= need_case) | (b >= need_ctrl)  # noqa: E731
    # Karma: keep only the relations of frequent pairs
    ok = {p for p, _ in _search(db, frequent, 2) if len(p) == 2}
    i, j = db.followers(np.arange(len(db.p)))
    m = len(db.names) * 3
    pair = db.c[i] * m + db.c[j] * 3 + db.rel
    db.rel[~np.isin(pair, [a * m + b for a, b in ok])] = -1
    # Lego
    pat, feat = _collect(db, _search(db, frequent, max_size))
    if len(pat):
        a, b = pat["n_case"] >= need_case, pat["n_control"] >= need_ctrl
        pat["frequent_in"] = np.where(a & b, "both", np.where(a, "cases", "controls"))
    return pat, feat


def count_patterns(iv, pts, keys, max_gap_h=MAX_GAP_H, order="start"):
    """Looks for GIVEN patterns in (other) patients, whatever their frequency there. For the held-out fold.
    pattern_id = position in keys."""
    keys = list(keys)
    wanted = {k: n for n, k in enumerate(keys)}
    used = {con for k in keys for con in split_key(k)[0]}
    db = Database(iv[iv["concept"].isin(used)], pts, (), max_gap_h, order)
    code_of = {n: i for i, n in enumerate(db.names)}
    children = defaultdict(set)
    for k in keys:
        con, rel = split_key(k)
        if not set(con) <= set(code_of):
            continue
        done, at = (), 0
        for n, name in enumerate(con):
            code = code_of[name]
            for r in rel[at:at + n]:
                code = code * 3 + r
            at += n
            children[done].add(code)
            done += (code,)
    keep = lambda prefix, code, a, b: np.isin(code, list(children.get(prefix, ())))  # noqa: E731
    pat, feat = _collect(db, _search(db, keep, MAX_SIZE))
    new_id = pat["key"].map(wanted)                           # beginnings that were not asked for -> NaN
    feat = feat.assign(pattern_id=feat["pattern_id"].map(new_id)).dropna(subset=["pattern_id"])
    return feat.astype({"pattern_id": np.int32}).reset_index(drop=True)


# ---------------------------------------------------------------- independent slow version, for checking
def slow_patterns(rows, max_size=MAX_SIZE, max_gap_h=MAX_GAP_H, order="start"):
    """One patient, straight from the definitions: tries every combination of intervals.
    rows: (concept, start_h, end_h). -> {key: (occurrences, mean duration)}"""
    def allen(a, b):
        (_, s1, e1), (_, s2, e2) = a, b
        if order == "start":
            return None if s2 - e1 > max_gap_h * 3600 else "before" if s1 < s2 else "equal"
        if e1 < s2:
            return "before" if s2 - e1 <= max_gap_h * 3600 else None
        if e1 == s2:
            return "meets"
        if s1 == s2:
            return "equal" if e1 == e2 else "starts"
        return "overlaps" if e1 < e2 else ("finished-by" if e1 == e2 else "contains")
    letter = {"before": "b", "meets": "b", "overlaps": "o", "finished-by": "c", "contains": "c", "starts": "c", "equal": "c"}
    seq = sorted(((n, round(s * 3600), round(e * 3600)) for n, s, e in rows), key=lambda r: (r[1], r[2], r[0]))
    out = defaultdict(list)
    for k in range(1, max_size + 1):
        for combo in itertools.combinations(seq, k):
            rel = [allen(combo[i], combo[j]) for j in range(k) for i in range(j)]
            if None not in rel:
                key = ",".join(r[0] for r in combo) + ":" + "".join(letter[r] for r in rel)
                out[key].append((max(r[2] for r in combo) - combo[0][1]) / 3600)
    return {k: (len(d), sum(d) / len(d)) for k, d in out.items()}


def slow_all(iv, ids, drop=(), **kw):
    x = iv[iv["subject_id"].isin(set(ids))]
    if drop:
        x = x[~x["concept"].str.endswith(tuple(drop))]
    by = {sid: slow_patterns(list(g[["concept", "start_h", "end_h"]].itertuples(index=False, name=None)), **kw)
          for sid, g in x.groupby("subject_id")}
    return {sid: by.get(sid, {}) for sid in ids}


def same_features(feat, keys, slow):
    """The fast features of these patients must equal the slow ones, for all patterns in keys."""
    keys = list(keys)
    f = feat[feat["subject_id"].isin(set(slow))]
    fast = {(s, keys[p]): (n, d) for s, p, n, d in f[["subject_id", "pattern_id", "n_occ", "mean_dur_h"]].itertuples(index=False)}
    kept = set(keys)
    ref = {(s, k): v for s, pats in slow.items() for k, v in pats.items() if k in kept}
    assert fast.keys() == ref.keys(), "fast and slow versions find different patterns"
    assert all(fast[k][0] == ref[k][0] and abs(fast[k][1] - ref[k][1]) < 1e-3 for k in ref), "different counts or durations"


# ---------------------------------------------------------------- stories and tables
def variable_of(concept):
    return concept.rsplit("_", 1)[0]


def is_story(key):
    con, rel = split_key(key)
    v = [variable_of(q) for q in con]
    pairs = [(i, j) for j in range(len(con)) for i in range(j)]
    return len(set(v)) >= 3 or (len(set(v)) == 2 and any(r < 2 and v[i] != v[j] for (i, j), r in zip(pairs, rel)))


def in_words(key):
    say = {"ABOVE": "high", "BELOW": "low", "INC": "rises", "DEC": "falls"}
    con, rel = split_key(key)
    word = [f"{variable_of(q)} {say.get(q.rsplit('_', 1)[-1], '')}".strip() for q in con]
    out, at = word[0], 0
    for j in range(1, len(con)):
        out += (" -> " if rel[at + j - 1] == 0 else " + ") + word[j]
        at += j
    return out


def describe(pat, size):
    """Adds readable text, support in % and whether it is a story."""
    pat = pat.copy()
    pat["pattern"] = [in_words(k) for k in pat["key"]]
    pat["concepts"] = [len({variable_of(q) for q in split_key(k)[0]}) for k in pat["key"]]
    pat["story"] = [is_story(k) for k in pat["key"]]
    pat["pct_case"] = 100 * pat["n_case"] / size["case"]
    pat["pct_control"] = 100 * pat["n_control"] / size["control"]
    pat["diff"] = pat["pct_case"] - pat["pct_control"]
    return pat


def share_csv(pat, path, mc):
    """Aggregate table with small cells hidden."""
    x = pat.assign(best=pat[["pct_case", "pct_control"]].max(axis=1)).sort_values("best", ascending=False).head(CSV_MAX)
    small = {g: x[f"n_{g}"].between(1, mc - 1) for g in ("case", "control")}
    out = x[["key", "pattern", "size", "frequent_in", "concepts", "story"]].copy()
    for g in ("case", "control"):
        out[f"n_{g}"] = x[f"n_{g}"].astype(str).mask(small[g], f"<{mc}")
        for col in (f"pct_{g}", f"mean_occ_{g}", f"mean_dur_h_{g}"):
            out[col] = x[col].round(2).mask(small[g])
    out["diff_pct_points"] = x["diff"].round(2).mask(small["case"] | small["control"])
    for col in ("n_occ_start_cut", "n_occ_end_cut"):
        out[col.replace("n_occ", "pct_occ")] = (100 * x[col] / x["n_occ_total"]).round(1).mask(x[col].between(1, mc - 1))
    out.to_csv(path, index=False, encoding="utf-8-sig")


def table(rep, x, size, mc):
    def pc(n, total):
        return f"<{mc} pts" if 0 < n < mc else f"{100 * n / total:.1f}%"

    def cut(n, total):
        return f"<{mc}" if 0 < n < mc else f"{100 * n / total:.0f}%"
    rep.line(f"{'cases':>8}{'controls':>10}{'occ':>6}{'hours':>7}{'start cut':>11}{'end cut':>9}   story")
    for r in x.itertuples():
        g = "case" if r.n_case >= mc else "control"
        rep.line(f"{pc(r.n_case, size['case']):>8}{pc(r.n_control, size['control']):>10}{getattr(r, 'mean_occ_' + g):>6.2f}"
                 f"{getattr(r, 'mean_dur_h_' + g):>7.1f}{cut(r.n_occ_start_cut, r.n_occ_total):>11}{cut(r.n_occ_end_cut, r.n_occ_total):>9}   {r.pattern}")


def report_arm(rep, arm, pat, feat, pts, size, mc):
    rep.h(f"Arm {arm} ({c.ARMS[arm]}), range {c.MAIN_WIDTH}")
    rep.line("intervals            1        2        3        4        5")
    rep.line("patterns     " + "".join(f"{int((pat['size'] == k).sum()):>9,}" for k in range(1, MAX_SIZE + 1)))
    st = pat[pat["story"].astype(bool)]
    rep.line("stories      " + "".join(f"{int((st['size'] == k).sum()):>9,}" for k in range(1, MAX_SIZE + 1)))
    rep.line(f"Stories with 3 or more different concepts: {int((st['concepts'] >= 3).sum()):,}. More frequent in cases: {int((st['diff'] > 0).sum()):,} of {len(st):,}.")
    n = pts["subject_id"].map(feat[feat["pattern_id"].isin(st["pattern_id"])].groupby("subject_id").size()).fillna(0)
    rep.line("Stories per patient, median (p10 - p90): " + " | ".join(f"{g}s {q.median():.0f} ({q.quantile(.1):.0f} - {q.quantile(.9):.0f})" for g, q in n.groupby(pts["group"])))
    for title, x in (("3+ different concepts", st[st["concepts"] >= 3]), ("two concepts", st[st["concepts"] == 2])):
        rep.line("")
        rep.line(f"--- {title}: largest case-control differences (up to 15 of {len(x):,})")
        if len(x):
            table(rep, x.loc[x["diff"].abs().sort_values(ascending=False).index[:15]], size, mc)


def legend(rep, size):
    rep.line(f"Patients: {size['case']:,} cases, {size['control']:,} controls. Window [t0-15h, t0-3h), shorter for those who came later.")
    rep.line(f"Kept: at least {min_patients(size['case'], MIN_SUPPORT)} cases or {min_patients(size['control'], MIN_SUPPORT)} controls ({MIN_SUPPORT:.0%}). 1-{MAX_SIZE} intervals.")
    rep.line("A -> B = B started later than A; A + B = both started together. high / low = above / below what is expected.")
    rep.line("Columns: occ = mean occurrences per patient who has it; hours = mean duration (in cases; in controls if there are")
    rep.line("  too few cases). start cut / end cut = share of occurrences in which 2+ intervals start at the opening / end at")
    rep.line("  the closing of the window.")
    rep.line("Descriptive: the lists show the largest differences. They are not tested here, not adjusted for window length or")
    rep.line("severity. Which stories hold is in b02_stories.txt; the final proof is the TEST set.")
    rep.line("These patterns were found on ALL of TRAIN. For 07, mine again inside every CV fold.")


# ---------------------------------------------------------------- self-test
def fake(rng, n_case, n_ctrl, names, max_n=8):
    """Synthetic patients. Whole-hour times, so ties (meets, starts, equal ...) are common."""
    pts = pd.DataFrame({"subject_id": 1000 + rng.permutation(n_case + n_ctrl),
                        "group": ["case"] * n_case + ["control"] * n_ctrl, "win_start": -9.0})
    rows = []
    for sid, g in zip(pts["subject_id"], pts["group"]):
        for _ in range(rng.integers(0, max_n + (g == "case"))):
            s = rng.integers(-9, -3)
            rows.append((sid, names[rng.integers(len(names))], float(s), float(rng.integers(s + 1, -2))))
    iv = pd.DataFrame(rows, columns=["subject_id", "concept", "start_h", "end_h"]).drop_duplicates()
    return iv.sample(frac=1, random_state=1).reset_index(drop=True), pts


def selftest():
    def one(rows, order="exact", **k):
        iv = pd.DataFrame([(1, *r) for r in rows], columns=["subject_id", "concept", "start_h", "end_h"])
        pts = pd.DataFrame({"subject_id": [1], "group": ["case"], "win_start": [-9.0]})
        pat, feat = mine(iv, pts, support=1.0, order=order, **k)
        f = feat.set_index("pattern_id")
        return {key: (int(f.loc[i, "n_occ"]), round(float(f.loc[i, "mean_dur_h"]), 3)) for i, key in zip(pat["pattern_id"], pat["key"])}

    # 1  the seven Allen relations -> three
    for a, b, want in [((-9, -8), (-6, -5), "A,B:b"), ((-9, -8), (-8, -5), "A,B:b"), ((-9, -7), (-8, -5), "A,B:o"),
                       ((-9, -5), (-8, -5), "A,B:c"), ((-9, -4), (-8, -5), "A,B:c"), ((-9, -8), (-9, -5), "A,B:c"),
                       ((-9, -5), (-9, -5), "A,B:c"), ((-9, -5), (-9, -8), "B,A:c")]:
        got = [k for k in one([("A", *a), ("B", *b)]) if "," in k]
        assert got == [want], (a, b, got)
    # 2  worked by hand: a bolus twice before a pressor -> 2 occurrences, durations 6 and 3 h, mean 4.5
    got = one([("FLUID_BOLUS", -9, -8), ("FLUID_BOLUS", -6, -5), ("VASOPRESSOR", -4, -3)])
    assert got == {"FLUID_BOLUS:": (2, 1.0), "VASOPRESSOR:": (1, 1.0), "FLUID_BOLUS,FLUID_BOLUS:b": (1, 4.0),
                   "FLUID_BOLUS,VASOPRESSOR:b": (2, 4.5), "FLUID_BOLUS,FLUID_BOLUS,VASOPRESSOR:bbb": (1, 6.0)}, got
    # the latest end is not always the end of the last interval
    assert one([("A", -9, -3), ("B", -8, -7)])["A,B:c"] == (1, 6.0)
    # max_gap: a longer gap breaks the pair
    assert "A,B:b" not in one([("A", -9, -8), ("B", -5, -4)], max_gap_h=2) and "A,B:b" in one([("A", -9, -8), ("B", -6, -4)], max_gap_h=2)
    # only the start counts: overlap and containing are the same story; the same start is its own case
    assert one([("A", -9, -7), ("B", -8, -5)], "start").keys() == one([("A", -9, -5), ("B", -8, -7)], "start").keys() == {"A:", "B:", "A,B:b"}
    assert "A,B:c" in one([("A", -9, -7), ("B", -9, -5)], "start") and "A,B:b" in one([("A", -15, -14), ("B", -4, -3)], "start")
    # 3  support limit: exactly 10% is enough; patients without intervals stay in the denominator
    assert [min_patients(n, .1) for n in (425, 1109, 20, 30, 10)] == [43, 111, 2, 3, 1]
    pts = pd.DataFrame({"subject_id": range(60), "group": ["case"] * 20 + ["control"] * 40, "win_start": -9.0})
    iv = pd.DataFrame([(0, "A"), (1, "A"), (2, "B"), (20, "B"), (21, "B"), (22, "B"), (23, "D"), (24, "D"), (25, "D"), (26, "D")],
                      columns=["subject_id", "concept"]).assign(start_h=-9.0, end_h=-8.0)
    pat, _ = mine(iv, pts, support=.1)
    assert dict(zip(pat["key"], pat["frequent_in"])) == {"A:": "cases", "D:": "controls"}
    # 4  against the slow version: separate mining of each group, every pattern, count and duration
    rng = np.random.default_rng(7)
    names = ["HR_ABOVE", "HR_DEC", "MAP_BELOW", "SBP_WITHIN", "VASOPRESSOR"]
    longest = 0
    for rep_no in range(6):
        iv, pts = fake(rng, 25, 45, names, 14)
        drop, order = ("_WITHIN",) if rep_no % 2 else (), "exact" if rep_no < 3 else "start"
        slow = slow_all(iv, pts["subject_id"], drop, order=order)
        expect = {}
        for g, ids in pts.groupby("group")["subject_id"]:
            cnt = defaultdict(int)
            for sid in ids:
                for k in slow[sid]:
                    cnt[k] += 1
            expect[g] = {k for k, v in cnt.items() if v >= .1 * len(ids) - 1e-9}
        pat, feat = mine(iv, pts, drop, support=.1, order=order)
        assert set(pat["key"]) == expect["case"] | expect["control"] and pat["key"].is_unique
        longest = max(longest, pat["size"].max())
        same_features(feat, pat["key"], slow)
        where = {k: "both" if k in expect["case"] and k in expect["control"] else "cases" if k in expect["case"] else "controls" for k in pat["key"]}
        assert dict(zip(pat["key"], pat["frequent_in"])) == where
        # 5  given patterns in new patients (held-out fold), also a selection without its beginnings
        iv2, new = fake(rng, 15, 15, names)
        chosen = pat.loc[pat["size"] >= 2, "key"].sample(frac=.3, random_state=rep_no).tolist() + ["NOT_THERE:"]
        same_features(count_patterns(iv2, new, chosen, order=order), chosen, slow_all(iv2, new["subject_id"], order=order))
    assert longest == 5, "test data has no long patterns"
    # 6  stories
    yes = ["BP_DEC,HR_INC:b", "BP_DEC,HR_INC,URINE_BELOW:ccc", "BP_DEC,BP_BELOW,HR_INC:cbb"]
    no = ["BP_DEC,HR_INC:c", "BP_DEC,BP_BELOW:b", "HR_ABOVE:", "BP_DEC,BP_BELOW,HR_INC:bcc"]
    assert all(map(is_story, yes)) and not any(map(is_story, no))
    assert in_words("HR_INC,SPO2_INC,BP_BELOW:bbc") == "HR rises -> SPO2 rises + BP low"
    print("b01 self-test passed (synthetic data).", flush=True)


# ---------------------------------------------------------------- real data
def load_intervals(paths, arm, width, pts):
    iv = pd.read_parquet(paths["data_local"] / f"a_intervals_{arm}_{width}.parquet")
    chk = iv.drop_duplicates("subject_id").merge(pts, on="subject_id", how="left", suffixes=("", "_train"))
    assert chk["group_train"].notna().all(), "a patient outside TRAIN is in the interval table"
    assert (chk["group"] == chk["group_train"]).all(), "group differs from the cohort file"
    assert (iv["end_h"] > iv["start_h"]).all() and not iv.duplicated(["subject_id", "concept", "start_h", "end_h"]).any()
    assert not iv["concept"].str.contains("[,:]").any()
    assert set(iv["concept"].map(variable_of)) <= set(c.CONCEPTS), "something besides the six concepts is in the table: run a03 again"
    return iv


def check_real(iv, pts, pat, feat):
    """Single concepts against a direct count of the table; random patients against the slow version."""
    direct = iv.groupby(["concept", "group"])["subject_id"].nunique().unstack(fill_value=0)
    for r in pat[pat["size"] == 1].itertuples():
        assert (r.n_case, r.n_control) == tuple(direct.loc[r.key[:-1], ["case", "control"]]), r.key
    ids = pts["subject_id"].sample(min(SPOT_CHECK_N, len(pts)), random_state=1).tolist()
    same_features(feat, pat["key"], slow_all(iv, ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="only the self-test, no patient data")
    only_test = ap.parse_args().selftest
    selftest()
    if only_test:
        return
    paths, mc = c.load_paths()
    out = paths["reports"] / "5_karmalego"
    out.mkdir(parents=True, exist_ok=True)
    pts = c.load_train(paths)
    size = pts["group"].value_counts().to_dict()
    rep = c.Report(out / "b01_karmalego.txt", "b01 – KarmaLego patterns (TRAIN only)", mc)
    legend(rep, size)
    res, w = {}, c.MAIN_WIDTH
    for arm in c.ARMS:
        t = time.time()
        iv = load_intervals(paths, arm, w, pts)
        pat, feat = mine(iv, pts)
        seconds = time.time() - t
        check_real(iv, pts, pat, feat)
        pat = describe(pat, size)
        pat.to_parquet(paths["data_local"] / f"b_patterns_{arm}_{w}.parquet", index=False)
        feat.to_parquet(paths["data_local"] / f"b_features_{arm}_{w}.parquet", index=False)
        share_csv(pat, out / f"b01_patterns_{arm}_{w}.csv", mc)
        res[arm] = pat
        print(f"Arm {arm}: {len(pat):,} patterns, {int(pat['story'].sum()):,} stories, search {seconds:.1f} s, checks passed", flush=True)
        report_arm(rep, arm, pat, feat, pts, size, mc)
    p, f = (set(res[a].loc[res[a]["story"].astype(bool), "key"]) for a in "PF")
    rep.h("Arm P and arm F: the same stories?")
    rep.line(f"in both {len(p & f):,} | only P {len(p - f):,} | only F {len(f - p):,}")
    rep.line("")
    rep.line(f"Checks passed in both arms: TRAIN only; only the six concepts; single concepts equal a direct count; {SPOT_CHECK_N} random")
    rep.line("patients equal the slow independent version (every combination of intervals).")
    rep.save()
    print("\nDone. Share ONLY the files in reports/5_karmalego/.")


if __name__ == "__main__":
    main()

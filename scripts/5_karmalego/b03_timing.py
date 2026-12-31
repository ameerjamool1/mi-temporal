"""
b03 – WHEN do the steps of a pattern happen? For the 15 patterns that hold, in the injured TRAIN patients who had them.
"1 -> 2" means only that 2 STARTED later. Here: how many hours later, how long every step lasts, and whether step 1 was
still going on when step 2 started. Nothing is chosen or tested; it describes the patterns of s03.
Of every patient the first occurrence is taken: the earliest step 1, then the earliest step 2 that starts after it, ...

Output: reports/5_karmalego/b03_timing.txt (aggregate, OK to share).   Press Run (self-test first).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "4_abstraction")]
import a_common as c  # noqa: E402
import b01_karmalego as b  # noqa: E402


def first(rows, con):
    """rows: {concept: [(start, end), ...]} of one patient -> (start, end) of every step, or None"""
    def go(j, after):
        if j == len(con):
            return []
        for s, e in sorted(rows.get(con[j], [])):
            if s > after + 1e-9:
                rest = go(j + 1, s)
                if rest is not None:
                    return [(s, e), *rest]
        return None
    return go(0, -np.inf)


def selftest():
    r = {"A": [(-14, -12), (-6, -5)], "B": [(-15, -14.5), (-13, -9)], "C": [(-4, -3)]}
    assert first(r, ["A", "B", "C"]) == [(-14, -12), (-13, -9), (-4, -3)] and first(r, ["C", "A"]) is None and first(r, ["B", "A"]) == [(-15, -14.5), (-14, -12)]
    print("b03 self-test passed (synthetic data).", flush=True)


def main():
    selftest()
    if "--selftest" in sys.argv:
        return
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    pts = c.load_train(paths)
    ids = set(pts.loc[pts["group"] == "case", "subject_id"])
    t = pd.read_csv(loc / "s03_stories.csv")
    t = t[(t["verdict"] == "HOLDS") & (t["range"] == c.MAIN_WIDTH)].sort_values(["arm", "high_p"]).drop_duplicates("key")
    rep = c.Report(paths["reports"] / "5_karmalego" / "b03_timing.txt", "b03 – When do the steps of the patterns happen? (injured TRAIN patients)", mc)
    rep.line("start = hours after the start of step 1; lasts = hours; median (a quarter - three quarters).")
    for arm in t["arm"].unique():
        iv = pd.read_parquet(loc / f"a_intervals_{arm}_{c.MAIN_WIDTH}.parquet")
        iv = iv[iv["subject_id"].isin(ids)]
        by = {s: {k: list(zip(h["start_h"], h["end_h"])) for k, h in g.groupby("concept")} for s, g in iv.groupby("subject_id")}
        for r in t[t["arm"] == arm].itertuples():
            con = list(b.split_key(r.key)[0])
            x = np.array([q for q in (first(v, con) for v in by.values()) if q is not None], float)
            rep.h(f"{b.in_words(r.key)}   [{c.ARMS[arm]}]")
            if len(x) < mc:
                rep.line(f"fewer than {mc} patients")
                continue
            q = lambda v: f"{np.median(v):5.1f} ({np.quantile(v, .25):.1f} - {np.quantile(v, .75):.1f})"  # noqa: E731
            rep.line(f"{len(x)} patients. Step 1 starts {q(-x[:, 0, 0])} hours before the troponin test.")
            for j, name in enumerate(con):
                line = f"  {j + 1}. {b.in_words(name + ':'):<14} start {q(x[:, j, 0] - x[:, 0, 0])}   lasts {q(x[:, j, 1] - x[:, j, 0])}"
                if j:
                    n = int((x[:, j - 1, 1] > x[:, j, 0] + 1e-9).sum())
                    m = len(x) - n
                    line += f"   step {j} still going on: " + (f"{100 * n / len(x):.0f}%" if n >= mc and m >= mc else "<10 patients" if n < mc else "almost always")
                rep.line(line)
    rep.save()


if __name__ == "__main__":
    main()

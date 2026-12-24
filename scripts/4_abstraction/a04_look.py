"""
a04 – LOOK: one page with the distributions, the ranges and the peer groups (TRAIN only, aggregate).

  1  Distribution of every variable in the window, cases vs controls, with the fixed range (arm F).
     Share of patients: a patient with n values gives each of them weight 1/n.
  2  Personal ranges (arm P) by admission reason, against the fixed range.
  3  How many similar controls each patient has.
Bins / rows with fewer than 10 patients are left out.

Inputs : data_local/{cohort.csv, split.csv, clean_window.parquet, a_ranges.parquet,
         x10_peer_groups.parquet, similarity_features.parquet}
Output : reports/4_abstraction/a04_look.html (opens in the browser)
Run from the project folder:  python scripts/4_abstraction/a04_look.py
"""
import base64
import io
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import a_common as c  # noqa: E402

CASE, CTRL, BAND = "#f47230", "#257de0", "#ececec"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
UNIT = {"SHOCK_INDEX": "HR / SBP", "URINE": "ml/h", "HR": "bpm", "MAP": "mmHg", "SBP": "mmHg", "DBP": "mmHg", "RR": "/min", "SpO2": "%", "Temp": "°C",
        "Hb": "g/dL", "Lactate": "mmol/L"}
STEP = {"SHOCK_INDEX": .1, "URINE": 25, "HR": 5, "MAP": 4, "SBP": 6, "DBP": 4, "RR": 2, "SpO2": 1, "Temp": .25, "Hb": .75, "Lactate": .5}
VARS = [v for v in c.VARIABLES if v not in c.YES_NO]
WHOLE = {"HR", "MAP", "SBP", "DBP", "RR", "SpO2"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF})


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def grid_axes(n, height):
    rows = -(-n // 2)
    fig, axs = plt.subplots(rows, 2, figsize=(11, height * rows))
    axs = np.ravel(axs)
    for a in axs[n:]:
        a.set_visible(False)
    return fig, axs


def fig_distributions(wv, pts, fixed, mc):
    wv = wv.merge(pts[["subject_id", "group"]], on="subject_id")
    fig, axs = grid_axes(len(VARS), 2.7)
    for ax, var in zip(axs, VARS):
        x, st = wv[wv["variable"] == var], STEP[var]
        lo, hi = fixed.loc[var]
        ax.axvspan(lo, hi, color=BAND, lw=0)
        for g, col in (("control", CTRL), ("case", CASE)):
            q = x[x["group"] == g]
            w = 1 / q.groupby("subject_id")["value"].transform("size") / q["subject_id"].nunique()
            b = (np.floor(q["value"] / st + 1e-9) * st).round(4)
            h = pd.DataFrame({"b": b, "w": w * 100, "s": q["subject_id"]}).groupby("b").agg(w=("w", "sum"), n=("s", "nunique"))
            h = h[h["n"] >= mc]["w"]
            if h.empty:
                continue
            h = h.reindex(np.round(np.arange(h.index.min(), h.index.max() + st / 2, st), 4))
            mid = (st - 1) / 2 if var in WHOLE else st / 2          # whole numbers sit on their own value
            ax.plot(h.index + mid, h.to_numpy(), color=col, lw=2, label=g + "s", solid_capstyle="round")
        ax.set_ylim(0)
        ax.set_title(f"{var} ({UNIT[var]})   fixed range {lo:.1f} – {hi:.1f}", loc="left", fontsize=10.5, weight="bold")
        ax.set_ylabel("% of patients' values")
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.set_axisbelow(True)
        clean(ax)
    h, l = axs[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=BAND))
    fig.tight_layout(h_pad=1.8)
    fig.legend(h, l + ["fixed range"], loc="lower left", bbox_to_anchor=(.03, 1), ncol=3, frameon=False)
    return png(fig)


def fig_ranges(rng, reason, fixed, mc):
    p = rng[rng["arm"] == "P"].assign(reason=lambda d: d["subject_id"].map(reason))
    size = p.drop_duplicates("subject_id")["reason"].value_counts()
    order = list(size[size >= mc].index[::-1])
    fig, axs = grid_axes(len(VARS), 2.7)
    for ax, var in zip(axs, VARS):
        m = p[p["variable"] == var].groupby("reason")[["lo", "hi"]].median()
        ax.axvspan(*fixed.loc[var], color=BAND, lw=0)
        for i, r in enumerate(order):
            a, b = m.loc[r]
            ax.plot([a, b], [i, i], color=CTRL, lw=2, marker="o", ms=7, mec=SURF, mew=1.5)
            ax.annotate(f"{a:.1f}", (a, i), (-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK2)
            ax.annotate(f"{b:.1f}", (b, i), (8, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK2)
        lo, hi = min(m["lo"].min(), fixed.loc[var, "lo"]), max(m["hi"].max(), fixed.loc[var, "hi"])
        ax.set_xlim(lo - .17 * (hi - lo), hi + .17 * (hi - lo))
        ax.set_yticks(range(len(order)), [f"{r} ({size[r]:,})" for r in order], fontsize=9)
        ax.set_ylim(-.6, len(order) - .4)
        ax.set_title(f"{var} ({UNIT[var]})", loc="left", fontsize=10.5, weight="bold")
        clean(ax)
    fig.tight_layout(h_pad=1.8)
    return png(fig)


def fig_groups(groups, mc):
    n = groups["control_ids"].apply(len)
    k = pd.cut(n, [0, 15, 17, 19, 21, 23, 25, 1000], labels=["15", "16–17", "18–19", "20–21", "22–23", "24–25", "26+"]).value_counts(sort=False)
    k = k[k >= mc]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    b = ax.bar(k.index.astype(str), k.to_numpy(), width=.6, color=CTRL)
    ax.bar_label(b, [f"{v:,}" for v in k], padding=3, color=INK2)
    ax.set_yticks([])
    ax.set_xlabel("similar controls in the patient's group")
    ax.set_ylabel("patients")
    clean(ax)
    return png(fig)


def main():
    paths, mc = c.load_paths()
    loc = paths["data_local"]
    pts = c.load_train(paths)
    wv = c.window_values(c.load_measurements(paths, pts), pts)
    rng = pd.read_parquet(loc / "a_ranges.parquet")
    rng = rng[rng["width"] == c.MAIN_WIDTH]
    groups = pd.read_parquet(loc / "x10_peer_groups.parquet")
    feat = pd.read_parquet(loc / "similarity_features.parquet", columns=["subject_id", "admission_reason"])
    reason = feat.drop_duplicates("subject_id").set_index("subject_id")["admission_reason"]
    fixed = rng[rng["arm"] == "F"].groupby("variable")[["lo", "hi"]].first()
    P = rng[rng["arm"] == "P"].groupby("variable")
    q = pd.DataFrame({"a": P["lo"].quantile(.1), "b": P["lo"].median(), "c": P["lo"].quantile(.9),
                      "d": P["hi"].quantile(.1), "e": P["hi"].median(), "f": P["hi"].quantile(.9)})
    rows = "".join(f"<tr><th>{v} <small>{UNIT[v]}</small></th><td>{fixed.lo[v]:.1f} – {fixed.hi[v]:.1f}</td>"
                   f"<td>{q.b[v]:.1f} – {q.e[v]:.1f}</td><td>{q.a[v]:.1f} to {q.c[v]:.1f}</td><td>{q.d[v]:.1f} to {q.f[v]:.1f}</td></tr>"
                   for v in VARS)
    n = pts["group"].value_counts()
    html = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Distributions, ranges and peer groups</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1040px;margin:32px auto;padding:0 20px;background:{SURF};color:{INK}}}
h1{{font-size:26px}}h2{{font-size:20px;margin-top:44px}}p{{max-width:760px}}img{{width:100%;height:auto}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{padding:7px 18px 7px 0;text-align:left;border-bottom:1px solid {GRID}}}
small{{color:{INK2};font-weight:400}}</style>
<h1>Distributions, ranges and peer groups</h1>
<p>TRAIN: {n['case']:,} cases, {n['control']:,} controls. Window [t0−9h, t0−3h). Aggregate only; fewer than {mc} patients = not shown.</p>
<h2>1. Ranges</h2><p>Fixed = one range for everyone (arm F). Personal = from each patient's similar controls (arm P).
The last two columns show how much the personal limits differ between patients (10th to 90th percentile of patients).</p>
<table><tr><th></th><th>Fixed</th><th>Personal, median</th><th>Personal lower limit</th><th>Personal upper limit</th></tr>{rows}</table>
<h2>2. Distributions</h2><p>Every patient counts equally. Grey = the fixed range (10th–90th percentile of the controls).
Outside the grey area = BELOW or ABOVE in arm F.</p>{fig_distributions(wv, pts, fixed, mc)}
<h2>3. Personal ranges by admission reason</h2><p>Blue = median personal lower and upper limit of the patients with that
reason (number of patients in brackets). Grey = the fixed range.</p>{fig_ranges(rng, reason, fixed, mc)}
<h2>4. Peer groups</h2><p>Each patient is compared with controls of the same sex, age ±10 years and same admission reason, the
15 most similar (ties included). With fewer than 15 such controls the group is completed by sex and age.</p>{fig_groups(groups, mc)}
</html>"""
    out = paths["rep"] / "a04_look.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved {out}")
    webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()

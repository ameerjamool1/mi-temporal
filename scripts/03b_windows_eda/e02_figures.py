"""
e02 – EDA FIGURES for the presentation (chat 03b, step 4c)

Figures (PNG, English) -> figures/03b_windows_eda/
  e02_fig1_flow.png          cohort flow diagram (numbers from reports/01_cohort.txt)        whole cohort
  e02_fig2_coverage.png      % patients with >= 1 value in the primary window, per variable   whole cohort (coverage only)
  e02_fig3_distributions.png measured values in the primary window + rulebook threshold      TRAIN only
  e02_fig4_abnormal.png      % patients with each abnormal state (rulebook rule) in the window TRAIN only
Report: reports/03b_windows_eda/e02_figures.txt – the numbers behind figures 2 and 4 (table view). OK to share.

Primary window = [t0-6h, t0). Abnormal state (figure 4), a first look before the real abstraction step:
  HR, MAP, SBP, SpO2, RR, Shock Index: >= 2 consecutive measurements beyond the threshold, <= 2h apart (D2)
  Temperature, Hb, lactate (states): >= 1 value beyond the threshold that is valid inside the window
     (validity: Temp 5h, Hb 24h, lactate 12h, so values measured up to that long before the window count)
  Shock Index = HR / SBP at times when both were charted.
Thresholds come from rules/rules.csv (SBP <= 100 and RR >= 22 are inclusive, as in the rulebook).

Run from the project folder (~1 min):  python scripts/03b_windows_eda/e02_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.io_mimic import load_local  # noqa: E402
from src.report import Report  # noqa: E402

PART = "03b_windows_eda"
NAME = "e02_figures"

# palette (validated reference palette, light mode): slot 1 blue = controls, slot 2 orange = cases
C_CTL, C_CASE = "#257de0", "#f47230"
INK, INK2, GRID, BOX = "#191919", "#666666", "#e6e6e6", "#f5f5f5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

UNITS = {"HR": "bpm", "MAP": "mmHg", "SBP": "mmHg", "SpO2": "%", "RR": "/min", "Temp": "°C",
         "Hb": "g/dL", "Lactate": "mmol/L"}
VARS = list(UNITS)
VALIDITY_H = {"Temp": 5, "Hb": 24, "Lactate": 12}
INCLUSIVE = {"R2", "R6"}


def pc(k, n, mc=10):
    return f"<{mc} / {n:,}" if 0 < k < mc else f"{k:,} / {n:,} ({100 * k / n:.1f}%)"


def legend(ax, **kw):
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_CASE), plt.Rectangle((0, 0), 1, 1, color=C_CTL)],
              labels=["Cases", "Controls"], frameon=False, labelcolor=INK, **kw)


# =============================================================================
# figure 1 – flow diagram (aggregate numbers, reports/01_cohort.txt)
# =============================================================================
FLOW = {
    "tests": "458,297 troponin T tests\n115,610 patients (MIMIC-IV 3.1)",
    "icu": "62,768 tests inside a real ICU stay\n22,973 patients",
    "cand": ("Candidates (rules 1–4)", ["Type 1: 317", "Type 2: 2,176", "Controls: 2,436"]),
    "excl": ["a  Cardiac surgery              16 | 186 | 80",
             "b  Acute MI principal diagnosis 12 | 482 | <10",
             "c  Angiography / PCI ≤ t0       30 | 173 | 39",
             "d  Troponin already abnormal    34 | 516 | 0",
             "e  Other cardiac / aortic dx    23 | 94 | 176",
             "f  Cardiac complaint (note)    <10 | 41 | 84",
             "g  Cardiac complaint (ED)      <10 | 16 | 28",
             "h  Chronic dialysis            <10 | 76 | 17",
             "6  < 6 h in ICU before t0       18 | 56 | 158"],
    "final": ["Type 1 cases\n172", "Type 2 cases\n536", "Controls\n1,849"],
}


def box(ax, x, y, w, h, text, fc=BOX, ec=INK2, fs=10, weight="normal", ha="center", family=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1))
    tx = x if ha == "center" else x - w / 2 + 0.015
    ax.text(tx, y, text, ha=ha, va="center", fontsize=fs, color=INK, weight=weight, family=family)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))


def fig_flow(path):
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    xc = 0.27
    box(ax, xc, 0.92, 0.40, 0.09, FLOW["tests"])
    arrow(ax, xc, 0.875, xc, 0.815)
    box(ax, xc, 0.77, 0.40, 0.09, FLOW["icu"])
    arrow(ax, xc, 0.725, xc, 0.665)
    title, items = FLOW["cand"]
    box(ax, xc, 0.60, 0.40, 0.13, title + "\n" + "   ".join(items))
    arrow(ax, xc, 0.535, xc, 0.215)
    ax.annotate("", xy=(0.52, 0.38), xytext=(xc, 0.38), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ex = "Excluded (type 1 | type 2 | controls)\n\n" + "\n".join(FLOW["excl"])
    box(ax, 0.75, 0.38, 0.46, 0.40, ex, fs=9, ha="left", family="DejaVu Sans Mono")
    for i, (t, c) in enumerate(zip(FLOW["final"], [C_CASE, C_CASE, C_CTL])):
        x = 0.12 + i * 0.15
        ax.add_patch(FancyBboxPatch((x - 0.065, 0.10), 0.13, 0.10, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    fc="white", ec=c, lw=2))
        ax.text(x, 0.15, t, ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
    ax.text(xc, 0.045, "Final cohort: 708 cases / 1,849 controls", ha="center", fontsize=11, color=INK, weight="bold")
    ax.set_title("Cohort selection", loc="left", fontsize=14, color=INK, weight="bold")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# window helpers
# =============================================================================
def in_primary(m):
    return (m["hours_before_t0"] > 0) & (m["hours_before_t0"] <= 6)


def rule_mask(v, rule, values):
    a = float(rule["anchor"])
    inc = rule["id"] in INCLUSIVE
    if rule["direction"] == "below":
        return values <= a if inc else values < a
    return values >= a if inc else values > a


def d2_patients(x, rule):
    """Patients with >= 2 consecutive measurements beyond the threshold, <= 2h apart."""
    x = x.sort_values(["subject_id", "charttime"])
    bad = rule_mask(None, rule, x["value"])
    prev_bad = bad.groupby(x["subject_id"]).shift(fill_value=False)
    gap = x.groupby("subject_id")["charttime"].diff() <= pd.Timedelta(hours=2)
    return set(x.loc[bad & prev_bad & gap, "subject_id"])


# =============================================================================
def main():
    cfg = load_config()
    loc = cfg["paths"]["data_local"]
    fdir = cfg["paths"]["figures"] / PART
    rdir = cfg["paths"]["reports"] / PART
    fdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    mc = cfg["report"]["min_cell"]
    rep = Report(rdir / f"{NAME}.txt", "e02 – NUMBERS BEHIND THE EDA FIGURES (aggregate)", mc)

    co = pd.read_csv(loc / "cohort.csv")
    m = load_local(loc / "clean_window")
    if m is None:
        sys.exit("clean_window not found – run q01_clean.py first.")
    if not (loc / "split.csv").exists():
        sys.exit("split.csv not found – run e00_split.py first.")
    sp = pd.read_csv(loc / "split.csv")
    rules = pd.read_csv(ROOT / "rules" / "rules.csv")
    grp = co.set_index("subject_id")["group"]

    # ---- figure 1
    fig_flow(fdir / "e02_fig1_flow.png")

    # ---- figure 2: coverage (whole cohort)
    w = m[in_primary(m)]
    cov = {}
    for v in VARS:
        if v in VALIDITY_H:
            ids = set(m.loc[(m["variable"] == v) & (m["hours_before_t0"] > 0)
                            & (m["hours_before_t0"] <= 6 + VALIDITY_H[v]), "subject_id"])
            label = f"{v} (valid ≤ {VALIDITY_H[v]}h)"
        else:
            ids = set(w.loc[w["variable"] == v, "subject_id"])
            label = v
        cov[label] = {g: grp.index[(grp == g)].isin(ids).sum() for g in ("case", "control")}
    n = {g: int((grp == g).sum()) for g in ("case", "control")}
    rep.h("FIGURE 2 – patients with >= 1 value in [t0-6h, t0) (whole cohort)")
    for lab, d in cov.items():
        rep.line(f"   {lab:<24} cases {pc(d['case'], n['case'], mc):>24} | controls {pc(d['control'], n['control'], mc):>26}")

    labels = list(cov)[::-1]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    h = 0.36
    for off, g, c in [(h / 2 + 0.02, "case", C_CASE), (-h / 2 - 0.02, "control", C_CTL)]:
        ks = [cov[l][g] for l in labels]
        vals = [0 if 0 < k < mc else 100 * k / n[g] for k in ks]
        ax.barh(y + off, vals, height=h, color=c)
        for yy, vv, k in zip(y + off, vals, ks):
            ax.text(vv + 0.8, yy, "<10" if 0 < k < mc else f"{vv:.0f}%", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 108)
    ax.set_xlabel("% of patients")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Data coverage in the primary window [t0−6h, t0)", loc="left", fontsize=13, color=INK, weight="bold", pad=28)
    legend(ax, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.savefig(fdir / "e02_fig2_coverage.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- TRAIN only from here
    train = set(sp.loc[sp["split"] == "train", "subject_id"])
    mt = m[m["subject_id"].isin(train)].copy()
    mt["group"] = mt["subject_id"].map(grp)
    wt = mt[in_primary(mt)]
    nt = {g: int(grp[grp.index.isin(train)].eq(g).sum()) for g in ("case", "control")}

    # ---- figure 3: distributions
    thr = {}
    for _, r in rules.iterrows():
        thr.setdefault(r["variable"], []).append(float(r["anchor"]))
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, v in zip(axes.ravel(), VARS):
        src = wt if v not in VALIDITY_H else mt[(mt["hours_before_t0"] > 0) & (mt["hours_before_t0"] <= 6)]
        x = src[src["variable"] == v]
        if x.empty:
            ax.set_visible(False)
            continue
        lo, hi = x["value"].quantile([0.005, 0.995])
        if v == "SpO2":
            lo = max(lo, 80)
        if (x["value"] % 1 == 0).mean() > 0.9:  # integer-charted (HR, RR, SpO2, BP): bins on whole numbers
            step = max(1, int(np.ceil((hi - lo) / 40)))
            bins = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + step, step)
        else:
            bins = np.linspace(lo, hi, 40)
        for g, c in [("control", C_CTL), ("case", C_CASE)]:
            vals = x.loc[x["group"] == g, "value"].clip(lo, hi)
            if len(vals) >= mc:
                ax.hist(vals, bins=bins, density=True, histtype="step", lw=2, color=c)
        for t in thr.get(v, []):
            ax.axvline(t, color=INK2, lw=1, ls="--")
            ax.text(t, ax.get_ylim()[1] * 0.97, f" {t:g}", color=INK2, fontsize=8, va="top")
        ax.set_title(f"{v} ({UNITS[v]})", loc="left", fontsize=10.5, color=INK)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    legend(axes[0, 0], loc="upper left", fontsize=8.5)
    fig.suptitle("Measured values in [t0−6h, t0) – training set; dashed = rulebook threshold",
                 x=0.01, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout()
    fig.savefig(fdir / "e02_fig3_distributions.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- figure 4: abnormal states (train)
    si = (wt[wt["variable"].isin(["HR", "SBP"])]
          .pivot_table(index=["subject_id", "charttime"], columns="variable", values="value", aggfunc="median")
          .dropna())
    si = pd.DataFrame({"subject_id": si.index.get_level_values(0), "charttime": si.index.get_level_values(1),
                       "value": (si["HR"] / si["SBP"]).values})
    res = []
    for _, r in rules.iterrows():
        v = r["variable"]
        sym = "≤" if r["id"] == "R2" else "≥" if r["id"] == "R6" else "<" if r["direction"] == "below" else ">"
        label = f"{r['id']} {v} {sym} {float(r['anchor']):g}"
        if v == "ShockIndex":
            ids = d2_patients(si, r)
        elif v in VALIDITY_H:
            x = mt[(mt["variable"] == v) & (mt["hours_before_t0"] > 0) & (mt["hours_before_t0"] <= 6 + VALIDITY_H[v])]
            ids = set(x.loc[rule_mask(v, r, x["value"]), "subject_id"])
        else:
            ids = d2_patients(wt[wt["variable"] == v], r)
        k = {g: int(grp[grp.index.isin(train) & grp.index.isin(ids)].eq(g).sum()) for g in ("case", "control")}
        res.append((label, k["case"], k["control"]))
    rep.h(f"FIGURE 4 – patients with each abnormal state in [t0-6h, t0) (TRAIN: {nt['case']} cases / {nt['control']} controls)")
    rep.line("   (D2 = >= 2 consecutive measurements beyond the threshold <= 2h apart; Temp/Hb/lactate = valid value)")
    for lab, kc, kk in res:
        rep.line(f"   {lab:<22} cases {pc(kc, nt['case'], mc):>22} | controls {pc(kk, nt['control'], mc):>24}")

    fig, ax = plt.subplots(figsize=(9, 6))
    labels = [r[0] for r in res][::-1]
    y = np.arange(len(labels))
    h = 0.36
    for off, idx, g, c in [(h / 2 + 0.02, 1, "case", C_CASE), (-h / 2 - 0.02, 2, "control", C_CTL)]:
        vals = [0 if 0 < r[idx] < mc else 100 * r[idx] / nt[g] for r in res][::-1]
        ax.barh(y + off, vals, height=h, color=c)
        for yy, vv, r in zip(y + off, vals, res[::-1]):
            k = r[idx]
            ax.text(vv + 0.6, yy, "<10" if 0 < k < mc else f"{vv:.0f}%", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, labels)
    ax.set_xlabel("% of patients (training set)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(100 * max(r[1] / nt["case"], r[2] / nt["control"]) for r in res) * 1.15 + 1)
    ax.set_title("Abnormal states in [t0−6h, t0) – rulebook thresholds", loc="left", fontsize=13, color=INK,
                 weight="bold", pad=28)
    legend(ax, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.savefig(fdir / "e02_fig4_abnormal.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    rep.line("")
    rep.line("Figures saved in figures/03b_windows_eda/ (e02_fig1 … e02_fig4). Figures 3–4 use the TRAINING set only.")
    rep.save()


if __name__ == "__main__":
    main()

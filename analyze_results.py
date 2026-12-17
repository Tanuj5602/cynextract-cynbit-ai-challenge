#!/usr/bin/env python3
"""Bootstrap CIs (resampling *documents*, since fields in one document are not
independent) and the report figures. Reads results/field_records.csv + metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
M = json.load(open(RES / "metrics.json"))
THR = M["config"]["threshold"]
df = pd.read_csv(RES / "field_records.csv")
df["auto"] = df["p"] >= THR

# validated default palette (light mode) - slots 1-4, fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white"})


def per_doc(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("id")
    out = pd.DataFrame({
        "n": g.size(), "correct": g["correct"].sum(), "auto": g["auto"].sum(),
        "auto_correct": g.apply(lambda x: (x.auto & x.correct).sum(), include_groups=False),
        "silent": g.apply(lambda x: (x.auto & ~x.correct).sum(), include_groups=False),
        "stp": g.apply(lambda x: bool(x.auto.all() and x.check_ok.all()), include_groups=False),
        "exact": g["correct"].all()})
    out["stp_exact"] = out.stp & out.exact
    return out


def boot(d: pd.DataFrame, B: int = 2000, seed: int = 0) -> dict:
    pdoc = per_doc(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pdoc), (B, len(pdoc)))
    a = pdoc.to_numpy(dtype=float)
    cols = {c: i for i, c in enumerate(pdoc.columns)}
    S = a[idx].sum(axis=1)                                  # B x cols
    metrics = {
        "field_accuracy": S[:, cols["correct"]] / S[:, cols["n"]],
        "auto_coverage": S[:, cols["auto"]] / S[:, cols["n"]],
        "auto_precision": S[:, cols["auto_correct"]] / np.maximum(S[:, cols["auto"]], 1),
        "silent_error_rate": S[:, cols["silent"]] / S[:, cols["n"]],
        "stp_rate": S[:, cols["stp"]] / len(pdoc),
        "stp_exact_of_stp": S[:, cols["stp_exact"]] / np.maximum(S[:, cols["stp"]], 1),
    }
    pt = {"field_accuracy": a[:, cols["correct"]].sum() / a[:, cols["n"]].sum(),
          "auto_coverage": a[:, cols["auto"]].sum() / a[:, cols["n"]].sum(),
          "auto_precision": a[:, cols["auto_correct"]].sum() / max(a[:, cols["auto"]].sum(), 1),
          "silent_error_rate": a[:, cols["silent"]].sum() / a[:, cols["n"]].sum(),
          "stp_rate": a[:, cols["stp"]].mean(),
          "stp_exact_of_stp": a[:, cols["stp_exact"]].sum() / max(a[:, cols["stp"]].sum(), 1)}
    return {k: {"point": float(pt[k]), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
            for k, v in metrics.items()}


seen, unseen = df[df.seen], df[~df.seen]
CI = {"seen": boot(seen), "unseen": boot(unseen)}
for lvl in ("digital", "clean", "noisy", "poor"):
    CI[f"seen_{lvl}"] = boot(seen[seen.level == lvl])
json.dump(CI, open(RES / "confidence_intervals.json", "w"), indent=1)


def label(ax, x, y, s, color=INK, dx=0, dy=0, ha="left", **kw):
    ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", color=color,
                fontsize=9, **kw)


def finish(fig, name, note=None):
    if note:
        fig.text(0.01, -0.08 if name.startswith("fig4") else -0.035, note, fontsize=7.5, color=INK2, va="top")
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---- Fig 1: precision vs coverage -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for key, col, nm in (("pr_curve_ocr_seen", ORANGE, "OCR confidence only"),
                     ("pr_curve_calibrated_seen", BLUE, "Learned confidence (before hard rules)")):
    pts = sorted(M[key])
    ax.plot([p[0] * 100 for p in pts], [p[1] * 100 for p in pts], color=col, lw=2, label=nm)
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
pc = sorted(M["pr_curve_calibrated_seen"]); po = sorted(M["pr_curve_ocr_seen"])
ax.set_xlabel("Share of fields auto-approved (%)")
ax.set_ylabel("Precision of auto-approved fields (%)")
ax.set_ylim(96, 100.4)
ax.set_xlim(40, 101)
op = M["seen"]
ax.scatter([op["coverage"] * 100], [op["auto_precision"] * 100], s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=5)
label(ax, op["coverage"] * 100, op["auto_precision"] * 100, f"shipped operating point (with hard rules): {op['coverage']:.0%} auto, {op['auto_precision']:.1%} precise",
      INK, dx=6, dy=-18, ha="right")
ax.set_title("Auto-approved fields stay about 99.5% precise up to ~90% automation", loc="left", fontsize=11, fontweight="bold")
finish(fig, "fig1_precision_coverage.png", "Test split, seen layouts (A-C), 1,008 fields. Fields with no extracted value are excluded from the curves.")

# ---- Fig 2: accuracy & auto-approval by scan quality, seen vs unseen layouts -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
lv = ["digital", "clean", "noisy", "poor"]
for ax, (nm, d) in zip(axes, (("Seen layouts (A-C)", seen), ("Unseen layout (D)", unseen))):
    acc = [d[d.level == l].correct.mean() * 100 for l in lv]
    cov = [d[d.level == l].auto.mean() * 100 for l in lv]
    x = np.arange(4)
    b1 = ax.bar(x - .2, acc, .38, color=BLUE)
    b2 = ax.bar(x + .2, cov, .38, color=ORANGE)
    for xs, vals in ((x - .2, acc), (x + .2, cov)):
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [l.capitalize() for l in lv])
    ax.set_title(nm, loc="left", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("%")
fig.legend([b1, b2], ["Field accuracy (best guess)", "Auto-approved share"], frameon=False, loc="lower center",
           ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Accuracy holds up to noisy scans; the system hands over what it cannot read", x=0.01, ha="left",
             fontsize=11, fontweight="bold")
fig.tight_layout()
finish(fig, "fig2_by_quality.png", "Test split. Layout D was never used to build or tune anything.")

# ---- Fig 3: ablation of candidate methods ---------------------------------------------------------
abl = M["ablation_methods_seen"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
names, vals = list(abl.keys())[::-1], [v * 100 for v in list(abl.values())[::-1]]
ax.barh(names, vals, color=BLUE, height=.55)
for i, v in enumerate(vals):
    ax.text(v + .6, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_xlim(50, 100)
ax.set_xlabel("Field accuracy, seen layouts (%)")
ax.grid(axis="y", visible=False)
ax.set_title("Every evidence source earns its place", loc="left", fontsize=11, fontweight="bold")
finish(fig, "fig3_ablation_methods.png", "Test split, 1,008 fields. Each row adds one method to the row below it.")

# ---- Fig 4: OCR preprocessing ablation -------------------------------------------------------------
oa = M["ablation_ocr_preprocessing"]
fig, ax = plt.subplots(figsize=(7.4, 3.9))
modes = [("none", "Grayscale only", BLUE), ("auto", "+ deskew if > 3 deg", ORANGE),
         ("full", "Heavy: binarise + denoise", AQUA), ("adaptive", "Adaptive (ours)", YELLOW)]
qs = ["clean", "noisy", "poor"]
x = np.arange(3)
for i, (k, nm, c) in enumerate(modes):
    v = [oa[k][q] * 100 for q in qs]
    bars = ax.bar(x + (i - 1.5) * .2, v, .18, color=c, label=nm)
    for xi, vi in zip(x + (i - 1.5) * .2, v):
        ax.text(xi, vi + 1.2, f"{vi:.0f}", ha="center", fontsize=8)
ax.set_xticks(x, [q.capitalize() + " scans" for q in qs])
ax.set_ylim(0, 112)
ax.set_ylabel("Field accuracy (%)")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.2, columnspacing=1.2, handlelength=1.2)
ax.grid(axis="x", visible=False)
ax.set_title("Heavy preprocessing helps poor scans but hurts good ones", loc="left", fontsize=11, fontweight="bold")
finish(fig, "fig4_ocr_preprocessing.png", "Test split, scanned documents of seen layouts (108 documents, 756 fields).")

# ---- Fig 5: routing outcome -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 3.0))
rows = []
for nm, d in (("Unseen layout D", unseen), ("Seen layouts A-C", seen)):
    n = len(d)
    rows.append((nm, [((d.auto & d.correct).sum() / n), ((~d.auto & ~d.correct).sum() / n),
                      ((~d.auto & d.correct).sum() / n), ((d.auto & ~d.correct).sum() / n)]))
cols = [BLUE, ORANGE, AQUA, YELLOW]
names = ["Auto-approved, correct", "Sent to review, would have been wrong (caught)",
         "Sent to review, was actually right (extra work)", "Auto-approved but wrong (silent error)"]
for yi, (nm, parts) in enumerate(rows):
    left = 0
    for p, c in zip(parts, cols):
        ax.barh(yi, p * 100, left=left, color=c, height=.55, edgecolor="white", linewidth=2)
        if p > .075:
            ax.text(left + p * 50, yi, f"{p:.1%}", ha="center", va="center", fontsize=8.5,
                    color="white" if c in (BLUE,) else INK)
        left += p * 100
    ax.text(101.5, yi, f"caught {parts[1]:.1%}\nextra review {parts[2]:.1%}\nsilent errors {parts[3]:.1%}",
            va="center", fontsize=8.2, color=INK, linespacing=1.4)
ax.set_yticks(range(2), [r[0] for r in rows])
ax.set_xlim(0, 132)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("% of fields")
ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
ax.legend(handles, names, frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2)
ax.set_title("Where every field goes", loc="left", fontsize=11, fontweight="bold")
finish(fig, "fig5_routing.png")

# ---- Fig 6: reliability -------------------------------------------------------------------------------
rel = pd.DataFrame(M["reliability_seen"])
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=(0, (4, 3)))
ax.plot(rel.mean_p, rel.acc, color=BLUE, lw=2, marker="o", ms=6, mfc=BLUE, mec="white", mew=1.5)
ax.set_xlabel("Predicted probability the field is correct")
ax.set_ylabel("Observed accuracy")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
label(ax, .55, .53, "perfectly calibrated", INK2, dy=-10, ha="left")
label(ax, .72, .93, f"model (ECE {M['ece_test_seen']:.3f})", BLUE, dy=9, ha="center")
ax.set_title("Confidence means what it says", loc="left", fontsize=11, fontweight="bold")
finish(fig, "fig6_reliability.png", "Test split, seen layouts; fields with a value.")
print(json.dumps({k: {m: {a: round(b, 4) for a, b in v.items()} for m, v in CI[k].items()} for k in ("seen", "unseen")}, indent=1))

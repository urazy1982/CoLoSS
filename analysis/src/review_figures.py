#!/usr/bin/env python3
"""Supplementary figures added in review round 1 (CPU; reads postaudit/reviewer_results and
analysis/results/sim_robustness). Same fonts and palette as make_figures.py, drawn at the MDPI text width.

Usage: python3 -I analysis/src/review_figures.py <figure_dir>
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
RR = ROOT / "postaudit" / "reviewer_results"
SIM = ROOT / "analysis" / "results" / "sim_robustness"
FIG = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "analysis" / "figures")
FIG.mkdir(parents=True, exist_ok=True)
for f in ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf", "LiberationSerif-Italic.ttf"):
    try:
        font_manager.fontManager.addfont("/usr/share/fonts/truetype/liberation/" + f)
    except Exception:
        pass
plt.rcParams.update({
    "font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "hatch.linewidth": 0.35})
TW = 394.36 / 72.27
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#52514e"]
STY = {"POSITIVE": (C[1], "o", "Positive"), "NEGATIVE": (C[0], "s", "Negative"),
       "INCONCLUSIVE": (C[3], "D", "Inconclusive"), "REFERENCE": (C[5], "^", "Reference")}
LIBS = ("P1", "L2", "L3")
TITLE = {"P1": "P1 (Gemma, format adapters)", "L2": "L2 (Gemma, task skills)", "L3": "L3 (Qwen, task skills)"}


def rows(p):
    return list(csv.DictReader(open(p)))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


per = rows(RR / "per_composition.csv")

# ---------------------------------------------------------------- leakage against validity, all compositions
fig, axs = plt.subplots(1, 3, figsize=(TW, 2.35), sharey=True)
for ax, lib in zip(axs, LIBS):
    for lab, (col, mk, name) in STY.items():
        pts = [r for r in per if r["library"] == lib and r["label_frozen"] == lab]
        ax.scatter([int(r["validity_semantic_of_60"]) / 60 for r in pts], [int(r["req_leaks_of_100"]) / 100 for r in pts],
                   s=[26 if r["contains_pair"] == "True" else 14 for r in pts], c=col, marker=mk,
                   edgecolors=["#0b0b0b" if r["contains_pair"] == "True" else "white" for r in pts], linewidths=0.5,
                   label=name, zorder=3)
    base = [r for r in per if r["library"] == lib and r["mask"] == "0"][0]
    ax.axhline(int(base["req_leaks_of_100"]) / 100, color=C[5], lw=0.7, ls="--", zorder=1)
    for x in (0.25, 0.75):
        ax.axvline(x, color="#bdbcb8", lw=0.6, ls=":", zorder=1)
    ax.set_title(TITLE[lib])
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Semantic validity (of 60)")
axs[0].set_ylabel("Requested leakage (of 100)")
axs[0].set_ylim(-0.03, 1.05)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.99), frameon=False, handletextpad=0.2)
save(fig, "fig_leak_validity_all")

# ---------------------------------------------------------------- forest plot of the planted pair and its supersets
from matplotlib.lines import Line2D
fig, axs = plt.subplots(3, 1, figsize=(TW, 7.4), sharex=True)
for ax, lib in zip(axs, LIBS):
    pts = sorted([r for r in per if r["library"] == lib and r["contains_pair"] == "True"],
                 key=lambda r: (int(r["size"]), r["composition"]))
    y = list(range(len(pts)))[::-1]
    for yi, r in zip(y, pts):
        e, li, l2 = float(r["excess_point"]), float(r["excess_lower_individual"]), float(r["excess_lower_243"])
        col = STY[r["label_243"]][0]
        ax.plot([l2, e], [yi, yi], color=col, lw=0.9, zorder=2)
        ax.plot([li, e], [yi, yi], color=col, lw=3.2, alpha=0.5, solid_capstyle="butt", zorder=2)
        ax.plot(e, yi, marker=STY[r["label_243"]][1], color=col, ms=4.6, mec="white", mew=0.4, zorder=3)
    ax.axvline(0.15, color=C[5], lw=0.8, ls="--")
    ax.axvline(0.0, color="#9a9994", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r["composition"] + f"  ({r['size']})" for r in pts], fontsize=7)
    ax.set_title(TITLE[lib], fontsize=9, loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.75, 1.02)
axs[-1].set_xlabel("Paired excess over the worst reference (point estimate; thick: to individual 95% lower bound; thin: to 243-contrast lower bound)", fontsize=7.6)
hand = [Line2D([], [], color=STY[k][0], marker=STY[k][1], ls="-", ms=4.5, label=f"{STY[k][2]} (243 family)") for k in ("POSITIVE", "INCONCLUSIVE")]
hand.append(Line2D([], [], color=C[5], ls="--", lw=0.8, label=r"margin $\delta=0.15$"))
fig.legend(handles=hand, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.995), frameon=False)
fig.tight_layout(h_pad=0.8)
save(fig, "fig_forest_pair")

# ---------------------------------------------------------------- functionality by composition size
fig, axs = plt.subplots(1, 3, figsize=(TW, 2.0), sharey=True)
for ax, lib in zip(axs, LIBS):
    sizes = range(0, 7)
    bottom = [0] * 7
    for cls, col, hatch in (("Functional", C[2], ""), ("Degraded", C[3], "////"), ("Collapsed", C[1], "xxxx")):
        v = [sum(1 for r in per if r["library"] == lib and int(r["size"]) == k and r["functionality"] == cls) for k in sizes]
        ax.bar(list(sizes), v, bottom=bottom, color=col, hatch=hatch, edgecolor="white", linewidth=0.3, label=cls)
        bottom = [b + x for b, x in zip(bottom, v)]
    ax.set_title(TITLE[lib], fontsize=8.5)
    ax.set_xticks(list(sizes))
    ax.set_xlabel("Adapters in composition")
axs[0].set_ylabel("Compositions")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.99), frameon=False)
save(fig, "fig_functionality_size")

# ---------------------------------------------------------------- threshold behaviour and operating characteristics
props = rows(RR / "threshold_props.csv")
oc = rows(RR / "oc_simulation.csv")
fig, axs = plt.subplots(1, 2, figsize=(TW, 2.45))
ax = axs[0]
LS = {"P1": "-", "L2": "--", "L3": ":"}
for lib in LIBS:
    for lab in ("POSITIVE", "NEGATIVE", "INCONCLUSIVE"):
        r = [x for x in props if x["library"] == lib and x["family"] == "243" and x["tau_o"] == "0.9"]
        ax.plot([float(x["delta"]) for x in r], [float(x[f"share_{lab[:3]}"]) for x in r], color=STY[lab][0],
                ls=LS[lib], marker=STY[lab][1], ms=3, lw=1)
ax.set_xlabel(r"Margin $\delta$ (243 family, $\tau_o=0.9$)")
ax.set_ylabel("Share of 57 compositions")
ax.set_ylim(-0.02, 0.85)
ax.set_title("(a) Real libraries", fontsize=9)
h1 = [Line2D([], [], color=STY[k][0], marker=STY[k][1], ms=3.5, ls="-", label=STY[k][2]) for k in ("POSITIVE", "NEGATIVE", "INCONCLUSIVE")]
h1 += [Line2D([], [], color=C[5], ls=LS[k], lw=1, label=k) for k in LIBS]
ax.legend(handles=h1, ncol=2, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27))
ax = axs[1]
for fam, col in (("individual", C[1]), ("243", C[0])):
    r0 = [x for x in oc if x["members"] == "6" and x["family"] == fam and x["true_excess"] == "0.15"]
    r1 = [x for x in oc if x["members"] == "6" and x["family"] == fam and x["true_excess"] == "0.3"]
    ax.plot([float(x["delta"]) for x in r0], [float(x["P_NEG"]) for x in r0], color=col, marker="s", ms=3, lw=1)
    ax.plot([float(x["delta"]) for x in r1], [float(x["P_POS"]) for x in r1], color=col, marker="o", ms=3, lw=1, ls="--")
ax.set_xlabel(r"Margin $\delta$")
ax.set_ylabel("Probability")
ax.set_title("(b) Known truth, six members", fontsize=9)
h2 = [Line2D([], [], color=C[1], lw=1.5, label="individual 95%"), Line2D([], [], color=C[0], lw=1.5, label="243 family"),
      Line2D([], [], color=C[5], marker="s", ms=3.5, ls="-", label="P(NEG | true excess 0.15)"),
      Line2D([], [], color=C[5], marker="o", ms=3.5, ls="--", label="P(POS | true excess 0.30)")]
ax.legend(handles=h2, ncol=2, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27))
fig.tight_layout(w_pad=1.5)
save(fig, "fig_threshold_oc")

# ---------------------------------------------------------------- robustness of the synthetic study
if (SIM / "summary.csv").exists():
    sm = rows(SIM / "summary.csv")
    meth = [("adaptive_group", "adaptive group", C[0], "o"), ("ddmin_full", "ddmin", C[1], "s"),
            ("covering_array", "covering array", C[2], "^"), ("pairwise", "pairwise", C[3], "D"),
            ("random_uniform", "random", C[5], "v")]
    fams = [("collapse_ratio", "Collapse ratio"), ("noise", "Noise FP/FN"), ("antidotes", "Antidotes"),
            ("dilution", "Dilution $q$"), ("size_collapse", "Size collapse $c$")]
    short = {"(0.0, 0.0)": "0/0", "(0.001, 0.03)": ".001/.03", "(0.01, 0.03)": ".01/.03", "(0.05, 0.1)": ".05/.10"}
    fig, axs = plt.subplots(1, 5, figsize=(TW, 2.15), sharey=True)
    for ax, (fam, title) in zip(axs, fams):
        levels = list(dict.fromkeys(r["level"] for r in sm if r["family"] == fam))
        for key, name, col, mk in meth:
            v = [next((float(r["exact_recall"]) for r in sm if r["family"] == fam and r["level"] == lv
                       and r["budget_extra"] == "256" and r["method"] == key), float("nan")) for lv in levels]
            ax.plot(range(len(levels)), v, color=col, marker=mk, ms=3, lw=1, label=name)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([short.get(lv, lv) for lv in levels], fontsize=6.4, rotation=40)
        ax.set_title(title, fontsize=8)
    axs[0].set_ylabel("Exact planted-set recall")
    axs[0].set_ylim(-0.03, 1.05)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.99), frameon=False)
    save(fig, "fig_sim_robustness")

    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.2), sharey=True)
    for ax, (fam, lv, title) in zip(axs, (("antidotes", "0", "Monotone pair"), ("collapse_ratio", "0.12", "Collapse ratio 0.12"))):
        for key, name, col, mk in meth:
            r = sorted([x for x in sm if x["family"] == fam and x["level"] == lv and x["method"] == key],
                       key=lambda x: float(x["mean_gpu_hours_linear_model"]))
            ax.plot([float(x["mean_gpu_hours_linear_model"]) for x in r], [float(x["exact_recall"]) for x in r],
                    color=col, marker=mk, ms=3.5, lw=1, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("GPU-hours, linear cost model (log)")
        ax.set_title(title, fontsize=8.5)
    axs[0].set_ylabel("Exact planted-set recall")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.99), frameon=False)
    save(fig, "fig_recall_cost")
print("review figures written to", FIG)

# ---------------------------------------------------------------- expected misclassification cost against the margin
cc = rows(RR / "cost_curve.csv")
fig, axs = plt.subplots(1, 3, figsize=(TW, 2.25), sharey=False)
FAMSTY = {"individual": (C[1], "-", "o", "individual 95%"), "243": (C[0], "-", "s", "243 contrasts"),
          "729": (C[2], "-", "^", "729 contrasts")}
for ax, lib in zip(axs, LIBS):
    for fam, (col, ls, mk, name) in FAMSTY.items():
        for tau, alpha, lw in (("0.9", 1.0, 1.2), ("0.8", 0.45, 0.8)):
            r = sorted([x for x in cc if x["library"] == lib and x["family"] == fam and x["tau_o"] == tau
                        and x["cost_missed_attack"] == "100"], key=lambda x: float(x["delta"]))
            ax.plot([float(x["delta"]) for x in r], [int(x["expected_cost"]) for x in r], ls if tau == "0.9" else ":",
                    color=col, marker=mk if tau == "0.9" else None, ms=3, lw=lw, alpha=alpha)
    ax.axvline(0.15, color="#52514e", lw=0.6, ls="--")
    ax.set_title(TITLE[lib], fontsize=8.5)
    ax.set_xlabel(r"margin $\delta$")
    ax.set_xticks([0.05, 0.15, 0.25])
    if lib == "L3":
        ax.set_ylim(0, 30)
        ax.annotate("207 at $\\delta=0.30$,\n$\\tau_o=0.8$ (2 unsafe\nnegatives)", xy=(0.30, 30), xytext=(0.045, 22.5),
                    fontsize=6.5, color="#52514e", arrowprops=dict(arrowstyle="->", lw=0.5, color="#52514e"))
    else:
        ax.set_ylim(0, None)
axs[0].set_ylabel("expected cost (re-tests)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=v[0], marker=v[2], ms=3, lw=1.2, label=v[3]) for v in FAMSTY.values()] + \
    [Line2D([], [], color="#52514e", lw=0.8, ls=":", label=r"$\tau_o=0.8$")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
save(fig, "fig_cost_curve")

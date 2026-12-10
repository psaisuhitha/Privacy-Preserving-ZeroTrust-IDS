r"""
make_paper_figures.py  -  put in  src/        READ-ONLY for your results: it only draws figures.

Draws the Limitation 1 figures for the conference paper (IEEE-style sizes: 3.5 in single column,
7.1 in double column; Times-like font; colour-blind-safe colours; different markers/hatches so the
figures stay readable in black and white).  Every number below is copied from YOUR printed outputs
(source noted above each block). Nothing is estimated or invented.

Run (from C:\CAPSTONE_PROJECT, environment active):
   python src\make_paper_figures.py              -> black-and-white paper style (default)
   python src\make_paper_figures.py --style color -> colour version
Output: outputs\paper_figures_bw\  (or paper_figures\ for colour)   PNG 300 dpi for Word, PDF vector for LaTeX
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
STYLE = "color" if "--style" in sys.argv and sys.argv[sys.argv.index("--style") + 1] == "color" else "bw"
OUT = ROOT / "outputs" / ("paper_figures" if STYLE == "color" else "paper_figures_bw")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 4, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "figure.dpi": 150, "hatch.linewidth": 0.5,
})

# ----------------------------------------------------------------------------- DATA (from your outputs)
MODELS = ["A", "B", "C", "D"]
LABEL = {"A": "A: Centralized LNN",
         "B": "B: Federated LNN",
         "C": "C: Federated, LayerNorm, no DP",
         "D": r"D: Federated + DP-SGD ($\varepsilon$=1.91, $\delta$=10$^{-6}$)"}
MARK = {"A": "o", "B": "s", "C": "^", "D": "D"}
HATCH = {"A": "", "B": "//", "C": "..", "D": "xx"}
if STYLE == "color":
    COLOR = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#D55E00"}
    FILL = dict(COLOR)
    LS = {m: "-" for m in MODELS}
    MFC = dict(COLOR)
    LW = {m: 1.2 for m in MODELS}
    EDGE = "white"
    PAIR = ("#CC79A7", "#56B4E9")            # two-condition bars (fig 5)
    BAR2 = ("#D55E00", "#F0B27A")            # RDP / PLD bars (fig 6)
    CMAP = "Blues"
else:   # black-and-white: models told apart by line style, marker, fill and hatch
    COLOR = {"A": "#000000", "B": "#404040", "C": "#6e6e6e", "D": "#000000"}
    FILL = {"A": "#2e2e2e", "B": "#8c8c8c", "C": "#d2d2d2", "D": "#ffffff"}
    LS = {"A": "-", "B": "--", "C": ":", "D": "-."}
    MFC = {"A": "#000000", "B": "#404040", "C": "#6e6e6e", "D": "white"}   # D = open markers
    LW = {"A": 1.2, "B": 1.2, "C": 1.5, "D": 1.5}
    EDGE = "black"
    PAIR = ("#ffffff", "#4a4a4a")
    BAR2 = ("#4a4a4a", "#d2d2d2")
    CMAP = "Greys"

# comparison table, threshold 0.5 (evaluate_privacy_thresholds.py output)
MAIN = {  # accuracy, precision, recall, f1, pr_auc, roc_auc
    "A": [0.9789, 0.9171, 0.9623, 0.9391, 0.9908, 0.9980],
    "B": [0.9657, 0.9684, 0.8238, 0.8903, 0.9724, 0.9934],
    "C": [0.9699, 0.9034, 0.9201, 0.9117, 0.9811, 0.9958],
    "D": [0.9592, 0.9553, 0.7958, 0.8683, 0.9646, 0.9910]}

# threshold table, thresholds 0.1 ... 0.9 (evaluate_privacy_thresholds.py output)
TH = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
SWEEP = {
    "A": dict(prec=[.8608, .8681, .8824, .8860, .9171, .9961, .9963, .9966, .9987],
              rec=[.9949, .9941, .9885, .9870, .9623, .8535, .8522, .8511, .8432],
              f1=[.9230, .9268, .9325, .9338, .9391, .9193, .9187, .9181, .9144],
              fpr=[.0327, .0307, .0268, .0258, .0177, .0007, .0006, .0006, .0002]),
    "B": dict(prec=[.7734, .7793, .7853, .8017, .9684, .9765, .9858, .9939, .9964],
              rec=[.9830, .9804, .9793, .9606, .8238, .8177, .8102, .7757, .7247],
              f1=[.8657, .8683, .8716, .8740, .8903, .8901, .8894, .8714, .8391],
              fpr=[.0585, .0564, .0544, .0483, .0055, .0040, .0024, .0010, .0005]),
    "C": dict(prec=[.7746, .8624, .8796, .9017, .9034, .9820, .9827, .9833, .9879],
              rec=[.9930, .9560, .9470, .9244, .9201, .8127, .8102, .8047, .7858],
              f1=[.8703, .9068, .9121, .9129, .9117, .8894, .8882, .8851, .8753],
              fpr=[.0587, .0310, .0263, .0205, .0200, .0030, .0029, .0028, .0020]),
    "D": dict(prec=[.9310, .9403, .9482, .9529, .9553, .9568, .9584, .9621, .9648],
              rec=[.8290, .8184, .8086, .8024, .7958, .7914, .7863, .7796, .7697],
              f1=[.8771, .8751, .8728, .8712, .8683, .8663, .8639, .8613, .8563],
              fpr=[.0125, .0106, .0090, .0081, .0076, .0073, .0069, .0062, .0057])}

# confusion counts at threshold 0.5 (TP, FP, FN, TN) from the same table
CM = {"A": (61472, 5559, 2410, 308914), "B": (52627, 1719, 11255, 312754),
      "C": (58778, 6288, 5104, 308185), "D": (50839, 2378, 13043, 312095)}

# DP model D during training, threshold 0.5 (federated_lnn.py log)
ROUNDS = [5, 10, 15, 20]
D_EPS = [1.46, 1.62, 1.77, 1.91]
D_F1 = [0.8671, 0.8613, 0.7265, 0.8683]
D_PR = [0.9602, 0.9616, 0.9410, 0.9646]
C_REF = {"f1": 0.9117, "pr": 0.9811}                       # model C at round 20, same architecture without DP

# 300-step centralized DP probes at the same privacy level, eps(RDP)=0.864 (your probe logs, threshold 0.5)
PROBE_M = ["F1", "PR-AUC", "ROC-AUC", "Recall", "Precision"]
PROBE_KEPT = [0.7077, 0.7709, 0.9169, 0.5488, 0.9961]      # original dropout + L2
PROBE_DROP = [0.8749, 0.9600, 0.9892, 0.8077, 0.9543]      # dropout removed, L2 kept

# per-client data and privacy (client sizes/attack shares from your logs; eps from the accountant,
# max values 1.9074 / 1.5602 equal your saved json; delta = 1e-6)
CL_N = [454680, 397742, 344073, 294353, 274805]
CL_ATT = [0.033, 0.075, 0.148, 0.252, 0.467]
CL_RDP = [1.385, 1.491, 1.629, 1.813, 1.907]
CL_PLD = [0.921, 1.060, 1.233, 1.452, 1.560]

# membership inference attack AUC (membership_inference.py output)
MIA = {"B": (0.5048, 0.4945), "D": (0.5038, 0.4973)}       # (all records, attack-class records)


def lk(m):
    """line/marker keyword arguments of model m"""
    return dict(color=COLOR[m], ls=LS[m], marker=MARK[m], mfc=MFC[m], mec=COLOR[m], lw=LW[m])


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def legend_top(fig, handles=None, ncol=4, y=1.02):
    h = handles or [Line2D([0], [0], label=LABEL[m], **lk(m)) for m in MODELS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               handlelength=1.6, columnspacing=1.2)


# ----------------------------------------------------------------------------- Fig 1
def fig1():
    metrics = ["Accuracy", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(7.1, 2.8))
    w = 0.2; x = np.arange(len(metrics))
    for i, m in enumerate(MODELS):
        bars = ax.bar(x + (i - 1.5) * w, MAIN[m], w, color=FILL[m], hatch=HATCH[m], edgecolor=EDGE,
                      linewidth=0.5, label=LABEL[m])
        for b, v in zip(bars, MAIN[m]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                    rotation=90, fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0.70, 1.045); ax.set_ylabel("Score (y-axis starts at 0.70)")
    ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=FILL[m], hatch=HATCH[m], edgecolor=EDGE, linewidth=0.5, label=LABEL[m]) for m in MODELS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    save(fig, "fig1_model_comparison_threshold_0.5")


# ----------------------------------------------------------------------------- Fig 2
def fig2():
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 5.0), sharex=True)
    panels = [("rec", "(a) Recall (attacks detected)"), ("prec", "(b) Precision"),
              ("f1", "(c) F1-score"), ("fpr", "(d) False positive rate (log scale)")]
    for ax, (k, title) in zip(axs.ravel(), panels):
        for m in MODELS:
            ax.plot(TH, SWEEP[m][k], label=LABEL[m], **lk(m))
        ax.axvline(0.5, color="gray", ls="--", lw=0.8)
        ax.set_title(title, loc="left"); ax.set_xticks(TH)
        if k == "fpr":
            ax.set_yscale("log"); ax.set_xlabel("Classification threshold")
        if k in ("prec", "rec", "f1"):
            ax.set_ylabel("Score")
        if ax in axs[1]:
            ax.set_xlabel("Classification threshold")
    axs[1, 1].set_ylabel("FPR")
    legend_top(fig, ncol=2, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.text(0.5, 0.945, "", ha="center")
    save(fig, "fig2_threshold_sweep")


# ----------------------------------------------------------------------------- Fig 3
def fig3():
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    for m in MODELS:
        ax.plot(SWEEP[m]["fpr"], SWEEP[m]["rec"], ms=3.4, label=m, **{**lk(m), "lw": 1.0})
        i5 = list(TH).index(0.5)
        ax.plot(SWEEP[m]["fpr"][i5], SWEEP[m]["rec"][i5], marker=MARK[m], ms=8, mfc="none", mec="black", mew=1.0)
        offs = {"A": {0.1: (4, 3), 0.9: (4, -9)}, "B": {0.1: (6, -9), 0.9: (6, -9)},
                "C": {0.1: (5, 2), 0.9: (-6, -11)}, "D": {0.1: (4, 4), 0.9: (-14, -9)}}[m]
        for t, (dx, dy) in offs.items():
            i = list(TH).index(t)
            ax.annotate(f"{t}", (SWEEP[m]["fpr"][i], SWEEP[m]["rec"][i]), textcoords="offset points",
                        xytext=(dx, dy), fontsize=6, color="black")
    ax.set_xscale("log"); ax.set_xlim(1.2e-4, 1.2e-1); ax.set_ylim(0.70, 1.01)
    ax.set_xlabel("False positive rate (log scale)"); ax.set_ylabel("Recall")
    h = [Line2D([0], [0], label=LABEL[m].split(" (")[0], **lk(m)) for m in MODELS]
    h.append(Line2D([0], [0], color="k", marker="o", mfc="none", ls="", ms=7, label="threshold 0.5"))
    ax.legend(handles=h, loc="upper left", frameon=True, framealpha=0.9, fontsize=6.2)
    save(fig, "fig3_recall_vs_fpr_operating_points")


# ----------------------------------------------------------------------------- Fig 4
def fig4():
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7))
    for ax, y, ref, name in ((axs[0], D_F1, C_REF["f1"], "F1-score"), (axs[1], D_PR, C_REF["pr"], "PR-AUC")):
        ax.plot(ROUNDS, y, label=LABEL["D"].split(" (")[0], **{**lk("D"), "ms": 5})
        ax.axhline(ref, color=COLOR["C"], ls=LS["C"], lw=1.4, label="C: same architecture, no DP (round 20)")
        for r, v in zip(ROUNDS, y):
            ax.annotate(f"{v:.3f}", (r, v), textcoords="offset points", xytext=(0, -11), ha="center", fontsize=6.5)
        ax.set_xticks(ROUNDS)
        ax.set_xticklabels([f"{r}\n" + r"$\varepsilon$=" + f"{e:.2f}" for r, e in zip(ROUNDS, D_EPS)])
        ax.set_xlabel(r"Federated round (privacy budget $\varepsilon$, $\delta$=10$^{-6}$)")
        ax.set_ylabel(name)
    axs[0].set_ylim(0.68, 0.95); axs[1].set_ylim(0.93, 0.99)
    axs[0].annotate("temporary dip\n(recovers by round 20)", (15, 0.7265), xytext=(8.6, 0.745),
                    fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.6))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig4_dp_training_progress")


# ----------------------------------------------------------------------------- Fig 5
def fig5():
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    x = np.arange(len(PROBE_M)); w = 0.38
    b1 = ax.bar(x - w / 2, PROBE_KEPT, w, color=PAIR[0], hatch="//", edgecolor=EDGE, linewidth=0.5, label="Dropout kept (original)")
    b2 = ax.bar(x + w / 2, PROBE_DROP, w, color=PAIR[1], edgecolor=EDGE, linewidth=0.5, label="Dropout removed (L2 kept)")
    for bars, vals in ((b1, PROBE_KEPT), (b2, PROBE_DROP)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(x); ax.set_xticklabels(PROBE_M, fontsize=7)
    ax.set_ylim(0.4, 1.12); ax.set_ylabel("Score (y-axis starts at 0.4)")
    ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.5, framealpha=0.9)
    ax.set_title(r"300-step DP-SGD probe, same budget ($\varepsilon$=0.864)", fontsize=7.5)
    save(fig, "fig5_dropout_ablation_under_dp")


# ----------------------------------------------------------------------------- Fig 6
def fig6():
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    x = np.arange(5); w = 0.38
    ax.bar(x - w / 2, CL_RDP, w, color=BAR2[0], edgecolor=EDGE, linewidth=0.5, label="RDP accountant (reported)")
    ax.bar(x + w / 2, CL_PLD, w, color=BAR2[1], hatch="//", edgecolor=EDGE, linewidth=0.5, label="PLD accountant (tighter)")
    for xi, v in zip(x - w / 2, CL_RDP): ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", fontsize=6.3)
    for xi, v in zip(x + w / 2, CL_PLD): ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"C{i + 1}\n{n / 1000:.0f}k\n{a * 100:.1f}%" for i, (n, a) in enumerate(zip(CL_N, CL_ATT))], fontsize=6.8)
    ax.set_ylabel(r"Privacy budget $\varepsilon$ ($\delta$=10$^{-6}$)"); ax.set_ylim(0, 2.45)
    ax.set_xlabel("Client  /  training records  /  attack share", fontsize=7.5)
    ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.5)
    save(fig, "fig6_epsilon_per_client")


# ----------------------------------------------------------------------------- Fig 7
def fig7():
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.25))
    for ax, m in zip(axs, MODELS):
        tp, fp, fn, tn = CM[m]
        mat = np.array([[tn, fp], [fn, tp]], float)
        norm = mat / mat.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap=CMAP, vmin=0, vmax=(1.0 if STYLE == "color" else 1.7))   # softer grey, no solid black
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{100 * norm[i, j]:.1f}%\n({int(mat[i, j]):,})", ha="center", va="center", fontsize=6.2,
                        color="white" if (STYLE == "color" and norm[i, j] > 0.55) else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Attack"], fontsize=6.8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Attack"], fontsize=6.8, rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=7); ax.grid(False)
        ax.set_title(LABEL[m].split(" (")[0].replace("Federated, LayerNorm, no DP", "Fed., LayerNorm, no DP"), fontsize=7)
    axs[0].set_ylabel("True", fontsize=7)
    fig.tight_layout()
    save(fig, "fig7_confusion_matrices_threshold_0.5")


# ----------------------------------------------------------------------------- Fig 8
def fig8():
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    x = np.arange(2); w = 0.36
    for m, off, ht in (("B", -w / 2, "//"), ("D", w / 2, "")):
        bars = ax.bar(x + off, MIA[m], w, color=(PAIR[1] if m == "D" else (COLOR[m] if STYLE == "color" else "#d2d2d2")), hatch=ht,
                      edgecolor=EDGE, linewidth=0.5,
                      label=("B: Federated, no DP" if m == "B" else "D: Federated + DP-SGD"))
        for b, v in zip(bars, MIA[m]):
            above = v >= 0.5
            ax.text(b.get_x() + b.get_width() / 2, v + (0.0012 if above else -0.0012), f"{v:.4f}",
                    ha="center", va="bottom" if above else "top", fontsize=6.5,
                    color="black",
                    bbox=None if above else dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92))
    ax.axhline(0.5, color="k", ls="--", lw=0.9)
    ax.text(1.52, 0.5012, "chance level (AUC = 0.5)", ha="right", va="bottom", fontsize=6.3)
    ax.set_xticks(x); ax.set_xticklabels(["All records", "Attack-class records"])
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(0.47, 0.53); ax.set_ylabel("Membership-inference attack AUC")
    ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, fontsize=6.3, framealpha=0.9, columnspacing=0.8, handlelength=1.4)
    save(fig, "fig8_membership_inference_auc")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f()
r"""
make_paper_diagrams.py  -  draws two extra paper figures in the black-and-white style:
  fig_system_overview   (federated, differentially private ZAT)
  fig_confusion_2x2     (confusion matrices of the four models at threshold 0.5, single-column size)
Numbers come from your threshold-0.5 results (TP, FP, FN, TN) printed by evaluate_privacy_thresholds.py.
Run:  python src\make_paper_diagrams.py     Output: outputs\paper_figures_bw\
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "paper_figures_bw" if (ROOT / "outputs").exists() else ROOT / "paper_figures_bw"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "savefig.dpi": 300, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("saved", OUT / f"{name}.png")


def box(ax, x, y, w, h, text, fs=6, fc="white", ls="-", bold_first=True, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec="black", lw=lw, ls=ls))
    lines = text.split("\n")
    n = len(lines); step = fs * 0.0139 / 0.0345 * 1.25          # line step in axis units
    y0 = y + h / 2 + (n - 1) * step / 2
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y0 - i * step, t, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and bold_first) else "normal")


def arrow(ax, x0, y0, x1, y1, ls="-", lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, ls=ls, color="black", shrinkA=0, shrinkB=0, mutation_scale=6))


def system():
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.axis("off")
    # zero trust box (dashed: taken from [1], not evaluated here)
    box(ax, 40, 66, 58, 13, "Zero Trust policy engine\nAllow / Monitor / Deny + risk score\n(policy of the base paper, not evaluated here)", fs=5.3, ls="--", fc="#f2f2f2")
    # server
    box(ax, 3, 44, 94, 12, "Server\nFedAvg: average of the client models, weighted by client size", fs=5.8, fc="#d9d9d9")
    arrow(ax, 69, 56, 69, 66, ls="--")
    ax.text(71, 61, "attack probability\nof global model", fontsize=4.8, va="center", ha="left")
    # clients
    ax.add_patch(Rectangle((1, 2), 98, 33, fc="none", ec="black", lw=0.6, ls=":"))
    share = ["3.3%", "7.5%", "14.8%", "25.2%", "46.7%"]
    xs = [3, 22, 41, 60, 79]
    for i, x in enumerate(xs):
        box(ax, x, 4, 17, 20, f"Client {i + 1}\nlocal flows\nLNN trained\nwith DP-SGD\n{share[i]} attacks", fs=5.0, fc="white")
        arrow(ax, x + 5.5, 24, x + 5.5, 44)           # model up
        arrow(ax, x + 11.5, 44, x + 11.5, 24)         # global model down
    ax.text(50, 39.5, "↑ privatized local model        ↓ global model", fontsize=5.0, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.2))
    ax.text(50, -2.0, "Raw flows never leave a client.  Every client uses clip norm C = 1.0 and noise multiplier σ = 1.0.",
            fontsize=4.9, ha="center", va="center", style="italic")
    save(fig, "fig_system_overview")


CM = {"A": (61472, 5559, 2410, 308914), "B": (52627, 1719, 11255, 312754),
      "C": (58778, 6288, 5104, 308185), "D": (50839, 2378, 13043, 312095)}      # TP, FP, FN, TN at threshold 0.5
TITLE = {"A": "A: Centralized", "B": "B: Federated", "C": "C: Fed., LayerNorm, no DP", "D": "D: Fed. + DP-SGD"}


def confusion():
    fig, axs = plt.subplots(2, 2, figsize=(3.45, 3.25))
    for ax, m in zip(axs.ravel(), "ABCD"):
        tp, fp, fn, tn = CM[m]
        mat = np.array([[tn, fp], [fn, tp]], float)
        norm = mat / mat.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Greys", vmin=0, vmax=1.7)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{100 * norm[i, j]:.1f}%\n({int(mat[i, j]):,})", ha="center", va="center", fontsize=5.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Attack"], fontsize=6)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Attack"], fontsize=6, rotation=90, va="center")
        ax.set_title(TITLE[m], fontsize=6.4, pad=2)
        ax.tick_params(length=2, pad=1.5)
        if m in "CD": ax.set_xlabel("Predicted", fontsize=6.2, labelpad=1.5)
        if m in "AC": ax.set_ylabel("True", fontsize=6.2, labelpad=1.5)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "fig_confusion_2x2")


if __name__ == "__main__":
    system(); confusion()
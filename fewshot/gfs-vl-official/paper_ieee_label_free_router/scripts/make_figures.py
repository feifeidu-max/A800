from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "figure.dpi": 120,
    }
)

PALETTE = {
    "ink": "#21313c",
    "muted": "#657786",
    "base": "#5f7ea8",
    "novel": "#d4895f",
    "risk": "#c84d5f",
    "safe": "#4f9a73",
    "soft": "#b89a42",
    "panel": "#f6f8f5",
    "line": "#c9d1d3",
    "gfs": "#e9eef4",
    "rccs": "#f2eadf",
}


def save_all(fig, name):
    path = FIG_DIR / name
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight")


def box(ax, xy, w, h, text, fc, ec=None, color=None, lw=1.0, fs=7, weight="normal"):
    if ec is None:
        ec = PALETTE["line"]
    if color is None:
        color = PALETTE["ink"]
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + w / 2,
        xy[1] + h / 2,
        text,
        ha="center",
        va="center",
        color=color,
        fontsize=fs,
        fontweight=weight,
        linespacing=1.15,
    )
    return patch


def arrow(ax, start, end, color=None, lw=1.2, rad=0.0, style="-|>"):
    if color is None:
        color = PALETTE["ink"]
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=9,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(patch)
    return patch


def make_pipeline():
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    ax.text(0.01, 0.96, "a", fontsize=10, fontweight="bold", va="top")
    ax.text(
        0.06,
        0.955,
        "GFS-VL Algorithm 0: dense VLM pseudo-labels are calibrated into hard targets",
        fontsize=8.5,
        fontweight="bold",
        va="top",
        color=PALETTE["ink"],
    )
    box(ax, (0.04, 0.62), 0.13, 0.17, "Base scene\n$X^b, Y^b$", PALETTE["gfs"])
    box(ax, (0.04, 0.26), 0.13, 0.17, "Novel support\n$K$ shots", PALETTE["gfs"])
    box(ax, (0.24, 0.62), 0.14, 0.17, "3D VLM\nraw labels\n$\\hat{Y}$", "#fff8e9")
    box(ax, (0.24, 0.26), 0.14, 0.17, "Support\nprototype\n$p_c$", "#fff8e9")
    box(ax, (0.45, 0.54), 0.16, 0.25, "Prototype-guided\nselection\n$\\mathrm{sim}(u_c,p_c)$", "#edf4ed")
    box(ax, (0.67, 0.54), 0.13, 0.25, "Adaptive\ninfilling\n$m_c$", "#edf4ed")
    box(ax, (0.86, 0.62), 0.10, 0.17, "Hard\nCE target\n$Y''$", "#f7e4df", ec=PALETTE["risk"])
    box(ax, (0.45, 0.18), 0.16, 0.17, "Novel-base\nmix", "#eef1f4")
    box(ax, (0.67, 0.18), 0.13, 0.17, "Backbone\n$\\Phi$", "#eef1f4")
    box(ax, (0.86, 0.18), 0.10, 0.17, "Linear\nheads", "#eef1f4")
    arrow(ax, (0.17, 0.705), (0.24, 0.705))
    arrow(ax, (0.17, 0.345), (0.24, 0.345))
    arrow(ax, (0.38, 0.705), (0.45, 0.665))
    arrow(ax, (0.38, 0.345), (0.45, 0.625))
    arrow(ax, (0.61, 0.665), (0.67, 0.665))
    arrow(ax, (0.80, 0.665), (0.86, 0.705), color=PALETTE["risk"])
    arrow(ax, (0.61, 0.265), (0.67, 0.265))
    arrow(ax, (0.80, 0.265), (0.86, 0.265))
    arrow(ax, (0.91, 0.62), (0.91, 0.35), color=PALETTE["risk"], rad=0.0)
    ax.text(
        0.06,
        0.08,
        "Risk exposed by Algorithm 0: after filtering and infilling, uncertain novel evidence is still written as a single hard label.",
        fontsize=7,
        color=PALETTE["muted"],
    )

    ax = axes[1]
    ax.text(0.01, 0.96, "b", fontsize=10, fontweight="bold", va="top")
    ax.text(
        0.06,
        0.955,
        "RCCS Algorithm 1: candidate evidence is routed by supervision risk",
        fontsize=8.5,
        fontweight="bold",
        va="top",
        color=PALETTE["ink"],
    )
    box(ax, (0.04, 0.54), 0.14, 0.2, "Baseline\nhard labels", "#e9eef4", ec=PALETTE["base"])
    box(ax, (0.04, 0.22), 0.14, 0.2, "Baseline\nignore regions", "#f4f4f1")
    box(ax, (0.25, 0.22), 0.16, 0.2, "RCPL-style\nnovel candidate set\n$S_i$", "#fff8e9")
    box(ax, (0.25, 0.54), 0.16, 0.2, "Teacher/base\nevidence", "#edf4ed")
    box(ax, (0.49, 0.38), 0.16, 0.24, "Risk gate\nbase-conflict\nsingleton test", "#f6e7e3", ec=PALETTE["risk"])
    box(ax, (0.72, 0.66), 0.17, 0.15, "Hard channel\nsafe singleton", "#e8f2ec", ec=PALETTE["safe"])
    box(ax, (0.72, 0.43), 0.17, 0.15, "Partial channel\nambiguous candidates", "#f6efd9", ec=PALETTE["soft"])
    box(ax, (0.72, 0.20), 0.17, 0.15, "Ignore/block\nunsafe singleton", "#f4e0e4", ec=PALETTE["risk"])
    box(ax, (0.46, 0.06), 0.22, 0.13, "Optional soft retention:\ndynamic + static + teacher agree", "#fff7df", ec=PALETTE["soft"])
    arrow(ax, (0.18, 0.64), (0.25, 0.64), color=PALETTE["base"])
    arrow(ax, (0.18, 0.32), (0.25, 0.32))
    arrow(ax, (0.41, 0.32), (0.49, 0.46))
    arrow(ax, (0.41, 0.64), (0.49, 0.54), color=PALETTE["base"])
    arrow(ax, (0.65, 0.52), (0.72, 0.735), color=PALETTE["safe"])
    arrow(ax, (0.65, 0.50), (0.72, 0.505), color=PALETTE["soft"])
    arrow(ax, (0.65, 0.48), (0.72, 0.275), color=PALETTE["risk"])
    arrow(ax, (0.57, 0.38), (0.57, 0.19), color=PALETTE["soft"])
    arrow(ax, (0.68, 0.125), (0.75, 0.43), color=PALETTE["soft"], rad=-0.25)
    ax.text(
        0.06,
        0.08,
        "RCCS preserves reliable baseline targets and only changes how uncertain novel evidence enters the loss.",
        fontsize=7,
        color=PALETTE["muted"],
    )
    save_all(fig, "fig1_rccs_pipeline")
    plt.close(fig)


def make_results():
    datasets = ["ScanNet200", "ScanNet++"]
    methods = ["GFS-VL\npaper", "RCCS guard\n(v3J)", "Soft retain\n(v3U)"]
    base = np.array([[0.6757, 0.6839, 0.6824], [0.6005, 0.5934, 0.6053]])
    novel = np.array([[0.3167, 0.3271, 0.3255], [0.2166, 0.2174, 0.2170]])
    hm = np.array([[0.4312, 0.4425, 0.4407], [0.3182, 0.3178, 0.3193]])
    hm_std = np.array([[0.0, 0.0091, 0.0057], [0.0, 0.0207, 0.0125]])

    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.35, wspace=0.28)
    colors = [PALETTE["muted"], PALETTE["safe"], PALETTE["soft"]]

    for row, ds in enumerate(datasets):
        ax = fig.add_subplot(gs[0, row])
        x = np.arange(len(methods))
        width = 0.24
        ax.bar(x - width, base[row], width, color=PALETTE["base"], label="Base")
        ax.bar(x, novel[row], width, color=PALETTE["novel"], label="Novel")
        ax.bar(x + width, hm[row], width, color=PALETTE["ink"], label="HM")
        ax.set_title(ds, fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=6.8)
        ax.set_ylim(0.18, 0.72)
        ax.set_ylabel("mIoU / HM" if row == 0 else "")
        ax.grid(axis="y", color="#e5e8e8", linewidth=0.7)
        for j, val in enumerate(hm[row]):
            ax.text(j + width, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=6)
        if row == 1:
            ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(-0.08, 1.18), fontsize=6.5)

    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(datasets))
    width = 0.26
    ax.bar(x - width, hm[:, 0], width, color=colors[0], label="GFS-VL paper")
    ax.bar(x, hm[:, 1], width, color=colors[1], yerr=hm_std[:, 1], capsize=3, label="RCCS guard")
    ax.bar(x + width, hm[:, 2], width, color=colors[2], yerr=hm_std[:, 2], capsize=3, label="Soft retain")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Harmonic mean")
    ax.set_ylim(0.28, 0.47)
    ax.grid(axis="y", color="#e5e8e8", linewidth=0.7)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=6.5)
    for i in range(len(datasets)):
        ax.text(i, hm[i, 1] + hm_std[i, 1] + 0.006, f"std {hm_std[i,1]:.3f}", ha="center", fontsize=6, color=PALETTE["safe"])
        ax.text(i + width, hm[i, 2] + hm_std[i, 2] + 0.006, f"std {hm_std[i,2]:.3f}", ha="center", fontsize=6, color="#7b651f")
    fig.suptitle(
        "RCCS improves or stabilizes the novel/base trade-off under the GFS-VL evaluation protocol",
        x=0.5,
        y=0.995,
        fontsize=9,
        fontweight="bold",
    )
    save_all(fig, "fig2_results_stability")
    plt.close(fig)


def make_stats():
    labels = [
        "candidate\nsize",
        "candidate size\non ignore",
        "partial-to-\nhard",
        "hard\nsupervision",
        "base\nreject",
        "candidate\nconfidence",
        "candidate\nmargin",
    ]
    scannet200_v3j = np.array([0.3576, 1.2192, 0.0088, 0.7029, 0.2320, 0.2871, 0.0431])
    scannet200_v3u = np.array([0.3588, 1.2155, 0.0091, 0.7001, 0.2285, 0.2906, 0.0434])
    scannetpp_v3j = np.array([0.9321, 2.1097, 0.0281, 0.5528, 0.3859, 0.3008, 0.0512])
    scannetpp_v3u = np.array([0.9562, 2.1384, 0.0276, 0.5491, 0.3895, 0.2919, 0.0476])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=False)
    for ax, title, j, u in [
        (axes[0], "ScanNet200: light candidate supervision", scannet200_v3j, scannet200_v3u),
        (axes[1], "ScanNet++: heavier and more sensitive candidates", scannetpp_v3j, scannetpp_v3u),
    ]:
        x = np.arange(len(labels))
        width = 0.34
        ax.bar(x - width / 2, j, width, color=PALETTE["safe"], label="RCCS guard")
        ax.bar(x + width / 2, u, width, color=PALETTE["soft"], label="Soft retain")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, fontsize=5.9)
        ax.set_title(title, fontsize=8, fontweight="bold")
        ax.grid(axis="y", color="#e5e8e8", linewidth=0.7)
        ax.set_ylim(0, 2.35)
        for idx in [2, 6]:
            ax.text(idx, max(j[idx], u[idx]) + 0.08, f"{max(j[idx], u[idx]):.3f}", ha="center", fontsize=5.7)
    axes[0].set_ylabel("Training-statistic mean")
    axes[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=6.5)
    fig.suptitle(
        "The same routing rule has different risk exposure because candidate supervision is dataset dependent",
        x=0.5,
        y=1.03,
        fontsize=9,
        fontweight="bold",
    )
    save_all(fig, "fig3_training_statistics")
    plt.close(fig)


if __name__ == "__main__":
    make_pipeline()
    make_results()
    make_stats()
    print(f"Saved figures to {FIG_DIR}")

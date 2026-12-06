"""Motivation figure for the PDCAT 2026 poster (paper 1125).

Single panel: audit precision of the two teachers and of their agreement.
Numbers follow the camera-ready (Sec. 5.4, Diagnostic Analysis).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

PURPLE = "#741B5B"
MAGENTA = "#C96AAE"
INK = "#33242F"
MUTED = "#7C6877"
GRID = "#E5D2E0"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 24,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.edgecolor": GRID,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "mathtext.default": "regular",
})

fig, ax = plt.subplots(figsize=(12.6, 5.85))

labels = ["Semantic\nteacher", "Instance\nteacher", "Cross-teacher\nagreement"]
values = [52.6, 39.6, 88.9]
colors = [MAGENTA, MAGENTA, PURPLE]
cov = ["coverage 23.1%", "coverage 52.6%", ""]

y = list(range(len(labels)))[::-1]
ax.barh(y, values, height=0.50, color=colors, edgecolor="none")

for yy, v, c in zip(y, values, cov):
    ax.text(v + 2.0, yy + (0.10 if c else 0.0), f"{v:.1f}%", va="center",
            ha="left", fontsize=30, fontweight="bold", color=INK)
    if c:
        ax.text(v + 2.0, yy - 0.26, c, va="center", ha="left",
                fontsize=19, color=MUTED)

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=24)
ax.set_xlim(0, 116)
ax.set_ylim(-0.55, 2.62)
ax.set_xlabel("Audit precision (%)", fontsize=22, labelpad=6)
ax.xaxis.set_major_locator(MultipleLocator(25))
ax.tick_params(axis="x", labelsize=19)
ax.grid(axis="x", color=GRID, linewidth=1.1)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)


fig.subplots_adjust(left=0.215, right=0.985, top=0.965, bottom=0.185)
fig.savefig("motivation.pdf", format="pdf")
print("wrote motivation.pdf")

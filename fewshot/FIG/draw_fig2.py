import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.8,
    "text.color": "#111111",
})


def rounded_box(ax, xy, width, height, edge, face, radius=0.04, lw=1.1,
                alpha=1.0, pad=0.012):
    box = FancyBboxPatch(
        xy, width, height,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=face, alpha=alpha,
        transform=ax.transAxes,
    )
    ax.add_patch(box)
    return box


def flow_point(ax, x, y, color, risk=0.25, margin=0.0, size=150):
    """Draw a schematic candidate flow.

    Border thickness encodes base-flip risk; fill saturation/size encodes the
    direction and strength of the margin change. These are visual encodings,
    not measured values.
    """
    border = "#15325f" if color in {"#3c78c8", "#75b84b"} else "#b40000"
    edge_lw = 0.9 + 3.2 * float(np.clip(risk, 0.0, 1.0))
    # Slightly enlarge points with a positive margin change.
    scale = 0.82 + 0.38 * float(np.clip(margin, -1.0, 1.0))
    outer = size * 1.42 * scale
    inner = size * scale
    ax.scatter([x], [y], s=outer, facecolors="white", edgecolors=border,
               linewidths=edge_lw, zorder=7)
    ax.scatter([x], [y], s=inner, c=[color], edgecolors="#111111",
               linewidths=0.45, alpha=0.94, zorder=8)


def callout(ax, text, xy, xytext, color, fontsize=6.0, ha="left"):
    ax.annotate(
        text, xy=xy, xytext=xytext,
        textcoords="data", ha=ha, va="center", fontsize=fontsize,
        linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.34", fc="white", ec=color,
                  lw=0.8, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8,
                        shrinkA=4, shrinkB=3, mutation_scale=8),
        zorder=11,
    )


def main():
    fig = plt.figure(figsize=(7.455, 5.275), facecolor="white")
    fig.text(0.485, 0.965, "Diagnostic Routing Map for LiBRA-3D",
             ha="center", va="top", fontsize=13.0, fontweight="bold")

    # Main diagnostic plane.
    ax = fig.add_axes([0.105, 0.285, 0.625, 0.595])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Axes with arrowheads.
    ax.annotate("", xy=(1.02, 0.0), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.45, color="black"),
                annotation_clip=False)
    ax.annotate("", xy=(0.0, 1.03), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.45, color="black"),
                annotation_clip=False)
    ax.annotate("", xy=(0.0, -0.03), xytext=(0.0, 1.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.15, color="black"),
                annotation_clip=False)

    # Accepted region and fixed evidence boundaries.
    rounded_box(ax, (0.015, 0.018), 0.485, 0.515,
                edge="#208f90", face="#eaf8f7", radius=0.035,
                lw=1.15, alpha=0.98, pad=0.009)
    ax.plot([0.015, 0.67], [0.57, 0.57], "--", color="#1b1b1b", lw=0.8,
            dashes=(5, 4), zorder=3)
    ax.plot([0.52, 0.52], [0.0, 0.96], "--", color="#1b1b1b", lw=0.8,
            dashes=(5, 4), zorder=3)
    ax.plot([0.30, 0.78], [0.0, 1.0], "--", color="#1b1b1b", lw=0.8,
            dashes=(5, 4), zorder=3)
    ax.plot([0.91, 0.91], [0.0, 0.96], "--", color="#1b1b1b", lw=0.8,
            dashes=(5, 4), zorder=3)
    ax.plot([0.52, 1.0], [0.34, 0.46], "--", color="#1b1b1b", lw=0.8,
            dashes=(5, 4), zorder=3)

    # Boundary labels.
    ax.text(0.005, 0.585, r"$\Delta$ent bound", fontsize=5.7,
            ha="left", va="bottom", fontweight="bold")
    ax.text(0.52, 0.962, r"$\Delta$mass bound", fontsize=5.7,
            ha="center", va="bottom", fontweight="bold")
    ax.text(0.77, 0.985, r"$\Delta$margin $>$ 0", fontsize=5.7,
            ha="center", va="bottom", fontweight="bold")
    ax.text(0.91, 0.962, "rbhf limit", fontsize=5.7,
            ha="center", va="bottom", fontweight="bold")
    ax.text(0.965, 0.47, "rb2n limit", fontsize=5.7,
            ha="center", va="bottom", fontweight="bold")

    # Directional axis labels.
    ax.text(0.50, -0.105, "Novel-mass change $\\Delta$mass", ha="center",
            va="top", fontsize=8.3, fontweight="bold")
    ax.text(0.02, -0.065, "contracted novel mass /\nbounded correction",
            ha="left", va="top", fontsize=5.6, fontweight="bold")
    ax.text(0.98, -0.065, "expanded diffuse novel evidence /\nover-expansion risk",
            ha="right", va="top", fontsize=5.6, fontweight="bold")
    ax.text(-0.095, 0.50, "Entropy change $\\Delta$ent", ha="center",
            va="center", rotation=90, fontsize=8.3, fontweight="bold")
    ax.text(-0.052, 0.98, "higher entropy /\nincreased uncertainty", ha="center",
            va="top", fontsize=5.6, fontweight="bold")
    ax.text(-0.052, 0.015, "lower entropy /\nsharper evidence", ha="center",
            va="bottom", fontsize=5.6, fontweight="bold")

    # Accepted candidates: lower entropy, bounded novel-mass change, low drift.
    accepted = [
        (0.075, 0.20, "#a9d785", 0.12, -0.05, 105),
        (0.110, 0.40, "#b5df8f", 0.08, -0.18, 130),
        (0.205, 0.34, "#86c95e", 0.10, 0.12, 190),
        (0.275, 0.45, "#9bd271", 0.12, 0.28, 220),
        (0.430, 0.48, "#62a8e5", 0.10, 0.18, 145),
        (0.180, 0.185, "#2f76c9", 0.08, 0.34, 150),
        (0.305, 0.105, "#2f76c9", 0.07, 0.50, 250),
        (0.100, 0.095, "#3f91dc", 0.06, 0.10, 90),
    ]
    for p in accepted:
        flow_point(ax, *p)

    # Rejected/risky candidates: expansion, entropy increase, or base drift.
    rejected = [
        (0.44, 0.74, "#ff9c27", 0.12, -0.25, 105),
        (0.63, 0.79, "#fa6b3e", 0.18, -0.22, 125),
        (0.58, 0.69, "#ffad55", 0.16, -0.18, 105),
        (0.53, 0.60, "#ffb04a", 0.16, 0.00, 120),
        (0.47, 0.54, "#ff941f", 0.20, -0.12, 165),
        (0.66, 0.53, "#e53935", 0.74, -0.42, 180),
        (0.74, 0.72, "#e43c37", 0.78, -0.45, 205),
        (0.81, 0.60, "#d92c2c", 0.82, -0.32, 205),
        (0.76, 0.34, "#e14b41", 0.73, -0.25, 180),
        (0.73, 0.10, "#ff8a72", 0.32, -0.42, 125),
        (0.58, 0.22, "#ff907b", 0.25, -0.28, 115),
        (0.68, 0.26, "#f36d5d", 0.40, -0.30, 130),
    ]
    for p in rejected:
        flow_point(ax, *p)

    # Main plot annotations.
    ax.text(0.29, 0.455, "PASS: bounded\nevidence correction",
            ha="center", va="center", fontsize=8.3, color="#147878",
            fontweight="bold", linespacing=1.1)
    callout(ax, "contracted\nnovel mass", (0.205, 0.34), (0.18, 0.50),
            "#147878", fontsize=5.4, ha="center")
    callout(ax, "lower\nentropy", (0.075, 0.20), (0.065, 0.31),
            "#147878", fontsize=5.4, ha="center")
    callout(ax, "clearer\nmargin", (0.275, 0.45), (0.36, 0.30),
            "#147878", fontsize=5.4, ha="center")
    callout(ax, "low base-flip\nrisk", (0.305, 0.105), (0.48, 0.30),
            "#147878", fontsize=5.4, ha="center")
    callout(ax, r"$q_{core}=1$", (0.10, 0.095), (0.16, 0.12),
            "#147878", fontsize=5.4, ha="center")
    callout(ax, "higher\nuncertainty", (0.44, 0.74), (0.31, 0.89),
            "#e33b2e", fontsize=5.4, ha="center")
    callout(ax, "reduced\nmargin", (0.63, 0.79), (0.56, 0.90),
            "#e33b2e", fontsize=5.4, ha="center")
    callout(ax, "novel\nover-expansion", (0.74, 0.72), (0.82, 0.88),
            "#e33b2e", fontsize=5.4, ha="center")
    callout(ax, "base-to-novel\nflip risk", (0.81, 0.60), (0.88, 0.72),
            "#e33b2e", fontsize=5.4, ha="center")
    callout(ax, "high-confidence\nbase damage", (0.66, 0.53), (0.85, 0.50),
            "#e33b2e", fontsize=5.4, ha="center")
    callout(ax, "non-core /\nablation-only\naction", (0.73, 0.10), (0.82, 0.09),
            "#e33b2e", fontsize=5.4, ha="center")

    # Right-hand explanatory panels.
    info = fig.add_axes([0.755, 0.285, 0.225, 0.595])
    info.axis("off")
    info.set_xlim(0, 1)
    info.set_ylim(0, 1)
    rounded_box(info, (0.00, 0.63), 0.98, 0.35, edge="#163f7a",
                face="#ffffff", radius=0.025, lw=0.8, pad=0.018)
    info.text(0.49, 0.95, "Diagnostic Terms", ha="center", va="top",
              fontsize=7.1, color="#163f7a", fontweight="bold")
    terms = [
        (r"$\Delta$mass", "Novel-mass change\n(novel evidence added)"),
        (r"$\Delta$ent", "Entropy change\n(uncertainty change)"),
        (r"$\Delta$margin", "Margin change\n(to correct label)"),
        ("rb2n", "Base-to-novel flip risk\n(low is better)"),
        ("rbhf", "High-confidence base\ndamage risk (low is better)"),
        ("rdis", "Diffuse / non-local\nevidence risk"),
        (r"$q_{core}$", "Core-voxel support\nratio (in-mask)"),
    ]
    y = 0.885
    for key, val in terms:
        info.text(0.06, y, key, ha="left", va="top", fontsize=5.4,
                  color="#163f7a", fontweight="bold")
        info.text(0.35, y, val, ha="left", va="top", fontsize=4.6,
                  linespacing=1.06)
        y -= 0.047

    rounded_box(info, (0.00, 0.38), 0.98, 0.19, edge="#163f7a",
                face="#ffffff", radius=0.025, lw=0.8, pad=0.018)
    info.text(0.49, 0.545, "Base-flip risk (rb2n / rbhf)", ha="center",
              va="top", fontsize=6.1, color="#163f7a", fontweight="bold")
    info.scatter([0.16], [0.465], s=340, facecolors="white",
                 edgecolors="#163f7a", linewidths=0.8)
    info.text(0.33, 0.465, "thin border =\nlow rb2n / low rbhf", ha="left",
              va="center", fontsize=4.8, linespacing=1.1)
    info.scatter([0.16], [0.405], s=340, facecolors="white",
                 edgecolors="#e00000", linewidths=2.7)
    info.text(0.33, 0.405, "thick warning border =\nhigh base-flip risk", ha="left",
              va="center", fontsize=4.8, linespacing=1.1)

    rounded_box(info, (0.00, 0.15), 0.98, 0.18, edge="#163f7a",
                face="#ffffff", radius=0.025, lw=0.8, pad=0.018)
    info.text(0.49, 0.305, "Margin change $\\Delta$margin",
              ha="center", va="top", fontsize=6.1, color="#163f7a",
              fontweight="bold")
    xs = np.linspace(0.17, 0.78, 5)
    sizes = [60, 90, 125, 165, 215]
    cols = ["#eff6d6", "#c8e7a8", "#9fd476", "#73bc4d", "#3a8c20"]
    for x, s, c in zip(xs, sizes, cols):
        info.scatter([x], [0.235], s=s, c=[c], edgecolors="#1b3515",
                     linewidths=0.45, zorder=3)
    info.annotate("", xy=(0.80, 0.195), xytext=(0.15, 0.195),
                  arrowprops=dict(arrowstyle="<->", color="#6d6d6d", lw=0.55))
    info.text(0.15, 0.17, "weakened margin", ha="left", va="top", fontsize=4.5)
    info.text(0.80, 0.17, "increased margin", ha="right", va="top", fontsize=4.5)

    # Bottom explanatory strip.
    strip = fig.add_axes([0.105, 0.105, 0.625, 0.105])
    strip.axis("off")
    rounded_box(strip, (0.0, 0.07), 1.0, 0.83, edge="#2d5da8",
                face="#ffffff", radius=0.03, lw=0.8, pad=0.017)
    strip.text(0.035, 0.49, "i", ha="center", va="center", fontsize=9.2,
               color="white", fontweight="bold",
               bbox=dict(boxstyle="circle,pad=0.18", fc="#2d69b3", ec="#2d69b3"))
    strip.text(0.53, 0.50,
               "Different splits may select different actions because\n"
               "diagnostic evidence changes, not because the routing rule changes.",
               ha="center", va="center", fontsize=6.2, fontweight="bold",
               linespacing=1.15)

    # Bottom legend and route-time contract.
    leg = fig.add_axes([0.105, 0.015, 0.875, 0.075])
    leg.axis("off")
    leg.set_xlim(0, 1)
    leg.set_ylim(0, 1)
    rounded_box(leg, (0.0, 0.05), 0.68, 0.88, edge="#555555",
                face="#ffffff", radius=0.025, lw=0.7, pad=0.012)
    leg.text(0.18, 0.83, "Accepted (PASS)", ha="center", va="top",
             fontsize=5.6, color="#167a3a", fontweight="bold")
    leg.text(0.49, 0.83, "Rejected (RISK)", ha="center", va="top",
             fontsize=5.6, color="#b63818", fontweight="bold")
    for x, c, border, lw in [(0.055, "#3d8f2b", "#15325f", 0.8),
                             (0.14, "#3c78c8", "#15325f", 0.8),
                             (0.37, "#ff9d24", "#b63818", 1.2),
                             (0.455, "#d92c2c", "#b40000", 2.4)]:
        leg.scatter([x], [0.44], s=145, c=[c], edgecolors=border,
                    linewidths=lw)
    leg.text(0.08, 0.22, "low risk,\nhigher margin", ha="center", va="top", fontsize=4.5)
    leg.text(0.165, 0.22, "low risk,\nmoderate margin", ha="center", va="top", fontsize=4.5)
    leg.text(0.395, 0.22, "elevated risk,\nweaker margin", ha="center", va="top", fontsize=4.5)
    leg.text(0.49, 0.22, "high risk,\nweakened margin", ha="center", va="top", fontsize=4.5)
    leg.text(0.60, 0.50, "Border thickness encodes\nbase-flip risk (rb2n / rbhf)\n"
             "Size/brightness encodes $\\Delta$margin", ha="center", va="center",
             fontsize=4.7, linespacing=1.12)

    contract = fig.add_axes([0.755, 0.015, 0.225, 0.105])
    contract.axis("off")
    rounded_box(contract, (0.0, 0.06), 0.98, 0.84, edge="#777777",
                face="#ffffff", radius=0.025, lw=0.7, pad=0.016)
    contract.text(0.11, 0.70, "■", fontsize=13, color="#2d69b3",
                  ha="center", va="center")
    contract.text(0.21, 0.69, "Route-time fields excluded", fontsize=5.7,
                  color="#163f7a", fontweight="bold", va="center")
    contract.text(0.21, 0.43, "labels and evaluation metrics\n"
                  "dataset ID and split ID\nlocked before audit metrics",
                  fontsize=4.7, va="top", linespacing=1.08)

    # The PNG is the Overleaf asset; vector companions aid local inspection.
    out = "D:/Ai/a800/fewshot/FIG/FIG2"
    fig.savefig(out + ".png", dpi=200, facecolor="white")
    fig.savefig(out + ".pdf", facecolor="white")
    fig.savefig(out + ".svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

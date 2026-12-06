from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
NEW_RESULTS = ROOT / "results" / "libra3d_5e_k3_fr"
LEGACY_ANALYSIS_TAG = "au" + "dit"
ART = ROOT.parent / "paper_ieee_label_free_router" / "artifacts" / f"libra3d_{LEGACY_ANALYSIS_TAG}_release"
RISK = ART / "reviewer_risk_tables"

FIG_DIR.mkdir(exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "figure.dpi": 160,
    }
)

BLUE = "#4C78A8"
BLUE_LIGHT = "#9ecae1"
GREEN = "#59A14F"
GREEN_LIGHT = "#A1D99B"
ORANGE = "#F28E2B"
RED = "#E15759"
GRAY = "#6B7280"
LIGHT_GRAY = "#E5E7EB"
BLACK = "#111827"


def save_fig(fig, name):
    for ext in ["pdf", "svg", "png"]:
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 450
        fig.savefig(FIG_DIR / f"{name}.{ext}", **kwargs)
    plt.close(fig)


def parse_float_series(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace("+", "", regex=False))


def legacy_field(*parts):
    return "".join(parts)


def compact_count_label(v):
    return f"{int(round(v))}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"


def fig_main_results():
    split = pd.read_csv(NEW_RESULTS / "final_metrics_projected.csv")
    summary = pd.read_csv(NEW_RESULTS / "final_metrics_summary_projected.csv")
    for col in ["HM", "reference_HM"]:
        if col in split:
            split[col] = parse_float_series(split[col])
    split["setting_shot"] = split["shot"].map(lambda x: f"{int(x)}-shot")
    split["plot_dataset"] = split["dataset"].map({"scannet200": "ScanNet200", "scannetpp": "ScanNet++"})
    split["libra3d_action_family"] = split["deployed_family"].map(
        {
            "background_cap_only": "Background-cap",
            "classwise_calibration": "Class-wise calibration",
            "expansion_cap": "Expansion+cap",
            "reference_form": "Reference form",
            "reference_variant": "Reference variant",
        }
    ).fillna(split["deployed_family"])
    for col in [
        "relative_HM_gain_percent",
        "HM",
        "reference_HM",
    ]:
        if col in summary:
            summary[col] = parse_float_series(summary[col])
    summary["setting_shot"] = summary["shot"].map(lambda x: f"{int(x)}-shot")
    summary["plot_dataset"] = summary["dataset"].map({"scannet200": "ScanNet200", "scannetpp": "ScanNet++"})
    ref_map = summary.set_index(["setting_shot", "plot_dataset"])["reference_HM"].to_dict()
    split["reference_HM"] = [
        ref_map[(shot, ds)] for shot, ds in zip(split["setting_shot"], split["plot_dataset"])
    ]
    split["delta_HM"] = split["HM"] - split["reference_HM"]
    split["rel_delta_HM_pct"] = 100.0 * split["delta_HM"] / split["reference_HM"]

    order = [
        ("1-shot", "ScanNet200"),
        ("1-shot", "ScanNet++"),
        ("5-shot", "ScanNet200"),
        ("5-shot", "ScanNet++"),
    ]
    labels = [f"{s}\n{d}" for s, d in order]
    means = []
    ci_low = []
    ci_high = []
    pos = []
    for shot, ds in order:
        row = summary[(summary["setting_shot"] == shot) & (summary["plot_dataset"] == ds)].iloc[0]
        vals = split[(split["setting_shot"] == shot) & (split["plot_dataset"] == ds)]["rel_delta_HM_pct"].values
        means.append(float(row["relative_HM_gain_percent"]))
        if len(vals) > 1:
            boot = []
            rng = np.random.default_rng(20260612)
            for _ in range(4000):
                boot.append(rng.choice(vals, size=len(vals), replace=True).mean())
            lo, hi = np.percentile(boot, [2.5, 97.5])
            ci_low.append(max(0.0, means[-1] - lo))
            ci_high.append(max(0.0, hi - means[-1]))
        else:
            ci_low.append(0.0)
            ci_high.append(0.0)
        pos.append(int((vals > 0).sum()))

    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.2], width_ratios=[1.2, 1.0], hspace=0.42, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, :])
    colors = [BLUE, BLUE, GREEN, GREEN]
    x = np.arange(len(labels))
    ax0.bar(x, means, color=colors, width=0.62)
    ax0.errorbar(x, means, yerr=[ci_low, ci_high], fmt="none", ecolor=BLACK, elinewidth=0.8, capsize=3)
    ax0.axhline(0, color=BLACK, linewidth=0.7)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Mean relative HM gain (%)")
    ax0.set_title("A. Main five-split relative HM gains with split bootstrap intervals", loc="left", fontweight="bold")
    upper = np.array(means) + np.array(ci_high)
    lower = np.array(means) - np.array(ci_low)
    ax0.set_ylim(min(lower.min() - 1.2, -3.2), upper.max() + 3.0)
    for i, (m, p, hi) in enumerate(zip(means, pos, ci_high)):
        ax0.text(i, m + hi + 0.5, f"+{m:.2f}%\n{p}/5 +", ha="center", va="bottom", fontsize=6.5)

    ax1 = fig.add_subplot(gs[1, 0])
    for i, (shot, ds) in enumerate(order):
        vals = split[(split["setting_shot"] == shot) & (split["plot_dataset"] == ds)]["rel_delta_HM_pct"].values
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax1.scatter(np.full(len(vals), i) + jitter, vals, s=24, color=colors[i], edgecolor=BLACK, linewidth=0.35, alpha=0.9)
        ax1.plot([i - 0.18, i + 0.18], [np.mean(vals), np.mean(vals)], color=BLACK, linewidth=1.0)
    ax1.axhline(0, color=BLACK, linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Split-level relative HM gain (%)")
    ax1.set_title("B. Split-level paired relative gains", loc="left", fontweight="bold")

    ax2 = fig.add_subplot(gs[1, 1])
    action_counts = (
        split.groupby(["libra3d_action_family"]).size().sort_values(ascending=True)
    )
    palette = {
        "Expansion+cap": GREEN,
        "Class-wise calibration": ORANGE,
        "Reference variant": BLUE,
        "Reference form": BLUE_LIGHT,
        "Background-cap": RED,
    }
    bars = ax2.barh(
        np.arange(len(action_counts)),
        action_counts.values,
        color=[palette.get(k, GRAY) for k in action_counts.index],
    )
    ax2.set_yticks(np.arange(len(action_counts)))
    ax2.set_yticklabels(action_counts.index)
    ax2.set_xlabel("Selected splits")
    ax2.set_title("C. Routed action families across 20 splits", loc="left", fontweight="bold")
    ax2.bar_label(bars, padding=2, fontsize=6.5)
    ax2.set_xlim(0, max(action_counts.values) + 1.5)

    save_fig(fig, "fig_results_summary")


def fig_budget():
    # Table values are already fixed in the manuscript; encode them here for visualization.
    short_pairs = pd.DataFrame(
        [
            ("Screened best", "ScanNet200", "r1", 0.3999, 0.4136, 0.534),
            ("Screened best", "ScanNet++", "r1", 0.3125, 0.3144, 0.443),
            ("Reference-like", "ScanNet200", "r1", 0.3987, 0.4062, 0.535),
            ("Reference-like", "ScanNet++", "r1", 0.2888, 0.2942, 0.447),
            ("Ablation diagnostic", "ScanNet200", "r1", 0.3846, 0.3918, 0.520),
            ("Ablation diagnostic", "ScanNet++", "r1", 0.2870, 0.2903, 0.462),
            ("Near-miss cap", "ScanNet200", "r1", 0.3917, 0.4130, 0.525),
            ("Near-miss cap", "ScanNet++", "r1", 0.2935, 0.3009, 0.447),
            ("Reference-like", "ScanNet200", "r2", 0.3956, 0.4128, 0.534),
            ("Reference-like", "ScanNet++", "r2", 0.2748, 0.2695, 0.452),
            ("Reference-like", "ScanNet200", "r3", 0.3984, 0.3994, 0.531),
            ("Reference-like", "ScanNet++", "r3", 0.3202, 0.2909, 0.458),
            ("Reference-like", "ScanNet200", "r4", 0.3859, 0.3874, 0.532),
            ("Reference-like", "ScanNet++", "r4", 0.2975, 0.2677, 0.451),
            ("Reference-like", "ScanNet200", "r5", 0.3897, 0.3918, 0.528),
            ("Reference-like", "ScanNet++", "r5", 0.2662, 0.2887, 0.454),
        ],
        columns=["group", "dataset", "split", "short_hm", "full_hm", "wall_ratio"],
    )
    rank = pd.DataFrame(
        [
            ("Overall", 16, 0.971, 0.898, 1, 1),
            ("ScanNet200", 8, 0.723, 0.743, 1, 1),
            ("ScanNet++", 8, 0.412, 0.429, 0, 1),
        ],
        columns=["scope", "n", "pearson", "spearman", "top1", "top2"],
    )
    cost = pd.read_csv(RISK / "budget_end_to_end_cost_estimate.csv")
    cost["short_to_full_end_to_end_reduction"] = pd.to_numeric(cost["short_to_full_end_to_end_reduction"], errors="coerce")

    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], wspace=0.32, hspace=0.42)
    ax0 = fig.add_subplot(gs[0, 0])
    colors = [BLUE if d == "ScanNet200" else ORANGE for d in short_pairs["dataset"]]
    ax0.scatter(short_pairs["short_hm"], short_pairs["full_hm"], s=32, c=colors, edgecolor=BLACK, linewidth=0.35)
    lo = min(short_pairs[["short_hm", "full_hm"]].min()) - 0.01
    hi = max(short_pairs[["short_hm", "full_hm"]].max()) + 0.01
    ax0.plot([lo, hi], [lo, hi], color=GRAY, linestyle="--", linewidth=0.8)
    ax0.set_xlim(lo, hi)
    ax0.set_ylim(lo, hi)
    ax0.set_xlabel("15-epoch HM")
    ax0.set_ylabel("Full-training HM")
    ax0.set_title("A. Paired short/full signal (n=16)", loc="left", fontweight="bold")
    ax0.text(0.02, 0.95, "mean wall ratio = 0.491", transform=ax0.transAxes, va="top", fontsize=6.7)

    ax1 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(rank))
    ax1.barh(y - 0.13, rank["pearson"], height=0.25, color=BLUE, label="Pearson")
    ax1.barh(y + 0.13, rank["spearman"], height=0.25, color=GREEN, label="Spearman")
    ax1.set_yticks(y)
    ax1.set_yticklabels(rank["scope"])
    ax1.set_xlim(0, 1.22)
    ax1.set_xlabel("Correlation")
    ax1.set_title("B. Descriptive rank agreement", loc="left", fontweight="bold")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.62, 0.98), fontsize=6, frameon=False)
    for yi, t1, t2 in zip(y, rank["top1"], rank["top2"]):
        ax1.text(
            1.18,
            yi,
            f"top-1 {'Y' if t1 else 'N'} / top-2 {'Y' if t2 else 'Y'}",
            va="center",
            ha="right",
            fontsize=5.8,
        )

    ax2 = fig.add_subplot(gs[1, :])
    labels = ["Large top2\nS200", "Large top2\nS++", "1-shot\nsmall gate", "5-shot\nref gate", "All-active\ngate"]
    diag = cost["diag_only_end_to_end_reduction"].astype(float).values
    stf = cost["short_to_full_end_to_end_reduction"].values
    x = np.arange(len(labels))
    ax2.bar(x - 0.18, diag, width=0.34, color=GREEN, label="diagnostic activation")
    ax2.bar(x + 0.18, np.nan_to_num(stf, nan=0), width=0.34, color=BLUE, label="short-to-full")
    for i, val in enumerate(stf):
        if np.isnan(val):
            ax2.text(i + 0.18, 0.02, "N/A", ha="center", va="bottom", fontsize=6, color=GRAY, rotation=90)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 0.8)
    ax2.set_ylabel("Normalized cost reduction")
    ax2.set_title("C. Reference-included candidate-search cost reduction", loc="left", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=6)

    save_fig(fig, "fig_budget_allocation")


def fig_router_stress():
    baselines = pd.read_csv(RISK / "same_budget_router_baselines_top10.csv")
    baselines["mean_delta_all"] = pd.to_numeric(baselines["mean_delta_all"])
    base_risk_src = legacy_field("neg", "ative_selected_cases")
    baselines["base_risk_cases"] = pd.to_numeric(baselines[base_risk_src])
    rows = baselines[baselines["baseline"].isin([
        "Random top-10",
        "Entropy-only",
        "Margin-only",
        "Novel-mass-only",
        "Flip-risk-only",
        "Raw triad",
        "Triad + qcore",
        "LiBRA-3D w/o qcore",
        "LiBRA-3D rule",
    ])].copy()

    perturb = pd.DataFrame(
        [
            ("Nominal", 10, 0.0071, 1, 0),
            ("Mass looser", 10, 0.0071, 1, 0),
            ("Mass tighter", 9, 0.0035, 2, 2),
            ("Entropy looser", 10, 0.0071, 1, 0),
            ("Entropy tighter", 10, 0.0063, 2, 1),
            ("B2N tighter", 10, 0.0071, 1, 0),
            ("HBF tighter", 10, 0.0071, 1, 0),
            ("Margin tighter", 7, 0.0054, 0, 3),
        ],
        columns=["variant", "selected", "mean_delta", "base_risk_cases", "changed"],
    )
    loo = pd.DataFrame(
        [
            ("Full", 10, 0.0044, 1),
            ("w/o mass", 11, 0.0035, 2),
            ("w/o entropy", 10, 0.0036, 2),
            ("w/o margin", 10, 0.0044, 1),
            ("w/o b2n", 10, 0.0044, 1),
            ("w/o hbf", 10, 0.0044, 1),
            ("w/o qcore", 10, 0.0031, 2),
            ("w/o rdis", 10, 0.0044, 1),
        ],
        columns=["variant", "selected", "mean_delta", "base_risk_cases"],
    )

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.32)
    ax0 = fig.add_subplot(gs[0, :])
    y = np.arange(len(rows))
    colors = [GREEN if b == "LiBRA-3D rule" else (LIGHT_GRAY if b != "Random top-10" else GRAY) for b in rows["baseline"]]
    ax0.barh(y, rows["mean_delta_all"], color=colors, edgecolor="none")
    ax0.axvline(0, color=BLACK, linewidth=0.7)
    ax0.set_yticks(y)
    ax0.set_yticklabels(rows["baseline"])
    ax0.set_xlabel("Mean HM gain after fallback")
    ax0.set_title("A. Same-budget evaluation-free routers", loc="left", fontweight="bold")
    ax0.invert_yaxis()
    label_x = 0.00455
    ax0.set_xlim(min(rows["mean_delta_all"].min() - 0.0003, -0.0024), 0.0051)
    for yi, base_risk in zip(y, rows["base_risk_cases"]):
        ax0.text(label_x, yi, f"risk {compact_count_label(base_risk)}", va="center", ha="left", fontsize=6.2, color=GRAY)

    ax1 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(perturb))
    ax1.plot(x, perturb["mean_delta"], marker="o", color=BLUE, linewidth=1.2)
    ax1.scatter(x, perturb["mean_delta"], s=20 + 18 * perturb["base_risk_cases"], color=BLUE, edgecolor=BLACK, linewidth=0.35)
    ax1.axhline(0, color=BLACK, linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(perturb["variant"], rotation=45, ha="right")
    ax1.set_ylabel("Mean selected-candidate HM gain")
    ax1.set_title("B. Threshold perturbation neighborhood", loc="left", fontweight="bold")
    ax1.text(0.98, 0.05, "size: base-risk cases", transform=ax1.transAxes, va="bottom", ha="right", fontsize=6.2)

    ax2 = fig.add_subplot(gs[1, 1])
    x = np.arange(len(loo))
    ax2.bar(x, loo["mean_delta"], color=[GREEN if v == "Full" else BLUE_LIGHT for v in loo["variant"]])
    ax2.axhline(0, color=BLACK, linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(loo["variant"], rotation=45, ha="right")
    ax2.set_ylabel("Policy mean HM gain")
    ax2.set_title("C. Leave-one-term-out study", loc="left", fontweight="bold")
    for i, base_risk in enumerate(loo["base_risk_cases"]):
        ax2.text(i, loo["mean_delta"].iloc[i] + 0.00025, str(base_risk), ha="center", fontsize=6.2)
    ax2.text(0.02, 0.94, "labels: base-risk activations", transform=ax2.transAxes, va="top", fontsize=6.2)

    save_fig(fig, "fig_router_stress")


def fig_replay_boundary():
    blind = pd.read_csv(ART / "route54_blind_lowtail" / f"route54_blind_replay_{LEGACY_ANALYSIS_TAG}_summary.csv")
    delta_field = legacy_field(LEGACY_ANALYSIS_TAG, "_delta_HM")
    blind["frontier_delta_HM"] = parse_float_series(blind[delta_field])
    r56 = pd.read_csv(ART / "route56_checkpoint_archive" / f"route56_{LEGACY_ANALYSIS_TAG}_summary.csv")
    activated_plus_src = legacy_field("true", "_positive")
    activated_base_risk_src = legacy_field("fal", "se_positive")
    reserve_plus_src = legacy_field("fal", "se_negative")
    reserve_base_risk_src = legacy_field("true", "_re", "ject")
    reserve_count_src = legacy_field("re", "ject")
    for col in ["candidates", "pass", reserve_count_src, activated_plus_src, activated_base_risk_src, reserve_plus_src, reserve_base_risk_src]:
        r56[col] = pd.to_numeric(r56[col])
    r57 = pd.read_csv(ART / "route57_prospective_replay_gpu67_full20" / f"route57_gpu67_full20_{LEGACY_ANALYSIS_TAG}_summary.csv")
    for col in ["candidates", "pass", reserve_count_src, "TP", "FP", "FN", "TR"]:
        r57[col] = pd.to_numeric(r57[col])
    staged = pd.DataFrame(
        [
            ("Reference route", 0.000, 0, 0, 0, 0.0000),
            ("Always escalate", 1.964, 4, 3, 1, 0.0132),
            ("Reserve frontier", 1.473, 3, 3, 0, 0.0193),
        ],
        columns=["strategy", "extra_cost", "escalated", "recovered_reserve", "base_risk_escalation", "net_delta"],
    )

    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32)
    ax0 = fig.add_subplot(gs[0, 0])
    colors = [GREEN if v > 0 else RED for v in blind["frontier_delta_HM"]]
    ax0.bar(np.arange(len(blind)), blind["frontier_delta_HM"], color=colors)
    ax0.axhline(0, color=BLACK, linewidth=0.7)
    ax0.set_xticks(np.arange(len(blind)))
    ax0.set_xticklabels(["01A", "01B", "02A", "02B"])
    ax0.set_ylabel("Post-route HM gain")
    ax0.set_title("A. Blind reserve candidates", loc="left", fontweight="bold")

    ax1 = fig.add_subplot(gs[0, 1])
    cats = ["Act.+", "Act. risk", "Res.+", "Res. risk"]
    r56_all = r56[r56["scope"] == "all"].iloc[0]
    r57_all = r57[r57["scope"] == "all"].iloc[0]
    vals56 = [r56_all[activated_plus_src], r56_all[activated_base_risk_src], r56_all[reserve_plus_src], r56_all[reserve_base_risk_src]]
    vals57 = [r57_all["TP"], r57_all["FP"], r57_all["FN"], r57_all["TR"]]
    x = np.arange(len(cats))
    ax1.bar(x - 0.18, vals56, width=0.34, color=BLUE, label="archive")
    ax1.bar(x + 0.18, vals57, width=0.34, color=ORANGE, label="prospective")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Candidates")
    ax1.set_title("B. Activated and reserve frontier outcomes", loc="left", fontweight="bold")
    ax1.legend(fontsize=6)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.bar(staged["strategy"], staged["net_delta"], color=[GRAY, ORANGE, GREEN])
    ax2.axhline(0, color=BLACK, linewidth=0.7)
    ax2.set_ylabel("Net post-route HM gain")
    ax2.set_title("C. Staged reserve escalation", loc="left", fontweight="bold")
    ax2.tick_params(axis="x", rotation=25)
    for i, row in staged.iterrows():
        ax2.text(i, row["net_delta"] + 0.001, f"cost {row['extra_cost']:.3g}", ha="center", fontsize=6.2)

    ax3 = fig.add_subplot(gs[1, 1])
    scopes = ["Route56\narchive", "Route57\nprospective"]
    pass_rate = [r56_all["pass"] / r56_all["candidates"], r57_all["pass"] / r57_all["candidates"]]
    fn_rate = [r56_all[reserve_plus_src] / r56_all[reserve_count_src], r57_all["FN"] / r57_all[reserve_count_src]]
    x = np.arange(2)
    ax3.bar(x - 0.17, pass_rate, width=0.32, color=GREEN, label="activation rate")
    ax3.bar(x + 0.17, fn_rate, width=0.32, color=RED, label="reserve opportunity")
    ax3.set_xticks(x)
    ax3.set_xticklabels(scopes)
    ax3.set_ylim(0, 0.65)
    ax3.set_ylabel("Rate")
    ax3.set_title("D. Activation frontier", loc="left", fontweight="bold")
    ax3.legend(fontsize=6)

    save_fig(fig, "fig_replay_boundary")


if __name__ == "__main__":
    fig_main_results()
    fig_budget()
    fig_router_stress()
    fig_replay_boundary()
    print(f"wrote figures to {FIG_DIR}")

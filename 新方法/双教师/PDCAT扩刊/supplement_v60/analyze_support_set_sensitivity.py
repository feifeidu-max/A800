"""Recalculate matched-support-set sensitivity from the frozen PDCAT v60 scores."""

import argparse
import csv
from decimal import Decimal
import hashlib
from pathlib import Path
from statistics import mean, median, stdev


SETTINGS = (("ScanNet200", 1), ("ScanNet200", 5), ("ScanNet++", 1), ("ScanNet++", 5))
GROUPS = tuple(f"regis{i}" for i in range(1, 6))


def read_pairs(path):
    pairs = {setting: {} for setting in SETTINGS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], int(row["shots"])
            group = row["fold"]
            if key not in pairs or group not in GROUPS or group in pairs[key]:
                raise ValueError(f"unexpected or duplicate setting/group: {key}, {group}")
            ours, baseline, delta = (Decimal(row[field]) for field in
                                     ("ours_hm_pct", "baseline_hm_pct", "paired_delta_pt"))
            if (not all(value.is_finite() for value in (ours, baseline, delta))
                    or not 0 <= ours <= 100 or not 0 <= baseline <= 100 or ours - baseline != delta):
                raise ValueError(f"invalid paired scores: {key}, {group}")
            pairs[key][group] = ours, baseline, delta
    if any(set(groups) != set(GROUPS) for groups in pairs.values()):
        raise ValueError("expected five matched support groups per setting")
    return pairs


def summarize(pairs):
    results = []
    for setting, groups in pairs.items():
        ours, baseline, deltas = zip(*(groups[group] for group in GROUPS))
        omitted = tuple(mean(d for j, d in enumerate(deltas) if j != i) for i in range(len(GROUPS)))
        row = {"dataset": setting[0], "shots": setting[1], "n_matched_groups": len(GROUPS),
               "pdcat_hm_mean_pct": mean(ours), "hop3d_hm_mean_pct": mean(baseline),
               "paired_mean_pt": mean(deltas), "paired_median_pt": median(deltas),
               "paired_sd_pt": round(stdev(deltas), 6), "groups_with_gain": sum(d > 0 for d in deltas),
               "omit_one_min_pt": min(omitted), "omit_one_max_pt": max(omitted),
               "omit_one_positive_count": sum(d > 0 for d in omitted)}
        row.update({f"paired_{g}_pt": d for g, d in zip(GROUPS, deltas)})
        row.update({f"omit_{g}_mean_pt": d for g, d in zip(GROUPS, omitted)})
        results.append(row)
    return results


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 2.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.22, right=.985, bottom=.28, top=.85, wspace=.18)
    labels = [f"{r['dataset']}  {r['shots']}-shot" for r in rows]
    for i, row in enumerate(rows):
        deltas = [float(row[f"paired_{g}_pt"]) for g in GROUPS]
        left.scatter(deltas, [i + off for off in (-.20, -.10, 0, .10, .20)], s=26, zorder=3,
                     color=["#11726f" if x > 0 else "#aa572e" for x in deltas])
        low, high = (float(row[field]) for field in ("omit_one_min_pt", "omit_one_max_pt"))
        right.plot([low, high], [i, i], color="#384452", lw=2, solid_capstyle="round", zorder=2)
        right.scatter([low, high], [i, i], s=17, color="#384452", zorder=3)
        right.scatter(float(row["paired_mean_pt"]), i, marker="D", s=32, color="#11726f",
                      edgecolor="white", linewidth=.5, zorder=4)
    left.set_yticks(range(len(rows)), labels)
    right.tick_params(axis="y", left=False, labelleft=False)
    left.tick_params(axis="y", length=0, pad=7)
    left.set_ylim(len(rows) - .45, -.55)
    left.set_xlim(-1.55, 3.35)
    for axis, title in ((left, "Five matched support sets"), (right, "Omit one support set")):
        axis.set_title(title, fontweight="semibold", pad=7)
        axis.axvline(0, ls="--", lw=1, color="#778490", zorder=0)
        axis.grid(axis="x", color="#e0e5e9", lw=.65, zorder=0)
        axis.set_xlabel("HM difference vs. HOP3D (points)", labelpad=5)
    fig.text(.22, .048, "Left: one dot per matching support set. Right: omission range; diamond = full five-set mean.",
             fontsize=8, color="#384452")
    for extension in ("pdf", "png"):
        fig.savefig(out / f"support_set_sensitivity.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    rows = summarize(read_pairs(args.source))
    sha = hashlib.sha256(args.source.read_bytes()).hexdigest()
    for row in rows:
        row["source_sha256"] = sha
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "support_set_sensitivity.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output_dir)
    print(f"Verified {len(rows)} settings, {len(rows) * len(GROUPS)} matched pairs.")
    print(f"Source SHA-256: {sha}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


DATASETS = ("scannet200", "scannetpp")
SPLITS = tuple(f"regis{i}" for i in range(1, 6))
GATES = {
    "BSSR-v1a": {
        "support_margin_mean_min": 2.40,
        "support_negative_count_max": 3,
        "base_win_ratio_max": 0.64,
    },
    "BSSR-v1b": {
        "support_margin_mean_min": 2.30,
        "support_negative_count_max": 3,
        "base_win_ratio_max": 0.65,
    },
    "BSSR-v1c": {
        "support_margin_mean_min": 2.20,
        "support_negative_count_max": 3,
        "base_win_ratio_max": 0.66,
    },
}
SUMMARY_RE = re.compile(
    r"^(?P<dataset>scannet200|scannetpp)\s+"
    r"(?P<method>baseline_original|rccs_guard)\s+"
    r"(?P<split>regis[1-5])\s+test\s+"
    r"mIoU=(?P<mIoU>[0-9.\-]+)\s+"
    r"Base=(?P<Base>[0-9.\-]+)\s+"
    r"Novel=(?P<Novel>[0-9.\-]+)\s+"
    r"HM=(?P<HM>[0-9.\-]+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline BSSR-LFER replay for route18 k1/k5 regis1-first validation."
    )
    parser.add_argument("--k1-exact", required=True)
    parser.add_argument("--k1-family", required=True)
    parser.add_argument("--k1-candidate-summary", required=True)
    parser.add_argument("--k5-clean", required=True)
    parser.add_argument("--k5-family", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def parse_summary(path: str | Path) -> dict[tuple[str, str, str], dict[str, float]]:
    metrics: dict[tuple[str, str, str], dict[str, float]] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        match = SUMMARY_RE.search(line.strip())
        if not match:
            continue
        method = "baseline" if match.group("method") == "baseline_original" else "v3U"
        key = (match.group("dataset"), match.group("split"), method)
        metrics[key] = {
            "mIoU": float(match.group("mIoU")),
            "Base": float(match.group("Base")),
            "Novel": float(match.group("Novel")),
            "HM": float(match.group("HM")),
        }
    missing = [
        (dataset, split, method)
        for dataset in DATASETS
        for split in SPLITS
        for method in ("baseline", "v3U")
        if (dataset, split, method) not in metrics
    ]
    if missing:
        raise RuntimeError(f"candidate summary missing metrics: {missing[:8]}")
    return metrics


def as_index(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        out[(row["dataset"], row["split"])] = row
    return out


def gate_passes(row: dict[str, str], gate: dict[str, float]) -> bool:
    return (
        to_float(row.get("support_margin_mean")) >= gate["support_margin_mean_min"]
        and to_float(row.get("support_negative_count")) <= gate["support_negative_count_max"]
        and to_float(row.get("base_win_ratio")) <= gate["base_win_ratio_max"]
    )


def metric_row(
    *,
    shot: int,
    dataset: str,
    split: str,
    router: str,
    selected_method: str,
    selected_family: str,
    metrics: dict[str, float],
    baseline: dict[str, float] | None,
    frozen5: dict[str, str] | None,
    oracle: str,
    oracle_hm: float,
    diag: dict[str, str] | None,
    uses_metric_feedback: bool = False,
) -> dict[str, object]:
    hm = float(metrics["HM"])
    baseline_hm = "" if baseline is None else baseline["HM"]
    frozen5_hm = "" if frozen5 is None else frozen5.get("HM", "")
    gap_to_oracle = hm - oracle_hm if oracle_hm else ""
    return {
        "shot": shot,
        "dataset": dataset,
        "split": split,
        "router": router,
        "selected_method": selected_method,
        "selected_family": selected_family,
        "Base": metrics["Base"],
        "Novel": metrics["Novel"],
        "HM": hm,
        "baseline_HM": baseline_hm,
        "frozen5_HM": frozen5_hm,
        "oracle": oracle,
        "oracle_HM": oracle_hm,
        "gap_to_oracle": gap_to_oracle,
        "base_win_ratio": "" if diag is None else diag.get("base_win_ratio", ""),
        "support_margin_mean": "" if diag is None else diag.get("support_margin_mean", ""),
        "support_negative_count": "" if diag is None else diag.get("support_negative_count", ""),
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_metric_feedback": uses_metric_feedback,
    }


def family_of(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW"):
        return "CW"
    if method in {"baseline", "v3U"}:
        return method
    return method.split("_", 1)[0]


def build_rows(
    *,
    k1_family: dict[tuple[str, str], dict[str, str]],
    k5_family: dict[tuple[str, str], dict[str, str]],
    candidate_metrics: dict[tuple[str, str, str], dict[str, float]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for split in SPLITS:
            k1 = k1_family[(dataset, split)]
            baseline = candidate_metrics[(dataset, split, "baseline")]
            v3u = candidate_metrics[(dataset, split, "v3U")]
            oracle = k1.get("oracle", "baseline")
            oracle_hm = to_float(k1.get("oracle_HM"))

            rows.append(
                metric_row(
                    shot=1,
                    dataset=dataset,
                    split=split,
                    router="frozen5",
                    selected_method=k1["selected_method"],
                    selected_family=family_of(k1["selected_method"]),
                    metrics={
                        "mIoU": to_float(k1.get("mIoU")),
                        "Base": to_float(k1.get("Base")),
                        "Novel": to_float(k1.get("Novel")),
                        "HM": to_float(k1.get("HM")),
                    },
                    baseline=baseline,
                    frozen5=k1,
                    oracle=oracle,
                    oracle_hm=oracle_hm,
                    diag=k1,
                )
            )
            rows.append(
                metric_row(
                    shot=1,
                    dataset=dataset,
                    split=split,
                    router="BSSR-v0",
                    selected_method="baseline",
                    selected_family="baseline",
                    metrics=baseline,
                    baseline=baseline,
                    frozen5=k1,
                    oracle=oracle,
                    oracle_hm=oracle_hm,
                    diag=k1,
                )
            )
            for name, gate in GATES.items():
                use_v3u = gate_passes(k1, gate)
                rows.append(
                    metric_row(
                        shot=1,
                        dataset=dataset,
                        split=split,
                        router=name,
                        selected_method="v3U" if use_v3u else "baseline",
                        selected_family="v3U" if use_v3u else "baseline",
                        metrics=v3u if use_v3u else baseline,
                        baseline=baseline,
                        frozen5=k1,
                        oracle=oracle,
                        oracle_hm=oracle_hm,
                        diag=k1,
                    )
                )

            k5 = k5_family[(dataset, split)]
            k5_metrics = {
                "mIoU": to_float(k5.get("mIoU")),
                "Base": to_float(k5.get("Base")),
                "Novel": to_float(k5.get("Novel")),
                "HM": to_float(k5.get("HM")),
            }
            for router in ("frozen5", "BSSR-v0", *GATES.keys()):
                rows.append(
                    metric_row(
                        shot=5,
                        dataset=dataset,
                        split=split,
                        router=router,
                        selected_method=k5.get("collapsed_method") or k5.get("router_selected", ""),
                        selected_family=k5.get("router_family", ""),
                        metrics=k5_metrics,
                        baseline=None,
                        frozen5=None,
                        oracle=k5.get("router_selected", ""),
                        oracle_hm=k5_metrics["HM"],
                        diag=None,
                    )
                )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, object, object], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(row["shot"], row["dataset"], row["router"])].append(row)
    out = []
    for (shot, dataset, router), group in sorted(groups.items()):
        out.append(
            {
                "shot": shot,
                "dataset": dataset,
                "router": router,
                "n": len(group),
                "Base": mean(float(r["Base"]) for r in group),
                "Novel": mean(float(r["Novel"]) for r in group),
                "HM": mean(float(r["HM"]) for r in group),
                "delta_vs_baseline": mean(
                    float(r["HM"]) - float(r["baseline_HM"])
                    for r in group
                    if r["baseline_HM"] != ""
                )
                if any(r["baseline_HM"] != "" for r in group)
                else "",
                "delta_vs_frozen5": mean(
                    float(r["HM"]) - float(r["frozen5_HM"])
                    for r in group
                    if r["frozen5_HM"] != ""
                )
                if any(r["frozen5_HM"] != "" for r in group)
                else "",
            }
        )
    return out


def action_counts(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counter: Counter[tuple[object, object, object, object]] = Counter()
    for row in rows:
        counter[(row["shot"], row["dataset"], row["router"], row["selected_family"])] += 1
    return [
        {
            "shot": shot,
            "dataset": dataset,
            "router": router,
            "selected_family": selected_family,
            "count": count,
        }
        for (shot, dataset, router, selected_family), count in sorted(counter.items())
    ]


def write_summary(path: Path, means_rows: list[dict[str, object]], regis1_means: list[dict[str, object]]) -> None:
    lines = ["Route18 P0 BSSR-LFER replay summary", ""]
    for title, rows in (("regis1 validation", regis1_means), ("full5 confirmation", means_rows)):
        lines.append(f"[{title}]")
        for row in rows:
            lines.append(
                "shot={shot} dataset={dataset} router={router} n={n} "
                "Base={Base:.4f} Novel={Novel:.4f} HM={HM:.4f} "
                "delta_vs_baseline={delta_vs_baseline} delta_vs_frozen5={delta_vs_frozen5}".format(
                    **{
                        **row,
                        "delta_vs_baseline": (
                            ""
                            if row["delta_vs_baseline"] == ""
                            else f"{float(row['delta_vs_baseline']):+.4f}"
                        ),
                        "delta_vs_frozen5": (
                            ""
                            if row["delta_vs_frozen5"] == ""
                            else f"{float(row['delta_vs_frozen5']):+.4f}"
                        ),
                    }
                )
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    k1_family = as_index(read_csv(args.k1_family))
    k5_family = as_index(read_csv(args.k5_family))
    candidate_metrics = parse_summary(args.k1_candidate_summary)

    rows = build_rows(
        k1_family=k1_family,
        k5_family=k5_family,
        candidate_metrics=candidate_metrics,
    )
    regis1_rows = [row for row in rows if row["split"] == "regis1"]
    fieldnames = list(rows[0].keys())

    write_csv(output_dir / "route18_bssr_p0_regis1_per_split.csv", regis1_rows, fieldnames)
    write_csv(output_dir / "route18_bssr_p0_per_split.csv", rows, fieldnames)

    regis1_means = summarize(regis1_rows)
    means_rows = summarize(rows)
    means_fields = list(means_rows[0].keys())
    write_csv(output_dir / "route18_bssr_p0_regis1_means.csv", regis1_means, means_fields)
    write_csv(output_dir / "route18_bssr_p0_means.csv", means_rows, means_fields)

    counts = action_counts(rows)
    write_csv(output_dir / "route18_bssr_p0_action_counts.csv", counts, list(counts[0].keys()))

    manifest = {
        "inputs": {
            "k1_exact": args.k1_exact,
            "k1_family": args.k1_family,
            "k1_candidate_summary": args.k1_candidate_summary,
            "k5_clean": args.k5_clean,
            "k5_family": args.k5_family,
        },
        "routers": ["frozen5", "BSSR-v0", *GATES.keys()],
        "gates": GATES,
        "notes": [
            "BSSR-v0 uses baseline for 1-shot and current family-collapse for 5-shot.",
            "BSSR-v1a/b/c are fixed narrow v3U gates using label-free diagnostics only.",
            "No dataset id, split id, HM, IoU, query labels, or test labels are used for routing.",
        ],
    }
    (output_dir / "route18_bssr_p0_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_summary(output_dir / "summary_route18_bssr_p0.txt", means_rows, regis1_means)
    print((output_dir / "summary_route18_bssr_p0.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

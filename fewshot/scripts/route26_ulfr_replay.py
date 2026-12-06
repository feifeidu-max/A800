#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
R23 = ROOT / "tmp" / "route23_current"
R25 = ROOT / "tmp" / "route25_current"
OUT = ROOT / "tmp" / "route26_current"


REFERENCE_MEAN = {
    (1, "scannet200"): 0.4038,
    (1, "scannetpp"): 0.2965,
    (5, "scannet200"): 0.4469,
    (5, "scannetpp"): 0.3274,
}


def f(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def pass_full(row: dict[str, object], *, drop: str = "") -> bool:
    checks = {
        "mass": f(row.get("delta_novel_mass")) < 0.0,
        "entropy": f(row.get("delta_entropy")) < 0.0,
        "margin": f(row.get("delta_abs_margin")) > 0.0,
    }
    if drop:
        checks.pop(drop, None)
    return all(checks.values())


def recovery_score(row: dict[str, object]) -> float:
    return (
        -f(row.get("delta_novel_mass"))
        - f(row.get("delta_entropy"))
        + f(row.get("delta_abs_margin"))
        - f(row.get("high_conf_base_flip_ratio"), 0.0)
        - f(row.get("base_to_novel_ratio"), 0.0)
        - 0.25 * f(row.get("disagreement_ratio"), 0.0)
    )


def load_route21_reference() -> dict[tuple[int, str, str], dict[str, object]]:
    refs: dict[tuple[int, str, str], dict[str, object]] = {}
    for row in read_csv(R23 / "route21_p6_final_per_split.csv"):
        key = (1, row["dataset"], row["split"])
        refs[key] = {
            "shot": 1,
            "dataset": row["dataset"],
            "split": row["split"],
            "method": row["selected_method"],
            "family": row["selected_family"],
            "HM": f(row["HM"]),
            "Base": f(row["Base"]),
            "Novel": f(row["Novel"]),
            "source": "route21_p6_reference",
        }
    return refs


def load_k5_reference() -> dict[tuple[int, str, str], dict[str, object]]:
    refs: dict[tuple[int, str, str], dict[str, object]] = {}
    for row in read_csv(R25 / "router_policy_replay_audit_table.csv"):
        key = (5, row["dataset"], row["split"])
        refs[key] = {
            "shot": 5,
            "dataset": row["dataset"],
            "split": row["split"],
            "method": row["selected_method"],
            "family": row["selected_method"],
            "HM": f(row["HM"]),
            "Base": f(row["Base"]),
            "Novel": f(row["Novel"]),
            "source": "route25_family_lfer_reference",
        }
    return refs


def normalize_diag_row(
    row: dict[str, str],
    *,
    shot: int,
    reference_hm: float,
    source: str,
) -> dict[str, object]:
    candidate = row.get("candidate") or row.get("candidate_method") or row.get("method") or ""
    candidate_hm = f(
        row.get("candidate_HM")
        or row.get("candidate_HM_audit_only")
        or row.get("HM")
    )
    ref_hm = f(row.get("route21_HM") or row.get("safe_HM_audit_only"), reference_hm)

    def delta(name: str, cand_name: str, ref_name: str) -> float:
        if row.get(name) not in (None, ""):
            return f(row.get(name))
        return f(row.get(cand_name)) - f(row.get(ref_name))

    return {
        "shot": shot,
        "dataset": row["dataset"],
        "split": row.get("split", "regis1"),
        "candidate": candidate,
        "family": row.get("family") or row.get("candidate_method") or candidate,
        "candidate_HM": candidate_hm,
        "reference_HM_for_audit": reference_hm,
        "delta_vs_reference_HM": candidate_hm - reference_hm,
        "delta_vs_diag_ref_HM": candidate_hm - ref_hm,
        "delta_novel_mass": delta("delta_novel_mass", "candidate_novel_mass", "ref_novel_mass"),
        "delta_entropy": delta("delta_entropy", "candidate_entropy", "ref_entropy"),
        "delta_abs_margin": delta("delta_abs_margin", "candidate_abs_margin", "ref_abs_margin"),
        "base_to_novel_ratio": f(row.get("base_to_novel_ratio")),
        "novel_to_base_ratio": f(row.get("novel_to_base_ratio")),
        "high_conf_base_flip_ratio": f(row.get("high_conf_base_flip_ratio")),
        "disagreement_ratio": f(row.get("disagreement_ratio") or row.get("candidate_ref_disagreement_ratio")),
        "low_margin_change_total_ratio": f(row.get("low_margin_change_total_ratio")),
        "source": source,
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_metric_feedback_for_deployed_rule": False,
    }


def load_k1_candidates(refs: dict[tuple[int, str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in ["scannet200", "scannetpp"]:
        for row in read_csv(R23 / f"route23_family_diag_regis1_{dataset}.csv"):
            ref = refs[(1, dataset, "regis1")]
            rows.append(
                normalize_diag_row(
                    row,
                    shot=1,
                    reference_hm=f(ref["HM"]),
                    source=f"route23_family_diag_regis1_{dataset}",
                )
            )

    for path in [
        R23 / "route23_p2_pair_diag_scannet200_b12.csv",
        R23 / "route23_p2_pair_diag_scannetpp_b12.csv",
        R23 / "route23_p3_pair_diag_balanced_missing_b12.csv",
    ]:
        for row in read_csv(path):
            ref = refs[(1, row["dataset"], row["split"])]
            rows.append(
                normalize_diag_row(
                    row,
                    shot=1,
                    reference_hm=f(ref["HM"]),
                    source=path.name,
                )
            )
    return rows


def load_k5_candidates(refs: dict[tuple[int, str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in [
        R25 / "route25_k5_v3u_vs_v3j_pair_diag_scannet200_b12.csv",
        R25 / "route25_k5_v3u_vs_v3j_pair_diag_scannetpp_b12.csv",
    ]:
        for row in read_csv(path):
            ref = refs[(5, row["dataset"], row["split"])]
            rows.append(
                normalize_diag_row(
                    row,
                    shot=5,
                    reference_hm=f(ref["HM"]),
                    source=path.name,
                )
            )
    return rows


def replay(
    refs: dict[tuple[int, str, str], dict[str, object]],
    candidates: list[dict[str, object]],
    *,
    drop: str = "",
) -> list[dict[str, object]]:
    by_key: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in candidates:
        by_key[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)

    out: list[dict[str, object]] = []
    for key, ref in sorted(refs.items()):
        passed = [row for row in by_key.get(key, []) if pass_full(row, drop=drop)]
        if passed:
            selected = max(passed, key=recovery_score)
            out.append(
                {
                    "shot": key[0],
                    "dataset": key[1],
                    "split": key[2],
                    "selected_method": selected["candidate"],
                    "selected_family": selected["family"],
                    "selected_source": selected["source"],
                    "selected_by_ulfr": True,
                    "Base": "",
                    "Novel": "",
                    "HM": selected["candidate_HM"],
                    "reference_method": ref["method"],
                    "reference_HM": ref["HM"],
                    "delta_vs_reference_HM": f(selected["candidate_HM"]) - f(ref["HM"]),
                    "recovery_score": recovery_score(selected),
                    "delta_novel_mass": selected["delta_novel_mass"],
                    "delta_entropy": selected["delta_entropy"],
                    "delta_abs_margin": selected["delta_abs_margin"],
                    "base_to_novel_ratio": selected["base_to_novel_ratio"],
                    "high_conf_base_flip_ratio": selected["high_conf_base_flip_ratio"],
                    "uses_dataset_identity": False,
                    "uses_split_identity": False,
                    "uses_metric_feedback_for_deployed_rule": False,
                }
            )
        else:
            out.append(
                {
                    "shot": key[0],
                    "dataset": key[1],
                    "split": key[2],
                    "selected_method": ref["method"],
                    "selected_family": ref["family"],
                    "selected_source": ref["source"],
                    "selected_by_ulfr": False,
                    "Base": ref["Base"],
                    "Novel": ref["Novel"],
                    "HM": ref["HM"],
                    "reference_method": ref["method"],
                    "reference_HM": ref["HM"],
                    "delta_vs_reference_HM": 0.0,
                    "recovery_score": "",
                    "delta_novel_mass": "",
                    "delta_entropy": "",
                    "delta_abs_margin": "",
                    "base_to_novel_ratio": "",
                    "high_conf_base_flip_ratio": "",
                    "uses_dataset_identity": False,
                    "uses_split_identity": False,
                    "uses_metric_feedback_for_deployed_rule": False,
                }
            )
    return out


def summarize(rows: list[dict[str, object]], label: str) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for shot in sorted({int(row["shot"]) for row in rows}):
        for dataset in sorted({str(row["dataset"]) for row in rows if int(row["shot"]) == shot}):
            ds_rows = [row for row in rows if int(row["shot"]) == shot and str(row["dataset"]) == dataset]
            hm = mean([f(row["HM"]) for row in ds_rows])
            ref_hm = REFERENCE_MEAN.get((shot, dataset), mean([f(row["reference_HM"]) for row in ds_rows]))
            out.append(
                {
                    "policy": label,
                    "shot": shot,
                    "dataset": dataset,
                    "n": len(ds_rows),
                    "selected_count": sum(1 for row in ds_rows if str(row["selected_by_ulfr"]) == "True" or row["selected_by_ulfr"] is True),
                    "HM": hm,
                    "reference_mean_HM": ref_hm,
                    "delta_vs_reference_mean": hm - ref_hm,
                    "per_split_reference_mean": mean([f(row["reference_HM"]) for row in ds_rows]),
                    "delta_vs_per_split_reference": mean([f(row["delta_vs_reference_HM"]) for row in ds_rows]),
                }
            )
    return out


def random_control(
    refs: dict[tuple[int, str, str], dict[str, object]],
    candidates: list[dict[str, object]],
    actual: list[dict[str, object]],
    *,
    trials: int = 20000,
) -> list[dict[str, object]]:
    rng = random.Random(2602)
    by_key: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in candidates:
        by_key[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)

    out = []
    for shot in sorted({key[0] for key in refs}):
        keys = [key for key in sorted(refs) if key[0] == shot]
        eligible = [key for key in keys if by_key.get(key)]
        actual_count = sum(
            1
            for row in actual
            if int(row["shot"]) == shot
            and (row["selected_by_ulfr"] is True or str(row["selected_by_ulfr"]) == "True")
        )
        actual_sum = sum(f(row["delta_vs_reference_HM"]) for row in actual if int(row["shot"]) == shot)
        samples = []
        for _ in range(trials):
            selected_keys = set(rng.sample(eligible, k=min(actual_count, len(eligible))))
            total = 0.0
            for key in selected_keys:
                total += f(rng.choice(by_key[key])["delta_vs_reference_HM"])
            samples.append(total)
        ge = sum(1 for value in samples if value >= actual_sum)
        out.append(
            {
                "shot": shot,
                "actual_selected_count": actual_count,
                "actual_delta_sum": actual_sum,
                "random_trials": trials,
                "random_mean_delta_sum": mean(samples),
                "random_best_delta_sum": max(samples) if samples else 0.0,
                "p_random_ge_actual": ge / trials if trials else 0.0,
            }
        )
    return out


def write_p0_manifest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "route25_p1_failure_manifest.txt").write_text(
        "\n".join(
            [
                "Route25 P1 failure manifest",
                "MER-SG-lite is stopped; no Route25-P2/k5/full5 expansion.",
                "scannet200 k1 regis1: mIoU=0.3270 Base=0.6101 Novel=0.2515 HM=0.3562",
                "scannetpp  k1 regis1: mIoU=0.3114 Base=0.5439 Novel=0.1565 HM=0.2430",
                "mechanism: accept_ratio=0.0000 and downweight_ratio=1.0000 on both datasets.",
                "decision: switch to ULFR label-free action selection/replay.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(
        OUT / "route25_mer_sg_lite_ratio_summary.csv",
        [
            {
                "dataset": "scannet200",
                "shot": 1,
                "split": "regis1",
                "evaluable_ratio_on_baseline_ignore": 0.0476,
                "accept_ratio": 0.0,
                "downweight_ratio": 1.0,
                "entropy_mean": 0.9884,
                "margin_mean": 0.0310,
                "base_conflict_ratio": 0.2353,
                "partial_weight_mean": 0.35,
                "HM": 0.3562,
            },
            {
                "dataset": "scannetpp",
                "shot": 1,
                "split": "regis1",
                "evaluable_ratio_on_baseline_ignore": 0.1400,
                "accept_ratio": 0.0,
                "downweight_ratio": 1.0,
                "entropy_mean": 0.9708,
                "margin_mean": 0.0509,
                "base_conflict_ratio": 0.4172,
                "partial_weight_mean": 0.35,
                "HM": 0.2430,
            },
        ],
    )


def main() -> int:
    write_p0_manifest()
    refs = {}
    refs.update(load_route21_reference())
    refs.update(load_k5_reference())
    k1 = load_k1_candidates(refs)
    k5 = load_k5_candidates(refs)
    all_candidates = k1 + k5

    write_csv(OUT / "route26_ulfr_candidate_diagnostics.csv", all_candidates)
    write_csv(OUT / "route23_k1_recovery_signal_table.csv", k1)
    write_csv(OUT / "route25_k5_triadsignal_table.csv", k5)

    replay_rows = replay(refs, all_candidates)
    write_csv(OUT / "route26_ulfr_replay_all.csv", replay_rows)
    write_csv(OUT / "route26_ulfr_replay_k1.csv", [row for row in replay_rows if int(row["shot"]) == 1])
    write_csv(OUT / "route26_ulfr_replay_k5.csv", [row for row in replay_rows if int(row["shot"]) == 5])

    summaries = summarize(replay_rows, "full_triad")
    ablation_rows: list[dict[str, object]] = []
    for drop in ["mass", "entropy", "margin"]:
        rows = replay(refs, all_candidates, drop=drop)
        ablation_rows.extend(summarize(rows, f"drop_{drop}"))
    write_csv(OUT / "route26_ulfr_feature_ablation.csv", summaries + ablation_rows)

    controls = random_control(refs, all_candidates, replay_rows)
    write_csv(OUT / "route26_ulfr_random_control.csv", controls)

    lines = ["Route26 ULFR P1 replay summary", ""]
    for row in summaries:
        lines.append(
            "shot={shot} dataset={dataset} HM={HM:.4f} ref={reference_mean_HM:.4f} "
            "delta={delta_vs_reference_mean:+.4f} selected={selected_count}/{n}".format(
                **row
            )
        )
    lines.append("")
    for row in controls:
        lines.append(
            "random shot={shot}: actual_sum={actual_delta_sum:+.4f} "
            "random_mean={random_mean_delta_sum:+.4f} p_ge={p_random_ge_actual:.4f}".format(
                **row
            )
        )
    lines.append("")
    lines.append("deployed_rule: delta_novel_mass < 0 and delta_entropy < 0 and delta_abs_margin > 0")
    lines.append("uses_dataset_identity=False")
    lines.append("uses_split_identity=False")
    lines.append("uses_metric_feedback_for_deployed_rule=False")
    (OUT / "summary_route26_ulfr_p1_replay.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

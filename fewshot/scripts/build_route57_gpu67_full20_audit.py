from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path


ROOT = Path(r"D:\Ai\a800\gfs-vl-official\paper_ieee_label_free_router\artifacts\libra3d_audit_release")
OUT = ROOT / "route57_prospective_replay_gpu67_full20"
PLAN = OUT / "locked_training_plan_route57_prospective_diag_p1_20260605_gpu67_full12_run2.csv"


REFERENCE = {
    ("scannet200", "regis2"): (0.3781, 0.6953, 0.2935, 0.4128, "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/test.log"),
    ("scannet200", "regis5"): (0.3609, 0.6864, 0.2741, 0.3918, "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/test.log"),
    ("scannetpp", "regis2"): (0.3558, 0.6327, 0.1712, 0.2695, "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/test.log"),
    ("scannetpp", "regis5"): (0.3660, 0.6347, 0.1868, 0.2887, "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12/test.log"),
}


AUDIT = {
    "scannet200_regis2_p01_c01": (0.3695, 0.6870, 0.2848, 0.4027),
    "scannet200_regis2_p01_c02": (0.3599, 0.6864, 0.2728, 0.3904),
    "scannet200_regis2_p01_c03": (0.3622, 0.6926, 0.2741, 0.3927),
    "scannet200_regis5_p02_c01": (0.3648, 0.6952, 0.2767, 0.3958),
    "scannet200_regis5_p02_c02": (0.3707, 0.6951, 0.2842, 0.4034),
    "scannet200_regis5_p02_c03": (0.3635, 0.6937, 0.2755, 0.3944),
    "scannetpp_regis2_p03_c01": (0.3522, 0.6388, 0.1612, 0.2574),
    "scannetpp_regis2_p03_c02": (0.3658, 0.6229, 0.1945, 0.2964),
    "scannetpp_regis2_p03_c03": (0.3725, 0.6420, 0.1929, 0.2966),
    "scannetpp_regis5_p04_c01": (0.3624, 0.6230, 0.1887, 0.2896),
    "scannetpp_regis5_p04_c02": (0.3655, 0.6319, 0.1880, 0.2898),
    "scannetpp_regis5_p04_c03": (0.3606, 0.6487, 0.1685, 0.2676),
}


TIMES = {
    "short": {
        "scannet200_regis2_p01_c01": ("6", "2026-06-05 08:09:55", "2026-06-05 08:50:38"),
        "scannet200_regis2_p01_c02": ("6", "2026-06-05 08:51:02", "2026-06-05 09:30:33"),
        "scannet200_regis2_p01_c03": ("6", "2026-06-05 09:31:09", "2026-06-05 10:11:16"),
        "scannet200_regis5_p02_c01": ("7", "2026-06-05 08:09:55", "2026-06-05 08:49:19"),
        "scannet200_regis5_p02_c02": ("7", "2026-06-05 08:51:02", "2026-06-05 09:29:14"),
        "scannet200_regis5_p02_c03": ("7", "2026-06-05 09:31:09", "2026-06-05 10:10:41"),
        "scannetpp_regis2_p03_c01": ("6", "2026-06-05 10:12:16", "2026-06-05 11:14:59"),
        "scannetpp_regis2_p03_c02": ("6", "2026-06-05 11:15:26", "2026-06-05 12:14:33"),
        "scannetpp_regis2_p03_c03": ("6", "2026-06-05 12:15:36", "2026-06-05 13:20:53"),
        "scannetpp_regis5_p04_c01": ("7", "2026-06-05 10:12:16", "2026-06-05 11:12:25"),
        "scannetpp_regis5_p04_c02": ("7", "2026-06-05 11:15:26", "2026-06-05 12:15:04"),
        "scannetpp_regis5_p04_c03": ("7", "2026-06-05 12:15:36", "2026-06-05 13:18:58"),
    },
    "full20": {
        "scannet200_regis2_p01_c01": ("6", "2026-06-05 15:13:09", "2026-06-05 18:05:51"),
        "scannet200_regis2_p01_c02": ("6", "2026-06-05 15:13:09", "2026-06-05 17:58:18"),
        "scannet200_regis2_p01_c03": ("6", "2026-06-05 19:27:56", "2026-06-05 22:16:50"),
        "scannet200_regis5_p02_c01": ("6", "2026-06-05 19:27:56", "2026-06-05 22:14:17"),
        "scannet200_regis5_p02_c02": ("6", "2026-06-05 23:41:42", "2026-06-06 02:20:36"),
        "scannet200_regis5_p02_c03": ("6", "2026-06-05 23:41:42", "2026-06-06 02:29:17"),
        "scannetpp_regis2_p03_c01": ("7", "2026-06-05 15:13:09", "2026-06-05 19:27:43"),
        "scannetpp_regis2_p03_c02": ("7", "2026-06-05 15:13:09", "2026-06-05 19:13:57"),
        "scannetpp_regis2_p03_c03": ("7", "2026-06-05 19:27:56", "2026-06-05 23:39:31"),
        "scannetpp_regis5_p04_c01": ("7", "2026-06-05 19:27:56", "2026-06-05 23:41:33"),
        "scannetpp_regis5_p04_c02": ("7", "2026-06-05 23:41:42", "2026-06-06 03:42:14"),
        "scannetpp_regis5_p04_c03": ("7", "2026-06-05 23:41:42", "2026-06-06 03:48:16"),
    },
}


def hours(start: str, end: str) -> float:
    fmt = "%Y-%m-%d %H:%M:%S"
    return (datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds() / 3600.0


def fmt_float(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "NA"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def summarize(rows: list[dict[str, object]], scope: str) -> dict[str, str]:
    pools = sorted({str(r["blind_pool_id"]) for r in rows})
    pass_rows = [r for r in rows if r["screen_decision"] == "train"]
    reject_rows = [r for r in rows if r["screen_decision"] != "train"]
    counts = {k: sum(1 for r in rows if r["audit_class"] == k) for k in ["TP", "FP", "FN", "TR"]}
    deltas = [float(r["audit_delta_HM"]) for r in rows]
    pass_deltas = [float(r["audit_delta_HM"]) for r in pass_rows]
    reject_deltas = [float(r["audit_delta_HM"]) for r in reject_rows]
    pool_best = {p: [r for r in rows if r["blind_pool_id"] == p and r["candidate_pool_best"] == "True"] for p in pools}
    top1 = sum(1 for p in pools if pool_best[p] and int(pool_best[p][0]["rank_by_frozen_score"]) <= 1)
    top2 = sum(1 for p in pools if pool_best[p] and int(pool_best[p][0]["rank_by_frozen_score"]) <= 2)
    top3 = sum(1 for p in pools if pool_best[p] and int(pool_best[p][0]["rank_by_frozen_score"]) <= 3)
    hard_hits = sum(1 for p in pools if any(r["hard_route_hits_reference_included_best"] == "True" for r in rows if r["blind_pool_id"] == p))
    pass_count = len(pass_rows)
    cand_count = len(rows)
    pool_count = len(pools)
    return {
        "scope": scope,
        "pools": str(pool_count),
        "candidates": str(cand_count),
        "pass": str(pass_count),
        "reject": str(len(reject_rows)),
        "TP": str(counts["TP"]),
        "FP": str(counts["FP"]),
        "FN": str(counts["FN"]),
        "TR": str(counts["TR"]),
        "pass_precision": fmt_float(counts["TP"] / pass_count if pass_count else None),
        "reject_false_negative_rate": fmt_float(counts["FN"] / len(reject_rows) if reject_rows else None),
        "mean_audit_delta_HM": fmt_float(sum(deltas) / len(deltas), signed=True),
        "mean_pass_delta_HM": fmt_float(sum(pass_deltas) / len(pass_deltas) if pass_deltas else None, signed=True),
        "mean_reject_delta_HM": fmt_float(sum(reject_deltas) / len(reject_deltas) if reject_deltas else None, signed=True),
        "hard_route_reference_included_best_hit_rate": fmt_float(hard_hits / pool_count if pool_count else None),
        "candidate_best_in_frozen_top1_rate": fmt_float(top1 / pool_count if pool_count else None),
        "candidate_best_in_frozen_top2_rate": fmt_float(top2 / pool_count if pool_count else None),
        "candidate_best_in_frozen_top3_rate": fmt_float(top3 / pool_count if pool_count else None),
        "candidate_full_training_reduction_if_only_pass_full_trained": fmt_float((cand_count - pass_count) / cand_count if cand_count else None),
        "reference_included_full_training_reduction_4ref_12cand_to_4ref_pass": fmt_float((pool_count + cand_count - (pool_count + pass_count)) / (pool_count + cand_count) if (pool_count + cand_count) else None),
        "note": "Strict GPU6/7 full20 audit. Audit HM is post-screening only; locked screening excluded HM/IoU/dataset/split identity.",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows: list[dict[str, object]] = []
    with PLAN.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["candidate_id"]
            audit_miou, audit_base, audit_novel, audit_hm = AUDIT[cid]
            ref_miou, ref_base, ref_novel, ref_hm, ref_src = REFERENCE[(row["dataset"], row["split"])]
            delta = audit_hm - ref_hm
            decision = row["screen_decision"]
            positive = audit_hm > ref_hm
            audit_class = ("TP" if positive else "FP") if decision == "train" else ("FN" if positive else "TR")
            source_log = (
                f"exp/{row['dataset']}/{row['dataset']}_k1_{row['candidate']}_{row['split']}_"
                "route57_prospective_full20_p1_20260605_gpu67_full12_run1_"
                f"{cid}_ep20_bs12_attempt01_bs12_chunk32768/train.log"
            )
            merged = {
                "tag": "route57_prospective_full20_p1_20260605_gpu67_full12_run1",
                "diag_tag": row["tag"],
                "candidate_id": cid,
                "blind_pool_id": row["blind_pool_id"],
                "blind_candidate_id": row["blind_candidate_id"],
                "dataset": row["dataset"],
                "split": row["split"],
                "family": row["family"],
                "candidate": row["candidate"],
                "screen_decision": decision,
                "bounded_cleanup_pass": row["bounded_cleanup_pass"],
                "rank_by_frozen_score": row["rank_by_frozen_score"],
                "screen_score": row["screen_score"],
                "pool_size": row["pool_size"],
                "pass_count": row["pass_count"],
                "reference_mIoU": fmt_float(ref_miou),
                "reference_Base": fmt_float(ref_base),
                "reference_Novel": fmt_float(ref_novel),
                "reference_HM": fmt_float(ref_hm),
                "audit_mIoU": fmt_float(audit_miou),
                "audit_Base": fmt_float(audit_base),
                "audit_Novel": fmt_float(audit_novel),
                "audit_HM": fmt_float(audit_hm),
                "audit_delta_HM": fmt_float(delta, signed=True),
                "audit_positive_over_reference": str(positive),
                "audit_class": audit_class,
                "audit_only": "True",
                "audit_metric_source": source_log,
                "reference_metric_source": ref_src,
                "decision_locked_before_training": row["decision_locked_before_training"],
                "delta_novel_mass": row["delta_novel_mass"],
                "delta_entropy": row["delta_entropy"],
                "delta_abs_margin": row["delta_abs_margin"],
                "base_to_novel_ratio": row["base_to_novel_ratio"],
                "high_conf_base_flip_ratio": row["high_conf_base_flip_ratio"],
                "disagreement_ratio": row["disagreement_ratio"],
                "low_margin_change_total_ratio": row["low_margin_change_total_ratio"],
                "batch_size": row["batch_size"],
                "gpu_id_screening": row["gpu_id"],
                "seed": row["seed"],
            }
            rows.append(merged)

    for pool in sorted({r["blind_pool_id"] for r in rows}):
        pool_rows = [r for r in rows if r["blind_pool_id"] == pool]
        best = max(pool_rows, key=lambda r: float(r["audit_HM"]))
        ref_hm = float(best["reference_HM"])
        ref_best = best if float(best["audit_HM"]) > ref_hm else None
        hard_hit = ref_best is None or ref_best["screen_decision"] == "train"
        for r in pool_rows:
            r["candidate_pool_best"] = str(r is best)
            r["reference_included_best"] = "reference" if ref_best is None else ref_best["blind_candidate_id"]
            r["hard_route_hits_reference_included_best"] = str(hard_hit and (ref_best is None or r is ref_best))

    rows = sorted(rows, key=lambda r: (str(r["blind_pool_id"]), int(r["rank_by_frozen_score"])))
    write_csv(OUT / "route57_gpu67_full20_audit_merged.csv", [{k: str(v) for k, v in r.items()} for r in rows])
    summary = [summarize(rows, "all")]
    write_csv(OUT / "route57_gpu67_full20_audit_summary.csv", summary)
    by_dataset = [summarize([r for r in rows if r["dataset"] == ds], ds) for ds in sorted({r["dataset"] for r in rows})]
    write_csv(OUT / "route57_gpu67_full20_audit_by_dataset.csv", by_dataset)
    by_family = [summarize([r for r in rows if r["family"] == family], family) for family in sorted({r["family"] for r in rows})]
    write_csv(OUT / "route57_gpu67_full20_audit_by_family.csv", by_family)

    cost_rows: list[dict[str, str]] = []
    for stage, epoch in [("short", "5"), ("full20", "20")]:
        for cid, (gpu, start, end) in TIMES[stage].items():
            cost_rows.append({
                "stage": stage,
                "candidate_id": cid,
                "gpu_id": gpu,
                "epoch": epoch,
                "batch_size": "12",
                "rcpl_similarity_chunk_size": "32768",
                "started_at": start,
                "finished_at": end,
                "gpu_hours": f"{hours(start, end):.6f}",
            })
    write_csv(OUT / "route57_gpu67_full20_cost_by_task.csv", cost_rows)

    short_total = sum(float(r["gpu_hours"]) for r in cost_rows if r["stage"] == "short")
    full_total = sum(float(r["gpu_hours"]) for r in cost_rows if r["stage"] == "full20")
    passed = {r["candidate_id"] for r in rows if r["screen_decision"] == "train"}
    passed_full = sum(float(r["gpu_hours"]) for r in cost_rows if r["stage"] == "full20" and r["candidate_id"] in passed)
    diag_wall = hours("2026-06-05 13:26:39", "2026-06-05 13:32:26")
    diag_gpu_upper = 2 * diag_wall
    deployable_libragpu = short_total + diag_gpu_upper + passed_full
    write_csv(OUT / "route57_gpu67_full20_cost_summary.csv", [{
        "scope": "strict_gpu67_full20_prospective",
        "candidates": "12",
        "passed_candidates": str(len(passed)),
        "train_all_candidate_full_gpu_hours": f"{full_total:.3f}",
        "libra_short_gpu_hours": f"{short_total:.3f}",
        "libra_diag_gpu_hours_upper_bound": f"{diag_gpu_upper:.3f}",
        "libra_passed_full_gpu_hours": f"{passed_full:.3f}",
        "libra_deployable_late_stage_gpu_hours": f"{deployable_libragpu:.3f}",
        "candidate_only_gpu_hour_reduction": f"{(full_total - deployable_libragpu) / full_total:.4f}",
        "full_all_audit_gpu_hours_for_reporting_rejects": f"{full_total:.3f}",
        "short_wall_hours": f"{hours('2026-06-05 08:09:55', '2026-06-05 13:21:46'):.3f}",
        "diag_wall_hours": f"{diag_wall:.3f}",
        "full20_wall_hours_four_concurrent_audit_only": f"{hours('2026-06-05 15:13:09', '2026-06-06 03:48:27'):.3f}",
        "note": "GPU-hour bill uses per-task supervisor times. The four-concurrent full20 wall time is audit-only and is not used as an end-to-end timing claim.",
    }])


if __name__ == "__main__":
    main()

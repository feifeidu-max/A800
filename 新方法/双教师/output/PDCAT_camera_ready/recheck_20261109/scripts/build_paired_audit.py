#!/usr/bin/env python3
"""Build read-only PDCAT Table 1(c) paired-fold audit evidence.

Outputs (under recheck_20261109/evidence):
  - paired_fold_audit.json
  - paired_fold_rawscores.csv
  - paired_fold_summary.csv

No training, no paper/Overleaf edits, no credential reads.
"""
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

T_CRIT_975_DF4 = 2.7764451051977987
OUT_DIR = Path(r"C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/evidence")

GROUPS = [
    {
        "key": "ScanNet200_5shot",
        "setting": "ScanNet200 5-shot",
        "dataset": "ScanNet200",
        "shots": 5,
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours": [46.62, 45.23, 45.08, 47.01, 45.94],
        "baseline": [44.20, 44.93, 44.26, 43.99, 45.41],
        "paper": {"mean": 1.42, "sd": 1.22, "positive": "5/5",
                  "range_min": 0.30, "range_max": 3.02},
        "source": "server report §1.3 (lines 36-41)",
    },
    {
        "key": "ScanNet200_1shot",
        "setting": "ScanNet200 1-shot",
        "dataset": "ScanNet200",
        "shots": 1,
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours": [42.44, 43.66, 43.19, 43.91, 42.80],
        "baseline": [43.08, 43.23, 43.50, 42.88, 42.89],
        "paper": {"mean": 0.08, "sd": 0.66, "positive": "3/5",
                  "range_min": -0.64, "range_max": 1.03},
        "source": ("ours: local k1fix record lines 17-22 / 46-50 and server "
                   "launch_logs_k1fix final eval lines; baseline: server report §1.2 lines 22-27"),
    },
    {
        "key": "ScanNetpp_5shot",
        "setting": "ScanNet++ 5-shot",
        "dataset": "ScanNet++",
        "shots": 5,
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours": [34.65, 35.97, 34.51, 33.44, 33.47],
        "baseline": [33.06, 35.28, 34.93, 34.71, 33.42],
        "paper": {"mean": 0.13, "sd": 1.09, "positive": "3/5",
                  "range_min": -1.27, "range_max": 1.59},
        "source": "server report §2.3 (lines 84-89)",
    },
    {
        "key": "ScanNetpp_1shot",
        "setting": "ScanNet++ 1-shot",
        "dataset": "ScanNet++",
        "shots": 1,
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours": [31.97, 32.07, 32.56, 31.74, 29.17],
        "baseline": [30.42, 31.81, 30.51, 32.23, 30.08],
        "paper": {"mean": 0.49, "sd": 1.28, "positive": "3/5",
                  "range_min": -0.91, "range_max": 2.05},
        "source": "server report §2.2 (lines 71-76)",
    },
]


def r2(x):
    return round(x + 0.0, 2)


def compute_group(g):
    ours = g["ours"]
    base = g["baseline"]
    deltas = [o - b for o, b in zip(ours, base)]
    n = len(deltas)
    m = mean(deltas)
    sd = stdev(deltas)  # sample SD, ddof=1
    se = sd / math.sqrt(n)
    half = T_CRIT_975_DF4 * se
    ci_low, ci_high = m - half, m + half

    ours_mean = mean(ours)
    base_mean = mean(base)
    # Difference of the two separately rounded HM means (as displayed in Tables 1a/1b)
    diff_rounded_means = r2(ours_mean) - r2(base_mean)
    # Mean of paired deltas formed after rounding each HM to 2 decimals
    m_from_hm_2dp = mean([round(o, 2) - round(b, 2) for o, b in zip(ours, base)])
    # Mean of paired deltas rounded to 2 decimals first
    m_from_delta_2dp = mean([round(d, 2) for d in deltas])

    positive = [f for f, d in zip(g["folds"], deltas) if d > 0]
    negative = [f for f, d in zip(g["folds"], deltas) if d < 0]
    zero = [f for f, d in zip(g["folds"], deltas) if d == 0]

    return {
        "setting": g["setting"],
        "dataset": g["dataset"],
        "shots": g["shots"],
        "folds": g["folds"],
        "ours_hm_pct_4dp": [round(x, 4) for x in ours],
        "baseline_hm_pct_4dp": [round(x, 4) for x in base],
        "paired_delta_pt_4dp": [round(d, 4) for d in deltas],
        "paired_delta_pt_2dp": [round(d, 2) for d in deltas],
        "n_folds": n,
        "mean_pt": round(m, 9),
        "mean_pt_2dp": r2(m),
        "sample_sd_pt_ddof1": round(sd, 9),
        "sample_sd_pt_2dp": r2(sd),
        "standard_error_pt": round(se, 9),
        "positive_count": len(positive),
        "positive_folds": positive,
        "negative_count": len(negative),
        "negative_folds": negative,
        "zero_count": len(zero),
        "zero_folds": zero,
        "range_min_pt": round(min(deltas), 4),
        "range_max_pt": round(max(deltas), 4),
        "range_width_pt": round(max(deltas) - min(deltas), 4),
        "t_stat_descriptive": round(m / se, 9),
        "df": 4,
        "t_crit_975_df4": T_CRIT_975_DF4,
        "paired_t_95ci_pt": [round(ci_low, 9), round(ci_high, 9)],
        "ci_includes_zero": ci_low <= 0 <= ci_high,
        "table1c": g["paper"],
        "table1c_match": {
            "mean": r2(m) == g["paper"]["mean"],
            "sample_sd": r2(sd) == g["paper"]["sd"],
            "positive_count": f"{len(positive)}/5" == g["paper"]["positive"],
            "range": (r2(min(deltas)) == g["paper"]["range_min"]
                      and r2(max(deltas)) == g["paper"]["range_max"]),
        },
        "rounding_audit": {
            "ours_mean_pct": round(ours_mean, 6),
            "ours_mean_pct_2dp": r2(ours_mean),
            "baseline_mean_pct": round(base_mean, 6),
            "baseline_mean_pct_2dp": r2(base_mean),
            "difference_of_rounded_hm_means_pt": diff_rounded_means,
            "mean_of_paired_deltas_pt": round(m, 9),
            "mean_of_deltas_from_2dp_hm_pt": round(m_from_hm_2dp, 9),
            "mean_of_2dp_rounded_deltas_pt": round(m_from_delta_2dp, 9),
            "table1c_mean_pt": g["paper"]["mean"],
            "rounding_delta_pt": round(m - g["paper"]["mean"], 9),
            "note": ("The 4-dp HM percentages are already exact at 2 decimal places in percent; "
                     "all three mean paths coincide. Table 1(c) mean equals the exact paired mean "
                     "after 2-dp rounding, with no half-way case."),
        },
        "source": g["source"],
        "verification_status": (
            "ours_direct_final_eval_log; baseline_report_transcription"
            if g["key"] == "ScanNet200_1shot"
            else "report_transcription"
        ),
    }


def main():
    groups = {g["key"]: compute_group(g) for g in GROUPS}
    ts = datetime.now().astimezone().isoformat(timespec="seconds")

    mismatches = []
    sn = groups["ScanNet200_1shot"]
    if not sn["table1c_match"]["positive_count"]:
        mismatches.append({
            "setting": "ScanNet200 1-shot",
            "field": "Folds > 0",
            "table1c_value": "3/5",
            "recomputed_value": f"{sn['positive_count']}/5",
            "positive_folds": sn["positive_folds"],
            "negative_folds": sn["negative_folds"],
            "impact": ("Only the fold count is wrong. Mean +0.08 pt, sample SD 0.66 pt, "
                       "and range -0.64 to +1.03 all match the recomputation."),
        })

    audit = {
        "audit_id": "PDCAT_table1c_paired_fold_audit_20261109",
        "created_at": ts,
        "mode": "read-only",
        "scope": "Table 1(c), all four settings, five paired folds each",
        "paper_under_audit": {
            "path": "C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex",
            "table1c_lines": "144-151",
            "table1c_rows_lines": "148-151",
            "paired_analysis_text_line": "239",
            "table1c_rows_as_written": [
                "ScanNet200 5-shot & +1.42 & 1.22 & 5/5 & +0.30 to +3.02",
                "ScanNet200 1-shot & +0.08 & 0.66 & 3/5 & -0.64 to +1.03",
                "ScanNet++ 5-shot & +0.13 & 1.09 & 3/5 & -1.27 to +1.59",
                "ScanNet++ 1-shot & +0.49 & 1.28 & 3/5 & -0.91 to +2.05",
            ],
        },
        "statistics": {
            "unit": "percentage points (pt) of HM IoU",
            "delta_definition": "ours HM minus baseline HM on the same regis fold",
            "mean": "arithmetic mean of the five paired deltas",
            "sample_sd": "sample standard deviation, ddof=1",
            "ci": "two-sided descriptive paired t interval: mean +/- t(0.975,4) * SD / sqrt(5)",
            "t_crit_975_df4": T_CRIT_975_DF4,
            "ci_caveat": ("Descriptive only. n=5 folds; folds share the same evaluation split/support "
                          "resampling and are not independent draws; do not describe these intervals "
                          "as strict significance tests."),
            "annotation_caveat": ("Paired means only that both methods are evaluated on the same five "
                                  "evaluation folds. Ours uses an additional offline train-GT budget for "
                                  "anchor calibration/training; this is not a matched-annotation comparison."),
        },
        "groups": groups,
        "table1c_check": {
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "verdict": ("Three of four rows match Table 1(c) on mean, sample SD, positive count and range. "
                        "The ScanNet200 1-shot row matches on mean/SD/range but its positive count is 2/5, "
                        "not the printed 3/5."),
        },
        "proposed_table1c_layout": {
            "note": ("Read-only proposal: show the five fold deltas and sample SD per row, replacing the "
                     "range-only column. Do not edit the paper from this audit."),
            "columns": ["Setting", "regis1", "regis2", "regis3", "regis4", "regis5",
                        "Mean", "Sample SD", "Folds > 0"],
            "rows": [
                ["ScanNet200 5-shot", "+2.42", "+0.30", "+0.82", "+3.02", "+0.53",
                 "+1.42", "1.22", "5/5"],
                ["ScanNet200 1-shot", "-0.64", "+0.43", "-0.31", "+1.03", "-0.09",
                 "+0.08", "0.66", "2/5"],
                ["ScanNet++ 5-shot", "+1.59", "+0.69", "-0.42", "-1.27", "+0.05",
                 "+0.13", "1.09", "3/5"],
                ["ScanNet++ 1-shot", "+1.55", "+0.26", "+2.05", "-0.49", "-0.91",
                 "+0.49", "1.28", "3/5"],
            ],
        },
        "verification_summary": {
            "directly_verified_from_final_eval_log": [
                "ScanNet200 1-shot Ours HM arrays (five folds, k1fix launch logs)",
            ],
            "report_transcription_not_rechecked_in_this_session": [
                "ScanNet200 5-shot Ours and baseline per-fold HM",
                "ScanNet200 1-shot baseline per-fold HM",
                "ScanNet++ 5-shot Ours and baseline per-fold HM",
                "ScanNet++ 1-shot Ours and baseline per-fold HM",
            ],
            "report_transcription_source": (
                "Server report states all 40 Finals were verified line-by-line from each "
                "exp directory's train.log; those raw log lines were not re-read here because "
                "the SSH inner target began refusing connections."
            ),
        },
        "unverified_items": [
            ("ScanNet200 1-shot baseline per-fold HM [43.08, 43.23, 43.50, 42.88, 42.89] "
             "comes from the already-read server report §1.2 (lines 22-27); its underlying "
             "exp/scannet200/hop3d_formal_phase2_scannet200_k1_regis*/train.log final lines were "
             "not independently re-read because the SSH endpoint refused connections during this audit."),
            ("ScanNet200 5-shot and both ScanNet++ per-fold HM arrays come from the same server report "
             "(§1.3 lines 36-41, §2.2 lines 71-76, §2.3 lines 84-89); their underlying train.log final "
             "lines were not independently re-read in this session for the same SSH outage."),
            ("The server report itself states that all 40 Finals (20 main cells + 20 LR cells) were "
             "verified line-by-line from each exp directory's train.log, and its K1 baseline mean "
             "0.4312 matches Table 1(b)'s 43.12."),
            ("ScanNet200 1-shot Ours HM arrays WERE independently verified from the k1fix final eval "
             "lines in dual_teacher_v4/launch_logs_k1fix/ (HM_IoU 0.4244/0.4366/0.4319/0.4391/0.4280). "
             "The canonical exp/.../train.log copies were not re-read."),
        ],
        "sources": [
            {
                "kind": "local experiment record",
                "path": "C:/Ai/a800/新方法/双教师/实验记录_k1fix_1shot重跑结果_20260925.md",
                "lines": "17-22 (five-fold table and mean), 37 (baseline 43.12), 46-50 (per-fold HM)",
            },
            {
                "kind": "server full5 comparison report",
                "path": "/duqifei/duqifei/fewshot/HOP3D/audit_verification_20260911/docs/系统full5对比_数据汇报_20260907.md",
                "lines": "22-27 (SN200 K1 baseline), 36-41 (SN200 K5), 71-76 (SN++ K1), 84-89 (SN++ K5)",
            },
            {
                "kind": "server k1fix final eval logs",
                "path": "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/launch_logs_k1fix/",
                "detail": {
                    "regis1": "train_regis1_resume2_20260925.log, 2026-09-25 10:54:57, HM_IoU 0.4244",
                    "regis2": "train_regis2.log, 2026-09-25 05:20:24, HM_IoU 0.4366",
                    "regis3": "train_regis3.log, 2026-09-25 06:46:48, HM_IoU 0.4319",
                    "regis4": "train_regis4.log, 2026-09-25 07:25:04, HM_IoU 0.4391",
                    "regis5": "train_regis5.log, 2026-09-25 06:28:24, HM_IoU 0.4280",
                },
            },
            {
                "kind": "canonical k1fix experiment logs (not re-read this session)",
                "path": "/duqifei/duqifei/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k1_regis{N}_k1calib_20260920/train.log",
            },
        ],
        "provenance": {
            "training_run": False,
            "paper_modified": False,
            "overleaf_touched": False,
            "credentials_read": False,
            "ssh_status": ("SSH a800 worked for the initial reads, then the inner target began "
                           "refusing connections; per coordinator instruction, no further repeated retries."),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "paired_fold_audit.json"
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Long-format raw scores, one row per setting/fold, with summary columns repeated.
    raw_path = OUT_DIR / "paired_fold_rawscores.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as fh:
        cols = ["setting", "dataset", "shots", "fold", "ours_hm_pct", "baseline_hm_pct",
                "paired_delta_pt", "n_folds", "mean_pt", "sample_sd_pt_ddof1",
                "positive_count", "range_min_pt", "range_max_pt",
                "ci95_low_pt", "ci95_high_pt", "source"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for g in groups.values():
            for i, fold in enumerate(g["folds"]):
                w.writerow({
                    "setting": g["setting"],
                    "dataset": g["dataset"],
                    "shots": g["shots"],
                    "fold": fold,
                    "ours_hm_pct": f"{g['ours_hm_pct_4dp'][i]:.4f}",
                    "baseline_hm_pct": f"{g['baseline_hm_pct_4dp'][i]:.4f}",
                    "paired_delta_pt": f"{g['paired_delta_pt_4dp'][i]:+.4f}",
                    "n_folds": g["n_folds"],
                    "mean_pt": f"{g['mean_pt']:.6f}",
                    "sample_sd_pt_ddof1": f"{g['sample_sd_pt_ddof1']:.6f}",
                    "positive_count": g["positive_count"],
                    "range_min_pt": f"{g['range_min_pt']:+.4f}",
                    "range_max_pt": f"{g['range_max_pt']:+.4f}",
                    "ci95_low_pt": f"{g['paired_t_95ci_pt'][0]:+.6f}",
                    "ci95_high_pt": f"{g['paired_t_95ci_pt'][1]:+.6f}",
                    "source": g["source"],
                })

    # Wide summary for the proposed Table 1(c) layout.
    summary_path = OUT_DIR / "paired_fold_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        cols = ["setting", "regis1", "regis2", "regis3", "regis4", "regis5",
                "mean_pt", "sample_sd_pt_ddof1", "positive_count", "folds_gt_zero",
                "range_min_pt", "range_max_pt", "ci95_low_pt", "ci95_high_pt",
                "table1c_mean", "table1c_sd", "table1c_positive", "match_mean",
                "match_sample_sd", "match_positive", "match_range"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for g in groups.values():
            d = g["paired_delta_pt_4dp"]
            w.writerow({
                "setting": g["setting"],
                "regis1": f"{d[0]:+.2f}",
                "regis2": f"{d[1]:+.2f}",
                "regis3": f"{d[2]:+.2f}",
                "regis4": f"{d[3]:+.2f}",
                "regis5": f"{d[4]:+.2f}",
                "mean_pt": f"{g['mean_pt']:.6f}",
                "sample_sd_pt_ddof1": f"{g['sample_sd_pt_ddof1']:.6f}",
                "positive_count": g["positive_count"],
                "folds_gt_zero": f"{g['positive_count']}/5",
                "range_min_pt": f"{g['range_min_pt']:+.4f}",
                "range_max_pt": f"{g['range_max_pt']:+.4f}",
                "ci95_low_pt": f"{g['paired_t_95ci_pt'][0]:+.6f}",
                "ci95_high_pt": f"{g['paired_t_95ci_pt'][1]:+.6f}",
                "table1c_mean": g["table1c"]["mean"],
                "table1c_sd": g["table1c"]["sd"],
                "table1c_positive": g["table1c"]["positive"],
                "match_mean": g["table1c_match"]["mean"],
                "match_sample_sd": g["table1c_match"]["sample_sd"],
                "match_positive": g["table1c_match"]["positive_count"],
                "match_range": g["table1c_match"]["range"],
            })

    print(f"WROTE {json_path}")
    print(f"WROTE {raw_path}")
    print(f"WROTE {summary_path}")
    for g in groups.values():
        print(f"{g['setting']}: deltas={g['paired_delta_pt_2dp']} mean={g['mean_pt']:.6f} "
              f"sd={g['sample_sd_pt_ddof1']:.6f} pos={g['positive_count']}/5 "
              f"ci=[{g['paired_t_95ci_pt'][0]:.6f},{g['paired_t_95ci_pt'][1]:.6f}] "
              f"match={g['table1c_match']}")


if __name__ == "__main__":
    main()

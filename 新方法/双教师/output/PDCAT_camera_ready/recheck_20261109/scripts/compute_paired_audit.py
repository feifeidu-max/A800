#!/usr/bin/env python3
"""Read-only recomputation of PDCAT Table 1(c) paired fold statistics.

Inputs are the four per-fold HM arrays transcribed from:
  - local 实验记录_k1fix_1shot重跑结果_20260925.md (SN200 1-shot, fixed package)
  - server docs/系统full5对比_数据汇报_20260907.md (three remaining groups)
  - server final train.log lines for the k1fix runs (verified)

Outputs a JSON evidence file. No training, no network writes, no credentials.
"""
import json
import math
from pathlib import Path
from statistics import mean, stdev

# two-sided 97.5% quantile, Student t, df=4
T_CRIT_975_DF4 = 2.7764451051977987

GROUPS = {
    "ScanNet200_5shot": {
        "label": "ScanNet200 5-shot",
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours_hm_pct": [46.62, 45.23, 45.08, 47.01, 45.94],
        "baseline_hm_pct": [44.20, 44.93, 44.26, 43.99, 45.41],
        "paper": {"mean": 1.42, "sd": 1.22, "positive": "5/5",
                  "range_min": 0.30, "range_max": 3.02},
    },
    "ScanNet200_1shot": {
        "label": "ScanNet200 1-shot",
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours_hm_pct": [42.44, 43.66, 43.19, 43.91, 42.80],
        "baseline_hm_pct": [43.08, 43.23, 43.50, 42.88, 42.89],
        "paper": {"mean": 0.08, "sd": 0.66, "positive": "3/5",
                  "range_min": -0.64, "range_max": 1.03},
    },
    "ScanNetpp_5shot": {
        "label": "ScanNet++ 5-shot",
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours_hm_pct": [34.65, 35.97, 34.51, 33.44, 33.47],
        "baseline_hm_pct": [33.06, 35.28, 34.93, 34.71, 33.42],
        "paper": {"mean": 0.13, "sd": 1.09, "positive": "3/5",
                  "range_min": -1.27, "range_max": 1.59},
    },
    "ScanNetpp_1shot": {
        "label": "ScanNet++ 1-shot",
        "folds": ["regis1", "regis2", "regis3", "regis4", "regis5"],
        "ours_hm_pct": [31.97, 32.07, 32.56, 31.74, 29.17],
        "baseline_hm_pct": [30.42, 31.81, 30.51, 32.23, 30.08],
        "paper": {"mean": 0.49, "sd": 1.28, "positive": "3/5",
                  "range_min": -0.91, "range_max": 2.05},
    },
}


def r2(x):
    # round-half-away-from-zero is not needed here; values are not ties
    return round(x + 0.0, 2)


def compute(group):
    ours = group["ours_hm_pct"]
    base = group["baseline_hm_pct"]
    deltas = [o - b for o, b in zip(ours, base)]
    m = mean(deltas)
    sd = stdev(deltas)  # ddof=1
    n = len(deltas)
    se = sd / math.sqrt(n)
    half = T_CRIT_975_DF4 * se

    # Alternative: first round each HM to 2 decimals (as displayed in Tables 1a/1b)
    ours_r = [round(x, 2) for x in ours]
    base_r = [round(x, 2) for x in base]
    deltas_from_rounded_hm = [o - b for o, b in zip(ours_r, base_r)]
    m_from_rounded_hm = mean(deltas_from_rounded_hm)
    sd_from_rounded_hm = stdev(deltas_from_rounded_hm)

    # Alternative: round each paired delta to 2 decimals first
    deltas_r = [round(d, 2) for d in deltas]
    m_from_rounded_delta = mean(deltas_r)
    sd_from_rounded_delta = stdev(deltas_r)

    return {
        "label": group["label"],
        "folds": group["folds"],
        "ours_hm_pct_4dp": ours,
        "baseline_hm_pct_4dp": base,
        "paired_delta_pt_4dp": [round(d, 4) for d in deltas],
        "paired_delta_pt_rounded_2dp": deltas_r,
        "n_folds": n,
        "mean_pt_exact": round(m, 6),
        "mean_pt_rounded_2dp": r2(m),
        "sample_sd_pt_ddof1_exact": round(sd, 6),
        "sample_sd_pt_rounded_2dp": r2(sd),
        "standard_error_pt": round(se, 6),
        "positive_count": sum(1 for d in deltas if d > 0),
        "zero_count": sum(1 for d in deltas if d == 0),
        "negative_count": sum(1 for d in deltas if d < 0),
        "range_min_pt": round(min(deltas), 4),
        "range_max_pt": round(max(deltas), 4),
        "paired_t_95ci_pt": [round(m - half, 6), round(m + half, 6)],
        "paired_t_ci_halfwidth_pt": round(half, 6),
        "t_crit_975_df4": T_CRIT_975_DF4,
        "mean_from_hm_rounded_2dp": round(m_from_rounded_hm, 6),
        "sd_from_hm_rounded_2dp": round(sd_from_rounded_hm, 6),
        "mean_from_delta_rounded_2dp": round(m_from_rounded_delta, 6),
        "sd_from_delta_rounded_2dp": round(sd_from_rounded_delta, 6),
        "paper_table1c": group["paper"],
        "checks": {
            "mean_matches_paper_after_2dp": r2(m) == group["paper"]["mean"],
            "sd_matches_paper_after_2dp": r2(sd) == group["paper"]["sd"],
            "positive_count_matches_paper": f"{sum(1 for d in deltas if d > 0)}/5" == group["paper"]["positive"],
            "range_matches_paper": (r2(min(deltas)) == group["paper"]["range_min"]
                                    and r2(max(deltas)) == group["paper"]["range_max"]),
        },
    }


def main():
    out = {}
    for key, group in GROUPS.items():
        out[key] = compute(group)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
